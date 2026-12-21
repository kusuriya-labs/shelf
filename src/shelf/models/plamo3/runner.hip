#include <shelf/models/plamo3/runner.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/output_gather.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/models/common/weight_slot.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace shelf::plamo3 {

namespace {

Status hip_check(hipError_t err, const char* what, const char* file, int line) {
    if (err == hipSuccess) {
        return Status::make_ok();
    }
    return Status::hip_error(what, hipGetErrorString(err), file, line);
}

std::size_t estimate_arena_bytes(const Config& cfg, uint32_t max_seqs, uint32_t max_seq_len,
                                 uint32_t max_batch_tokens, uint32_t page_tokens,
                                 kernel::KVCacheDType kv_dtype, std::size_t override_bytes) {
    if (override_bytes != 0u) {
        return override_bytes;
    }
    const uint64_t h = cfg.hidden_size;
    const uint64_t q = cfg.num_attention_heads * cfg.head_dim;
    const uint64_t kv = cfg.num_key_value_heads * cfg.head_dim;
    const uint64_t f = cfg.intermediate_size;
    const uint64_t v = cfg.vocab_size;
    const uint64_t per_layer = (h * q + h * kv * 2u + q * h + h * f * 3u) * 2u + h * 24u;
    const uint64_t weights_bytes =
        per_layer * cfg.num_hidden_layers + v * h * 4u + 64ull * 1024ull * 1024ull;
    const uint32_t pages_per_seq = (max_seq_len + page_tokens - 1u) / page_tokens;
    const uint32_t num_pages = std::max(max_seqs * pages_per_seq + 8u, 16u);
    const uint64_t kv_bytes = state::PagedKVPool::page_bytes(
                                  page_tokens, static_cast<uint32_t>(cfg.num_hidden_layers),
                                  static_cast<uint32_t>(cfg.num_key_value_heads),
                                  static_cast<uint32_t>(cfg.head_dim), kv_dtype) *
                              num_pages;
    const uint64_t ws_bytes =
        static_cast<uint64_t>(max_batch_tokens) * (h * 20u + q * 16u + kv * 16u + f * 16u) +
        static_cast<uint64_t>(max_seqs) * v * 8u + 64ull * 1024ull * 1024ull;
    return static_cast<std::size_t>(weights_bytes + kv_bytes + ws_bytes);
}

}

Plamo3Runner::~Plamo3Runner() {
    (void)shutdown();
}

engine::RunnerCapabilities Plamo3Runner::capabilities() const noexcept {
    engine::RunnerCapabilities caps{};
    caps.supports_speculative_decode = false;
    caps.supports_tree_verify = false;
    caps.supports_fused_sampling = true;
    caps.supports_prefix_state_snapshot = false;
    caps.supports_multimodal = false;
    caps.max_tp_size = 1u;
    return caps;
}

Status Plamo3Runner::bind_resources(state::OpaqueStatePool*,
                                    engine::tp::P2pRingGroup*,
                                    std::span<const int>) {
    return Status::make_ok();
}

Status Plamo3Runner::shutdown() noexcept {
    Status first_err = Status::make_ok();
    if (!initialized_) {
        return first_err;
    }
    initialized_ = false;
    megakernel_ready_ = false;
    if (kv_pool_) {
        slots_.release_all(*kv_pool_);
    }
    slots_.reset();
    linear_ws_.reset();
    rope_local_inv_freq_ = {};
    rope_full_inv_freq_ = {};
    dev_weight_slots_ = {};
    dev_param_slots_ = {};
    ws_x_ = {};
    ws_norm_ = {};
    ws_qkv_ = {};
    ws_kv_raw_ = {};
    ws_q_ = {};
    ws_k_ = {};
    ws_v_ = {};
    ws_qn_ = {};
    ws_kn_ = {};
    ws_qr_ = {};
    ws_kr_ = {};
    ws_ctx_ = {};
    ws_proj_ = {};
    ws_post_norm_ = {};
    ws_ar_ = {};
    ws_gate_up_ = {};
    ws_gate_ = {};
    ws_up_ = {};
    ws_silu_f32_ = {};
    ws_silu_bf16_ = {};
    ws_prod_ = {};
    ws_selected_ = {};
    ws_final_norm_ = {};
    ws_logits_bf16_ = {};
    ws_logits_ = {};
    weights_ = {};
    kv_pool_.reset();
    if (stream_ != nullptr) {
        (void)hipSetDevice(device_id_);
        const hipError_t err = hipStreamDestroy(stream_);
        stream_ = nullptr;
        if (err != hipSuccess && first_err.ok()) {
            first_err = hip_check(err, "plamo3: destroy stream", __FILE__, __LINE__);
        }
    }
    if (arena_) {
        Status st = arena_->shutdown();
        if (!st.ok() && first_err.ok()) {
            first_err = st;
        }
        arena_.reset();
    }
    return first_err;
}

Result<std::unique_ptr<Plamo3Runner>> Plamo3Runner::open(const engine::RunnerOpenConfig& cfg) {
    if (cfg.model_dir.empty()) {
        return Status::invalid_argument("plamo3: model_dir is empty", __FILE__, __LINE__);
    }
    auto cfg_res = read_config(cfg.model_dir);
    if (!cfg_res.ok()) {
        return cfg_res.status();
    }
    const Config config = cfg_res.release();
    if (config.num_hidden_layers == 0u || config.sliding_window_pattern == 0u ||
        config.head_dim == 0u || config.num_key_value_heads == 0u ||
        config.num_attention_heads % config.num_key_value_heads != 0u) {
        return Status::invalid_argument("plamo3: invalid config geometry", __FILE__, __LINE__);
    }

    auto runner = std::unique_ptr<Plamo3Runner>(new Plamo3Runner());
    runner->config_ = config;
    runner->device_id_ = cfg.devices.empty() ? 0 : cfg.devices.front();
    runner->max_seqs_ = std::max(cfg.max_concurrent_requests, 1u);
    const uint32_t default_seq_len =
        static_cast<uint32_t>(std::min<std::size_t>(config.max_position_embeddings, 4096u));
    runner->max_seq_len_ =
        cfg.max_seq_len != 0u ? cfg.max_seq_len : std::max(default_seq_len, 256u);
    runner->max_batch_tokens_ = std::min(runner->max_seq_len_, 2048u);
    const uint32_t page_tokens = cfg.page_tokens != 0u ? cfg.page_tokens : 16u;
    const auto kv_dtype = models::parse_kv_cache_dtype(cfg.kv_cache_dtype);

    auto scoped_res = gpu::ScopedDevice::create(runner->device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();
    Status st = hip_check(hipStreamCreateWithFlags(&runner->stream_, hipStreamNonBlocking),
                          "plamo3: create stream", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    const std::size_t arena_bytes = estimate_arena_bytes(
        config, runner->max_seqs_, runner->max_seq_len_, runner->max_batch_tokens_, page_tokens,
        kv_dtype, cfg.arena_bytes);
    auto arena_res = gpu::GpuArena::create(runner->device_id_, arena_bytes);
    if (!arena_res.ok()) {
        (void)runner->shutdown();
        return arena_res.status();
    }
    runner->arena_ = std::make_unique<gpu::GpuArena>(arena_res.release());

    auto w_res = load_weights(cfg.model_dir, config, *runner->arena_, runner->stream_);
    if (!w_res.ok()) {
        (void)runner->shutdown();
        return w_res.status();
    }
    runner->weights_ = w_res.release();

    const uint32_t pages_per_seq = (runner->max_seq_len_ + page_tokens - 1u) / page_tokens;
    const uint32_t num_pages = std::max(runner->max_seqs_ * pages_per_seq + 8u, 16u);
    auto kv_res = state::PagedKVPool::create(
        *runner->arena_, num_pages, page_tokens, static_cast<uint32_t>(config.num_hidden_layers),
        static_cast<uint32_t>(config.num_key_value_heads), static_cast<uint32_t>(config.head_dim),
        kv_dtype);
    if (!kv_res.ok()) {
        (void)runner->shutdown();
        return kv_res.status();
    }
    runner->kv_pool_ = std::make_unique<state::PagedKVPool>(kv_res.release());

    st = runner->slots_.init(*runner->arena_, runner->max_seqs_, runner->max_seq_len_,
                             runner->max_batch_tokens_, page_tokens);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    const uint32_t h = static_cast<uint32_t>(config.hidden_size);
    const uint32_t d = static_cast<uint32_t>(config.head_dim);
    const uint32_t q = static_cast<uint32_t>(config.num_attention_heads * config.head_dim);
    const uint32_t kv = static_cast<uint32_t>(config.num_key_value_heads * config.head_dim);
    const uint32_t f = static_cast<uint32_t>(config.intermediate_size);
    const uint32_t v = runner->weights_.lm_head.rows;
    const uint32_t max_k = std::max({h, q, f});
    const uint32_t max_n = std::max({h, q + 2u * kv, 2u * f, v});

    const kernel::Plamo3Geometry geom{h, q, kv, f};
    const std::size_t mk_ws_bytes =
        kernel::plamo3_geometry_supported(geom) ? kernel::plamo3_megakernel_workspace_bytes(geom)
                                                : 0u;
    st = runner->linear_ws_.init(*runner->arena_, runner->max_batch_tokens_, max_k, max_n, 0u,
                                 mk_ws_bytes);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    runner->exl3_2b_ =
        config.hidden_size == 2560u && config.intermediate_size == 10240u &&
        config.vocab_size == 107520u && config.num_hidden_layers == 24u &&
        config.num_attention_heads == 24u && config.num_key_value_heads == 4u &&
        config.head_dim == 128u && !runner->weights_.layers.empty() &&
        runner->weights_.layers[0].q.quant_spec ==
            quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
        runner->weights_.layers[0].q.exl3_ka == 5u &&
        runner->weights_.layers[0].down.exl3_ka == 4u &&
        runner->weights_.lm_head.quant_spec == quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
        runner->weights_.lm_head.exl3_ka == 8u;

    const uint32_t rope_stride = std::max(d / 2u, 64u);
    auto r_loc = models::direct_alloc_1d<double>(*runner->arena_, rope_stride, 256u);
    auto r_full = models::direct_alloc_1d<double>(*runner->arena_, rope_stride, 256u);
    if (!r_loc.ok() || !r_full.ok()) {
        (void)runner->shutdown();
        return !r_loc.ok() ? r_loc.status() : r_full.status();
    }
    runner->rope_local_inv_freq_ = r_loc.release();
    runner->rope_full_inv_freq_ = r_full.release();
    runner->full_rope_scale_ = static_cast<float>(1.0 + 0.1 * std::log(config.full_rope.factor));

    st = models::direct_init_rope_table_default(runner->rope_local_inv_freq_.data<double>(), d,
                                                config.local_rope.theta, true, runner->stream_);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }
    st = models::direct_init_rope_table_yarn(
        runner->rope_full_inv_freq_.data<double>(), d, config.full_rope.theta,
        config.full_rope.factor,
        static_cast<uint32_t>(config.full_rope.original_max_position_embeddings),
        config.full_rope.beta_fast, config.full_rope.beta_slow, config.full_rope.truncate, true,
        runner->stream_);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    const std::size_t mb = runner->max_batch_tokens_;
    const std::size_t ms = runner->max_seqs_;
    auto alloc_bf16 = [&](gpu::Tensor& dst, std::size_t elems) -> Status {
        auto r = models::direct_alloc_1d<bf16_t>(*runner->arena_, elems, 256u);
        if (!r.ok()) {
            return r.status();
        }
        dst = r.release();
        return Status::make_ok();
    };
    auto alloc_f32 = [&](gpu::Tensor& dst, std::size_t elems) -> Status {
        auto r = models::direct_alloc_1d<float>(*runner->arena_, elems, 256u);
        if (!r.ok()) {
            return r.status();
        }
        dst = r.release();
        return Status::make_ok();
    };

    if (!(st = alloc_bf16(runner->ws_x_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_norm_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_qkv_, mb * (q + 2u * kv))).ok() ||
        !(st = alloc_bf16(runner->ws_kv_raw_, mb * (2u * kv))).ok() ||
        !(st = alloc_bf16(runner->ws_q_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_k_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_v_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_qn_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_kn_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_qr_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_kr_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_ctx_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_proj_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_post_norm_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_ar_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_gate_up_, mb * (2u * f))).ok() ||
        !(st = alloc_bf16(runner->ws_gate_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_up_, mb * f)).ok() ||
        !(st = alloc_f32(runner->ws_silu_f32_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_silu_bf16_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_prod_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_selected_, ms * h)).ok() ||
        !(st = alloc_bf16(runner->ws_final_norm_, ms * h)).ok() ||
        !(st = alloc_bf16(runner->ws_logits_bf16_, ms * v)).ok() ||
        !(st = alloc_f32(runner->ws_logits_, ms * v)).ok()) {
        (void)runner->shutdown();
        return st;
    }

    const bool bf16_layers =
        !runner->weights_.layers.empty() &&
        (runner->weights_.layers[0].split_projections
             ? runner->weights_.layers[0].q.encoding == weights::MatrixEncoding::Bf16
             : runner->weights_.layers[0].qkv.encoding == weights::MatrixEncoding::Bf16);
    if (kv_dtype == kernel::KVCacheDType::BF16 && d == 128u && page_tokens % 8u == 0u &&
        config.num_hidden_layers > 0u && config.num_hidden_layers <= kernel::kPlamo3MaxLayers &&
        kernel::plamo3_geometry_supported(geom) &&
        kernel::plamo3_megakernel_supported(geom, bf16_layers) &&
        (bf16_layers || runner->exl3_2b_)) {
        std::vector<runtime::WeightSlot> host_w;
        std::vector<runtime::StaticParameterSlot> host_p;
        kernel::Plamo3MegakernelArgs args{};
        args.layer_count = static_cast<uint32_t>(runner->weights_.layers.size());
        args.eps = static_cast<float>(config.rms_norm_eps);
        args.geometry = geom;
        args.flags = bf16_layers ? kernel::kPlamo3Bf16 : 0u;
        args.input = runner->ws_x_.data<bf16_t>();
        args.output = runner->ws_ar_.data<bf16_t>();
        args.positions = runner->slots_.dev_row_positions.data<uint32_t>();
        args.slots = runner->slots_.dev_row_slots.data<uint32_t>();
        args.table = runner->slots_.block_table_view();
        args.kv = state::make_paged_kv_bf16_view(*runner->kv_pool_);
        args.workspace = runner->linear_ws_.attn_partials.data<uint8_t>();
        args.workspace_bytes = runner->linear_ws_.attn_partials.allocation_bytes();
        args.error_word = runner->linear_ws_.error_word.data<uint32_t>();

        auto push_w = [&](const weights::MatrixWeight& m, bool is_down) -> uint16_t {
            const uint16_t idx = static_cast<uint16_t>(host_w.size());
            auto slot = models::make_weight_slot(m);
            if (runner->exl3_2b_ && !m.exl3_half &&
                m.quant_spec == quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
                (m.exl3_ka == 4u || m.exl3_ka == 5u || m.exl3_ka == 8u)) {
                slot.exl3_layout_flags |= runtime::kExl3LayoutLinearDense2b;
            }
            if (is_down && runner->exl3_2b_ &&
                m.quant_spec == quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
                m.exl3_ka == 4u && m.rows == 2560u && m.cols == 10240u) {
                slot.exl3_layout_flags |= runtime::kExl3LayoutSplit4;
            }
            host_w.push_back(slot);
            return idx;
        };
        auto push_p = [&](const gpu::Tensor& t) -> uint16_t {
            const uint16_t idx = static_cast<uint16_t>(host_p.size());
            runtime::StaticParameterSlot slot{};
            slot.device_ptr = t.data();
            slot.elements = t.ndim() == 1u ? static_cast<uint32_t>(t.dim(0)) : 0u;
            slot.dtype = runtime::ValueDType::BF16;
            host_p.push_back(slot);
            return idx;
        };

        bool ok_mk = true;
        for (uint32_t i = 0u; i < args.layer_count; ++i) {
            const auto& lw = runner->weights_.layers[i];
            auto& dst = args.layers[i];
            dst.bf16 = bf16_layers ? 1u : 0u;
            dst.grouped_qkv = lw.split_projections ? 0u : 1u;
            dst.grouped_mlp = lw.split_projections ? 0u : 1u;
            const bool full = config.is_full_attention(i);
            dst.rope = full ? runner->rope_full_inv_freq_.data<double>()
                            : runner->rope_local_inv_freq_.data<double>();
            dst.rope_scale = full ? runner->full_rope_scale_ : 1.0f;

            dst.params[kernel::PlamoPreMixer] = push_p(lw.pre_mixer_norm);
            dst.params[kernel::PlamoQNorm] = push_p(lw.q_norm);
            dst.params[kernel::PlamoKNorm] = push_p(lw.k_norm);
            dst.params[kernel::PlamoPostMixer] = push_p(lw.post_mixer_norm);
            dst.params[kernel::PlamoPreMlp] = push_p(lw.pre_mlp_norm);
            dst.params[kernel::PlamoPostMlp] = push_p(lw.post_mlp_norm);

            if (lw.split_projections) {
                dst.weights[kernel::PlamoQ] = push_w(lw.q, false);
                dst.weights[kernel::PlamoK] = push_w(lw.k, false);
                dst.weights[kernel::PlamoV] = push_w(lw.v, false);
                dst.weights[kernel::PlamoGate] = push_w(lw.gate, false);
                dst.weights[kernel::PlamoUp] = push_w(lw.up, false);
            } else {
                if (!bf16_layers) {
                    ok_mk = false;
                    break;
                }
                const uint16_t qkv_idx = push_w(lw.qkv, false);
                dst.weights[kernel::PlamoQ] = qkv_idx;
                dst.weights[kernel::PlamoK] = qkv_idx;
                dst.weights[kernel::PlamoV] = qkv_idx;
                const uint16_t gu_idx = push_w(lw.gate_up, false);
                dst.weights[kernel::PlamoGate] = gu_idx;
                dst.weights[kernel::PlamoUp] = gu_idx;
            }
            dst.weights[kernel::PlamoO] = push_w(lw.o_proj, false);
            dst.weights[kernel::PlamoDown] = push_w(lw.down, true);

            if (!bf16_layers) {
                const weights::MatrixWeight* ms_arr[7] = {
                    &lw.q, &lw.k, &lw.v, &lw.o_proj, &lw.gate, &lw.up, &lw.down};
                for (uint32_t p = 0u; p < 7u; ++p) {
                    const auto& mw = *ms_arr[p];
                    if (mw.encoding != weights::MatrixEncoding::Exl3 ||
                        (mw.exl3_ka != 4u && mw.exl3_ka != 5u)) {
                        ok_mk = false;
                        break;
                    }
                    const uint32_t scratch = static_cast<uint32_t>(std::min<uint64_t>(
                        runner->linear_ws_.exl3_accum.allocation_bytes() /
                            (static_cast<uint64_t>(mw.rows) * sizeof(float)),
                        UINT32_MAX));
                    const uint32_t sp =
                        kernel::exl3_mul24_gemm_splits(1u, mw.rows, mw.cols, scratch, mw.exl3_ka);
                    if (sp == 0u || sp > 16u) {
                        ok_mk = false;
                        break;
                    }
                    dst.bits[p] = static_cast<uint8_t>(mw.exl3_ka);
                    dst.splits[p] = static_cast<uint8_t>(sp);
                }
            }
            if (!ok_mk) {
                break;
            }
        }
        if (ok_mk) {
            auto rw = models::direct_alloc_1d<uint8_t>(
                *runner->arena_, host_w.size() * sizeof(runtime::WeightSlot), 256u);
            auto rp = models::direct_alloc_1d<uint8_t>(
                *runner->arena_, host_p.size() * sizeof(runtime::StaticParameterSlot), 256u);
            if (rw.ok() && rp.ok()) {
                runner->dev_weight_slots_ = rw.release();
                runner->dev_param_slots_ = rp.release();
                st = hip_check(
                    hipMemcpyAsync(runner->dev_weight_slots_.data<uint8_t>(), host_w.data(),
                                   host_w.size() * sizeof(runtime::WeightSlot),
                                   hipMemcpyHostToDevice, runner->stream_),
                    "plamo3: copy weight slots", __FILE__, __LINE__);
                if (!st.ok()) {
                    (void)runner->shutdown();
                    return st;
                }
                st = hip_check(
                    hipMemcpyAsync(runner->dev_param_slots_.data<uint8_t>(), host_p.data(),
                                   host_p.size() * sizeof(runtime::StaticParameterSlot),
                                   hipMemcpyHostToDevice, runner->stream_),
                    "plamo3: copy param slots", __FILE__, __LINE__);
                if (!st.ok()) {
                    (void)runner->shutdown();
                    return st;
                }
                args.weights =
                    reinterpret_cast<const runtime::WeightSlot*>(runner->dev_weight_slots_.data());
                args.params = reinterpret_cast<const runtime::StaticParameterSlot*>(
                    runner->dev_param_slots_.data());
                runner->megakernel_args_ = args;
                runner->megakernel_ready_ = true;
            }
        }
    }

    st = hip_check(hipStreamSynchronize(runner->stream_), "plamo3: sync init", __FILE__, __LINE__);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    runner->runtime_info_.vocab_size = static_cast<uint32_t>(config.vocab_size);
    runner->runtime_info_.hidden_size = h;
    runner->runtime_info_.num_layers = static_cast<uint32_t>(config.num_hidden_layers);
    runner->runtime_info_.num_full_attention_layers =
        static_cast<uint32_t>(config.num_hidden_layers);
    runner->runtime_info_.num_attention_heads = static_cast<uint32_t>(config.num_attention_heads);
    runner->runtime_info_.num_kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    runner->runtime_info_.head_dim = d;
    runner->runtime_info_.page_size = page_tokens;
    runner->runtime_info_.max_position_embeddings = runner->max_seq_len_;
    runner->runtime_info_.stop_tokens = {1, 16};
    runner->initialized_ = true;
    return runner;
}

Status Plamo3Runner::forward_step(const engine::StepBatch& batch, engine::StepOutput& output) {
    if (!initialized_) {
        return Status::invalid_state("plamo3: runner not initialized", __FILE__, __LINE__);
    }
    auto scoped_res = gpu::ScopedDevice::create(device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();

    Status st = slots_.prepare_batch(batch, *kv_pool_, stream_);
    if (!st.ok()) {
        return st;
    }

    const uint32_t rows = batch.total_tokens;
    const uint32_t num_out = batch.num_seqs;
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t d = static_cast<uint32_t>(config_.head_dim);
    const uint32_t q = static_cast<uint32_t>(config_.num_attention_heads * config_.head_dim);
    const uint32_t kv = static_cast<uint32_t>(config_.num_key_value_heads * config_.head_dim);
    const uint32_t f = static_cast<uint32_t>(config_.intermediate_size);
    const uint32_t v = weights_.lm_head.rows;
    const float eps = static_cast<float>(config_.rms_norm_eps);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    const float post_mlp_offset = static_cast<float>(1.0 / std::pow(5.0, 1.5));

    st = models::direct_embedding(weights_.embed_tokens, slots_.dev_token_ids.data<int32_t>(),
                                  ws_x_.data<bf16_t>(), rows, h, h,
                                  linear_ws_.error_word.data<uint32_t>(), stream_);
    if (!st.ok()) {
        return st;
    }

    const bf16_t* final_hidden = ws_x_.data<bf16_t>();
    const bool use_megakernel =
        megakernel_ready_ && batch.is_decode_only && rows == 1u && num_out == 1u &&
        (batch.positions[0] + 1u) <= kernel::kPlamo3MaxVisible;
    if (use_megakernel) {
        st = hip_check(kernel::launch_plamo3_megakernel(megakernel_args_, stream_),
                       "plamo3: megakernel", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
        final_hidden = ws_ar_.data<bf16_t>();
    } else {
        for (uint32_t i = 0u; i < weights_.layers.size(); ++i) {
            const auto& l = weights_.layers[i];
            st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                               ws_x_.data<bf16_t>(), l.pre_mixer_norm.data(),
                               ws_norm_.data<bf16_t>(), rows, h, h, h, h, true, eps, 1.0f, stream_,
                               false),
                           "plamo3: pre_mixer_norm", __FILE__, __LINE__);
            if (!st.ok()) {
                return st;
            }

            if (l.split_projections) {
                if (!(st = models::direct_linear(l.q, ws_norm_.data<bf16_t>(), ws_q_.data<bf16_t>(),
                                                 false, rows, h, q, linear_ws_, stream_))
                         .ok() ||
                    !(st = models::direct_linear(l.k, ws_norm_.data<bf16_t>(), ws_k_.data<bf16_t>(),
                                                 false, rows, h, kv, linear_ws_, stream_))
                         .ok() ||
                    !(st = models::direct_linear(l.v, ws_norm_.data<bf16_t>(), ws_v_.data<bf16_t>(),
                                                 false, rows, h, kv, linear_ws_, stream_))
                         .ok()) {
                    return st;
                }
            } else {
                if (!(st = models::direct_linear(l.qkv, ws_norm_.data<bf16_t>(),
                                                 ws_qkv_.data<bf16_t>(), false, rows, h,
                                                 q + 2u * kv, linear_ws_, stream_))
                         .ok() ||
                    !(st = hip_check(kernel::launch_split_uneven_bf16(
                                         ws_qkv_.data<bf16_t>(), q + 2u * kv, ws_q_.data<bf16_t>(),
                                         q, ws_kv_raw_.data<bf16_t>(), 2u * kv, rows, q, 2u * kv,
                                         stream_),
                                     "plamo3: q_kv_split", __FILE__, __LINE__))
                         .ok() ||
                    !(st = hip_check(kernel::launch_split_bf16(
                                         ws_kv_raw_.data<bf16_t>(), 2u * kv, ws_k_.data<bf16_t>(),
                                         kv, ws_v_.data<bf16_t>(), kv, rows, kv,
                                         kernel::ElementwiseSplitLayout::Halves, 0u, stream_),
                                     "plamo3: k_v_split", __FILE__, __LINE__))
                         .ok()) {
                    return st;
                }
            }

            const bool small_qk = exl3_2b_ && d == 128u;
            const bool full = config_.is_full_attention(i);
            const double* inv_freq = full ? rope_full_inv_freq_.data<double>()
                                          : rope_local_inv_freq_.data<double>();
            const float theta = static_cast<float>(full ? config_.full_rope.theta
                                                        : config_.local_rope.theta);
            const float attn_factor = full ? full_rope_scale_ : 1.0f;

            if (!(st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                                     ws_q_.data<bf16_t>(), l.q_norm.data(), ws_qn_.data<bf16_t>(),
                                     rows, q, d, q, q, false, eps, 1.0f, stream_, small_qk),
                                 "plamo3: q_norm", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                                     ws_k_.data<bf16_t>(), l.k_norm.data(), ws_kn_.data<bf16_t>(),
                                     rows, kv, d, kv, kv, false, eps, 1.0f, stream_, small_qk),
                                 "plamo3: k_norm", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(kernel::launch_rope_bf16_rounded(
                                     ws_qn_.data<bf16_t>(), q, ws_qr_.data<bf16_t>(), q,
                                     slots_.dev_row_positions.data<uint32_t>(), rows, q, d, d,
                                     theta, inv_freq, attn_factor, stream_),
                                 "plamo3: q_rope", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(kernel::launch_rope_bf16_rounded(
                                     ws_kn_.data<bf16_t>(), kv, ws_kr_.data<bf16_t>(), kv,
                                     slots_.dev_row_positions.data<uint32_t>(), rows, kv, d, d,
                                     theta, inv_freq, attn_factor, stream_),
                                 "plamo3: k_rope", __FILE__, __LINE__))
                     .ok() ||
                !(st = models::direct_kv_append(*kv_pool_, i, ws_kr_.data<bf16_t>(), kv,
                                                ws_v_.data<bf16_t>(), kv, slots_, rows, stream_))
                     .ok() ||
                !(st = models::direct_paged_attention(
                      *kv_pool_, i, ws_qr_.data<bf16_t>(), q, ws_ctx_.data<bf16_t>(), q, false,
                      static_cast<uint32_t>(config_.num_attention_heads), scale, 0u, slots_, rows,
                      batch.is_decode_only, linear_ws_, stream_))
                     .ok() ||
                !(st = models::direct_linear(l.o_proj, ws_ctx_.data<bf16_t>(),
                                             ws_proj_.data<bf16_t>(), false, rows, q, h, linear_ws_,
                                             stream_))
                     .ok() ||
                !(st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                                     ws_proj_.data<bf16_t>(), l.post_mixer_norm.data(),
                                     ws_post_norm_.data<bf16_t>(), rows, h, h, h, h, true, eps,
                                     0.2f, stream_, false),
                                 "plamo3: post_mixer_norm", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(kernel::launch_residual_add_bf16(ws_x_.data<bf16_t>(), h,
                                                                  ws_post_norm_.data<bf16_t>(), h,
                                                                  ws_ar_.data<bf16_t>(), h, rows, h,
                                                                  stream_),
                                 "plamo3: attn_residual", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                                     ws_ar_.data<bf16_t>(), l.pre_mlp_norm.data(),
                                     ws_norm_.data<bf16_t>(), rows, h, h, h, h, true, eps, 1.0f,
                                     stream_, false),
                                 "plamo3: pre_mlp_norm", __FILE__, __LINE__))
                     .ok()) {
                return st;
            }

            if (l.split_projections) {
                if (!(st = models::direct_linear(l.gate, ws_norm_.data<bf16_t>(),
                                                 ws_gate_.data<bf16_t>(), false, rows, h, f,
                                                 linear_ws_, stream_))
                         .ok() ||
                    !(st = models::direct_linear(l.up, ws_norm_.data<bf16_t>(),
                                                 ws_up_.data<bf16_t>(), false, rows, h, f,
                                                 linear_ws_, stream_))
                         .ok()) {
                    return st;
                }
            } else {
                if (!(st = models::direct_linear(l.gate_up, ws_norm_.data<bf16_t>(),
                                                 ws_gate_up_.data<bf16_t>(), false, rows, h, 2u * f,
                                                 linear_ws_, stream_))
                         .ok() ||
                    !(st = hip_check(kernel::launch_split_bf16(
                                         ws_gate_up_.data<bf16_t>(), 2u * f, ws_gate_.data<bf16_t>(),
                                         f, ws_up_.data<bf16_t>(), f, rows, f,
                                         kernel::ElementwiseSplitLayout::Halves, 0u, stream_),
                                     "plamo3: gate_up_split", __FILE__, __LINE__))
                         .ok()) {
                    return st;
                }
            }

            if (!(st = hip_check(kernel::launch_swiglu_bf16(ws_gate_.data<bf16_t>(), f,
                                                            ws_up_.data<bf16_t>(), f,
                                                            ws_prod_.data<bf16_t>(), f, rows, f,
                                                            stream_, true),
                                 "plamo3: swiglu", __FILE__, __LINE__))
                     .ok() ||
                !(st = models::direct_linear(l.down, ws_prod_.data<bf16_t>(),
                                             ws_proj_.data<bf16_t>(), false, rows, f, h, linear_ws_,
                                             stream_))
                     .ok() ||
                !(st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                                     ws_proj_.data<bf16_t>(), l.post_mlp_norm.data(),
                                     ws_post_norm_.data<bf16_t>(), rows, h, h, h, h, true, eps,
                                     post_mlp_offset, stream_, false),
                                 "plamo3: post_mlp_norm", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(kernel::launch_residual_add_bf16(ws_ar_.data<bf16_t>(), h,
                                                                  ws_post_norm_.data<bf16_t>(), h,
                                                                  ws_x_.data<bf16_t>(), h, rows, h,
                                                                  stream_),
                                 "plamo3: ffn_residual", __FILE__, __LINE__))
                     .ok()) {
                return st;
            }
        }
    }

    st = hip_check(kernel::launch_output_gather(final_hidden, h, ws_selected_.data<bf16_t>(), h,
                                                slots_.device_batch_ctx(), num_out, h,
                                                runtime::ValueDType::BF16, stream_),
                   "plamo3: output_gather", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_check(kernel::launch_rmsnorm_offset_bf16(ws_selected_.data<bf16_t>(),
                                                      weights_.final_norm.data(),
                                                      ws_final_norm_.data<bf16_t>(), num_out, h, h,
                                                      h, h, true, eps, 1.0f, stream_, false),
                   "plamo3: final_norm", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = models::direct_linear(weights_.lm_head, ws_final_norm_.data<bf16_t>(),
                               ws_logits_bf16_.data<bf16_t>(), false, num_out, h, v, linear_ws_,
                               stream_);
    if (!st.ok()) {
        return st;
    }
    st = hip_check(kernel::launch_scale_bf16_f32(ws_logits_bf16_.data<bf16_t>(), v,
                                                 ws_logits_.data<float>(), v, num_out, v, 1.0f,
                                                 stream_),
                   "plamo3: logits_bf16_to_f32", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    return models::direct_select_tokens(ws_logits_.data<float>(), num_out,
                                        static_cast<uint32_t>(config_.vocab_size), v, batch,
                                        slots_, linear_ws_, output, stream_);
}

Status Plamo3Runner::commit_or_rollback(const engine::CommitPlan& plan) {
    if (!initialized_ || !kv_pool_) {
        return Status::make_ok();
    }
    return slots_.commit_or_rollback(plan, *kv_pool_);
}

Status register_plamo3_runner(engine::ModelRegistry& registry) {
    if (registry.has_key("plamo3")) {
        return Status::make_ok();
    }
    engine::ModelRegistration reg;
    reg.key = "plamo3";
    reg.model_types = {"plamo3"};
    reg.dir_matcher = [](const std::string& dir) {
        auto r = is_plamo3_config(dir);
        return r.ok() && r.value();
    };
    reg.factory = [](const engine::RunnerOpenConfig& cfg)
        -> Result<std::unique_ptr<engine::IModelRunner>> {
        auto r = Plamo3Runner::open(cfg);
        if (!r.ok()) {
            return r.status();
        }
        return std::unique_ptr<engine::IModelRunner>(r.release().release());
    };
    return registry.register_model(std::move(reg));
}

}
