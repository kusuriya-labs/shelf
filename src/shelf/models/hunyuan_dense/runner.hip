#include <shelf/models/hunyuan_dense/runner.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/output_gather.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/models/common/weight_slot.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace shelf::hunyuan_dense {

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
    const uint64_t per_layer = (h * q + h * kv * 2u + q * h + h * f * 3u) * 2u + h * 16u;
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
        static_cast<uint64_t>(max_batch_tokens) * (h * 16u + q * 16u + kv * 16u + f * 12u) +
        static_cast<uint64_t>(max_seqs) * v * 8u + 64ull * 1024ull * 1024ull;
    return static_cast<std::size_t>(weights_bytes + kv_bytes + ws_bytes);
}

bool is_hunyuan_exl3_4bit(const weights::MatrixWeight& w, uint32_t expected_rows,
                          uint32_t expected_cols) noexcept {
    return w.encoding == weights::MatrixEncoding::Exl3 && w.rows == expected_rows &&
           w.cols == expected_cols && w.k_padded == expected_cols && w.exl3_ka == 4u &&
           !w.exl3_half && w.experts == 1u && w.codes.ndim() > 0u && w.exl3_suh.ndim() > 0u &&
           w.exl3_svh.ndim() > 0u;
}

}

HunyuanDenseRunner::~HunyuanDenseRunner() {
    (void)shutdown();
}

engine::RunnerCapabilities HunyuanDenseRunner::capabilities() const noexcept {
    engine::RunnerCapabilities caps{};
    caps.supports_speculative_decode = false;
    caps.supports_tree_verify = false;
    caps.supports_fused_sampling = true;
    caps.supports_prefix_state_snapshot = false;
    caps.supports_multimodal = false;
    caps.max_tp_size = 1u;
    return caps;
}

Status HunyuanDenseRunner::bind_resources(state::OpaqueStatePool*,
                                          engine::tp::P2pRingGroup*,
                                          std::span<const int>) {
    return Status::make_ok();
}

Status HunyuanDenseRunner::shutdown() noexcept {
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
    rope_inv_freq_ = {};
    dev_weight_slots_ = {};
    dev_param_slots_ = {};
    ws_x_ = {};
    ws_norm_ = {};
    ws_q_ = {};
    ws_k_ = {};
    ws_v_ = {};
    ws_qr_ = {};
    ws_kr_ = {};
    ws_qn_ = {};
    ws_kn_ = {};
    ws_ctx_ = {};
    ws_proj_ = {};
    ws_ar_ = {};
    ws_gate_ = {};
    ws_up_ = {};
    ws_prod_ = {};
    ws_selected_ = {};
    ws_final_norm_ = {};
    ws_logits_ = {};
    weights_ = {};
    kv_pool_.reset();
    if (stream_ != nullptr) {
        (void)hipSetDevice(device_id_);
        const hipError_t err = hipStreamDestroy(stream_);
        stream_ = nullptr;
        if (err != hipSuccess && first_err.ok()) {
            first_err = hip_check(err, "hunyuan_dense: destroy stream", __FILE__, __LINE__);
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

Result<std::unique_ptr<HunyuanDenseRunner>> HunyuanDenseRunner::open(
    const engine::RunnerOpenConfig& cfg) {
    if (cfg.model_dir.empty()) {
        return Status::invalid_argument("hunyuan_dense: model_dir is empty", __FILE__, __LINE__);
    }
    auto cfg_res = read_config(cfg.model_dir);
    if (!cfg_res.ok()) {
        return cfg_res.status();
    }
    const Config config = cfg_res.release();
    auto rope_res = resolve_rope_profile(config);
    if (!rope_res.ok()) {
        return rope_res.status();
    }
    const auto rope_profile = rope_res.release();

    auto runner = std::unique_ptr<HunyuanDenseRunner>(new HunyuanDenseRunner());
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
                          "hunyuan_dense: create stream", __FILE__, __LINE__);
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
    const uint32_t max_n = std::max({h, q, kv, f, v});

    st = runner->linear_ws_.init(*runner->arena_, runner->max_batch_tokens_, max_k, max_n,
                                 kernel::kHunyuanMegakernelWorkspaceBytes);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    const uint32_t rope_stride = std::max(d / 2u, 64u);
    auto r_rope = models::direct_alloc_1d<double>(*runner->arena_, rope_stride, 256u);
    if (!r_rope.ok()) {
        (void)runner->shutdown();
        return r_rope.status();
    }
    runner->rope_inv_freq_ = r_rope.release();
    runner->rope_attention_factor_ = 1.0f;
    if (rope_profile.type == runtime::EffectiveRopeProfile::Type::Yarn) {
        st = models::direct_init_rope_table_yarn(
            runner->rope_inv_freq_.data<double>(), d, rope_profile.theta, rope_profile.factor,
            rope_profile.original_max_position_embeddings, rope_profile.beta_fast,
            rope_profile.beta_slow, rope_profile.truncate, rope_profile.float32_frequencies,
            runner->stream_);
    } else {
        st = models::direct_init_rope_table_default(
            runner->rope_inv_freq_.data<double>(), d, rope_profile.theta,
            rope_profile.float32_frequencies, runner->stream_);
    }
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
        !(st = alloc_bf16(runner->ws_q_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_k_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_v_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_qr_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_kr_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_qn_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_kn_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_ctx_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_proj_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_ar_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_gate_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_up_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_prod_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_selected_, ms * h)).ok() ||
        !(st = alloc_bf16(runner->ws_final_norm_, ms * h)).ok() ||
        !(st = alloc_f32(runner->ws_logits_, ms * v)).ok()) {
        (void)runner->shutdown();
        return st;
    }

    const bool kv_is_fp8 = kv_dtype == kernel::KVCacheDType::FP8_E4M3;
    const uint32_t expected_f = (h == 2048u) ? 6144u : 14336u;
    const uint32_t mk_grid =
        ((h == 2048u || h == 4096u) && d == 128u && q == h && kv == h / 4u && f == expected_f &&
         config.num_hidden_layers > 0u && config.num_hidden_layers <= kernel::kHunyuanMaxLayers)
            ? kernel::hunyuan_megakernel_grid_size(h, kv_is_fp8)
            : 0u;
    if (mk_grid > 0u) {
        bool all_exl3 = true;
        for (const auto& lw : runner->weights_.layers) {
            if (!is_hunyuan_exl3_4bit(lw.q_proj, h, h) ||
                !is_hunyuan_exl3_4bit(lw.k_proj, kv, h) ||
                !is_hunyuan_exl3_4bit(lw.v_proj, kv, h) ||
                !is_hunyuan_exl3_4bit(lw.o_proj, h, h) ||
                !is_hunyuan_exl3_4bit(lw.gate_proj, f, h) ||
                !is_hunyuan_exl3_4bit(lw.up_proj, f, h) ||
                !is_hunyuan_exl3_4bit(lw.down_proj, h, f)) {
                all_exl3 = false;
                break;
            }
        }
        if (all_exl3) {
            std::vector<runtime::WeightSlot> host_w;
            std::vector<runtime::StaticParameterSlot> host_p;
            kernel::HunyuanMegakernelArgs args{};
            args.layer_count = static_cast<uint32_t>(runner->weights_.layers.size());
            args.hidden_size = h;
            args.grid_size = mk_grid;
            args.kv_is_fp8 = kv_is_fp8 ? 1u : 0u;
            args.eps = static_cast<float>(config.rms_norm_eps);
            args.scale = 1.0f / std::sqrt(static_cast<float>(d));
            args.inv_freq = runner->rope_inv_freq_.data<double>();
            args.input = runner->ws_x_.data<bf16_t>();
            args.output = runner->ws_ar_.data<bf16_t>();
            args.positions = runner->slots_.dev_row_positions.data<uint32_t>();
            args.slots = runner->slots_.dev_row_slots.data<uint32_t>();
            args.table = runner->slots_.block_table_view();
            if (kv_is_fp8) {
                args.kv_fp8 = state::make_paged_kv_fp8_view(*runner->kv_pool_);
            } else {
                args.kv_bf16 = state::make_paged_kv_bf16_view(*runner->kv_pool_);
            }
            args.workspace = runner->linear_ws_.exl3_accum.data<uint8_t>();
            args.error_word = runner->linear_ws_.error_word.data<uint32_t>();

            auto push_w = [&](const weights::MatrixWeight& m) -> uint16_t {
                const uint16_t idx = static_cast<uint16_t>(host_w.size());
                host_w.push_back(models::make_weight_slot(m));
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

            for (uint32_t i = 0u; i < args.layer_count; ++i) {
                const auto& lw = runner->weights_.layers[i];
                auto& ld = args.layers[i];
                ld.weights[kernel::HunyuanQ] = push_w(lw.q_proj);
                ld.weights[kernel::HunyuanK] = push_w(lw.k_proj);
                ld.weights[kernel::HunyuanV] = push_w(lw.v_proj);
                ld.weights[kernel::HunyuanO] = push_w(lw.o_proj);
                ld.weights[kernel::HunyuanGate] = push_w(lw.gate_proj);
                ld.weights[kernel::HunyuanUp] = push_w(lw.up_proj);
                ld.weights[kernel::HunyuanDown] = push_w(lw.down_proj);
                ld.params[kernel::HunyuanInputNorm] = push_p(lw.input_layernorm);
                ld.params[kernel::HunyuanQNorm] = push_p(lw.query_layernorm);
                ld.params[kernel::HunyuanKNorm] = push_p(lw.key_layernorm);
                ld.params[kernel::HunyuanPostNorm] = push_p(lw.post_attention_layernorm);
            }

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
                    "hunyuan_dense: copy weight slots", __FILE__, __LINE__);
                if (!st.ok()) {
                    (void)runner->shutdown();
                    return st;
                }
                st = hip_check(
                    hipMemcpyAsync(runner->dev_param_slots_.data<uint8_t>(), host_p.data(),
                                   host_p.size() * sizeof(runtime::StaticParameterSlot),
                                   hipMemcpyHostToDevice, runner->stream_),
                    "hunyuan_dense: copy param slots", __FILE__, __LINE__);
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

    st = hip_check(hipStreamSynchronize(runner->stream_), "hunyuan_dense: sync init", __FILE__,
                   __LINE__);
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
    runner->runtime_info_.stop_tokens = config.stop_tokens;
    runner->initialized_ = true;
    return runner;
}

Status HunyuanDenseRunner::forward_step(const engine::StepBatch& batch,
                                        engine::StepOutput& output) {
    if (!initialized_) {
        return Status::invalid_state("hunyuan_dense: runner not initialized", __FILE__, __LINE__);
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

    st = models::direct_embedding(weights_.embed_tokens, slots_.dev_token_ids.data<int32_t>(),
                                  ws_x_.data<bf16_t>(), rows, h, h,
                                  linear_ws_.error_word.data<uint32_t>(), stream_);
    if (!st.ok()) {
        return st;
    }

    const bf16_t* final_hidden = ws_x_.data<bf16_t>();
    if (megakernel_ready_ && batch.is_decode_only && rows == 1u && num_out == 1u) {
        st = hip_check(kernel::launch_hunyuan_megakernel(megakernel_args_, stream_),
                       "hunyuan_dense: megakernel", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
        final_hidden = ws_ar_.data<bf16_t>();
    } else {
        const bool is_bf16_kv = kv_pool_->dtype() == kernel::KVCacheDType::BF16;
        const bool is_fp8_kv = kv_pool_->dtype() == kernel::KVCacheDType::FP8_E4M3;
        const bool can_fused_qk = rows >= 2u && d == 128u && (is_bf16_kv || is_fp8_kv);

        for (uint32_t i = 0u; i < weights_.layers.size(); ++i) {
            const auto& l = weights_.layers[i];
            if (!(st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                                     ws_x_.data<bf16_t>(), l.input_layernorm.data(),
                                     ws_norm_.data<bf16_t>(), rows, h, h, h, h, true, eps, 0.0f,
                                     stream_, false),
                                 "hunyuan_dense: input_layernorm", __FILE__, __LINE__))
                     .ok() ||
                !(st = models::direct_linear(l.q_proj, ws_norm_.data<bf16_t>(), ws_q_.data<bf16_t>(),
                                             false, rows, h, q, linear_ws_, stream_))
                     .ok() ||
                !(st = models::direct_linear(l.k_proj, ws_norm_.data<bf16_t>(), ws_k_.data<bf16_t>(),
                                             false, rows, h, kv, linear_ws_, stream_))
                     .ok() ||
                !(st = models::direct_linear(l.v_proj, ws_norm_.data<bf16_t>(), ws_v_.data<bf16_t>(),
                                             false, rows, h, kv, linear_ws_, stream_))
                     .ok()) {
                return st;
            }

            if (can_fused_qk) {
                kernel::HunyuanQkRopeNormKvArgs qk{};
                qk.q_in = ws_q_.data<bf16_t>();
                qk.k_in = ws_k_.data<bf16_t>();
                qk.v_in = ws_v_.data<bf16_t>();
                qk.q_out = ws_qn_.data<bf16_t>();
                qk.q_norm = l.query_layernorm.data<bf16_t>();
                qk.k_norm = l.key_layernorm.data<bf16_t>();
                qk.inv_freq = rope_inv_freq_.data<double>();
                qk.positions = slots_.dev_row_positions.data<uint32_t>();
                qk.slots = slots_.dev_row_slots.data<uint32_t>();
                qk.table = slots_.block_table_view();
                if (is_fp8_kv) {
                    qk.kv_fp8 = state::make_paged_kv_fp8_view(*kv_pool_);
                } else {
                    qk.kv_bf16 = state::make_paged_kv_bf16_view(*kv_pool_);
                }
                qk.rows = rows;
                qk.q_heads = static_cast<uint32_t>(config_.num_attention_heads);
                qk.kv_heads = static_cast<uint32_t>(config_.num_key_value_heads);
                qk.q_in_stride = q;
                qk.k_in_stride = kv;
                qk.v_in_stride = kv;
                qk.q_out_stride = q;
                qk.layer = i;
                qk.kv_is_fp8 = is_fp8_kv ? 1u : 0u;
                qk.mode = 0u;
                qk.eps = eps;
                st = hip_check(kernel::launch_hunyuan_qk_rope_norm_kv_append(qk, stream_),
                               "hunyuan_dense: fused_qk_rope_norm_kv", __FILE__, __LINE__);
                if (!st.ok()) {
                    return st;
                }
            } else {
                if (!(st = hip_check(kernel::launch_rope_bf16_rounded(
                                         ws_q_.data<bf16_t>(), q, ws_qr_.data<bf16_t>(), q,
                                         slots_.dev_row_positions.data<uint32_t>(), rows, q, d, d,
                                         static_cast<float>(config_.rope_theta),
                                         rope_inv_freq_.data<double>(), rope_attention_factor_,
                                         stream_),
                                     "hunyuan_dense: q_rope", __FILE__, __LINE__))
                         .ok() ||
                    !(st = hip_check(kernel::launch_rope_bf16_rounded(
                                         ws_k_.data<bf16_t>(), kv, ws_kr_.data<bf16_t>(), kv,
                                         slots_.dev_row_positions.data<uint32_t>(), rows, kv, d, d,
                                         static_cast<float>(config_.rope_theta),
                                         rope_inv_freq_.data<double>(), rope_attention_factor_,
                                         stream_),
                                     "hunyuan_dense: k_rope", __FILE__, __LINE__))
                         .ok() ||
                    !(st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                                         ws_qr_.data<bf16_t>(), l.query_layernorm.data(),
                                         ws_qn_.data<bf16_t>(), rows, q, d, q, q, false, eps, 0.0f,
                                         stream_, d == 128u),
                                     "hunyuan_dense: q_norm", __FILE__, __LINE__))
                         .ok() ||
                    !(st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                                         ws_kr_.data<bf16_t>(), l.key_layernorm.data(),
                                         ws_kn_.data<bf16_t>(), rows, kv, d, kv, kv, false, eps,
                                         0.0f, stream_, d == 128u),
                                     "hunyuan_dense: k_norm", __FILE__, __LINE__))
                         .ok() ||
                    !(st = models::direct_kv_append(*kv_pool_, i, ws_kn_.data<bf16_t>(), kv,
                                                    ws_v_.data<bf16_t>(), kv, slots_, rows,
                                                    stream_))
                         .ok()) {
                    return st;
                }
            }

            if (!(st = models::direct_paged_attention(
                      *kv_pool_, i, ws_qn_.data<bf16_t>(), q, ws_ctx_.data<bf16_t>(), q, false,
                      static_cast<uint32_t>(config_.num_attention_heads), scale, 0u, slots_, rows,
                      batch.is_decode_only, linear_ws_, stream_))
                     .ok() ||
                !(st = models::direct_linear(l.o_proj, ws_ctx_.data<bf16_t>(),
                                             ws_proj_.data<bf16_t>(), false, rows, q, h, linear_ws_,
                                             stream_))
                     .ok() ||
                !(st = hip_check(kernel::launch_residual_add_bf16(ws_x_.data<bf16_t>(), h,
                                                                  ws_proj_.data<bf16_t>(), h,
                                                                  ws_ar_.data<bf16_t>(), h, rows, h,
                                                                  stream_),
                                 "hunyuan_dense: attn_residual", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(kernel::launch_rmsnorm_offset_bf16(
                                     ws_ar_.data<bf16_t>(), l.post_attention_layernorm.data(),
                                     ws_norm_.data<bf16_t>(), rows, h, h, h, h, true, eps, 0.0f,
                                     stream_, false),
                                 "hunyuan_dense: post_attn_norm", __FILE__, __LINE__))
                     .ok() ||
                !(st = models::direct_linear(l.gate_proj, ws_norm_.data<bf16_t>(),
                                             ws_gate_.data<bf16_t>(), false, rows, h, f, linear_ws_,
                                             stream_))
                     .ok() ||
                !(st = models::direct_linear(l.up_proj, ws_norm_.data<bf16_t>(),
                                             ws_up_.data<bf16_t>(), false, rows, h, f, linear_ws_,
                                             stream_))
                     .ok() ||
                !(st = hip_check(kernel::launch_swiglu_bf16(ws_gate_.data<bf16_t>(), f,
                                                            ws_up_.data<bf16_t>(), f,
                                                            ws_prod_.data<bf16_t>(), f, rows, f,
                                                            stream_, true),
                                 "hunyuan_dense: swiglu", __FILE__, __LINE__))
                     .ok() ||
                !(st = models::direct_linear(l.down_proj, ws_prod_.data<bf16_t>(),
                                             ws_proj_.data<bf16_t>(), false, rows, f, h, linear_ws_,
                                             stream_))
                     .ok() ||
                !(st = hip_check(kernel::launch_residual_add_bf16(ws_ar_.data<bf16_t>(), h,
                                                                  ws_proj_.data<bf16_t>(), h,
                                                                  ws_x_.data<bf16_t>(), h, rows, h,
                                                                  stream_),
                                 "hunyuan_dense: ffn_residual", __FILE__, __LINE__))
                     .ok()) {
                return st;
            }
        }
    }

    st = hip_check(kernel::launch_output_gather(final_hidden, h, ws_selected_.data<bf16_t>(), h,
                                                slots_.device_batch_ctx(), num_out, h,
                                                runtime::ValueDType::BF16, stream_),
                   "hunyuan_dense: output_gather", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_check(kernel::launch_rmsnorm_offset_bf16(ws_selected_.data<bf16_t>(),
                                                      weights_.final_norm.data(),
                                                      ws_final_norm_.data<bf16_t>(), num_out, h, h,
                                                      h, h, true, eps, 0.0f, stream_, false),
                   "hunyuan_dense: final_norm", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = models::direct_linear(weights_.lm_head, ws_final_norm_.data<bf16_t>(),
                               ws_logits_.data<float>(), true, num_out, h, v, linear_ws_, stream_);
    if (!st.ok()) {
        return st;
    }

    return models::direct_select_tokens(ws_logits_.data<float>(), num_out,
                                        static_cast<uint32_t>(config_.vocab_size), v, batch,
                                        slots_, linear_ws_, output, stream_);
}

Status HunyuanDenseRunner::commit_or_rollback(const engine::CommitPlan& plan) {
    if (!initialized_ || !kv_pool_) {
        return Status::make_ok();
    }
    return slots_.commit_or_rollback(plan, *kv_pool_);
}

Status register_hunyuan_dense_runner(engine::ModelRegistry& registry) {
    if (registry.has_key("hunyuan_v1_dense")) {
        return Status::make_ok();
    }
    engine::ModelRegistration reg;
    reg.key = "hunyuan_v1_dense";
    reg.model_types = {"hunyuan_v1_dense"};
    reg.dir_matcher = [](const std::string& dir) {
        auto r = is_hunyuan_dense_config(dir);
        return r.ok() && r.value();
    };
    reg.factory = [](const engine::RunnerOpenConfig& cfg)
        -> Result<std::unique_ptr<engine::IModelRunner>> {
        auto r = HunyuanDenseRunner::open(cfg);
        if (!r.ok()) {
            return r.status();
        }
        return std::unique_ptr<engine::IModelRunner>(r.release().release());
    };
    return registry.register_model(std::move(reg));
}

}
