#include <shelf/models/qwen35/runner.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/kernels/arch/gdn/conv1d.h>
#include <shelf/kernels/arch/gdn/recurrence.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/l2_normalize.h>
#include <shelf/kernels/optimized/output_gather.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/models/model_classification.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace shelf::qwen35 {

namespace {

Status hip_check(hipError_t err, const char* what, const char* file, int line) {
    if (err == hipSuccess) {
        return Status::make_ok();
    }
    return Status::hip_error(what, hipGetErrorString(err), file, line);
}

std::size_t estimate_arena_bytes(const Qwen35TextConfig& cfg, uint32_t num_gdn, uint32_t num_attn,
                                 uint32_t max_seqs, uint32_t max_seq_len,
                                 uint32_t max_batch_tokens, uint32_t page_tokens,
                                 kernel::KVCacheDType kv_dtype, bool has_mtp,
                                 std::size_t override_bytes) {
    if (override_bytes != 0u) {
        return override_bytes;
    }
    const uint64_t h = cfg.hidden_size;
    const uint64_t q = cfg.num_attention_heads * cfg.attention_head_dim;
    const uint64_t kv = cfg.num_key_value_heads * cfg.attention_head_dim;
    const uint64_t f = cfg.ffn.intermediate_size;
    const uint64_t v = cfg.vocab_size;
    const uint64_t qk = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    const uint64_t val = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    const uint64_t conv_dim = 2u * qk + val;
    const uint64_t per_layer =
        (std::max(h * q * 2u + h * kv * 2u + q * h, h * (conv_dim + val * 2u)) + h * f * 3u) * 2u +
        h * 32u;
    const uint64_t weights_bytes =
        per_layer * (cfg.num_hidden_layers + (has_mtp ? 1u : 0u)) + v * h * 4u +
        64ull * 1024ull * 1024ull;
    const uint32_t kv_layers = std::max(num_attn + (has_mtp ? 1u : 0u), 1u);
    const uint32_t pages_per_seq = (max_seq_len + page_tokens - 1u) / page_tokens;
    const uint32_t num_pages = std::max(max_seqs * pages_per_seq + 8u, 16u);
    const uint64_t kv_bytes = state::PagedKVPool::page_bytes(
                                  page_tokens, kv_layers,
                                  static_cast<uint32_t>(cfg.num_key_value_heads),
                                  static_cast<uint32_t>(cfg.attention_head_dim), kv_dtype) *
                              num_pages;
    const uint32_t conv_hist =
        cfg.linear_conv_kernel_dim > 0u ? static_cast<uint32_t>(cfg.linear_conv_kernel_dim - 1u)
                                        : 3u;
    const uint64_t gdn_bytes =
        static_cast<uint64_t>(max_seqs) * num_gdn *
        (((conv_dim + 7u) & ~7ull) * conv_hist * 2u +
         cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * 4u +
         512u);
    const uint64_t ws_bytes =
        static_cast<uint64_t>(max_batch_tokens) *
            (h * 16u + q * 24u + kv * 16u + f * 12u + conv_dim * 12u + val * 16u) +
        static_cast<uint64_t>(max_seqs) * v * 8u + 64ull * 1024ull * 1024ull;
    return static_cast<std::size_t>(weights_bytes + kv_bytes + gdn_bytes + ws_bytes);
}

uint32_t compute_rotary_dim(const Qwen35TextConfig& cfg) noexcept {
    const double raw = static_cast<double>(cfg.attention_head_dim) *
                       static_cast<double>(cfg.partial_rotary_factor);
    uint32_t rd = static_cast<uint32_t>(std::floor(raw));
    rd &= ~1u;
    if (rd == 0u || rd > cfg.attention_head_dim) {
        rd = static_cast<uint32_t>(cfg.attention_head_dim);
    }
    return rd;
}

}

Qwen35Runner::~Qwen35Runner() {
    (void)shutdown();
}

engine::RunnerCapabilities Qwen35Runner::capabilities() const noexcept {
    engine::RunnerCapabilities caps{};
    caps.supports_speculative_decode = has_mtp_;
    caps.supports_tree_verify = false;
    caps.supports_fused_sampling = true;
    caps.supports_prefix_state_snapshot = num_gdn_layers_ > 0u;
    caps.supports_multimodal = false;
    caps.max_tp_size = 1u;
    return caps;
}

std::vector<state::StateSlotSpec> Qwen35Runner::state_specs() const {
    if (num_gdn_layers_ == 0u) {
        return {};
    }
    std::vector<state::StateSlotSpec> specs;
    specs.push_back(state::StateSlotSpec{
        .channel_id = kQwen35GdnConvChannelId,
        .bytes_per_slot = gdn_layout_.conv_bytes(),
        .alignment = kGdnSlotSubplaneAlignment,
        .lifetime = state::StateLifetime::PerSequenceFixed,
        .prefix_cache_serializable = true,
    });
    specs.push_back(state::StateSlotSpec{
        .channel_id = kQwen35GdnRecurrentChannelId,
        .bytes_per_slot = gdn_layout_.recurrent_bytes(),
        .alignment = kGdnSlotSubplaneAlignment,
        .lifetime = state::StateLifetime::PerSequenceFixed,
        .prefix_cache_serializable = true,
    });
    return specs;
}

Status Qwen35Runner::bind_resources(state::OpaqueStatePool* state_pool,
                                    engine::tp::P2pRingGroup*,
                                    std::span<const int>) {
    if (state_pool != nullptr && num_gdn_layers_ > 0u) {
        state_pool_ = state_pool;
    }
    return Status::make_ok();
}

void Qwen35Runner::set_target_hidden_taps(std::span<const uint32_t> layers,
                                          std::span<bf16_t* const> dst_buffers) {
    tap_layers_.assign(layers.begin(), layers.end());
    tap_dsts_.assign(dst_buffers.begin(), dst_buffers.end());
}

Status Qwen35Runner::shutdown() noexcept {
    Status first_err = Status::make_ok();
    if (!initialized_) {
        return first_err;
    }
    initialized_ = false;
    if (kv_pool_) {
        slots_.release_all(*kv_pool_);
    }
    slots_.reset();
    linear_ws_.reset();
    rope_inv_freq_ = {};
    ws_x_ = {};
    ws_ar_ = {};
    ws_norm_ = {};
    ws_qkv_gdn_ = {};
    ws_z_gdn_ = {};
    ws_a_gdn_ = {};
    ws_b_gdn_ = {};
    ws_conv_f32_ = {};
    ws_act_bf16_ = {};
    ws_nq_f32_ = {};
    ws_nk_f32_ = {};
    ws_sq_f32_ = {};
    ws_rec_f32_ = {};
    ws_gdn_rms_f32_ = {};
    ws_gdn_z_f32_ = {};
    ws_gdn_gated_ = {};
    ws_qproj_ = {};
    ws_q_ = {};
    ws_gate_ = {};
    ws_k_ = {};
    ws_v_ = {};
    ws_qn_f32_ = {};
    ws_kn_f32_ = {};
    ws_qr_ = {};
    ws_kr_ = {};
    ws_ctx_f32_ = {};
    ws_gs_f32_ = {};
    ws_att_ = {};
    ws_proj_ = {};
    ws_mlp_gate_ = {};
    ws_mlp_up_ = {};
    ws_mlp_prod_ = {};
    ws_selected_ = {};
    ws_final_norm_ = {};
    ws_logits_ = {};
    ws_mtp_emb_ = {};
    ws_mtp_emb_norm_ = {};
    ws_mtp_hid_norm_ = {};
    ws_mtp_concat_ = {};
    ws_mtp_hidden_ = {};
    state_pool_ = nullptr;
    if (owned_state_pool_) {
        Status st = owned_state_pool_->shutdown();
        if (!st.ok() && first_err.ok()) {
            first_err = st;
        }
        owned_state_pool_.reset();
    }
    model_.reset();
    kv_pool_.reset();
    if (stream_ != nullptr) {
        (void)hipSetDevice(device_id_);
        const hipError_t err = hipStreamDestroy(stream_);
        stream_ = nullptr;
        if (err != hipSuccess && first_err.ok()) {
            first_err = hip_check(err, "qwen35: destroy stream", __FILE__, __LINE__);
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

Result<std::unique_ptr<Qwen35Runner>> Qwen35Runner::open(const engine::RunnerOpenConfig& cfg) {
    if (cfg.model_dir.empty()) {
        return Status::invalid_argument("qwen35: model_dir is empty", __FILE__, __LINE__);
    }
    auto cfg_res = read_qwen35_text_config(cfg.model_dir);
    if (!cfg_res.ok()) {
        return cfg_res.status();
    }
    const Qwen35TextConfig config = cfg_res.release();
    const auto topo = count_layer_topology(config);
    if (config.num_hidden_layers == 0u || config.hidden_size == 0u || config.vocab_size == 0u) {
        return Status::invalid_argument("qwen35: invalid config geometry", __FILE__, __LINE__);
    }

    auto runner = std::unique_ptr<Qwen35Runner>(new Qwen35Runner());
    runner->config_ = config;
    runner->device_id_ = cfg.devices.empty() ? 0 : cfg.devices.front();
    runner->max_seqs_ = std::max(cfg.max_concurrent_requests, 1u);
    runner->max_seq_len_ = cfg.max_seq_len != 0u ? cfg.max_seq_len : 4096u;
    runner->max_batch_tokens_ = std::min(runner->max_seq_len_, 2048u);
    runner->num_gdn_layers_ = static_cast<uint32_t>(topo.gdn_layers);
    runner->num_attn_layers_ = static_cast<uint32_t>(topo.attention_layers);
    runner->rotary_dim_ = compute_rotary_dim(config);

    const uint32_t page_tokens = cfg.page_tokens != 0u ? cfg.page_tokens : 16u;
    const auto kv_dtype = models::parse_kv_cache_dtype(cfg.kv_cache_dtype);

    auto scoped_res = gpu::ScopedDevice::create(runner->device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();

    Status st = hip_check(hipStreamCreateWithFlags(&runner->stream_, hipStreamNonBlocking),
                          "qwen35: create stream", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    const std::size_t arena_bytes = estimate_arena_bytes(
        config, runner->num_gdn_layers_, runner->num_attn_layers_, runner->max_seqs_,
        runner->max_seq_len_, runner->max_batch_tokens_, page_tokens, kv_dtype, cfg.enable_mtp,
        cfg.arena_bytes);
    auto arena_res = gpu::GpuArena::create(runner->device_id_, arena_bytes);
    if (!arena_res.ok()) {
        (void)runner->shutdown();
        return arena_res.status();
    }
    runner->arena_ = std::make_unique<gpu::GpuArena>(arena_res.release());

    Qwen35LoadOptions load_opts{};
    load_opts.load_mtp_layers = cfg.enable_mtp;
    auto m_res = Qwen35Model::load_from_safetensors(cfg.model_dir, *runner->arena_,
                                                    runner->stream_, load_opts);
    if (!m_res.ok()) {
        (void)runner->shutdown();
        return m_res.status();
    }
    runner->model_ = std::make_unique<Qwen35Model>(m_res.release());
    runner->has_mtp_ = runner->model_->weights().mtp.present;

    const uint32_t h = static_cast<uint32_t>(config.hidden_size);
    const uint32_t d = static_cast<uint32_t>(config.attention_head_dim);
    const uint32_t q = static_cast<uint32_t>(config.num_attention_heads * d);
    const uint32_t kv = static_cast<uint32_t>(config.num_key_value_heads * d);
    const uint32_t f = static_cast<uint32_t>(config.ffn.intermediate_size);
    const uint32_t qk = static_cast<uint32_t>(config.linear_num_key_heads * config.linear_key_head_dim);
    const uint32_t val =
        static_cast<uint32_t>(config.linear_num_value_heads * config.linear_value_head_dim);
    const uint32_t conv_dim = 2u * qk + val;
    const uint32_t conv_hist =
        config.linear_conv_kernel_dim > 0u ? static_cast<uint32_t>(config.linear_conv_kernel_dim - 1u)
                                           : 3u;
    const auto& lm_head_w = runner->model_->weights().lm_head_tied
                                ? runner->model_->weights().embed_tokens
                                : runner->model_->weights().lm_head;
    const uint32_t v = lm_head_w.rows;

    runner->layer_state_index_.resize(config.num_hidden_layers, 0u);
    uint32_t gdn_cursor = 0u;
    uint32_t attn_cursor = 0u;
    for (std::size_t i = 0u; i < config.num_hidden_layers; ++i) {
        if (runner->model_->weights().layers[i].is_gdn) {
            runner->layer_state_index_[i] = gdn_cursor++;
        } else {
            runner->layer_state_index_[i] = attn_cursor++;
        }
    }

    if (runner->num_gdn_layers_ > 0u) {
        runner->gdn_layout_ = GdnSlotLayout::make(
            runner->num_gdn_layers_, conv_dim, conv_hist,
            static_cast<uint32_t>(config.linear_num_value_heads),
            static_cast<uint32_t>(config.linear_key_head_dim),
            static_cast<uint32_t>(config.linear_value_head_dim));
        const auto specs = runner->state_specs();
        auto sp_res =
            state::OpaqueStatePool::create(*runner->arena_, specs, runner->max_seqs_);
        if (!sp_res.ok()) {
            (void)runner->shutdown();
            return sp_res.status();
        }
        runner->owned_state_pool_ = std::make_unique<state::OpaqueStatePool>(sp_res.release());
        runner->state_pool_ = runner->owned_state_pool_.get();
    }

    const uint32_t total_kv_layers =
        std::max(runner->num_attn_layers_ + (runner->has_mtp_ ? 1u : 0u), 1u);
    const uint32_t pages_per_seq = (runner->max_seq_len_ + page_tokens - 1u) / page_tokens;
    const uint32_t num_pages = std::max(runner->max_seqs_ * pages_per_seq + 8u, 16u);
    auto kv_res = models::direct_create_kv_pool(
        *runner->arena_, num_pages, page_tokens, total_kv_layers,
        static_cast<uint32_t>(config.num_key_value_heads), d, kv_dtype);
    if (!kv_res.ok()) {
        (void)runner->shutdown();
        return kv_res.status();
    }
    runner->kv_pool_ = kv_res.release();

    st = runner->slots_.init(*runner->arena_, runner->max_seqs_, runner->max_seq_len_,
                             runner->max_batch_tokens_, page_tokens);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    const uint32_t max_k = std::max({h, 2u * h, q, f, val});
    const uint32_t max_n = std::max({h, 2u * q, kv, f, conv_dim, val, v});
    st = runner->linear_ws_.init(*runner->arena_, runner->max_batch_tokens_, max_k, max_n);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    const uint32_t rope_stride = std::max(runner->rotary_dim_ / 2u, 64u);
    auto r_rope = models::direct_alloc_1d<double>(*runner->arena_, rope_stride, 256u);
    if (!r_rope.ok()) {
        (void)runner->shutdown();
        return r_rope.status();
    }
    runner->rope_inv_freq_ = r_rope.release();
    st = models::direct_init_rope_table_default(runner->rope_inv_freq_.data<double>(),
                                                runner->rotary_dim_, config.rope_theta, false,
                                                runner->stream_);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    const std::size_t mb = runner->max_batch_tokens_;
    const std::size_t ms = runner->max_seqs_;
    const uint32_t v_heads = static_cast<uint32_t>(config.linear_num_value_heads);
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
        !(st = alloc_bf16(runner->ws_ar_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_norm_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_qkv_gdn_, mb * std::max(conv_dim, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_z_gdn_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_a_gdn_, mb * std::max(v_heads, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_b_gdn_, mb * std::max(v_heads, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_conv_f32_, mb * std::max(conv_dim, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_act_bf16_, mb * std::max(conv_dim, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_nq_f32_, mb * std::max(qk, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_nk_f32_, mb * std::max(qk, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_sq_f32_, mb * std::max(qk, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_rec_f32_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_gdn_rms_f32_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_f32(runner->ws_gdn_z_f32_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_gdn_gated_, mb * std::max(val, 1u))).ok() ||
        !(st = alloc_bf16(runner->ws_qproj_, mb * 2u * q)).ok() ||
        !(st = alloc_bf16(runner->ws_q_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_gate_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_k_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_v_, mb * kv)).ok() ||
        !(st = alloc_f32(runner->ws_qn_f32_, mb * q)).ok() ||
        !(st = alloc_f32(runner->ws_kn_f32_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_qr_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_kr_, mb * kv)).ok() ||
        !(st = alloc_f32(runner->ws_ctx_f32_, mb * q)).ok() ||
        !(st = alloc_f32(runner->ws_gs_f32_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_att_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_proj_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_mlp_gate_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_mlp_up_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_mlp_prod_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_selected_, ms * h)).ok() ||
        !(st = alloc_bf16(runner->ws_final_norm_, ms * h)).ok() ||
        !(st = alloc_f32(runner->ws_logits_, ms * v)).ok()) {
        (void)runner->shutdown();
        return st;
    }

    if (runner->has_mtp_) {
        if (!(st = alloc_bf16(runner->ws_mtp_emb_, ms * h)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_emb_norm_, ms * h)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_hid_norm_, ms * h)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_concat_, ms * 2u * h)).ok() ||
            !(st = alloc_bf16(runner->ws_mtp_hidden_, ms * h)).ok()) {
            (void)runner->shutdown();
            return st;
        }
    }

    st = hip_check(hipStreamSynchronize(runner->stream_), "qwen35: sync init", __FILE__, __LINE__);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    runner->runtime_info_.vocab_size = static_cast<uint32_t>(config.vocab_size);
    runner->runtime_info_.hidden_size = h;
    runner->runtime_info_.num_layers = static_cast<uint32_t>(config.num_hidden_layers);
    runner->runtime_info_.num_full_attention_layers = runner->num_attn_layers_;
    runner->runtime_info_.num_attention_heads = static_cast<uint32_t>(config.num_attention_heads);
    runner->runtime_info_.num_kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    runner->runtime_info_.head_dim = d;
    runner->runtime_info_.page_size = page_tokens;
    runner->runtime_info_.max_position_embeddings = runner->max_seq_len_;
    runner->runtime_info_.stop_tokens = config.stop_tokens;
    runner->runtime_info_.mtp_num_heads = runner->has_mtp_ ? 1u : 0u;
    runner->runtime_info_.has_recurrent_state = runner->num_gdn_layers_ > 0u;
    runner->initialized_ = true;
    return runner;
}

Status Qwen35Runner::ensure_slot_states(const engine::StepBatch& batch) {
    if (state_pool_ == nullptr || num_gdn_layers_ == 0u) {
        return Status::make_ok();
    }
    for (uint32_t s = 0u; s < batch.num_seqs; ++s) {
        const uint32_t slot = batch.slot_ids[s];
        if (!state_pool_->is_allocated(slot)) {
            Status st = state_pool_->allocate(slot);
            if (!st.ok()) {
                return st;
            }
            st = state_pool_->reset_slot(slot, stream_);
            if (!st.ok()) {
                return st;
            }
        }
    }
    return Status::make_ok();
}

Status Qwen35Runner::run_gdn_layer(const Qwen35LayerWeights& layer, uint32_t gdn_idx, uint32_t rows,
                                   uint32_t num_reqs, const bf16_t* x_in, bf16_t* x_out) {
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t k_heads = static_cast<uint32_t>(config_.linear_num_key_heads);
    const uint32_t v_heads = static_cast<uint32_t>(config_.linear_num_value_heads);
    const uint32_t kd = static_cast<uint32_t>(config_.linear_key_head_dim);
    const uint32_t vd = static_cast<uint32_t>(config_.linear_value_head_dim);
    const uint32_t qk = k_heads * kd;
    const uint32_t val = v_heads * vd;
    const uint32_t conv_dim = 2u * qk + val;
    const float eps = config_.rms_norm_eps;

    Status st = hip_check(
        kernel::launch_rmsnorm(x_in, kernel::RmsNormDataType::BF16,
                               layer.input_layernorm_weight.data(), kernel::RmsNormDataType::BF16,
                               kernel::RmsNormWeightLayout::PER_FEATURE,
                               kernel::RmsNormWeightMode::ONE_PLUS, ws_norm_.data<bf16_t>(),
                               kernel::RmsNormDataType::BF16, rows, h, h, h, h, eps, stream_),
        "qwen35: gdn input_layernorm", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    if (!(st = models::direct_linear(layer.attn_in_proj_qkv, ws_norm_.data<bf16_t>(),
                                     ws_qkv_gdn_.data<bf16_t>(), false, rows, h, conv_dim,
                                     linear_ws_, stream_))
             .ok() ||
        !(st = models::direct_linear(layer.attn_in_proj_z, ws_norm_.data<bf16_t>(),
                                     ws_z_gdn_.data<bf16_t>(), false, rows, h, val, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = models::direct_linear(layer.attn_in_proj_b, ws_norm_.data<bf16_t>(),
                                     ws_b_gdn_.data<bf16_t>(), false, rows, h, v_heads, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = models::direct_linear(layer.attn_in_proj_a, ws_norm_.data<bf16_t>(),
                                     ws_a_gdn_.data<bf16_t>(), false, rows, h, v_heads, linear_ws_,
                                     stream_))
             .ok()) {
        return st;
    }

    const auto* conv_ch = state_pool_->find_channel(kQwen35GdnConvChannelId);
    const auto* rec_ch = state_pool_->find_channel(kQwen35GdnRecurrentChannelId);
    if (conv_ch == nullptr || rec_ch == nullptr) {
        return Status::invalid_state("qwen35: missing opaque GDN state channels", __FILE__,
                                     __LINE__);
    }
    const auto conv_h0 = state_pool_->slot_handle(kQwen35GdnConvChannelId, 0u);
    const auto rec_h0 = state_pool_->slot_handle(kQwen35GdnRecurrentChannelId, 0u);

    kernel::GdnConv1dArgs cargs{};
    cargs.input = ws_qkv_gdn_.data<bf16_t>();
    cargs.output = ws_conv_f32_.data<float>();
    cargs.conv_weight = layer.attn_conv1d_weight.data<bf16_t>();
    cargs.conv_state = static_cast<bf16_t*>(conv_h0.device_ptr);
    cargs.requests =
        reinterpret_cast<const runtime::DeviceRequestDescriptor*>(slots_.dev_requests.data());
    cargs.num_requests = num_reqs;
    cargs.actual_rows = rows;
    cargs.max_request_rows = slots_.last_max_request_rows;
    cargs.input_row_stride = conv_dim;
    cargs.output_row_stride = conv_dim;
    cargs.conv_dim = conv_dim;
    cargs.conv_history = gdn_layout_.conv_history;
    cargs.state_index = gdn_idx;
    cargs.max_sequences = state_pool_->max_sequences();
    cargs.conv_slot_stride = conv_ch->slot_stride_bytes / sizeof(bf16_t);
    cargs.conv_layer_stride = gdn_layout_.conv_layer_elems();
    cargs.conv_history_stride = gdn_layout_.conv_history_stride;

    const float q_scale = kd > 0u ? (1.0f / std::sqrt(static_cast<float>(kd))) : 1.0f;
    if (!(st = hip_check(kernel::launch_gdn_conv1d_bf16_f32(cargs, stream_), "qwen35: gdn_conv1d",
                         __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_silu_f32_bf16(ws_conv_f32_.data<float>(), conv_dim,
                                                      ws_act_bf16_.data<bf16_t>(), conv_dim, rows,
                                                      conv_dim, stream_),
                         "qwen35: gdn_silu", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_l2_normalize_bf16_f32(
                             ws_act_bf16_.data<bf16_t>(), conv_dim, ws_nq_f32_.data<float>(), qk,
                             rows, qk, kd, 1e-6f, stream_),
                         "qwen35: gdn_l2_q", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_l2_normalize_bf16_f32(
                             ws_act_bf16_.data<bf16_t>() + qk, conv_dim, ws_nk_f32_.data<float>(),
                             qk, rows, qk, kd, 1e-6f, stream_),
                         "qwen35: gdn_l2_k", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_scale_f32(ws_nq_f32_.data<float>(), qk,
                                                  ws_sq_f32_.data<float>(), qk, rows, qk, q_scale,
                                                  stream_),
                         "qwen35: gdn_q_scale", __FILE__, __LINE__))
             .ok()) {
        return st;
    }

    kernel::GdnRecurrenceArgs rargs{};
    rargs.q = ws_sq_f32_.data<float>();
    rargs.k = ws_nk_f32_.data<float>();
    rargs.v = ws_act_bf16_.data<bf16_t>() + 2u * qk;
    rargs.a = ws_a_gdn_.data<bf16_t>();
    rargs.b = ws_b_gdn_.data<bf16_t>();
    rargs.dt_bias = layer.attn_dt_bias.data<bf16_t>();
    rargs.a_log = layer.attn_A_log.data<bf16_t>();
    rargs.recurrent_state = static_cast<state::GdnStateScalar*>(rec_h0.device_ptr);
    rargs.output = ws_rec_f32_.data<float>();
    rargs.requests =
        reinterpret_cast<const runtime::DeviceRequestDescriptor*>(slots_.dev_requests.data());
    rargs.num_requests = num_reqs;
    rargs.actual_rows = rows;
    rargs.max_request_rows = slots_.last_max_request_rows;
    rargs.q_row_stride = qk;
    rargs.k_row_stride = qk;
    rargs.v_row_stride = conv_dim;
    rargs.a_row_stride = v_heads;
    rargs.b_row_stride = v_heads;
    rargs.output_row_stride = val;
    rargs.state_index = gdn_idx;
    rargs.max_sequences = state_pool_->max_sequences();
    rargs.num_gdn_states = num_gdn_layers_;
    rargs.key_heads = k_heads;
    rargs.num_v_heads = v_heads;
    rargs.head_k = kd;
    rargs.head_v = vd;
    rargs.recurrent_slot_stride = rec_ch->slot_stride_bytes / sizeof(state::GdnStateScalar);
    rargs.recurrent_layer_stride = gdn_layout_.recurrent_layer_elems();

    if (!(st = hip_check(kernel::launch_gdn_recurrence_f32(rargs, stream_),
                         "qwen35: gdn_recurrence", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rmsnorm(
                             ws_rec_f32_.data<float>(), kernel::RmsNormDataType::F32,
                             layer.attn_norm_weight.data(), kernel::RmsNormDataType::BF16,
                             kernel::RmsNormWeightLayout::PER_GROUP,
                             kernel::RmsNormWeightMode::DIRECT, ws_gdn_rms_f32_.data<float>(),
                             kernel::RmsNormDataType::F32, rows, val, vd, val, val, eps, stream_),
                         "qwen35: gdn_norm", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_silu_bf16_f32(ws_z_gdn_.data<bf16_t>(), val,
                                                      ws_gdn_z_f32_.data<float>(), val, rows, val,
                                                      stream_),
                         "qwen35: gdn_z_silu", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_mul_f32_f32_bf16(ws_gdn_rms_f32_.data<float>(), val,
                                                         ws_gdn_z_f32_.data<float>(), val,
                                                         ws_gdn_gated_.data<bf16_t>(), val, rows,
                                                         val, stream_),
                         "qwen35: gdn_gated", __FILE__, __LINE__))
             .ok() ||
        !(st = models::direct_linear(layer.attn_out_proj, ws_gdn_gated_.data<bf16_t>(),
                                     ws_proj_.data<bf16_t>(), false, rows, val, h, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = hip_check(kernel::launch_residual_add_bf16(x_in, h, ws_proj_.data<bf16_t>(), h,
                                                          x_out, h, rows, h, stream_),
                         "qwen35: gdn_residual", __FILE__, __LINE__))
             .ok()) {
        return st;
    }
    return Status::make_ok();
}

Status Qwen35Runner::run_gated_attention_layer(const Qwen35LayerWeights& layer, uint32_t attn_idx,
                                               uint32_t rows, bool is_decode_only,
                                               const bf16_t* x_in, bf16_t* x_out) {
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t d = static_cast<uint32_t>(config_.attention_head_dim);
    const uint32_t q = static_cast<uint32_t>(config_.num_attention_heads * d);
    const uint32_t kv = static_cast<uint32_t>(config_.num_key_value_heads * d);
    const float eps = config_.rms_norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));

    Status st = hip_check(
        kernel::launch_rmsnorm(x_in, kernel::RmsNormDataType::BF16,
                               layer.input_layernorm_weight.data(), kernel::RmsNormDataType::BF16,
                               kernel::RmsNormWeightLayout::PER_FEATURE,
                               kernel::RmsNormWeightMode::ONE_PLUS, ws_norm_.data<bf16_t>(),
                               kernel::RmsNormDataType::BF16, rows, h, h, h, h, eps, stream_),
        "qwen35: attn input_layernorm", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    if (!(st = models::direct_linear(layer.attn_q_proj, ws_norm_.data<bf16_t>(),
                                     ws_qproj_.data<bf16_t>(), false, rows, h, 2u * q, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = models::direct_linear(layer.attn_k_proj, ws_norm_.data<bf16_t>(),
                                     ws_k_.data<bf16_t>(), false, rows, h, kv, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = models::direct_linear(layer.attn_v_proj, ws_norm_.data<bf16_t>(),
                                     ws_v_.data<bf16_t>(), false, rows, h, kv, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = hip_check(kernel::launch_split_bf16(
                             ws_qproj_.data<bf16_t>(), 2u * q, ws_q_.data<bf16_t>(), q,
                             ws_gate_.data<bf16_t>(), q, rows, q,
                             kernel::ElementwiseSplitLayout::InterleavedHeads, d, stream_),
                         "qwen35: q_gate_split", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rmsnorm(
                             ws_q_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                             layer.attn_q_norm_weight.data(), kernel::RmsNormDataType::BF16,
                             kernel::RmsNormWeightLayout::PER_GROUP,
                             kernel::RmsNormWeightMode::ONE_PLUS, ws_qn_f32_.data<float>(),
                             kernel::RmsNormDataType::F32, rows, q, d, q, q, eps, stream_),
                         "qwen35: q_norm", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rope_f32_bf16(
                             ws_qn_f32_.data<float>(), q, ws_qr_.data<bf16_t>(), q,
                             slots_.dev_row_positions.data<uint32_t>(), rows, q, d, rotary_dim_,
                             config_.rope_theta, rope_inv_freq_.data<double>(), 1.0f, stream_),
                         "qwen35: q_rope", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rmsnorm(
                             ws_k_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                             layer.attn_k_norm_weight.data(), kernel::RmsNormDataType::BF16,
                             kernel::RmsNormWeightLayout::PER_GROUP,
                             kernel::RmsNormWeightMode::ONE_PLUS, ws_kn_f32_.data<float>(),
                             kernel::RmsNormDataType::F32, rows, kv, d, kv, kv, eps, stream_),
                         "qwen35: k_norm", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_rope_f32_bf16(
                             ws_kn_f32_.data<float>(), kv, ws_kr_.data<bf16_t>(), kv,
                             slots_.dev_row_positions.data<uint32_t>(), rows, kv, d, rotary_dim_,
                             config_.rope_theta, rope_inv_freq_.data<double>(), 1.0f, stream_),
                         "qwen35: k_rope", __FILE__, __LINE__))
             .ok() ||
        !(st = models::direct_kv_append(*kv_pool_, attn_idx, ws_kr_.data<bf16_t>(), kv,
                                        ws_v_.data<bf16_t>(), kv, slots_, rows, stream_))
             .ok() ||
        !(st = models::direct_paged_attention(
              *kv_pool_, attn_idx, ws_qr_.data<bf16_t>(), q, ws_ctx_f32_.data<float>(), q, true,
              static_cast<uint32_t>(config_.num_attention_heads), scale, 0u, slots_, rows,
              is_decode_only, linear_ws_, stream_))
             .ok() ||
        !(st = hip_check(kernel::launch_sigmoid_bf16_f32(ws_gate_.data<bf16_t>(), q,
                                                         ws_gs_f32_.data<float>(), q, rows, q,
                                                         stream_),
                         "qwen35: attn_gate", __FILE__, __LINE__))
             .ok() ||
        !(st = hip_check(kernel::launch_mul_f32_f32_bf16(ws_ctx_f32_.data<float>(), q,
                                                         ws_gs_f32_.data<float>(), q,
                                                         ws_att_.data<bf16_t>(), q, rows, q,
                                                         stream_),
                         "qwen35: attn_gated", __FILE__, __LINE__))
             .ok() ||
        !(st = models::direct_linear(layer.attn_o_proj, ws_att_.data<bf16_t>(),
                                     ws_proj_.data<bf16_t>(), false, rows, q, h, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = hip_check(kernel::launch_residual_add_bf16(x_in, h, ws_proj_.data<bf16_t>(), h,
                                                          x_out, h, rows, h, stream_),
                         "qwen35: attn_residual", __FILE__, __LINE__))
             .ok()) {
        return st;
    }
    return Status::make_ok();
}

Status Qwen35Runner::run_dense_ffn(const Qwen35LayerWeights& layer, uint32_t rows,
                                   const bf16_t* x_in, bf16_t* x_out) {
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const uint32_t f = static_cast<uint32_t>(config_.ffn.intermediate_size);
    const float eps = config_.rms_norm_eps;

    Status st = hip_check(
        kernel::launch_rmsnorm(x_in, kernel::RmsNormDataType::BF16,
                               layer.post_attention_layernorm_weight.data(),
                               kernel::RmsNormDataType::BF16,
                               kernel::RmsNormWeightLayout::PER_FEATURE,
                               kernel::RmsNormWeightMode::ONE_PLUS, ws_norm_.data<bf16_t>(),
                               kernel::RmsNormDataType::BF16, rows, h, h, h, h, eps, stream_),
        "qwen35: post_attn_norm", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    if (!(st = models::direct_linear(layer.ffn.gate, ws_norm_.data<bf16_t>(),
                                     ws_mlp_gate_.data<bf16_t>(), false, rows, h, f, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = models::direct_linear(layer.ffn.up, ws_norm_.data<bf16_t>(),
                                     ws_mlp_up_.data<bf16_t>(), false, rows, h, f, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = hip_check(kernel::launch_swiglu_bf16(ws_mlp_gate_.data<bf16_t>(), f,
                                                    ws_mlp_up_.data<bf16_t>(), f,
                                                    ws_mlp_prod_.data<bf16_t>(), f, rows, f,
                                                    stream_, false),
                         "qwen35: swiglu", __FILE__, __LINE__))
             .ok() ||
        !(st = models::direct_linear(layer.ffn.down, ws_mlp_prod_.data<bf16_t>(),
                                     ws_proj_.data<bf16_t>(), false, rows, f, h, linear_ws_,
                                     stream_))
             .ok() ||
        !(st = hip_check(kernel::launch_residual_add_bf16(x_in, h, ws_proj_.data<bf16_t>(), h,
                                                          x_out, h, rows, h, stream_),
                         "qwen35: ffn_residual", __FILE__, __LINE__))
             .ok()) {
        return st;
    }
    return Status::make_ok();
}

Status Qwen35Runner::forward_step(const engine::StepBatch& batch, engine::StepOutput& output) {
    if (!initialized_) {
        return Status::invalid_state("qwen35: runner not initialized", __FILE__, __LINE__);
    }
    auto scoped_res = gpu::ScopedDevice::create(device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();

    Status st = ensure_slot_states(batch);
    if (!st.ok()) {
        return st;
    }
    st = slots_.prepare_batch(batch, *kv_pool_, stream_);
    if (!st.ok()) {
        return st;
    }

    const uint32_t rows = batch.total_tokens;
    const uint32_t num_out = batch.num_seqs;
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const auto& weights = model_->weights();
    const auto& lm_head_w = weights.lm_head_tied ? weights.embed_tokens : weights.lm_head;
    const uint32_t v = lm_head_w.rows;
    const float eps = config_.rms_norm_eps;

    st = models::direct_embedding(weights.embed_tokens, slots_.dev_token_ids.data<int32_t>(),
                                  ws_x_.data<bf16_t>(), rows, h, h,
                                  linear_ws_.error_word.data<uint32_t>(), stream_);
    if (!st.ok()) {
        return st;
    }

    for (uint32_t i = 0u; i < weights.layers.size(); ++i) {
        const auto& layer = weights.layers[i];
        if (layer.is_gdn) {
            st = run_gdn_layer(layer, layer_state_index_[i], rows, num_out, ws_x_.data<bf16_t>(),
                               ws_ar_.data<bf16_t>());
        } else {
            st = run_gated_attention_layer(layer, layer_state_index_[i], rows, batch.is_decode_only,
                                           ws_x_.data<bf16_t>(), ws_ar_.data<bf16_t>());
        }
        if (!st.ok()) {
            return st;
        }
        st = run_dense_ffn(layer, rows, ws_ar_.data<bf16_t>(), ws_x_.data<bf16_t>());
        if (!st.ok()) {
            return st;
        }
        for (std::size_t t = 0u; t < tap_layers_.size() && t < tap_dsts_.size(); ++t) {
            if (tap_layers_[t] == i && tap_dsts_[t] != nullptr) {
                st = hip_check(
                    hipMemcpyAsync(tap_dsts_[t], ws_x_.data<bf16_t>(),
                                   static_cast<std::size_t>(rows) * h * sizeof(bf16_t),
                                   hipMemcpyDeviceToDevice, stream_),
                    "qwen35: copy hidden tap", __FILE__, __LINE__);
                if (!st.ok()) {
                    return st;
                }
            }
        }
    }

    st = hip_check(kernel::launch_output_gather(ws_x_.data<bf16_t>(), h, ws_selected_.data<bf16_t>(),
                                                h, slots_.device_batch_ctx(), num_out, h,
                                                runtime::ValueDType::BF16, stream_),
                   "qwen35: output_gather", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_check(
        kernel::launch_rmsnorm(ws_selected_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                               weights.final_norm_weight.data(), kernel::RmsNormDataType::BF16,
                               kernel::RmsNormWeightLayout::PER_FEATURE,
                               kernel::RmsNormWeightMode::ONE_PLUS, ws_final_norm_.data<bf16_t>(),
                               kernel::RmsNormDataType::BF16, num_out, h, h, h, h, eps, stream_),
        "qwen35: final_norm", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = models::direct_linear(lm_head_w, ws_final_norm_.data<bf16_t>(), ws_logits_.data<float>(),
                               true, num_out, h, v, linear_ws_, stream_);
    if (!st.ok()) {
        return st;
    }

    return models::direct_select_tokens(ws_logits_.data<float>(), num_out,
                                        static_cast<uint32_t>(config_.vocab_size), v, batch,
                                        slots_, linear_ws_, output, stream_);
}

Status Qwen35Runner::draft_propose(const engine::StepBatch& batch, uint32_t num_draft_tokens,
                                   int32_t* out_draft_tokens_host) {
    if (!initialized_ || !has_mtp_) {
        return Status::unsupported("qwen35: MTP drafter not enabled", __FILE__, __LINE__);
    }
    if (num_draft_tokens == 0u || out_draft_tokens_host == nullptr || batch.num_seqs == 0u) {
        return Status::invalid_argument("qwen35: invalid draft_propose arguments", __FILE__,
                                        __LINE__);
    }
    auto scoped_res = gpu::ScopedDevice::create(device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();

    const uint32_t num_seqs = batch.num_seqs;
    const uint32_t h = static_cast<uint32_t>(config_.hidden_size);
    const auto& weights = model_->weights();
    const auto& mtp = weights.mtp;
    const auto& lm_head_w = weights.lm_head_tied ? weights.embed_tokens : weights.lm_head;
    const uint32_t v = lm_head_w.rows;
    const float eps = config_.rms_norm_eps;

    std::vector<int32_t> cur_tokens(num_seqs);
    std::vector<uint32_t> cur_pos(num_seqs);
    std::vector<uint32_t> offsets(num_seqs + 1u);
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const uint32_t end = batch.seq_offsets[s + 1u];
        cur_tokens[s] = batch.token_ids[end - 1u];
        cur_pos[s] = batch.positions[end - 1u];
        offsets[s] = s;
    }
    offsets[num_seqs] = num_seqs;

    Status st = hip_check(
        hipMemcpyAsync(ws_mtp_hidden_.data<bf16_t>(), ws_selected_.data<bf16_t>(),
                       static_cast<std::size_t>(num_seqs) * h * sizeof(bf16_t),
                       hipMemcpyDeviceToDevice, stream_),
        "qwen35: mtp seed hidden", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    for (uint32_t step = 0u; step < num_draft_tokens; ++step) {
        engine::StepBatch draft_batch{};
        draft_batch.slot_ids = batch.slot_ids;
        draft_batch.token_ids = cur_tokens.data();
        draft_batch.positions = cur_pos.data();
        draft_batch.seq_offsets = offsets.data();
        draft_batch.num_seqs = num_seqs;
        draft_batch.total_tokens = num_seqs;
        draft_batch.is_decode_only = true;

        st = slots_.prepare_batch(draft_batch, *kv_pool_, stream_);
        if (!st.ok()) {
            return st;
        }
        if (!(st = models::direct_embedding(weights.embed_tokens,
                                            slots_.dev_token_ids.data<int32_t>(),
                                            ws_mtp_emb_.data<bf16_t>(), num_seqs, h, h,
                                            linear_ws_.error_word.data<uint32_t>(), stream_))
                 .ok() ||
            !(st = hip_check(kernel::launch_rmsnorm(
                                 ws_mtp_emb_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                 mtp.pre_fc_norm_embedding_weight.data(),
                                 kernel::RmsNormDataType::BF16,
                                 kernel::RmsNormWeightLayout::PER_FEATURE,
                                 kernel::RmsNormWeightMode::ONE_PLUS,
                                 ws_mtp_emb_norm_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                 num_seqs, h, h, h, h, eps, stream_),
                             "qwen35: mtp pre_fc_norm_emb", __FILE__, __LINE__))
                 .ok() ||
            !(st = hip_check(kernel::launch_rmsnorm(
                                 ws_mtp_hidden_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                 mtp.pre_fc_norm_hidden_weight.data(),
                                 kernel::RmsNormDataType::BF16,
                                 kernel::RmsNormWeightLayout::PER_FEATURE,
                                 kernel::RmsNormWeightMode::ONE_PLUS,
                                 ws_mtp_hid_norm_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                 num_seqs, h, h, h, h, eps, stream_),
                             "qwen35: mtp pre_fc_norm_hid", __FILE__, __LINE__))
                 .ok() ||
            !(st = hip_check(kernel::launch_concat_bf16(
                                 ws_mtp_emb_norm_.data<bf16_t>(), h,
                                 ws_mtp_hid_norm_.data<bf16_t>(), h,
                                 ws_mtp_concat_.data<bf16_t>(), 2u * h, num_seqs, h, h, stream_),
                             "qwen35: mtp concat", __FILE__, __LINE__))
                 .ok() ||
            !(st = models::direct_linear(mtp.fc, ws_mtp_concat_.data<bf16_t>(),
                                         ws_x_.data<bf16_t>(), false, num_seqs, 2u * h, h,
                                         linear_ws_, stream_))
                 .ok() ||
            !(st = run_gated_attention_layer(mtp.layer, num_attn_layers_, num_seqs, true,
                                             ws_x_.data<bf16_t>(), ws_ar_.data<bf16_t>()))
                 .ok() ||
            !(st = run_dense_ffn(mtp.layer, num_seqs, ws_ar_.data<bf16_t>(),
                                 ws_mtp_hidden_.data<bf16_t>()))
                 .ok() ||
            !(st = hip_check(kernel::launch_rmsnorm(
                                 ws_mtp_hidden_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                 mtp.final_norm_weight.data(), kernel::RmsNormDataType::BF16,
                                 kernel::RmsNormWeightLayout::PER_FEATURE,
                                 kernel::RmsNormWeightMode::ONE_PLUS,
                                 ws_final_norm_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                 num_seqs, h, h, h, h, eps, stream_),
                             "qwen35: mtp final_norm", __FILE__, __LINE__))
                 .ok() ||
            !(st = models::direct_linear(lm_head_w, ws_final_norm_.data<bf16_t>(),
                                         ws_logits_.data<float>(), true, num_seqs, h, v, linear_ws_,
                                         stream_))
                 .ok()) {
            return st;
        }

        std::vector<int32_t> step_toks(num_seqs, -1);
        engine::StepOutput step_out{};
        step_out.sampled_tokens_host = step_toks.data();
        st = models::direct_select_tokens(ws_logits_.data<float>(), num_seqs,
                                          static_cast<uint32_t>(config_.vocab_size), v, draft_batch,
                                          slots_, linear_ws_, step_out, stream_);
        if (!st.ok()) {
            return st;
        }
        for (uint32_t s = 0u; s < num_seqs; ++s) {
            out_draft_tokens_host[static_cast<std::size_t>(s) * num_draft_tokens + step] =
                step_toks[s];
            cur_tokens[s] = step_toks[s];
            cur_pos[s] += 1u;
        }
    }
    return Status::make_ok();
}

Status Qwen35Runner::commit_or_rollback(const engine::CommitPlan& plan) {
    if (!initialized_ || !kv_pool_) {
        return Status::make_ok();
    }
    Status st = slots_.commit_or_rollback(plan, *kv_pool_);
    if (!st.ok()) {
        return st;
    }
    if (state_pool_ != nullptr && plan.slot_ids != nullptr && plan.new_seq_lengths != nullptr) {
        for (uint32_t i = 0u; i < plan.num_seqs; ++i) {
            if (plan.new_seq_lengths[i] == 0u && state_pool_->is_allocated(plan.slot_ids[i])) {
                st = state_pool_->release(plan.slot_ids[i]);
                if (!st.ok()) {
                    return st;
                }
            }
        }
    }
    return Status::make_ok();
}

Status Qwen35Runner::export_slot_state(uint32_t slot_id, std::vector<uint8_t>& out_blob) {
    out_blob.clear();
    if (!initialized_ || state_pool_ == nullptr || num_gdn_layers_ == 0u) {
        return Status::make_ok();
    }
    auto scoped_res = gpu::ScopedDevice::create(device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();
    const uint64_t bytes = state_pool_->prefix_cache_export_bytes();
    out_blob.resize(static_cast<std::size_t>(bytes));
    if (bytes == 0u) {
        return Status::make_ok();
    }
    Status st = state_pool_->export_slot_to_host(slot_id, out_blob.data(), out_blob.size(),
                                                 stream_);
    if (!st.ok()) {
        return st;
    }
    return hip_check(hipStreamSynchronize(stream_), "qwen35: sync export_slot_state", __FILE__,
                     __LINE__);
}

Status Qwen35Runner::import_slot_state(uint32_t slot_id, std::span<const uint8_t> blob) {
    if (!initialized_ || state_pool_ == nullptr || num_gdn_layers_ == 0u || blob.empty()) {
        return Status::make_ok();
    }
    auto scoped_res = gpu::ScopedDevice::create(device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();
    if (!state_pool_->is_allocated(slot_id)) {
        Status st = state_pool_->allocate(slot_id);
        if (!st.ok()) {
            return st;
        }
    }
    Status st = state_pool_->import_slot_from_host(slot_id, blob.data(), blob.size(), stream_);
    if (!st.ok()) {
        return st;
    }
    return hip_check(hipStreamSynchronize(stream_), "qwen35: sync import_slot_state", __FILE__,
                     __LINE__);
}

Status register_qwen35_runner(engine::ModelRegistry& registry) {
    if (registry.has_key("qwen35")) {
        return Status::make_ok();
    }
    engine::ModelRegistration reg;
    reg.key = "qwen35";
    reg.dir_matcher = [](const std::string& dir) {
        auto r = models::classify_model_dir(dir);
        return r.ok() && r.value().architecture == models::ModelArchitecture::Qwen35;
    };
    reg.factory = [](const engine::RunnerOpenConfig& cfg)
        -> Result<std::unique_ptr<engine::IModelRunner>> {
        auto r = Qwen35Runner::open(cfg);
        if (!r.ok()) {
            return r.status();
        }
        return std::unique_ptr<engine::IModelRunner>(r.release().release());
    };
    return registry.register_model(std::move(reg));
}

}
