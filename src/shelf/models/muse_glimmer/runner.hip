#include <shelf/models/muse_glimmer/runner.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/output_gather.h>
#include <shelf/kernels/optimized/rmsnorm.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace shelf::muse_glimmer {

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
    const uint64_t per_layer =
        (h * q * 2u + h * kv * 2u + q * h + h * f * 3u) * 2u + h * 16u;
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
        static_cast<uint64_t>(max_batch_tokens) * (h * 16u + q * 24u + kv * 16u + f * 12u) +
        static_cast<uint64_t>(max_seqs) * v * 8u + 64ull * 1024ull * 1024ull;
    return static_cast<std::size_t>(weights_bytes + kv_bytes + ws_bytes);
}

}

MuseGlimmerRunner::~MuseGlimmerRunner() {
    (void)shutdown();
}

engine::RunnerCapabilities MuseGlimmerRunner::capabilities() const noexcept {
    engine::RunnerCapabilities caps{};
    caps.supports_speculative_decode = false;
    caps.supports_tree_verify = false;
    caps.supports_fused_sampling = true;
    caps.supports_prefix_state_snapshot = false;
    caps.supports_multimodal = false;
    caps.max_tp_size = 1u;
    return caps;
}

Status MuseGlimmerRunner::bind_resources(state::OpaqueStatePool*,
                                         engine::tp::P2pRingGroup*,
                                         std::span<const int>) {
    return Status::make_ok();
}

Status MuseGlimmerRunner::shutdown() noexcept {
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
    rope_tables_ = {};
    ws_x_ = {};
    ws_norm_ = {};
    ws_q_ = {};
    ws_k_ = {};
    ws_v_ = {};
    ws_gate_ = {};
    ws_q_f32_ = {};
    ws_k_f32_ = {};
    ws_q_ready_ = {};
    ws_k_ready_ = {};
    ws_ctx_f32_ = {};
    ws_gate_f32_ = {};
    ws_gated_ = {};
    ws_proj_ = {};
    ws_ar_ = {};
    ws_mlp_gate_ = {};
    ws_mlp_up_ = {};
    ws_mlp_prod_ = {};
    ws_selected_ = {};
    ws_final_norm_ = {};
    ws_raw_logits_ = {};
    ws_logits_ = {};
    weights_ = {};
    kv_pool_.reset();
    if (stream_ != nullptr) {
        (void)hipSetDevice(device_id_);
        const hipError_t err = hipStreamDestroy(stream_);
        stream_ = nullptr;
        if (err != hipSuccess && first_err.ok()) {
            first_err = hip_check(err, "muse_glimmer: destroy stream", __FILE__, __LINE__);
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

Result<std::unique_ptr<MuseGlimmerRunner>> MuseGlimmerRunner::open(
    const engine::RunnerOpenConfig& cfg) {
    if (cfg.model_dir.empty()) {
        return Status::invalid_argument("muse_glimmer: model_dir is empty", __FILE__, __LINE__);
    }
    auto cfg_res = read_config(cfg.model_dir);
    if (!cfg_res.ok()) {
        return cfg_res.status();
    }
    const Config config = cfg_res.release();
    if (config.num_hidden_layers == 0u || config.hidden_size == 0u || config.head_dim == 0u ||
        config.num_attention_heads == 0u || config.num_key_value_heads == 0u ||
        config.vocab_size == 0u) {
        return Status::invalid_argument("muse_glimmer: invalid config geometry", __FILE__,
                                        __LINE__);
    }

    auto runner = std::unique_ptr<MuseGlimmerRunner>(new MuseGlimmerRunner());
    runner->config_ = config;
    runner->device_id_ = cfg.devices.empty() ? 0 : cfg.devices.front();
    runner->max_seqs_ = std::max(cfg.max_concurrent_requests, 1u);
    const uint32_t default_seq_len =
        static_cast<uint32_t>(std::min<std::size_t>(config.max_position_embeddings, 4096u));
    runner->max_seq_len_ = cfg.max_seq_len != 0u ? cfg.max_seq_len : std::max(default_seq_len, 256u);
    runner->max_batch_tokens_ = std::min(runner->max_seq_len_, 2048u);
    const uint32_t page_tokens = cfg.page_tokens != 0u ? cfg.page_tokens : 16u;
    const auto kv_dtype = models::parse_kv_cache_dtype(cfg.kv_cache_dtype);

    auto scoped_res = gpu::ScopedDevice::create(runner->device_id_);
    if (!scoped_res.ok()) {
        return scoped_res.status();
    }
    auto scoped = scoped_res.release();
    Status st = hip_check(hipStreamCreateWithFlags(&runner->stream_, hipStreamNonBlocking),
                          "muse_glimmer: create stream", __FILE__, __LINE__);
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

    st = runner->linear_ws_.init(*runner->arena_, runner->max_batch_tokens_, max_k, max_n);
    if (!st.ok()) {
        (void)runner->shutdown();
        return st;
    }

    runner->rope_thetas_.clear();
    runner->rope_thetas_.push_back(config.rope_theta);
    runner->layer_rope_idx_.resize(config.num_hidden_layers, 0u);
    for (std::size_t i = 0u; i < config.num_hidden_layers; ++i) {
        const double th = config.rope_theta_for(i);
        if (th <= 0.0) {
            runner->layer_rope_idx_[i] = UINT32_MAX;
            continue;
        }
        uint32_t found = UINT32_MAX;
        for (std::size_t idx = 0u; idx < runner->rope_thetas_.size(); ++idx) {
            if (runner->rope_thetas_[idx] == th) {
                found = static_cast<uint32_t>(idx);
                break;
            }
        }
        if (found == UINT32_MAX) {
            found = static_cast<uint32_t>(runner->rope_thetas_.size());
            runner->rope_thetas_.push_back(th);
        }
        runner->layer_rope_idx_[i] = found;
    }
    runner->rope_table_stride_ = std::max(d / 2u, 64u);
    auto r_rope = models::direct_alloc_1d<double>(
        *runner->arena_, runner->rope_thetas_.size() * runner->rope_table_stride_, 256u);
    if (!r_rope.ok()) {
        (void)runner->shutdown();
        return r_rope.status();
    }
    runner->rope_tables_ = r_rope.release();
    for (std::size_t idx = 0u; idx < runner->rope_thetas_.size(); ++idx) {
        st = models::direct_init_rope_table_default(
            runner->rope_tables_.data<double>() + idx * runner->rope_table_stride_, d,
            runner->rope_thetas_[idx], true, runner->stream_);
        if (!st.ok()) {
            (void)runner->shutdown();
            return st;
        }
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
        !(st = alloc_bf16(runner->ws_gate_, mb * q)).ok() ||
        !(st = alloc_f32(runner->ws_q_f32_, mb * q)).ok() ||
        !(st = alloc_f32(runner->ws_k_f32_, mb * kv)).ok() ||
        !(st = alloc_bf16(runner->ws_q_ready_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_k_ready_, mb * kv)).ok() ||
        !(st = alloc_f32(runner->ws_ctx_f32_, mb * q)).ok() ||
        !(st = alloc_f32(runner->ws_gate_f32_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_gated_, mb * q)).ok() ||
        !(st = alloc_bf16(runner->ws_proj_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_ar_, mb * h)).ok() ||
        !(st = alloc_bf16(runner->ws_mlp_gate_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_mlp_up_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_mlp_prod_, mb * f)).ok() ||
        !(st = alloc_bf16(runner->ws_selected_, ms * h)).ok() ||
        !(st = alloc_bf16(runner->ws_final_norm_, ms * h)).ok() ||
        !(st = alloc_f32(runner->ws_raw_logits_, ms * v)).ok() ||
        !(st = alloc_f32(runner->ws_logits_, ms * v)).ok()) {
        (void)runner->shutdown();
        return st;
    }

    st = hip_check(hipStreamSynchronize(runner->stream_), "muse_glimmer: sync init", __FILE__,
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

Status MuseGlimmerRunner::forward_step(const engine::StepBatch& batch, engine::StepOutput& output) {
    if (!initialized_) {
        return Status::invalid_state("muse_glimmer: runner not initialized", __FILE__, __LINE__);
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
    const float post_eps = static_cast<float>(config_.post_norm_eps);
    const float sm_scale =
        static_cast<float>(config_.qk_scale_factor / std::sqrt(static_cast<double>(d)));

    st = models::direct_embedding(weights_.embed_tokens, slots_.dev_token_ids.data<int32_t>(),
                                  ws_norm_.data<bf16_t>(), rows, h, h,
                                  linear_ws_.error_word.data<uint32_t>(), stream_);
    if (!st.ok()) {
        return st;
    }
    st = hip_check(
        kernel::launch_rmsnorm(ws_norm_.data<bf16_t>(), kernel::RmsNormDataType::BF16, nullptr,
                               kernel::RmsNormDataType::BF16, kernel::RmsNormWeightLayout::NONE,
                               kernel::RmsNormWeightMode::ONE_PLUS, ws_x_.data<bf16_t>(),
                               kernel::RmsNormDataType::BF16, rows, h, h, h, h, eps, stream_),
        "muse_glimmer: embed_norm", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    for (uint32_t i = 0u; i < weights_.layers.size(); ++i) {
        const auto& l = weights_.layers[i];
        st = hip_check(
            kernel::launch_rmsnorm(ws_x_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                   l.input_layernorm.data(), kernel::RmsNormDataType::BF16,
                                   kernel::RmsNormWeightLayout::PER_FEATURE,
                                   kernel::RmsNormWeightMode::ONE_PLUS, ws_norm_.data<bf16_t>(),
                                   kernel::RmsNormDataType::BF16, rows, h, h, h, h, eps, stream_),
            "muse_glimmer: input_layernorm", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }

        if (!(st = models::direct_linear(l.q_proj, ws_norm_.data<bf16_t>(), ws_q_.data<bf16_t>(),
                                         false, rows, h, q, linear_ws_, stream_))
                 .ok() ||
            !(st = models::direct_linear(l.k_proj, ws_norm_.data<bf16_t>(), ws_k_.data<bf16_t>(),
                                         false, rows, h, kv, linear_ws_, stream_))
                 .ok() ||
            !(st = models::direct_linear(l.v_proj, ws_norm_.data<bf16_t>(), ws_v_.data<bf16_t>(),
                                         false, rows, h, kv, linear_ws_, stream_))
                 .ok() ||
            !(st = models::direct_linear(l.attn_gate_proj, ws_norm_.data<bf16_t>(),
                                         ws_gate_.data<bf16_t>(), false, rows, h, q, linear_ws_,
                                         stream_))
                 .ok()) {
            return st;
        }

        const uint32_t rope_idx = layer_rope_idx_[i];
        if (rope_idx != UINT32_MAX) {
            const double* inv_freq =
                rope_tables_.data<double>() + static_cast<std::size_t>(rope_idx) * rope_table_stride_;
            const float theta = static_cast<float>(rope_thetas_[rope_idx]);
            if (!(st = hip_check(
                      kernel::launch_rmsnorm(ws_q_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                             nullptr, kernel::RmsNormDataType::BF16,
                                             kernel::RmsNormWeightLayout::NONE,
                                             kernel::RmsNormWeightMode::ONE_PLUS,
                                             ws_q_f32_.data<float>(), kernel::RmsNormDataType::F32,
                                             rows, q, d, q, q, eps, stream_),
                      "muse_glimmer: q_norm", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(
                      kernel::launch_rmsnorm(ws_k_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                             nullptr, kernel::RmsNormDataType::BF16,
                                             kernel::RmsNormWeightLayout::NONE,
                                             kernel::RmsNormWeightMode::ONE_PLUS,
                                             ws_k_f32_.data<float>(), kernel::RmsNormDataType::F32,
                                             rows, kv, d, kv, kv, eps, stream_),
                      "muse_glimmer: k_norm", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(
                      kernel::launch_rope_f32_bf16(ws_q_f32_.data<float>(), q,
                                                   ws_q_ready_.data<bf16_t>(), q,
                                                   slots_.dev_row_positions.data<uint32_t>(), rows,
                                                   q, d, d, theta, inv_freq, 1.0f, stream_),
                      "muse_glimmer: q_rope", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(
                      kernel::launch_rope_f32_bf16(ws_k_f32_.data<float>(), kv,
                                                   ws_k_ready_.data<bf16_t>(), kv,
                                                   slots_.dev_row_positions.data<uint32_t>(), rows,
                                                   kv, d, d, theta, inv_freq, 1.0f, stream_),
                      "muse_glimmer: k_rope", __FILE__, __LINE__))
                     .ok()) {
                return st;
            }
        } else {
            if (!(st = hip_check(
                      kernel::launch_rmsnorm(ws_q_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                             nullptr, kernel::RmsNormDataType::BF16,
                                             kernel::RmsNormWeightLayout::NONE,
                                             kernel::RmsNormWeightMode::ONE_PLUS,
                                             ws_q_ready_.data<bf16_t>(),
                                             kernel::RmsNormDataType::BF16, rows, q, d, q, q, eps,
                                             stream_),
                      "muse_glimmer: q_norm_bf16", __FILE__, __LINE__))
                     .ok() ||
                !(st = hip_check(
                      kernel::launch_rmsnorm(ws_k_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                             nullptr, kernel::RmsNormDataType::BF16,
                                             kernel::RmsNormWeightLayout::NONE,
                                             kernel::RmsNormWeightMode::ONE_PLUS,
                                             ws_k_ready_.data<bf16_t>(),
                                             kernel::RmsNormDataType::BF16, rows, kv, d, kv, kv,
                                             eps, stream_),
                      "muse_glimmer: k_norm_bf16", __FILE__, __LINE__))
                     .ok()) {
                return st;
            }
        }

        st = models::direct_kv_append(*kv_pool_, i, ws_k_ready_.data<bf16_t>(), kv,
                                      ws_v_.data<bf16_t>(), kv, slots_, rows, stream_);
        if (!st.ok()) {
            return st;
        }
        const uint32_t sw =
            config_.is_sliding(i) ? static_cast<uint32_t>(config_.sliding_window) : 0u;
        st = models::direct_paged_attention(
            *kv_pool_, i, ws_q_ready_.data<bf16_t>(), q, ws_ctx_f32_.data<float>(), q, true,
            static_cast<uint32_t>(config_.num_attention_heads), sm_scale, sw, slots_, rows,
            batch.is_decode_only, linear_ws_, stream_);
        if (!st.ok()) {
            return st;
        }

        if (!(st = hip_check(kernel::launch_sigmoid_bf16_f32(ws_gate_.data<bf16_t>(), q,
                                                             ws_gate_f32_.data<float>(), q, rows,
                                                             q, stream_),
                             "muse_glimmer: attn_gate_sigmoid", __FILE__, __LINE__))
                 .ok() ||
            !(st = hip_check(kernel::launch_mul_f32_f32_bf16(ws_ctx_f32_.data<float>(), q,
                                                             ws_gate_f32_.data<float>(), q,
                                                             ws_gated_.data<bf16_t>(), q, rows, q,
                                                             stream_),
                             "muse_glimmer: attn_gated", __FILE__, __LINE__))
                 .ok() ||
            !(st = models::direct_linear(l.o_proj, ws_gated_.data<bf16_t>(), ws_proj_.data<bf16_t>(),
                                         false, rows, q, h, linear_ws_, stream_))
                 .ok() ||
            !(st = hip_check(
                  kernel::launch_rmsnorm(ws_proj_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                         l.post_attention_layernorm.data(),
                                         kernel::RmsNormDataType::BF16,
                                         kernel::RmsNormWeightLayout::PER_FEATURE,
                                         kernel::RmsNormWeightMode::ONE_PLUS,
                                         ws_norm_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                         rows, h, h, h, h, post_eps, stream_),
                  "muse_glimmer: post_attn_norm", __FILE__, __LINE__))
                 .ok() ||
            !(st = hip_check(kernel::launch_residual_add_bf16(ws_x_.data<bf16_t>(), h,
                                                              ws_norm_.data<bf16_t>(), h,
                                                              ws_ar_.data<bf16_t>(), h, rows, h,
                                                              stream_),
                             "muse_glimmer: attn_residual", __FILE__, __LINE__))
                 .ok()) {
            return st;
        }

        if (!(st = hip_check(
                  kernel::launch_rmsnorm(ws_ar_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                         l.pre_feedforward_layernorm.data(),
                                         kernel::RmsNormDataType::BF16,
                                         kernel::RmsNormWeightLayout::PER_FEATURE,
                                         kernel::RmsNormWeightMode::ONE_PLUS,
                                         ws_norm_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                         rows, h, h, h, h, eps, stream_),
                  "muse_glimmer: pre_ffn_norm", __FILE__, __LINE__))
                 .ok() ||
            !(st = models::direct_linear(l.mlp_gate_proj, ws_norm_.data<bf16_t>(),
                                         ws_mlp_gate_.data<bf16_t>(), false, rows, h, f,
                                         linear_ws_, stream_))
                 .ok() ||
            !(st = models::direct_linear(l.mlp_up_proj, ws_norm_.data<bf16_t>(),
                                         ws_mlp_up_.data<bf16_t>(), false, rows, h, f, linear_ws_,
                                         stream_))
                 .ok() ||
            !(st = hip_check(kernel::launch_swiglu_bf16(ws_mlp_gate_.data<bf16_t>(), f,
                                                        ws_mlp_up_.data<bf16_t>(), f,
                                                        ws_mlp_prod_.data<bf16_t>(), f, rows, f,
                                                        stream_, false),
                             "muse_glimmer: swiglu", __FILE__, __LINE__))
                 .ok() ||
            !(st = models::direct_linear(l.mlp_down_proj, ws_mlp_prod_.data<bf16_t>(),
                                         ws_proj_.data<bf16_t>(), false, rows, f, h, linear_ws_,
                                         stream_))
                 .ok() ||
            !(st = hip_check(
                  kernel::launch_rmsnorm(ws_proj_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                         l.post_feedforward_layernorm.data(),
                                         kernel::RmsNormDataType::BF16,
                                         kernel::RmsNormWeightLayout::PER_FEATURE,
                                         kernel::RmsNormWeightMode::ONE_PLUS,
                                         ws_norm_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                                         rows, h, h, h, h, post_eps, stream_),
                  "muse_glimmer: post_ffn_norm", __FILE__, __LINE__))
                 .ok() ||
            !(st = hip_check(kernel::launch_residual_add_bf16(ws_ar_.data<bf16_t>(), h,
                                                              ws_norm_.data<bf16_t>(), h,
                                                              ws_x_.data<bf16_t>(), h, rows, h,
                                                              stream_),
                             "muse_glimmer: ffn_residual", __FILE__, __LINE__))
                 .ok()) {
            return st;
        }
    }

    st = hip_check(kernel::launch_output_gather(ws_x_.data<bf16_t>(), h, ws_selected_.data<bf16_t>(),
                                                h, slots_.device_batch_ctx(), num_out, h,
                                                runtime::ValueDType::BF16, stream_),
                   "muse_glimmer: output_gather", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }
    st = hip_check(
        kernel::launch_rmsnorm(ws_selected_.data<bf16_t>(), kernel::RmsNormDataType::BF16,
                               weights_.final_norm.data(), kernel::RmsNormDataType::BF16,
                               kernel::RmsNormWeightLayout::PER_FEATURE,
                               kernel::RmsNormWeightMode::DIRECT, ws_final_norm_.data<bf16_t>(),
                               kernel::RmsNormDataType::BF16, num_out, h, h, h, h, eps, stream_),
        "muse_glimmer: final_norm", __FILE__, __LINE__);
    if (!st.ok()) {
        return st;
    }

    const bool need_scale =
        config_.output_multiplier != 1.0 || config_.final_logit_softcapping > 0.0;
    float* raw_dst = need_scale ? ws_raw_logits_.data<float>() : ws_logits_.data<float>();
    st = models::direct_linear(weights_.lm_head, ws_final_norm_.data<bf16_t>(), raw_dst, true,
                               num_out, h, v, linear_ws_, stream_);
    if (!st.ok()) {
        return st;
    }
    float* final_logits = raw_dst;
    if (need_scale) {
        st = hip_check(kernel::launch_scale_f32(raw_dst, v, ws_logits_.data<float>(), v, num_out,
                                                v, static_cast<float>(config_.output_multiplier),
                                                stream_,
                                                static_cast<float>(config_.final_logit_softcapping)),
                       "muse_glimmer: logits_scale", __FILE__, __LINE__);
        if (!st.ok()) {
            return st;
        }
        final_logits = ws_logits_.data<float>();
    }

    return models::direct_select_tokens(final_logits, num_out,
                                        static_cast<uint32_t>(config_.vocab_size), v, batch,
                                        slots_, linear_ws_, output, stream_);
}

Status MuseGlimmerRunner::commit_or_rollback(const engine::CommitPlan& plan) {
    if (!initialized_ || !kv_pool_) {
        return Status::make_ok();
    }
    return slots_.commit_or_rollback(plan, *kv_pool_);
}

Status register_muse_glimmer_runner(engine::ModelRegistry& registry) {
    if (registry.has_key("muse_glimmer")) {
        return Status::make_ok();
    }
    engine::ModelRegistration reg;
    reg.key = "muse_glimmer";
    reg.model_types = {"muse_glimmer", "muse_glimmer_text"};
    reg.dir_matcher = [](const std::string& dir) {
        auto r = is_muse_glimmer_config(dir);
        return r.ok() && r.value();
    };
    reg.factory = [](const engine::RunnerOpenConfig& cfg)
        -> Result<std::unique_ptr<engine::IModelRunner>> {
        auto r = MuseGlimmerRunner::open(cfg);
        if (!r.ok()) {
            return r.status();
        }
        return std::unique_ptr<engine::IModelRunner>(r.release().release());
    };
    return registry.register_model(std::move(reg));
}

}
