#include <shelf/models/mistral5/backend.h>

#include <shelf/models/backend_factory.h>
#include <shelf/models/mistral5/dsa.h>
#include <shelf/models/mistral5/gdp.h>
#include <shelf/models/mistral5/moe.h>
#include <shelf/models/mistral5/ops.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

namespace shelf::mistral5 {
namespace {

std::uint64_t splitmix64_next(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
}

double uniform01(std::uint64_t& state) noexcept {
    return static_cast<double>(splitmix64_next(state) >> 11u) * (1.0 / 9007199254740992.0);
}

Status hip_check(hipError_t err, const char* what, const char* file, int line) {
    if (err == hipSuccess) return Status::make_ok();
    return Status::hip_error(what, hipGetErrorString(err), file, line);
}

class Mistral5BackendImpl final : public runtime::IInferenceBackend {
public:
    explicit Mistral5BackendImpl(std::unique_ptr<Executor> executor)
        : executor_(std::move(executor)) {}

    ~Mistral5BackendImpl() override {
        (void)shutdown();
    }

    Result<runtime::BackendRequestId> admit(runtime::GenerationRequest&& req) override {
        if (shut_down_ || executor_ == nullptr) {
            return Status::invalid_state("mistral5 backend is shut down", __FILE__, __LINE__);
        }
        if (active_.has_value()) {
            return Status::unsupported(
                "mistral5 Stage 1 backend supports one active request at a time",
                __FILE__, __LINE__);
        }
        const auto& cfg = executor_->config();
        const std::uint32_t max_seq = executor_->residency().ranks[0].state.max_seq_len;
        if (req.prompt_tokens.empty() || req.max_new_tokens == 0u) {
            return Status::invalid_argument(
                "mistral5: empty prompt or zero max_new_tokens", __FILE__, __LINE__);
        }
        if (req.prompt_tokens.size() + req.max_new_tokens > max_seq) {
            return Status::invalid_argument(
                "mistral5: request exceeds max_seq_len", __FILE__, __LINE__);
        }
        for (const std::int32_t tok : req.prompt_tokens) {
            if (tok < 0 || static_cast<std::uint32_t>(tok) >= cfg.vocab_size) {
                return Status::invalid_argument(
                    "mistral5: prompt token out of vocabulary range", __FILE__, __LINE__);
            }
        }
        if (!std::isfinite(req.sampling.temperature) || req.sampling.temperature < 0.0f ||
            !std::isfinite(req.sampling.top_p) || req.sampling.top_p <= 0.0f || req.sampling.top_p > 1.0f ||
            !std::isfinite(req.sampling.min_p) || req.sampling.min_p < 0.0f || req.sampling.min_p > 1.0f) {
            return Status::invalid_argument(
                "mistral5: invalid sampling parameters", __FILE__, __LINE__);
        }

        Status rst = executor_->reset();
        if (!rst.ok()) return rst;

        ActiveRequest st{};
        st.id = next_id_++;
        st.prompt = std::move(req.prompt_tokens);
        st.max_new_tokens = req.max_new_tokens;
        st.sampling = req.sampling;
        st.rng_state = req.sampling.seed == 0u ? 0x243f6a8885a308d3ull : req.sampling.seed;
        active_ = std::move(st);
        return active_->id;
    }

    Status cancel(runtime::BackendRequestId id) override {
        if (active_.has_value() && active_->id == id) {
            active_.reset();
            if (executor_ != nullptr) {
                return executor_->reset();
            }
        }
        return Status::make_ok();
    }

    Result<runtime::StepEvents> step() override {
        if (shut_down_ || executor_ == nullptr) {
            return Status::invalid_state("mistral5 backend is shut down", __FILE__, __LINE__);
        }
        runtime::StepEvents out;
        if (!active_.has_value()) {
            out.idle = true;
            return out;
        }
        auto& req = *active_;
        const std::span<const std::int32_t> step_tokens = req.generated == 0u
            ? std::span<const std::int32_t>(req.prompt.data(), req.prompt.size())
            : std::span<const std::int32_t>(&req.last_token, 1u);

        std::int32_t next_tok = -1;
        const bool is_greedy = (req.sampling.temperature == 0.0f);
        if (is_greedy) {
            auto r = executor_->forward_last_argmax(step_tokens);
            if (!r.ok()) return r.status();
            next_tok = r.value();
        } else {
            auto logits_res = executor_->forward_last_logits(step_tokens);
            if (!logits_res.ok()) return logits_res.status();
            const auto& logits = logits_res.value();
            for (const float v : logits) {
                if (!std::isfinite(v)) {
                    return Status::invalid_state("mistral5: non-finite logits", __FILE__, __LINE__);
                }
            }
            next_tok = sample_logits_cpu(logits, req.sampling, req.rng_state);
        }

        req.last_token = next_tok;
        ++req.generated;

        const bool hit_eos = (next_tok == kMistral5EosTokenId);
        const bool hit_limit = (req.generated >= req.max_new_tokens);
        runtime::StepTokenEvent ev{};
        ev.id = req.id;
        ev.token = next_tok;
        ev.finished = hit_eos || hit_limit;
        if (hit_eos) {
            ev.finish_reason = runtime::FinishReason::Eos;
        } else if (hit_limit) {
            ev.finish_reason = runtime::FinishReason::MaxNewTokens;
        }
        out.events.push_back(std::move(ev));
        if (hit_eos || hit_limit) {
            active_.reset();
            out.idle = true;
        }
        return out;
    }

    runtime::BackendDiagnostics diagnostics() const override {
        runtime::BackendDiagnostics d{};
        d.backend_name = "mistral5";
        d.active_requests = active_.has_value() ? 1u : 0u;
        if (executor_ != nullptr) {
            for (const auto& rr : executor_->residency().ranks) {
                if (rr.arena != nullptr) {
                    d.arena_used_bytes += rr.arena->used();
                    d.arena_capacity_bytes += rr.arena->capacity();
                }
            }
        }
        return d;
    }

    Status shutdown() noexcept override {
        if (shut_down_) return Status::make_ok();
        shut_down_ = true;
        active_.reset();
        if (executor_ != nullptr) {
            const Status st = executor_->shutdown();
            executor_.reset();
            return st;
        }
        return Status::make_ok();
    }

private:
    struct ActiveRequest {
        runtime::BackendRequestId id = 0u;
        std::vector<std::int32_t> prompt;
        std::uint32_t max_new_tokens = 0u;
        std::uint32_t generated = 0u;
        std::int32_t last_token = 0;
        runtime::SamplingConfig sampling{};
        std::uint64_t rng_state = 0u;
    };

    std::unique_ptr<Executor> executor_;
    std::optional<ActiveRequest> active_;
    runtime::BackendRequestId next_id_ = 1u;
    bool shut_down_ = false;
};

}

std::int32_t sample_logits_cpu(
    std::span<const float> logits,
    const runtime::SamplingConfig& sampling,
    std::uint64_t& rng_state) {
    if (logits.empty()) return 0;
    if (sampling.temperature <= 0.0f) {
        auto it = std::max_element(logits.begin(), logits.end());
        return static_cast<std::int32_t>(std::distance(logits.begin(), it));
    }

    const std::size_t n = logits.size();
    const double inv_temp = 1.0 / sampling.temperature;
    float max_val = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0u; i < n; ++i) {
        const float s = logits[i];
        if (s > max_val) max_val = s;
    }

    std::vector<std::pair<float, std::int32_t>> probs;
    probs.reserve(n);
    double sum_exp = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const float p = static_cast<float>(std::exp((static_cast<double>(logits[i]) - max_val) * inv_temp));
        probs.emplace_back(p, static_cast<std::int32_t>(i));
        sum_exp += static_cast<double>(p);
    }
    const float inv_sum = sum_exp > 0.0 ? static_cast<float>(1.0 / sum_exp) : 1.0f;
    for (auto& kv : probs) kv.first *= inv_sum;

    std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::size_t keep = probs.size();
    if (sampling.top_k > 0u && sampling.top_k < keep) {
        keep = sampling.top_k;
    }
    if (sampling.min_p > 0.0f && !probs.empty()) {
        const float threshold = probs[0].first * sampling.min_p;
        std::size_t k_minp = 1u;
        while (k_minp < keep && probs[k_minp].first >= threshold) {
            ++k_minp;
        }
        keep = k_minp;
    }
    if (sampling.top_p < 1.0f && keep > 1u) {
        double cum = 0.0;
        std::size_t k_topp = 0u;
        for (std::size_t i = 0u; i < keep; ++i) {
            cum += static_cast<double>(probs[i].first);
            ++k_topp;
            if (cum >= static_cast<double>(sampling.top_p)) break;
        }
        keep = std::max<std::size_t>(1u, k_topp);
    }

    double keep_sum = 0.0;
    for (std::size_t i = 0u; i < keep; ++i) {
        keep_sum += static_cast<double>(probs[i].first);
    }
    const double target = uniform01(rng_state) * keep_sum;
    double acc = 0.0;
    for (std::size_t i = 0u; i < keep; ++i) {
        acc += static_cast<double>(probs[i].first);
        if (acc >= target) return probs[i].second;
    }
    return probs[keep - 1u].second;
}

Executor::Executor(std::unique_ptr<Residency> residency)
    : residency_(std::move(residency)),
      team_(std::make_unique<TpTeam>(*residency_)) {}

Executor::~Executor() {
    (void)shutdown();
}

Result<std::unique_ptr<Executor>> Executor::create(std::unique_ptr<Residency> residency) {
    if (residency == nullptr || residency->ranks.empty()) {
        return Status::invalid_argument("mistral5: null residency", __FILE__, __LINE__);
    }
    return std::unique_ptr<Executor>(new Executor(std::move(residency)));
}

Status Executor::reset() {
    if (shut_down_ || residency_ == nullptr) {
        return Status::invalid_state("mistral5: executor is shut down", __FILE__, __LINE__);
    }
    return residency_->reset_state();
}

std::uint32_t Executor::seq_len() const noexcept {
    if (residency_ == nullptr || residency_->ranks.empty()) return 0u;
    return residency_->ranks[0].state.seq_len;
}

const Mistral5Config& Executor::config() const noexcept {
    return residency_->config;
}

Status Executor::shutdown() noexcept {
    if (shut_down_) return Status::make_ok();
    shut_down_ = true;
    team_.reset();
    if (residency_ != nullptr) {
        const Status st = residency_->shutdown();
        residency_.reset();
        return st;
    }
    return Status::make_ok();
}

Status Executor::run_rank_chunk(
    std::uint32_t rank, std::uint32_t rows, std::uint32_t base_pos, bool all_logits) {
    const Mistral5Config& cfg = residency_->config;
    RankResidency& rr = residency_->ranks[rank];
    const TpShardPlan& tp = rr.tp;
    RankWorkspace& ws = rr.ws;
    RankStatePool& state = rr.state;
    hipStream_t stream = rr.stream;
    const std::uint32_t D = cfg.dim;
    const std::uint32_t S = cfg.num_streams();

    Status st = hip_check(
        launch_embed_replicate(
            static_cast<const bf16_t*>(rr.weights.tok_embeddings.data),
            ws.token_ids, ws.residual_streams, rows, D, S, stream),
        "mistral5: embed_replicate", __FILE__, __LINE__);
    if (!st.ok()) return st;

    for (const auto& block : rr.weights.blocks) {
        const BlockSpec& spec = block.spec;

        if (spec.ffn == FfnKind::LatentShortcutMoE) {
            st = hip_check(
                launch_wr_read_rms(
                    ws.residual_streams,
                    static_cast<const float*>(block.moe.shortcut_reader_logit.data),
                    static_cast<const bf16_t*>(block.moe.shortcut_pre_norm.data),
                    ws.shortcut_in, rows, D, S, cfg.norm_eps, stream),
                "mistral5: shortcut wr_read_rms", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }

        if (spec.mixer == MixerKind::Gdp) {
            const auto& g = block.gdp;
            const std::uint32_t q_dim = tp.local_gdp_qk_heads * cfg.gdp.qk_head_dim;
            const std::uint32_t k_dim = q_dim * cfg.gdp.num_householder;
            const std::uint32_t o_dim = tp.local_gdp_v_heads * cfg.gdp.v_head_dim;
            const std::uint32_t v_dim = o_dim * cfg.gdp.num_householder;

            st = hip_check(
                launch_wr_read_rms(
                    ws.residual_streams,
                    static_cast<const float*>(g.connection.read_logit.data),
                    static_cast<const bf16_t*>(g.attention_norm.data),
                    ws.mixer_in, rows, D, S, cfg.norm_eps, stream),
                "mistral5: gdp wr_read_rms", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(g.wq.data), ws.mixer_in, ws.gdp_q, false, rows, q_dim, D, stream), "mistral5: gdp wq", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(g.wk.data), ws.mixer_in, ws.gdp_k, false, rows, k_dim, D, stream), "mistral5: gdp wk", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(g.wv.data), ws.mixer_in, ws.gdp_v, false, rows, v_dim, D, stream), "mistral5: gdp wv", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(g.wo_gate.data), ws.mixer_in, ws.gdp_gate, false, rows, o_dim, D, stream), "mistral5: gdp wo_gate", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(g.w_decay.data), ws.mixer_in, ws.gdp_decay_logits, false, rows, tp.local_gdp_v_heads, D, stream), "mistral5: gdp w_decay", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(g.w_beta.data), ws.mixer_in, ws.gdp_beta_logits, false, rows, tp.local_gdp_v_heads * cfg.gdp.num_householder, D, stream), "mistral5: gdp w_beta", __FILE__, __LINE__);
            if (!st.ok()) return st;

            const std::size_t gi = static_cast<std::size_t>(spec.gdp_state_index);
            st = hip_check(launch_gdp_conv1d_silu(ws.gdp_q, static_cast<const bf16_t*>(g.q_conv1d.data), state.gdp_q_conv_states[gi], ws.gdp_q_conv, rows, q_dim, cfg.gdp.conv_kernel_size, stream), "mistral5: gdp q_conv", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_gdp_conv1d_silu(ws.gdp_k, static_cast<const bf16_t*>(g.k_conv1d.data), state.gdp_k_conv_states[gi], ws.gdp_k_conv, rows, k_dim, cfg.gdp.conv_kernel_size, stream), "mistral5: gdp k_conv", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_gdp_conv1d_silu(ws.gdp_v, static_cast<const bf16_t*>(g.v_conv1d.data), state.gdp_v_conv_states[gi], ws.gdp_v_conv, rows, v_dim, cfg.gdp.conv_kernel_size, stream), "mistral5: gdp v_conv", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(
                launch_gdp_gates(
                    ws.gdp_decay_logits, ws.gdp_beta_logits,
                    static_cast<const float*>(g.a_log.data),
                    static_cast<const float*>(g.dt_bias.data),
                    ws.gdp_log_decay, ws.gdp_beta,
                    rows, tp.local_gdp_v_heads, cfg.gdp.num_householder,
                    cfg.gdp.decay_lower_bound.has_value(),
                    cfg.gdp.decay_lower_bound.value_or(0.0f),
                    stream),
                "mistral5: gdp gates", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(
                launch_gdp_recurrence(
                    ws.gdp_q_conv, ws.gdp_k_conv, ws.gdp_v_conv,
                    ws.gdp_log_decay, ws.gdp_beta,
                    state.gdp_ssm_states[gi], ws.gdp_rec_out,
                    rows, tp.local_gdp_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                    cfg.gdp.num_householder, stream),
                "mistral5: gdp recurrence", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(
                launch_gdp_mamba2_gated_rmsnorm(
                    ws.gdp_rec_out, ws.gdp_gate,
                    static_cast<const bf16_t*>(g.o_norm.data),
                    ws.gdp_norm_out, rows, tp.local_gdp_v_heads, cfg.gdp.v_head_dim,
                    cfg.norm_eps, stream),
                "mistral5: gdp o_norm", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(
                launch_bf16_linear(
                    static_cast<const bf16_t*>(g.wo.data), ws.gdp_norm_out,
                    ws.mixer_out, false, rows, D, o_dim, stream),
                "mistral5: gdp wo", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = team_->all_reduce_bf16(rank, ws.mixer_out, static_cast<std::uint64_t>(rows) * D);
            if (!st.ok()) return st;

            st = hip_check(
                launch_wr_write(
                    ws.residual_streams, ws.mixer_out, nullptr,
                    static_cast<const float*>(g.connection.write_logit.data),
                    static_cast<const float*>(g.connection.retention_logit.data),
                    cfg.wide_residual.max_forget, rows, D, S, stream),
                "mistral5: gdp wr_write", __FILE__, __LINE__);
            if (!st.ok()) return st;
        } else if (spec.mixer == MixerKind::SparseMqa) {
            const auto& a = block.attn;
            const std::uint32_t q_dim = tp.local_attn_heads * cfg.head_dim;
            const std::uint32_t kv_dim = tp.local_attn_kv_heads * cfg.head_dim;
            const std::size_t ai = static_cast<std::size_t>(spec.attn_state_index);

            st = hip_check(
                launch_wr_read_rms(
                    ws.residual_streams,
                    static_cast<const float*>(a.connection.read_logit.data),
                    static_cast<const bf16_t*>(a.attention_norm.data),
                    ws.mixer_in, rows, D, S, cfg.norm_eps, stream),
                "mistral5: attn wr_read_rms", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(a.wq.data), ws.mixer_in, ws.attn_q, false, rows, q_dim, D, stream), "mistral5: attn wq", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(a.wk.data), ws.mixer_in, ws.attn_k, false, rows, kv_dim, D, stream), "mistral5: attn wk", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(a.wv.data), ws.mixer_in, ws.attn_v, false, rows, kv_dim, D, stream), "mistral5: attn wv", __FILE__, __LINE__);
            if (!st.ok()) return st;

            if (state.fp8_kv_cache) {
                st = hip_check(launch_kv_write_fp8(ws.attn_k, ws.attn_v, state.mqa_kv_fp8[ai], base_pos, rows, tp.local_attn_kv_heads, stream), "mistral5: kv_write_fp8", __FILE__, __LINE__);
            } else {
                st = hip_check(launch_kv_write_bf16(ws.attn_k, ws.attn_v, state.mqa_k_bf16[ai], state.mqa_v_bf16[ai], base_pos, rows, tp.local_attn_kv_heads, cfg.head_dim, stream), "mistral5: kv_write_bf16", __FILE__, __LINE__);
            }
            if (!st.ok()) return st;

            const std::uint32_t topk = std::min(cfg.dsa.topk, state.max_seq_len);
            if (a.has_indexer) {
                const auto& idx = a.indexer;
                st = hip_check(
                    launch_layernorm_bf16(
                        ws.mixer_in,
                        static_cast<const bf16_t*>(idx.q_input_norm_weight.data),
                        static_cast<const bf16_t*>(idx.q_input_norm_bias.data),
                        ws.dsa_q_normed, rows, D, cfg.dsa.norm_eps, stream),
                    "mistral5: dsa q_input_norm", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(idx.wq_b.data), ws.dsa_q_normed, ws.dsa_q, false, rows, cfg.dsa.n_heads * cfg.dsa.head_dim, D, stream), "mistral5: dsa wq_b", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(idx.wk.data), ws.mixer_in, ws.dsa_k, false, rows, cfg.dsa.head_dim, D, stream), "mistral5: dsa wk", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    launch_layernorm_bf16(
                        ws.dsa_k,
                        static_cast<const bf16_t*>(idx.k_norm_weight.data),
                        static_cast<const bf16_t*>(idx.k_norm_bias.data),
                        ws.dsa_k_normed, rows, cfg.dsa.head_dim, cfg.dsa.norm_eps, stream),
                    "mistral5: dsa k_norm", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(idx.weights_proj.data), ws.mixer_in, ws.dsa_weights, false, rows, cfg.dsa.n_heads, D, stream), "mistral5: dsa weights_proj", __FILE__, __LINE__);
                if (!st.ok()) return st;

                if (state.fp8_indexer) {
                    st = hip_check(launch_dsa_k_write_fp8(ws.dsa_k_normed, state.dsa_k_fp8[ai], state.dsa_k_fp8_scales[ai], base_pos, rows, cfg.dsa.head_dim, stream), "mistral5: dsa_k_write_fp8", __FILE__, __LINE__);
                } else {
                    st = hip_check(launch_dsa_k_write_bf16(ws.dsa_k_normed, state.dsa_k_bf16[ai], base_pos, rows, cfg.dsa.head_dim, stream), "mistral5: dsa_k_write_bf16", __FILE__, __LINE__);
                }
                if (!st.ok()) return st;

                st = hip_check(
                    launch_dsa_scores(
                        ws.dsa_q, ws.dsa_weights,
                        state.fp8_indexer ? state.dsa_k_fp8[ai] : nullptr,
                        state.fp8_indexer ? state.dsa_k_fp8_scales[ai] : nullptr,
                        state.fp8_indexer ? nullptr : state.dsa_k_bf16[ai],
                        state.fp8_indexer,
                        ws.dsa_scores, base_pos, rows, base_pos + rows,
                        state.max_seq_len, cfg.dsa.n_heads, cfg.dsa.head_dim, stream),
                    "mistral5: dsa_scores", __FILE__, __LINE__);
                if (!st.ok()) return st;

                st = hip_check(
                    launch_dsa_topk(
                        ws.dsa_scores, ws.dsa_topk_indices, ws.dsa_topk_counts,
                        base_pos, rows, state.max_seq_len, topk, stream),
                    "mistral5: dsa_topk", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }

            st = hip_check(
                launch_sparse_mqa_attention(
                    ws.attn_q,
                    state.fp8_kv_cache ? state.mqa_kv_fp8[ai] : nullptr,
                    state.fp8_kv_cache ? nullptr : state.mqa_k_bf16[ai],
                    state.fp8_kv_cache ? nullptr : state.mqa_v_bf16[ai],
                    state.fp8_kv_cache,
                    a.has_indexer ? ws.dsa_topk_indices : nullptr,
                    a.has_indexer ? ws.dsa_topk_counts : nullptr,
                    a.has_indexer,
                    ws.attn_out, base_pos, rows, topk,
                    tp.local_attn_heads, tp.local_attn_kv_heads, cfg.head_dim, stream),
                "mistral5: sparse_mqa_attention", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(a.wo.data), ws.attn_out, ws.mixer_out, false, rows, D, q_dim, stream), "mistral5: attn wo", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = team_->all_reduce_bf16(rank, ws.mixer_out, static_cast<std::uint64_t>(rows) * D);
            if (!st.ok()) return st;

            st = hip_check(
                launch_wr_write(
                    ws.residual_streams, ws.mixer_out, nullptr,
                    static_cast<const float*>(a.connection.write_logit.data),
                    static_cast<const float*>(a.connection.retention_logit.data),
                    cfg.wide_residual.max_forget, rows, D, S, stream),
                "mistral5: attn wr_write", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }

        if (spec.ffn == FfnKind::Dense) {
            const auto& f = block.dense_ffn;
            st = hip_check(
                launch_wr_read_rms(
                    ws.residual_streams,
                    static_cast<const float*>(f.connection.read_logit.data),
                    static_cast<const bf16_t*>(f.ffn_norm.data),
                    ws.ffn_in, rows, D, S, cfg.norm_eps, stream),
                "mistral5: dense wr_read_rms", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(f.w1.data), ws.ffn_in, ws.dense_mid, false, rows, tp.local_dense_hidden, D, stream), "mistral5: dense w1", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_clamped_relu2_bf16(ws.dense_mid, ws.dense_mid, static_cast<std::uint64_t>(rows) * tp.local_dense_hidden, cfg.squared_relu_tanh_clamp_scale, stream), "mistral5: dense act", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(f.w2.data), ws.dense_mid, ws.ffn_out, false, rows, D, tp.local_dense_hidden, stream), "mistral5: dense w2", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = team_->all_reduce_bf16(rank, ws.ffn_out, static_cast<std::uint64_t>(rows) * D);
            if (!st.ok()) return st;

            st = hip_check(
                launch_wr_write(
                    ws.residual_streams, ws.ffn_out, nullptr,
                    static_cast<const float*>(f.connection.write_logit.data),
                    static_cast<const float*>(f.connection.retention_logit.data),
                    cfg.wide_residual.max_forget, rows, D, S, stream),
                "mistral5: dense wr_write", __FILE__, __LINE__);
            if (!st.ok()) return st;
        } else if (spec.ffn == FfnKind::LatentMoE || spec.ffn == FfnKind::LatentShortcutMoE) {
            const auto& m = block.moe;
            const std::uint32_t LD = cfg.moe.expert_latent_dim;
            st = hip_check(
                launch_wr_read_rms(
                    ws.residual_streams,
                    static_cast<const float*>(m.connection.read_logit.data),
                    static_cast<const bf16_t*>(m.ffn_norm.data),
                    ws.ffn_in, rows, D, S, cfg.norm_eps, stream),
                "mistral5: moe wr_read_rms", __FILE__, __LINE__);
            if (!st.ok()) return st;

            const bf16_t* router_in = m.has_shortcut ? ws.shortcut_in : ws.ffn_in;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(m.gate.data), router_in, ws.router_logits, true, rows, cfg.moe.num_experts, D, stream), "mistral5: moe gate", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(
                launch_router_sigmoid_topk(
                    ws.router_logits,
                    cfg.moe.use_load_balancing_bias ? static_cast<const float*>(m.router_biases.data) : nullptr,
                    ws.topk_ids, ws.topk_weights, rows,
                    cfg.moe.num_experts, cfg.moe.num_experts_per_tok,
                    cfg.moe.routed_scale, cfg.moe.router_bias_space, stream),
                "mistral5: moe router", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(m.down_proj.data), router_in, ws.latent_in, false, rows, LD, D, stream), "mistral5: moe down_proj", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(
                launch_moe_routed_mxfp4_forward(
                    m.routed.w1_mxfp4, m.routed.w2_mxfp4,
                    ws.latent_in, ws.topk_ids, ws.topk_weights,
                    ws.latent_acc, ws, rows,
                    cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                    cfg.squared_relu_tanh_clamp_scale, stream),
                "mistral5: moe routed mxfp4", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = team_->all_reduce_bf16(rank, ws.latent_acc, static_cast<std::uint64_t>(rows) * LD);
            if (!st.ok()) return st;

            const bf16_t* up_in = ws.latent_acc;
            if (cfg.moe.expert_latent_rms_norm) {
                st = hip_check(
                    launch_rmsnorm_bf16(
                        ws.latent_acc, static_cast<const bf16_t*>(m.latent_norm.data),
                        ws.latent_normed, rows, LD, cfg.norm_eps, stream),
                    "mistral5: moe latent_norm", __FILE__, __LINE__);
                if (!st.ok()) return st;
                up_in = ws.latent_normed;
            }
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(m.up_proj.data), up_in, ws.routed_out, false, rows, D, LD, stream), "mistral5: moe up_proj", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(m.shared_w1.data), ws.ffn_in, ws.shared_mid, false, rows, tp.local_shared_hidden, D, stream), "mistral5: shared w1", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_clamped_relu2_bf16(ws.shared_mid, ws.shared_mid, static_cast<std::uint64_t>(rows) * tp.local_shared_hidden, cfg.squared_relu_tanh_clamp_scale, stream), "mistral5: shared act", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_bf16_linear(static_cast<const bf16_t*>(m.shared_w2.data), ws.shared_mid, ws.shared_out, false, rows, D, tp.local_shared_hidden, stream), "mistral5: shared w2", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = team_->all_reduce_bf16(rank, ws.shared_out, static_cast<std::uint64_t>(rows) * D);
            if (!st.ok()) return st;

            st = hip_check(
                launch_wr_write(
                    ws.residual_streams, ws.shared_out, ws.routed_out,
                    static_cast<const float*>(m.connection.write_logit.data),
                    static_cast<const float*>(m.connection.retention_logit.data),
                    cfg.wide_residual.max_forget, rows, D, S, stream),
                "mistral5: moe wr_write", __FILE__, __LINE__);
            if (!st.ok()) return st;
        }
    }

    st = hip_check(
        launch_wr_read_rms(
            ws.residual_streams,
            static_cast<const float*>(rr.weights.wide_readout_logit.data),
            static_cast<const bf16_t*>(rr.weights.final_norm.data),
            ws.final_hidden, rows, D, S, cfg.norm_eps, stream),
        "mistral5: final readout", __FILE__, __LINE__);
    if (!st.ok()) return st;

    const bf16_t* lm_in = all_logits
        ? ws.final_hidden
        : (ws.final_hidden + static_cast<std::size_t>(rows - 1u) * D);
    const std::uint32_t lm_rows = all_logits ? rows : 1u;
    st = hip_check(
        launch_bf16_linear(
            static_cast<const bf16_t*>(rr.weights.output_weight.data),
            lm_in, ws.logits_f32, true, lm_rows, tp.local_vocab_size, D, stream),
        "mistral5: lm_head", __FILE__, __LINE__);
    if (!st.ok()) return st;

    rr.state.seq_len = base_pos + rows;
    return Status::make_ok();
}

Status Executor::forward_chunk(std::span<const std::int32_t> chunk, bool all_logits) {
    const std::uint32_t rows = static_cast<std::uint32_t>(chunk.size());
    const std::uint32_t base_pos = residency_->ranks[0].state.seq_len;
    return team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        Status st = hip_check(
            hipMemcpyAsync(rr.ws.token_ids, chunk.data(), rows * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, rr.stream),
            "mistral5: H2D token_ids", __FILE__, __LINE__);
        if (!st.ok()) return st;
        return run_rank_chunk(rank, rows, base_pos, all_logits);
    });
}

Status Executor::validate_tokens(std::span<const std::int32_t> tokens) const {
    if (shut_down_ || residency_ == nullptr) {
        return Status::invalid_state("mistral5: executor is shut down", __FILE__, __LINE__);
    }
    if (tokens.empty()) {
        return Status::invalid_argument("mistral5: empty token span", __FILE__, __LINE__);
    }
    for (const auto id : tokens) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= residency_->config.vocab_size) {
            return Status::invalid_argument("mistral5: token outside vocabulary", __FILE__, __LINE__);
        }
    }
    const std::uint32_t max_seq = residency_->ranks[0].state.max_seq_len;
    if (tokens.size() > max_seq - seq_len()) {
        return Status::invalid_argument("mistral5: sequence exceeds max_seq_len", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<std::vector<float>> Executor::forward_all_logits(std::span<const std::int32_t> tokens) {
    const Status valid = validate_tokens(tokens);
    if (!valid.ok()) return valid;
    const std::uint32_t max_rows = residency_->ranks[0].ws.max_batch_rows;
    const std::size_t vocab = residency_->config.vocab_size;
    std::vector<float> all_logits(tokens.size() * vocab, 0.0f);
    std::vector<std::vector<float>> staging(residency_->tp_size);
    for (const auto& rr : residency_->ranks) {
        staging[rr.tp_rank].resize(std::min<std::size_t>(tokens.size(), max_rows) * rr.tp.local_vocab_size);
    }
    std::size_t off = 0u;
    while (off < tokens.size()) {
        const std::size_t n = std::min<std::size_t>(max_rows, tokens.size() - off);
        Status st = forward_chunk(tokens.subspan(off, n), true);
        if (!st.ok()) return st;

        Status gather_st = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            const std::size_t local_v = rr.tp.local_vocab_size;
            auto& tmp = staging[rank];
            const hipError_t cpy = hipMemcpyAsync(
                tmp.data(), rr.ws.logits_f32, n * local_v * sizeof(float),
                hipMemcpyDeviceToHost, rr.stream);
            if (cpy != hipSuccess) {
                return Status::hip_error("mistral5: D2H all logits failed",
                                         hipGetErrorString(cpy), __FILE__, __LINE__);
            }
            const Status sync_st = hip_check(
                hipStreamSynchronize(rr.stream), "mistral5: all logits sync", __FILE__, __LINE__);
            if (!sync_st.ok()) return sync_st;
            for (std::size_t r = 0u; r < n; ++r) {
                std::copy_n(
                    tmp.data() + r * local_v, local_v,
                    all_logits.data() + (off + r) * vocab + rr.tp.vocab_offset);
            }
            return Status::make_ok();
        });
        if (!gather_st.ok()) return gather_st;
        off += n;
    }
    return all_logits;
}

Result<std::vector<float>> Executor::forward_last_logits(std::span<const std::int32_t> tokens) {
    const Status valid = validate_tokens(tokens);
    if (!valid.ok()) return valid;
    const std::uint32_t max_rows = residency_->ranks[0].ws.max_batch_rows;
    std::size_t off = 0u;
    while (off < tokens.size()) {
        const std::size_t n = std::min<std::size_t>(max_rows, tokens.size() - off);
        Status st = forward_chunk(tokens.subspan(off, n));
        if (!st.ok()) return st;
        off += n;
    }

    std::vector<float> full_logits(residency_->config.vocab_size, 0.0f);
    Status gather_st = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        const hipError_t cpy = hipMemcpyAsync(
            full_logits.data() + rr.tp.vocab_offset,
            rr.ws.logits_f32,
            rr.tp.local_vocab_size * sizeof(float),
            hipMemcpyDeviceToHost, rr.stream);
        if (cpy != hipSuccess) {
            return Status::hip_error("mistral5: D2H logits failed", hipGetErrorString(cpy), __FILE__, __LINE__);
        }
        return hip_check(hipStreamSynchronize(rr.stream), "mistral5: logits sync", __FILE__, __LINE__);
    });
    if (!gather_st.ok()) return gather_st;
    return full_logits;
}

Result<std::int32_t> Executor::forward_last_argmax(std::span<const std::int32_t> tokens) {
    const Status valid = validate_tokens(tokens);
    if (!valid.ok()) return valid;
    const std::uint32_t max_rows = residency_->ranks[0].ws.max_batch_rows;
    std::size_t off = 0u;
    while (off < tokens.size()) {
        const std::size_t n = std::min<std::size_t>(max_rows, tokens.size() - off);
        Status st = forward_chunk(tokens.subspan(off, n));
        if (!st.ok()) return st;
        off += n;
    }

    std::int32_t global_id = 0;
    Status st = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        Status s = hip_check(
            launch_argmax_f32(
                rr.ws.logits_f32, rr.ws.tp_argmax_vals, rr.ws.tp_argmax_ids,
                1u, rr.tp.local_vocab_size, rr.tp.vocab_offset, rr.stream),
            "mistral5: argmax", __FILE__, __LINE__);
        if (!s.ok()) return s;
        float val = 0.0f;
        std::int32_t id = 0;
        s = hip_check(hipMemcpyAsync(&val, rr.ws.tp_argmax_vals, sizeof(float), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H argmax val", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check(hipMemcpyAsync(&id, rr.ws.tp_argmax_ids, sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H argmax id", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check(hipStreamSynchronize(rr.stream), "mistral5: argmax sync", __FILE__, __LINE__);
        if (!s.ok()) return s;
        std::int32_t out_id = 0;
        s = team_->all_reduce_argmax(rank, val, id, out_id);
        if (!s.ok()) return s;
        if (rank == 0u) global_id = out_id;
        return Status::make_ok();
    });
    if (!st.ok()) return st;
    return global_id;
}

Result<std::unique_ptr<runtime::IInferenceBackend>> create_mistral5_backend(
    const std::string& model_dir,
    const BackendConfig& config) {
    ResidencyOptions ropts{};
    ropts.devices = config.devices;
    ropts.max_seq_len = config.max_seq_len;
    ropts.max_batch_rows = config.max_batch_rows;
    ropts.arena_bytes_per_rank = config.arena_bytes_per_rank;
    ropts.force_bf16_kv = config.force_bf16_kv;
    ropts.validate_qscales = config.validate_qscales;

    auto res = Residency::load(model_dir, ropts);
    if (!res.ok()) return res.status();
    auto exec = Executor::create(res.release());
    if (!exec.ok()) return exec.status();
    return std::unique_ptr<runtime::IInferenceBackend>(
        std::make_unique<Mistral5BackendImpl>(exec.release()));
}

}

namespace shelf::models {

Result<std::unique_ptr<runtime::IInferenceBackend>> create_mistral5_backend(
    const std::string& model_dir,
    const std::vector<int>& devices,
    std::uint32_t max_seq_len,
    std::size_t arena_bytes_per_rank,
    bool force_bf16_kv) {
    shelf::mistral5::BackendConfig cfg{};
    cfg.devices = devices;
    cfg.max_seq_len = max_seq_len;
    cfg.arena_bytes_per_rank = arena_bytes_per_rank;
    cfg.force_bf16_kv = force_bf16_kv;
    return shelf::mistral5::create_mistral5_backend(model_dir, cfg);
}

}
