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
      team_(std::make_unique<TpTeam>(*residency_)),
      graph_cache_(std::make_unique<Mistral5GraphCache>()) {}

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
    Status first_err = Status::make_ok();
    if (graph_cache_ != nullptr) {
        const Status gst = graph_cache_->invalidate_and_destroy();
        if (!gst.ok() && first_err.ok()) first_err = gst;
        graph_cache_.reset();
    }
    team_.reset();
    if (residency_ != nullptr) {
        const Status st = residency_->shutdown();
        if (!st.ok() && first_err.ok()) first_err = st;
        residency_.reset();
    }
    return first_err;
}

Status Executor::run_rank_chunk(
    std::uint32_t rank,
    std::uint32_t rows,
    std::uint32_t base_pos,
    bool all_logits,
    bool include_argmax,
    bool capturing,
    const Mistral5StepDescriptor* step_desc,
    bool dcp_sparse_topk) {
    const Mistral5Config& cfg = residency_->config;
    RankResidency& rr = residency_->ranks[rank];
    const TpShardPlan& tp = rr.tp;
    RankWorkspace& ws = rr.ws;
    RankStatePool& state = rr.state;
    hipStream_t stream = rr.stream;
    const std::uint32_t D = cfg.dim;
    const std::uint32_t S = cfg.num_streams();
    team_->reset_p2p_cursors(rank);

    const std::int32_t* tok_ptr = (step_desc != nullptr) ? step_desc->token_ids : ws.token_ids;
    Status st = Status::make_ok();
    if (rr.weights.tok_embeddings.format == MatrixStorageFormat::Int8W32) {
        st = hip_check(
            launch_embed_int8_w32_replicate(
                rr.weights.tok_embeddings.int8_codes,
                rr.weights.tok_embeddings.int8_scales,
                tok_ptr, ws.residual_streams, rows, D, S, stream),
            "mistral5: embed_int8_w32_replicate", __FILE__, __LINE__);
    } else {
        st = hip_check(
            launch_embed_replicate(
                static_cast<const bf16_t*>(rr.weights.tok_embeddings.data),
                tok_ptr, ws.residual_streams, rows, D, S, stream),
            "mistral5: embed_replicate", __FILE__, __LINE__);
    }
    if (!st.ok()) return st;

    const auto& blocks = rr.weights.blocks;
    auto launch_wr_transition = [&](
        std::size_t next_bi,
        const bf16_t* update,
        const bf16_t* extra_update,
        const float* write_logit,
        const float* retention_logit,
        const char* label) -> Status {
        if (next_bi < blocks.size()) {
            const auto& nb = blocks[next_bi];
            const auto& nspec = nb.spec;
            const float* r1_logit = nullptr;
            const bf16_t* r1_norm = nullptr;
            bf16_t* r1_out = nullptr;
            const float* r2_logit = nullptr;
            const bf16_t* r2_norm = nullptr;
            bf16_t* r2_out = nullptr;
            if (nspec.mixer == MixerKind::Gdp) {
                r1_logit = static_cast<const float*>(nb.gdp.connection.read_logit.data);
                r1_norm = static_cast<const bf16_t*>(nb.gdp.attention_norm.data);
                r1_out = ws.mixer_in;
                if (nspec.ffn == FfnKind::LatentShortcutMoE) {
                    r2_logit = static_cast<const float*>(nb.moe.shortcut_reader_logit.data);
                    r2_norm = static_cast<const bf16_t*>(nb.moe.shortcut_pre_norm.data);
                    r2_out = ws.shortcut_in;
                }
            } else if (nspec.mixer == MixerKind::SparseMqa) {
                r1_logit = static_cast<const float*>(nb.attn.connection.read_logit.data);
                r1_norm = static_cast<const bf16_t*>(nb.attn.attention_norm.data);
                r1_out = ws.mixer_in;
                if (nspec.ffn == FfnKind::LatentShortcutMoE) {
                    r2_logit = static_cast<const float*>(nb.moe.shortcut_reader_logit.data);
                    r2_norm = static_cast<const bf16_t*>(nb.moe.shortcut_pre_norm.data);
                    r2_out = ws.shortcut_in;
                }
            } else if (nspec.ffn == FfnKind::Dense) {
                r1_logit = static_cast<const float*>(nb.dense_ffn.connection.read_logit.data);
                r1_norm = static_cast<const bf16_t*>(nb.dense_ffn.ffn_norm.data);
                r1_out = ws.ffn_in;
            } else if (nspec.ffn == FfnKind::LatentMoE || nspec.ffn == FfnKind::LatentShortcutMoE) {
                r1_logit = static_cast<const float*>(nb.moe.connection.read_logit.data);
                r1_norm = static_cast<const bf16_t*>(nb.moe.ffn_norm.data);
                r1_out = ws.ffn_in;
                if (nspec.ffn == FfnKind::LatentShortcutMoE) {
                    r2_logit = static_cast<const float*>(nb.moe.shortcut_reader_logit.data);
                    r2_norm = static_cast<const bf16_t*>(nb.moe.shortcut_pre_norm.data);
                    r2_out = ws.shortcut_in;
                }
            }
            return hip_check(
                launch_wr_write_fused_read_rms(
                    ws.residual_streams, update, extra_update, write_logit, retention_logit,
                    cfg.wide_residual.max_forget,
                    r1_logit, r1_norm, r1_out,
                    r2_logit, r2_norm, r2_out,
                    rows, D, S, cfg.norm_eps, stream),
                label, __FILE__, __LINE__);
        }
        return hip_check(
            launch_wr_write_fused_read_rms(
                ws.residual_streams, update, extra_update, write_logit, retention_logit,
                cfg.wide_residual.max_forget,
                static_cast<const float*>(rr.weights.wide_readout_logit.data),
                static_cast<const bf16_t*>(rr.weights.final_norm.data),
                ws.final_hidden,
                nullptr, nullptr, nullptr,
                rows, D, S, cfg.norm_eps, stream),
            label, __FILE__, __LINE__);
    };

    // S3-A1: Fused initial read (+ shortcut read if block 0 has Shortcut MoE) before block 0.
    st = launch_wr_transition(0u, nullptr, nullptr, nullptr, nullptr, "mistral5: initial wr_read_rms");
    if (!st.ok()) return st;

    for (std::size_t bi = 0u; bi < blocks.size(); ++bi) {
        const auto& block = blocks[bi];
        const BlockSpec& spec = block.spec;

        if (spec.mixer == MixerKind::Gdp) {
            const auto& g = block.gdp;
            const std::uint32_t q_dim = tp.local_gdp_qk_heads * cfg.gdp.qk_head_dim;
            const std::uint32_t k_dim = q_dim * cfg.gdp.num_householder;
            const std::uint32_t o_dim = tp.local_gdp_v_heads * cfg.gdp.v_head_dim;
            const std::uint32_t v_dim = o_dim * cfg.gdp.num_householder;

            st = hip_check(launch_linear_matrix(g.wq, ws.mixer_in, ws.gdp_q, false, rows, ws, stream), "mistral5: gdp wq", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(g.wk, ws.mixer_in, ws.gdp_k, false, rows, ws, stream), "mistral5: gdp wk", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(g.wv, ws.mixer_in, ws.gdp_v, false, rows, ws, stream), "mistral5: gdp wv", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(g.wo_gate, ws.mixer_in, ws.gdp_gate, false, rows, ws, stream), "mistral5: gdp wo_gate", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(g.w_decay, ws.mixer_in, ws.gdp_decay_logits, false, rows, ws, stream), "mistral5: gdp w_decay", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(g.w_beta, ws.mixer_in, ws.gdp_beta_logits, false, rows, ws, stream), "mistral5: gdp w_beta", __FILE__, __LINE__);
            if (!st.ok()) return st;

            const std::size_t gi = static_cast<std::size_t>(spec.gdp_state_index);
            st = hip_check(launch_gdp_conv1d_silu(ws.gdp_q, static_cast<const bf16_t*>(g.q_conv1d.data), state.gdp_q_conv_states[gi], ws.gdp_q_conv, rows, q_dim, cfg.gdp.conv_kernel_size, stream), "mistral5: gdp q_conv", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_gdp_conv1d_silu(ws.gdp_k, static_cast<const bf16_t*>(g.k_conv1d.data), state.gdp_k_conv_states[gi], ws.gdp_k_conv, rows, k_dim, cfg.gdp.conv_kernel_size, stream), "mistral5: gdp k_conv", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_gdp_conv1d_silu(ws.gdp_v, static_cast<const bf16_t*>(g.v_conv1d.data), state.gdp_v_conv_states[gi], ws.gdp_v_conv, rows, v_dim, cfg.gdp.conv_kernel_size, stream), "mistral5: gdp v_conv", __FILE__, __LINE__);
            if (!st.ok()) return st;

            const bool use_fused_decode =
                (rows <= 16u) && (cfg.gdp.num_householder == 3u) &&
                (cfg.gdp.qk_head_dim == 128u) && ((cfg.gdp.v_head_dim % 8u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(state.gdp_ssm_states[gi]) % 16u) == 0u);
            if (use_fused_decode) {
                st = hip_check(
                    launch_gdp_decode_fused_gates(
                        ws.gdp_q_conv, ws.gdp_k_conv, ws.gdp_v_conv,
                        ws.gdp_decay_logits, ws.gdp_beta_logits,
                        static_cast<const float*>(g.a_log.data),
                        static_cast<const float*>(g.dt_bias.data),
                        state.gdp_ssm_states[gi], ws.gdp_rec_out,
                        rows, tp.local_gdp_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim,
                        cfg.gdp.num_householder,
                        cfg.gdp.decay_lower_bound.has_value(),
                        cfg.gdp.decay_lower_bound.value_or(0.0f),
                        stream),
                    "mistral5: gdp fused decode", __FILE__, __LINE__);
                if (!st.ok()) return st;
            } else {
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
                        cfg.gdp.num_householder, stream,
                        ws.gdp_wy_workspace, ws.gdp_wy_workspace_floats),
                    "mistral5: gdp recurrence", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }

            st = hip_check(
                launch_gdp_mamba2_gated_rmsnorm(
                    ws.gdp_rec_out, ws.gdp_gate,
                    static_cast<const bf16_t*>(g.o_norm.data),
                    ws.gdp_norm_out, rows, tp.local_gdp_v_heads, cfg.gdp.v_head_dim,
                    cfg.norm_eps, stream),
                "mistral5: gdp o_norm", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = hip_check(
                launch_linear_matrix(g.wo, ws.gdp_norm_out, ws.mixer_out, false, rows, ws, stream),
                "mistral5: gdp wo", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = team_->all_reduce_bf16(rank, ws.mixer_out, static_cast<std::uint64_t>(rows) * D);
            if (!st.ok()) return st;

            if (spec.ffn == FfnKind::Dense) {
                st = hip_check(
                    launch_wr_write_fused_read_rms(
                        ws.residual_streams, ws.mixer_out, nullptr,
                        static_cast<const float*>(g.connection.write_logit.data),
                        static_cast<const float*>(g.connection.retention_logit.data),
                        cfg.wide_residual.max_forget,
                        static_cast<const float*>(block.dense_ffn.connection.read_logit.data),
                        static_cast<const bf16_t*>(block.dense_ffn.ffn_norm.data),
                        ws.ffn_in,
                        nullptr, nullptr, nullptr,
                        rows, D, S, cfg.norm_eps, stream),
                    "mistral5: gdp wr_write+dense_read", __FILE__, __LINE__);
            } else if (spec.ffn == FfnKind::LatentMoE || spec.ffn == FfnKind::LatentShortcutMoE) {
                st = hip_check(
                    launch_wr_write_fused_read_rms(
                        ws.residual_streams, ws.mixer_out, nullptr,
                        static_cast<const float*>(g.connection.write_logit.data),
                        static_cast<const float*>(g.connection.retention_logit.data),
                        cfg.wide_residual.max_forget,
                        static_cast<const float*>(block.moe.connection.read_logit.data),
                        static_cast<const bf16_t*>(block.moe.ffn_norm.data),
                        ws.ffn_in,
                        nullptr, nullptr, nullptr,
                        rows, D, S, cfg.norm_eps, stream),
                    "mistral5: gdp wr_write+moe_read", __FILE__, __LINE__);
            } else {
                st = launch_wr_transition(
                    bi + 1u, ws.mixer_out, nullptr,
                    static_cast<const float*>(g.connection.write_logit.data),
                    static_cast<const float*>(g.connection.retention_logit.data),
                    "mistral5: gdp wr_write+next_read");
            }
            if (!st.ok()) return st;
        } else if (spec.mixer == MixerKind::SparseMqa) {
            const auto& a = block.attn;
            const std::size_t ai = static_cast<std::size_t>(spec.attn_state_index);
            const std::uint32_t dcp_rank = state.dcp.dcp_rank;
            const std::uint32_t dcp_world = state.dcp.dcp_world;
            const std::uint32_t dcp_page = state.dcp.page_size;

            st = hip_check(launch_linear_matrix(a.wq, ws.mixer_in, ws.attn_q, false, rows, ws, stream), "mistral5: attn wq", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(a.wk, ws.mixer_in, ws.attn_k, false, rows, ws, stream), "mistral5: attn wk", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(a.wv, ws.mixer_in, ws.attn_v, false, rows, ws, stream), "mistral5: attn wv", __FILE__, __LINE__);
            if (!st.ok()) return st;

            if (state.fp8_kv_cache) {
                st = hip_check(launch_kv_write_fp8(
                    ws.attn_k, ws.attn_v, state.mqa_kv_fp8[ai], base_pos, rows,
                    tp.local_attn_kv_heads, stream, dcp_rank, dcp_world, dcp_page, step_desc),
                    "mistral5: kv_write_fp8", __FILE__, __LINE__);
            } else {
                st = hip_check(launch_kv_write_bf16(
                    ws.attn_k, ws.attn_v, state.mqa_k_bf16[ai], state.mqa_v_bf16[ai],
                    base_pos, rows, tp.local_attn_kv_heads, cfg.head_dim, stream,
                    dcp_rank, dcp_world, dcp_page, step_desc),
                    "mistral5: kv_write_bf16", __FILE__, __LINE__);
            }
            if (!st.ok()) return st;

            const std::uint32_t topk = std::min(cfg.dsa.topk, state.max_seq_len);
            bool dcp_use_owned_topk = false;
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
                st = hip_check(launch_linear_matrix(idx.wq_b, ws.dsa_q_normed, ws.dsa_q, false, rows, ws, stream), "mistral5: dsa wq_b", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(launch_linear_matrix(idx.wk, ws.mixer_in, ws.dsa_k, false, rows, ws, stream), "mistral5: dsa wk", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    launch_layernorm_bf16(
                        ws.dsa_k,
                        static_cast<const bf16_t*>(idx.k_norm_weight.data),
                        static_cast<const bf16_t*>(idx.k_norm_bias.data),
                        ws.dsa_k_normed, rows, cfg.dsa.head_dim, cfg.dsa.norm_eps, stream),
                    "mistral5: dsa k_norm", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(launch_linear_matrix(idx.weights_proj, ws.mixer_in, ws.dsa_weights, false, rows, ws, stream), "mistral5: dsa weights_proj", __FILE__, __LINE__);
                if (!st.ok()) return st;

                if (state.fp8_indexer) {
                    st = hip_check(launch_dsa_k_write_fp8(
                        ws.dsa_k_normed, state.dsa_k_fp8[ai], state.dsa_k_fp8_scales[ai],
                        base_pos, rows, cfg.dsa.head_dim, stream, dcp_rank, dcp_world, dcp_page, step_desc),
                        "mistral5: dsa_k_write_fp8", __FILE__, __LINE__);
                } else {
                    st = hip_check(launch_dsa_k_write_bf16(
                        ws.dsa_k_normed, state.dsa_k_bf16[ai], base_pos, rows,
                        cfg.dsa.head_dim, stream, dcp_rank, dcp_world, dcp_page, step_desc),
                        "mistral5: dsa_k_write_bf16", __FILE__, __LINE__);
                }
                if (!st.ok()) return st;

                const bool need_topk_select = !state.dcp.enabled || dcp_sparse_topk;
                if (need_topk_select) {
                    const std::uint32_t score_chunk = std::max(1u, ws.dsa_score_rows);
                    for (std::uint32_t r0 = 0u; r0 < rows; r0 += score_chunk) {
                        const std::uint32_t r_cnt = std::min(rows - r0, score_chunk);
                        st = hip_check(
                            launch_dsa_scores(
                                ws.dsa_q + static_cast<std::size_t>(r0) * cfg.dsa.n_heads * cfg.dsa.head_dim,
                                ws.dsa_weights + static_cast<std::size_t>(r0) * cfg.dsa.n_heads,
                                state.fp8_indexer ? state.dsa_k_fp8[ai] : nullptr,
                                state.fp8_indexer ? state.dsa_k_fp8_scales[ai] : nullptr,
                                state.fp8_indexer ? nullptr : state.dsa_k_bf16[ai],
                                state.fp8_indexer,
                                ws.dsa_scores, base_pos + r0, r_cnt, base_pos + rows,
                                ws.dsa_score_stride, cfg.dsa.n_heads, cfg.dsa.head_dim, stream,
                                dcp_rank, dcp_world, dcp_page, step_desc),
                            "mistral5: dsa_scores", __FILE__, __LINE__);
                        if (!st.ok()) return st;

                        st = hip_check(
                            launch_dsa_topk(
                                ws.dsa_scores,
                                (state.dcp.enabled ? ws.dcp_local_topk_pos : ws.dsa_topk_indices) +
                                    static_cast<std::size_t>(r0) * topk,
                                (state.dcp.enabled ? ws.dcp_local_topk_counts : ws.dsa_topk_counts) + r0,
                                base_pos + r0, r_cnt, ws.dsa_score_stride, topk, stream,
                                state.dcp.enabled ? (ws.dcp_local_topk_scores + static_cast<std::size_t>(r0) * topk) : nullptr,
                                dcp_rank, dcp_world, dcp_page, step_desc),
                            "mistral5: dsa_topk", __FILE__, __LINE__);
                        if (!st.ok()) return st;
                    }
                    if (state.dcp.enabled) {
                        st = team_->all_gather_dcp_topk(
                            rank, ws.dcp_local_topk_scores, ws.dcp_local_topk_pos,
                            ws.dcp_local_topk_counts, ws.dcp_owned_local_slots,
                            ws.dcp_owned_counts, rows, topk);
                        if (!st.ok()) return st;
                        dcp_use_owned_topk = true;
                    }
                }
            }

            if (state.dcp.enabled) {
                st = team_->all_gather_q_bf16(
                    rank, ws.attn_q, ws.dcp_attn_q_full, rows, tp.local_attn_heads, cfg.head_dim);
                if (!st.ok()) return st;

                st = hip_check(
                    launch_sparse_mqa_attention(
                        ws.dcp_attn_q_full,
                        state.fp8_kv_cache ? state.mqa_kv_fp8[ai] : nullptr,
                        state.fp8_kv_cache ? nullptr : state.mqa_k_bf16[ai],
                        state.fp8_kv_cache ? nullptr : state.mqa_v_bf16[ai],
                        state.fp8_kv_cache,
                        dcp_use_owned_topk ? ws.dcp_owned_local_slots : nullptr,
                        dcp_use_owned_topk ? ws.dcp_owned_counts : nullptr,
                        dcp_use_owned_topk,
                        nullptr, base_pos, rows, topk,
                        cfg.n_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                        ws.dcp_partial_o, ws.dcp_partial_lse, dcp_rank, dcp_world, dcp_page, step_desc),
                    "mistral5: dcp sparse_mqa_attention_partial", __FILE__, __LINE__);
                if (!st.ok()) return st;

                st = team_->reduce_scatter_dcp_lse(
                    rank, ws.dcp_partial_o, ws.dcp_partial_lse, ws.attn_out,
                    rows, cfg.n_heads, tp.local_attn_heads, tp.attn_head_offset, cfg.head_dim);
                if (!st.ok()) return st;
            } else {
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
                        tp.local_attn_heads, tp.local_attn_kv_heads, cfg.head_dim, stream,
                        nullptr, nullptr, 0u, 1u, kDcpPageSize, step_desc),
                    "mistral5: sparse_mqa_attention", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }

            st = hip_check(launch_linear_matrix(a.wo, ws.attn_out, ws.mixer_out, false, rows, ws, stream), "mistral5: attn wo", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = team_->all_reduce_bf16(rank, ws.mixer_out, static_cast<std::uint64_t>(rows) * D);
            if (!st.ok()) return st;

            if (spec.ffn == FfnKind::Dense) {
                st = hip_check(
                    launch_wr_write_fused_read_rms(
                        ws.residual_streams, ws.mixer_out, nullptr,
                        static_cast<const float*>(a.connection.write_logit.data),
                        static_cast<const float*>(a.connection.retention_logit.data),
                        cfg.wide_residual.max_forget,
                        static_cast<const float*>(block.dense_ffn.connection.read_logit.data),
                        static_cast<const bf16_t*>(block.dense_ffn.ffn_norm.data),
                        ws.ffn_in,
                        nullptr, nullptr, nullptr,
                        rows, D, S, cfg.norm_eps, stream),
                    "mistral5: attn wr_write+dense_read", __FILE__, __LINE__);
            } else if (spec.ffn == FfnKind::LatentMoE || spec.ffn == FfnKind::LatentShortcutMoE) {
                st = hip_check(
                    launch_wr_write_fused_read_rms(
                        ws.residual_streams, ws.mixer_out, nullptr,
                        static_cast<const float*>(a.connection.write_logit.data),
                        static_cast<const float*>(a.connection.retention_logit.data),
                        cfg.wide_residual.max_forget,
                        static_cast<const float*>(block.moe.connection.read_logit.data),
                        static_cast<const bf16_t*>(block.moe.ffn_norm.data),
                        ws.ffn_in,
                        nullptr, nullptr, nullptr,
                        rows, D, S, cfg.norm_eps, stream),
                    "mistral5: attn wr_write+moe_read", __FILE__, __LINE__);
            } else {
                st = launch_wr_transition(
                    bi + 1u, ws.mixer_out, nullptr,
                    static_cast<const float*>(a.connection.write_logit.data),
                    static_cast<const float*>(a.connection.retention_logit.data),
                    "mistral5: attn wr_write+next_read");
            }
            if (!st.ok()) return st;
        }

        if (spec.ffn == FfnKind::Dense) {
            const auto& f = block.dense_ffn;
            st = hip_check(launch_linear_matrix(f.w1, ws.ffn_in, ws.dense_mid, false, rows, ws, stream), "mistral5: dense w1", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_clamped_relu2_bf16(ws.dense_mid, ws.dense_mid, static_cast<std::uint64_t>(rows) * tp.local_dense_hidden, cfg.squared_relu_tanh_clamp_scale, stream), "mistral5: dense act", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = hip_check(launch_linear_matrix(f.w2, ws.dense_mid, ws.ffn_out, false, rows, ws, stream), "mistral5: dense w2", __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = team_->all_reduce_bf16(rank, ws.ffn_out, static_cast<std::uint64_t>(rows) * D);
            if (!st.ok()) return st;

            st = launch_wr_transition(
                bi + 1u, ws.ffn_out, nullptr,
                static_cast<const float*>(f.connection.write_logit.data),
                static_cast<const float*>(f.connection.retention_logit.data),
                "mistral5: dense wr_write+next_read");
            if (!st.ok()) return st;
        } else if (spec.ffn == FfnKind::LatentMoE || spec.ffn == FfnKind::LatentShortcutMoE) {
            const auto& m = block.moe;
            const std::uint32_t LD = cfg.moe.expert_latent_dim;

            const bf16_t* router_in = m.has_shortcut ? ws.shortcut_in : ws.ffn_in;
            st = hip_check(launch_linear_matrix(m.gate, router_in, ws.router_logits, true, rows, ws, stream), "mistral5: moe gate", __FILE__, __LINE__);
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

            st = hip_check(launch_linear_matrix(m.down_proj, router_in, ws.latent_in, false, rows, ws, stream), "mistral5: moe down_proj", __FILE__, __LINE__);
            if (!st.ok()) return st;

            if (m.routed.format == RoutedExpertFormat::Exl3Int8) {
                st = hip_check(
                    launch_moe_routed_exl3_forward(
                        m.routed.w1_exl3, m.routed.w2_exl3,
                        ws.latent_in, ws.topk_ids, ws.topk_weights,
                        ws.latent_acc, ws, rows,
                        cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                        cfg.squared_relu_tanh_clamp_scale, stream),
                    "mistral5: moe routed exl3", __FILE__, __LINE__);
            } else {
                st = hip_check(
                    launch_moe_routed_mxfp4_forward(
                        m.routed.w1_mxfp4, m.routed.w2_mxfp4,
                        ws.latent_in, ws.topk_ids, ws.topk_weights,
                        ws.latent_acc, ws, rows,
                        cfg.moe.num_experts_per_tok, LD, tp.local_expert_hidden,
                        cfg.squared_relu_tanh_clamp_scale, stream),
                    "mistral5: moe routed mxfp4", __FILE__, __LINE__);
            }
            if (!st.ok()) return st;

            // S3-D: Overlap tiny latent[768] (1.5 KiB/tok) Routed AllReduce with Shared Expert
            // (w1 -> Clamped SqReLU -> w2) on rr.aux_stream using strict event synchronization
            // (disabled during HIP Graph capture to guarantee single-stream graph reliability).
            const bool overlap_shared =
                !capturing && (rr.aux_stream != nullptr && rr.aux_start_ev != nullptr && rr.aux_done_ev != nullptr);
            hipStream_t shared_stream = overlap_shared ? rr.aux_stream : stream;
            if (overlap_shared) {
                st = hip_check(hipEventRecord(rr.aux_start_ev, stream), "mistral5: aux_start record", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(hipStreamWaitEvent(rr.aux_stream, rr.aux_start_ev, 0u), "mistral5: aux_start wait", __FILE__, __LINE__);
                if (!st.ok()) return st;

                st = hip_check(launch_linear_matrix(m.shared_w1, ws.ffn_in, ws.shared_mid, false, rows, ws, shared_stream), "mistral5: shared w1", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(launch_clamped_relu2_bf16(ws.shared_mid, ws.shared_mid, static_cast<std::uint64_t>(rows) * tp.local_shared_hidden, cfg.squared_relu_tanh_clamp_scale, shared_stream), "mistral5: shared act", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(launch_linear_matrix(m.shared_w2, ws.shared_mid, ws.shared_out, false, rows, ws, shared_stream), "mistral5: shared w2", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(hipEventRecord(rr.aux_done_ev, shared_stream), "mistral5: aux_done record", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }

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
            if (overlap_shared && m.up_proj.format != MatrixStorageFormat::Bf16) {
                // EXL3 up_proj uses ws.exl3_* scratch; wait for aux_stream before up_proj to guarantee zero race.
                st = hip_check(hipStreamWaitEvent(stream, rr.aux_done_ev, 0u), "mistral5: aux_done wait pre-up", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }
            st = hip_check(launch_linear_matrix(m.up_proj, up_in, ws.routed_out, false, rows, ws, stream), "mistral5: moe up_proj", __FILE__, __LINE__);
            if (!st.ok()) return st;

            if (overlap_shared) {
                if (m.up_proj.format == MatrixStorageFormat::Bf16) {
                    st = hip_check(hipStreamWaitEvent(stream, rr.aux_done_ev, 0u), "mistral5: aux_done wait", __FILE__, __LINE__);
                    if (!st.ok()) return st;
                }
            } else {
                st = hip_check(launch_linear_matrix(m.shared_w1, ws.ffn_in, ws.shared_mid, false, rows, ws, stream), "mistral5: shared w1", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(launch_clamped_relu2_bf16(ws.shared_mid, ws.shared_mid, static_cast<std::uint64_t>(rows) * tp.local_shared_hidden, cfg.squared_relu_tanh_clamp_scale, stream), "mistral5: shared act", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(launch_linear_matrix(m.shared_w2, ws.shared_mid, ws.shared_out, false, rows, ws, stream), "mistral5: shared w2", __FILE__, __LINE__);
                if (!st.ok()) return st;
            }

            st = team_->all_reduce_bf16(rank, ws.shared_out, static_cast<std::uint64_t>(rows) * D);
            if (!st.ok()) return st;

            st = launch_wr_transition(
                bi + 1u, ws.shared_out, ws.routed_out,
                static_cast<const float*>(m.connection.write_logit.data),
                static_cast<const float*>(m.connection.retention_logit.data),
                "mistral5: moe wr_write+next_read");
            if (!st.ok()) return st;
        }
    }

    const bf16_t* lm_in = all_logits
        ? ws.final_hidden
        : (ws.final_hidden + static_cast<std::size_t>(rows - 1u) * D);
    const std::uint32_t lm_rows = all_logits ? rows : 1u;
    if (lm_rows > ws.logits_max_rows) {
        return Status::invalid_argument(
            "mistral5: lm_head rows exceed bounded logits_max_rows", __FILE__, __LINE__);
    }
    st = hip_check(
        launch_linear_matrix(rr.weights.output_weight, lm_in, ws.logits_f32, true, lm_rows, ws, stream),
        "mistral5: lm_head", __FILE__, __LINE__);
    if (!st.ok()) return st;

    if (include_argmax && !all_logits) {
        st = hip_check(
            launch_argmax_f32(
                ws.logits_f32, ws.tp_argmax_vals, ws.tp_argmax_ids,
                1u, tp.local_vocab_size, tp.vocab_offset, stream),
            "mistral5: argmax", __FILE__, __LINE__);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status Executor::forward_chunk(
    std::span<const std::int32_t> chunk,
    bool all_logits,
    bool include_argmax) {
    const std::uint32_t rows = static_cast<std::uint32_t>(chunk.size());
    const std::uint32_t base_pos = residency_->ranks[0].state.seq_len;
    const std::uint32_t topk = std::min(
        residency_->config.dsa.topk, residency_->ranks[0].state.max_seq_len);
    const bool dcp_sparse_topk = residency_->dcp_enabled && (base_pos + rows > topk);

    const bool can_graph =
        residency_->graph_enabled &&
        graph_cache_ != nullptr &&
        !graph_cache_->is_capture_disabled() &&
        rows >= 1u &&
        rows <= kMistral5GraphMaxRows &&
        (!all_logits || rows <= residency_->ranks[0].ws.logits_max_rows) &&
        !(residency_->tp_size > 1u && !residency_->p2p_enabled);

    if (can_graph) {
        const Mistral5GraphKey key = make_graph_key(
            rows, all_logits, include_argmax, residency_->dcp_enabled, dcp_sparse_topk);
        Mistral5GraphEntry* entry = graph_cache_->find(key);
        if (entry != nullptr) {
            Status replay_st = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                const Mistral5StepDescriptor host_desc =
                    make_step_descriptor(chunk, base_pos, rr.dcp, topk, key.graph_mode);
                Status st = hip_check(
                    hipMemcpyAsync(rr.ws.step_desc, &host_desc, sizeof(Mistral5StepDescriptor),
                                   hipMemcpyHostToDevice, rr.stream),
                    "mistral5: graph H2D step_desc", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(entry->exec[rank], rr.stream),
                    "mistral5: hipGraphLaunch replay", __FILE__, __LINE__);
                if (!st.ok()) return st;
                rr.state.seq_len = base_pos + rows;
                return Status::make_ok();
            });
            if (!replay_st.ok()) return replay_st;
            ++entry->launches;
            graph_cache_->record_replay();
            return Status::make_ok();
        }

        // Capture full 44-block decode/verify graph per TP rank.
        std::array<hipGraphExec_t, kMaxTpRanks> cap_exec{};
        std::array<int, kMaxTpRanks> cap_devs{};
        std::array<bool, kMaxTpRanks> cap_ok{};
        Status cap_run = team_->run([&](std::uint32_t rank) -> Status {
            RankResidency& rr = residency_->ranks[rank];
            cap_devs[rank] = rr.device_id;
            const hipError_t berr = hipStreamBeginCapture(rr.stream, hipStreamCaptureModeThreadLocal);
            if (berr != hipSuccess) {
                (void)hipGetLastError();
                return Status::make_ok();
            }
            Status rst = run_rank_chunk(
                rank, rows, base_pos, all_logits, include_argmax,
                true, rr.ws.step_desc, dcp_sparse_topk);
            hipGraph_t graph = nullptr;
            const hipError_t eerr = hipStreamEndCapture(rr.stream, &graph);
            if (!rst.ok() || eerr != hipSuccess || graph == nullptr) {
                if (graph != nullptr) (void)hipGraphDestroy(graph);
                (void)hipGetLastError();
                return Status::make_ok();
            }
            hipGraphExec_t exec = nullptr;
            const hipError_t ierr = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
            if (ierr != hipSuccess || exec == nullptr) {
                if (exec != nullptr) (void)hipGraphExecDestroy(exec);
                (void)hipGetLastError();
                return Status::make_ok();
            }
            cap_exec[rank] = exec;
            cap_ok[rank] = true;
            return Status::make_ok();
        });

        bool all_captured = cap_run.ok();
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (!cap_ok[r]) all_captured = false;
        }
        if (all_captured) {
            Mistral5GraphEntry new_entry{};
            new_entry.key = key;
            new_entry.exec = cap_exec;
            new_entry.device_ids = cap_devs;
            new_entry.tp_size = residency_->tp_size;
            Mistral5GraphEntry& stored = graph_cache_->insert(std::move(new_entry));

            Status first_launch = team_->run([&](std::uint32_t rank) -> Status {
                RankResidency& rr = residency_->ranks[rank];
                const Mistral5StepDescriptor host_desc =
                    make_step_descriptor(chunk, base_pos, rr.dcp, topk, key.graph_mode);
                Status st = hip_check(
                    hipMemcpyAsync(rr.ws.step_desc, &host_desc, sizeof(Mistral5StepDescriptor),
                                   hipMemcpyHostToDevice, rr.stream),
                    "mistral5: graph H2D step_desc", __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = hip_check(
                    hipGraphLaunch(stored.exec[rank], rr.stream),
                    "mistral5: hipGraphLaunch initial", __FILE__, __LINE__);
                if (!st.ok()) return st;
                rr.state.seq_len = base_pos + rows;
                return Status::make_ok();
            });
            if (!first_launch.ok()) return first_launch;
            ++stored.launches;
            return Status::make_ok();
        }

        // Clean fallback to eager if graph capture fails on any rank (0 leaks).
        for (std::uint32_t r = 0u; r < residency_->tp_size; ++r) {
            if (cap_exec[r] != nullptr) {
                (void)hipSetDevice(cap_devs[r]);
                (void)hipGraphExecDestroy(cap_exec[r]);
                cap_exec[r] = nullptr;
            }
        }
        graph_cache_->disable_capture();
        graph_cache_->record_fallback();
    }

    return team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        Status st = hip_check(
            hipMemcpyAsync(rr.ws.token_ids, chunk.data(), rows * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, rr.stream),
            "mistral5: H2D token_ids", __FILE__, __LINE__);
        if (!st.ok()) return st;
        st = run_rank_chunk(
            rank, rows, base_pos, all_logits, include_argmax,
            false, nullptr, dcp_sparse_topk);
        if (!st.ok()) return st;
        rr.state.seq_len = base_pos + rows;
        return Status::make_ok();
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
    const std::uint32_t max_rows = std::min(
        residency_->ranks[0].ws.max_batch_rows,
        std::max(1u, residency_->ranks[0].ws.logits_max_rows));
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
        const bool is_last = (off + n == tokens.size());
        Status st = forward_chunk(tokens.subspan(off, n), false, is_last);
        if (!st.ok()) return st;
        off += n;
    }

    std::int32_t global_id = 0;
    Status st = team_->run([&](std::uint32_t rank) -> Status {
        RankResidency& rr = residency_->ranks[rank];
        float val = 0.0f;
        std::int32_t id = 0;
        Status s = hip_check(hipMemcpyAsync(&val, rr.ws.tp_argmax_vals, sizeof(float), hipMemcpyDeviceToHost, rr.stream), "mistral5: D2H argmax val", __FILE__, __LINE__);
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
    ropts.dcp_mode = config.dcp_mode;
    ropts.dcp_page_size = config.dcp_page_size;
    ropts.mxfp8_mode = config.mxfp8_mode;
    ropts.graph_mode = config.graph_mode;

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
