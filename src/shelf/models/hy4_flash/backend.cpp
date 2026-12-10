#include <shelf/models/hy4_flash/backend.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace shelf::hy4 {
namespace {

constexpr int kHy4VocabSize = 120832;

runtime::FinishReason parse_finish_reason(const char* reason) noexcept {
    if (reason == nullptr) return runtime::FinishReason::None;
    const std::string_view sv(reason);
    if (sv == "stop") return runtime::FinishReason::Eos;
    if (sv == "length") return runtime::FinishReason::MaxNewTokens;
    if (sv == "cancelled") return runtime::FinishReason::Cancelled;
    return runtime::FinishReason::Error;
}

class Hy4Backend final : public runtime::IInferenceBackend {
public:
    Hy4Backend(Residency& residency, const Hy4BackendConfig& config)
        : residency_(&residency),
          config_(config) {
        session_ = std::make_unique<Hy4BatchSession>(
            residency,
            [this](int internal_id, int token) { on_emit(internal_id, token); },
            [this](int internal_id, const std::vector<int>&, const char* reason) {
                on_done(internal_id, reason);
            },
            config.draft_tokens,
            config.adaptive);
        session_->set_prefix_cache(config.prefix_cache);
        session_->set_prefill_decode_interval(config.prefill_decode_interval);
        session_->set_spec_verify_budget(config.spec_verify_budget, config.spec_budget_policy);
    }

    ~Hy4Backend() override {
        (void)shutdown();
    }

    Result<runtime::BackendRequestId> admit(runtime::GenerationRequest&& req) override {
        if (shut_down_ || session_ == nullptr || residency_ == nullptr) {
            return Status::invalid_state("hy4 backend is shut down", __FILE__, __LINE__);
        }
        if (req.prompt_tokens.empty() || req.max_new_tokens == 0u) {
            return Status::invalid_argument("hy4: empty prompt or zero max_new_tokens",
                                            __FILE__, __LINE__);
        }
        if (req.prompt_tokens.size() + req.max_new_tokens > residency_->tokens) {
            return Status::invalid_argument("hy4: request exceeds slot context length",
                                            __FILE__, __LINE__);
        }
        if (!std::isfinite(req.sampling.temperature) || req.sampling.temperature < 0.0f ||
            req.sampling.min_p != 0.0f) {
            return Status::invalid_argument("hy4: unsupported sampling parameters",
                                            __FILE__, __LINE__);
        }
        if (std::any_of(req.prompt_tokens.begin(), req.prompt_tokens.end(), [](std::int32_t t) {
                return t < 0 || t >= kHy4VocabSize;
            })) {
            return Status::invalid_argument("hy4: prompt token out of vocabulary range",
                                            __FILE__, __LINE__);
        }
        if (next_internal_id_ == std::numeric_limits<int>::max()) {
            return Status::invalid_state("hy4: request id space exhausted", __FILE__, __LINE__);
        }
        const int internal_id = next_internal_id_++;
        const runtime::BackendRequestId external_id = next_external_id_++;
        Hy4Request hy4_req;
        hy4_req.id = internal_id;
        hy4_req.input_ids.assign(req.prompt_tokens.begin(), req.prompt_tokens.end());
        hy4_req.count = static_cast<int>(req.max_new_tokens);
        hy4_req.options.chunk = config_.chunk;
        hy4_req.options.temperature = req.sampling.temperature;
        hy4_req.options.seed = req.sampling.seed;
        hy4_req.options.top_k = static_cast<int>(req.sampling.top_k);
        hy4_req.options.top_p = req.sampling.top_p;
        hy4_req.options.draft_tokens = config_.draft_tokens;
        hy4_req.options.adaptive = config_.adaptive;
        hy4_req.options.spec_verify_budget = config_.spec_verify_budget;
        hy4_req.options.spec_budget_policy = config_.spec_budget_policy;
        try {
            internal_to_external_[internal_id] = external_id;
            external_to_internal_[external_id] = internal_id;
            session_->admit(std::move(hy4_req));
        } catch (const std::exception& e) {
            internal_to_external_.erase(internal_id);
            external_to_internal_.erase(external_id);
            return Status::invalid_argument(e.what(), __FILE__, __LINE__);
        }
        return external_id;
    }

    Status cancel(runtime::BackendRequestId id) override {
        if (shut_down_ || session_ == nullptr) {
            return Status::invalid_state("hy4 backend is shut down", __FILE__, __LINE__);
        }
        const auto it = external_to_internal_.find(id);
        if (it == external_to_internal_.end()) {
            return Status::make_ok();
        }
        try {
            session_->cancel(it->second);
        } catch (const std::exception& e) {
            return Status::invalid_argument(e.what(), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Result<runtime::StepEvents> step() override {
        if (shut_down_ || session_ == nullptr) {
            return Status::invalid_state("hy4 backend is shut down", __FILE__, __LINE__);
        }
        runtime::StepEvents out;
        if (session_->active() == 0u && session_->queued() == 0u && pending_events_.empty()) {
            out.idle = true;
            return out;
        }
        try {
            if (session_->active() > 0u || session_->queued() > 0u) {
                session_->step();
            }
        } catch (const std::exception& e) {
            return Status::invalid_state(e.what(), __FILE__, __LINE__);
        }
        out.events.swap(pending_events_);
        out.idle = (session_->active() == 0u && session_->queued() == 0u);
        return out;
    }

    runtime::BackendDiagnostics diagnostics() const override {
        runtime::BackendDiagnostics d;
        d.backend_name = "hy4_flash";
        if (session_ != nullptr) {
            d.active_requests = session_->active() + session_->queued();
        }
        if (residency_ != nullptr) {
            d.arena_used_bytes = residency_->used_kv_pages() * kv_page_tokens;
            d.arena_capacity_bytes = residency_->kv_pages_total * kv_page_tokens;
        }
        return d;
    }

    Status shutdown() noexcept override {
        if (shut_down_) return Status::make_ok();
        shut_down_ = true;
        session_.reset();
        pending_events_.clear();
        internal_to_external_.clear();
        external_to_internal_.clear();
        return Status::make_ok();
    }

private:
    void on_emit(int internal_id, int token) {
        const auto it = internal_to_external_.find(internal_id);
        if (it == internal_to_external_.end()) return;
        runtime::StepTokenEvent ev;
        ev.id = it->second;
        ev.token = static_cast<std::int32_t>(token);
        ev.finished = false;
        ev.finish_reason = runtime::FinishReason::None;
        pending_events_.push_back(std::move(ev));
    }

    void on_done(int internal_id, const char* reason) {
        const auto it = internal_to_external_.find(internal_id);
        if (it == internal_to_external_.end()) return;
        const runtime::BackendRequestId external_id = it->second;
        internal_to_external_.erase(it);
        external_to_internal_.erase(external_id);
        runtime::StepTokenEvent ev;
        ev.id = external_id;
        ev.token = -1;
        ev.finished = true;
        ev.finish_reason = parse_finish_reason(reason);
        pending_events_.push_back(std::move(ev));
    }

    Residency* residency_ = nullptr;
    Hy4BackendConfig config_{};
    std::unique_ptr<Hy4BatchSession> session_;
    std::vector<runtime::StepTokenEvent> pending_events_;
    std::unordered_map<int, runtime::BackendRequestId> internal_to_external_;
    std::unordered_map<runtime::BackendRequestId, int> external_to_internal_;
    int next_internal_id_ = 1;
    runtime::BackendRequestId next_external_id_ = 1u;
    bool shut_down_ = false;
};

}

Result<std::unique_ptr<runtime::IInferenceBackend>> create_hy4_backend(
    Residency& residency,
    const Hy4BackendConfig& config) {
    if (config.chunk <= 0 || config.prefill_decode_interval < 0) {
        return Status::invalid_argument("hy4 backend: invalid config", __FILE__, __LINE__);
    }
    try {
        return std::unique_ptr<runtime::IInferenceBackend>(
            std::make_unique<Hy4Backend>(residency, config));
    } catch (const std::exception& e) {
        return Status::invalid_argument(e.what(), __FILE__, __LINE__);
    }
}

}
