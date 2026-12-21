#include <shelf/engine/compute_session.h>
#include <shelf/runtime/inference_backend.h>

#include <unordered_map>
#include <utility>

namespace shelf::engine {
namespace {

using RequestId = runtime::BackendRequestId;
using runtime::BackendDiagnostics;
using runtime::GenerationRequest;
using runtime::IInferenceBackend;
using runtime::StepEvents;
using runtime::StepTokenEvent;

class StandardEngineBackend final : public IInferenceBackend {
public:
    explicit StandardEngineBackend(std::unique_ptr<ComputeSession> session)
        : session_(std::move(session)) {}

    Result<RequestId> admit(GenerationRequest&& req) override {
        if (session_ == nullptr) {
            return Status::invalid_state("standard engine backend is shut down", __FILE__, __LINE__);
        }
        auto id_res = session_->submit(
            std::move(req.prompt_tokens), req.max_new_tokens, req.sampling);
        if (!id_res.ok()) return id_res.status();
        emitted_counts_[id_res.value()] = 0u;
        return id_res.value();
    }

    Status cancel(RequestId id) override {
        if (session_ == nullptr) return Status::make_ok();
        emitted_counts_.erase(id);
        return session_->cancel(id);
    }

    Result<StepEvents> step() override {
        if (session_ == nullptr) {
            return Status::invalid_state("standard engine backend is shut down", __FILE__, __LINE__);
        }
        StepEvents out;
        if (emitted_counts_.empty()) {
            out.idle = true;
            return out;
        }
        auto st = session_->step();
        if (!st.ok()) return st.status();

        std::vector<RequestId> completed;
        for (auto& [id, emitted] : emitted_counts_) {
            const RequestView view = session_->request(id);
            if (!view.found) {
                completed.push_back(id);
                continue;
            }
            const bool is_done = view.state == runtime::RequestState::Finished;
            for (std::size_t idx = emitted; idx < view.generated_size; ++idx) {
                StepTokenEvent ev;
                ev.id = id;
                ev.token = view.generated[idx];
                ev.finished = is_done && (idx + 1u == view.generated_size);
                ev.finish_reason = ev.finished ? view.finish_reason : runtime::FinishReason::None;
                out.events.push_back(std::move(ev));
            }
            if (is_done && emitted == view.generated_size) {
                StepTokenEvent ev;
                ev.id = id;
                ev.token = -1;
                ev.finished = true;
                ev.finish_reason = view.finish_reason;
                if (view.error_message != nullptr) ev.error_message = view.error_message;
                out.events.push_back(std::move(ev));
            }
            emitted = view.generated_size;
            if (is_done) {
                completed.push_back(id);
            }
        }
        for (const RequestId id : completed) {
            emitted_counts_.erase(id);
            (void)session_->retire(id);
        }
        out.idle = emitted_counts_.empty();
        return out;
    }

    BackendDiagnostics diagnostics() const override {
        BackendDiagnostics d;
        d.backend_name = "standard";
        d.active_requests = emitted_counts_.size();
        if (session_ != nullptr) {
            const PoolUsage usage = session_->pool_usage();
            d.arena_used_bytes = usage.arena_used_bytes;
            d.arena_capacity_bytes = usage.arena_capacity_bytes;
        }
        return d;
    }

    Status shutdown() noexcept override {
        emitted_counts_.clear();
        if (session_ != nullptr) {
            const Status st = session_->shutdown();
            session_.reset();
            return st;
        }
        return Status::make_ok();
    }

private:
    std::unique_ptr<ComputeSession> session_;
    std::unordered_map<RequestId, std::size_t> emitted_counts_;
};

}

Result<std::unique_ptr<runtime::IInferenceBackend>> create_standard_engine_backend(
    const ComputeConfig& config) {
    auto session = ComputeSession::create(config);
    if (!session.ok()) return session.status();
    return std::unique_ptr<runtime::IInferenceBackend>(
        std::make_unique<StandardEngineBackend>(session.release()));
}

}
