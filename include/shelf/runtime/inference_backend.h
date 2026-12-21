#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/runtime_request.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf::runtime {

using BackendRequestId = std::uint64_t;

struct GenerationRequest {
    std::vector<std::int32_t> prompt_tokens;
    std::uint32_t max_new_tokens = 32u;
    SamplingConfig sampling{};
};

struct StepTokenEvent {
    BackendRequestId id = 0u;
    std::int32_t token = -1;
    bool finished = false;
    FinishReason finish_reason = FinishReason::None;
    std::string error_message;
};

struct StepEvents {
    std::vector<StepTokenEvent> events;
    bool idle = false;
};

struct BackendDiagnostics {
    std::string backend_name;
    std::uint64_t active_requests = 0u;
    std::uint64_t arena_used_bytes = 0u;
    std::uint64_t arena_capacity_bytes = 0u;
};

class IInferenceBackend {
public:
    virtual ~IInferenceBackend() = default;

    virtual Result<BackendRequestId> admit(GenerationRequest&& req) = 0;
    virtual Status cancel(BackendRequestId id) = 0;
    virtual Result<StepEvents> step() = 0;
    virtual BackendDiagnostics diagnostics() const = 0;
    virtual Status shutdown() noexcept = 0;
};

}
