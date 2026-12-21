#pragma once

#include <shelf/core/status.h>
#include <shelf/engine/model_runner.h>
#include <shelf/engine/scheduler/prefix_manager.h>
#include <shelf/inference/scheduling/sampling_params.h>

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace shelf::engine::scheduler {

enum class BatchFinishReason : std::uint8_t {
    None = 0u,
    Eos = 1u,
    MaxNewTokens = 2u,
    Cancelled = 3u,
    Error = 4u,
};

struct BatchRequest {
    std::vector<std::int32_t> prompt_tokens;
    std::uint32_t max_new_tokens = 32u;
    scheduling::SamplingConfig sampling{};
    bool ignore_eos = false;
};

struct BatchTokenEvent {
    std::uint64_t request_id = 0u;
    std::int32_t token = -1;
    bool finished = false;
    BatchFinishReason finish_reason = BatchFinishReason::None;
    std::string error_message;
};

struct BatchStepEvents {
    std::vector<BatchTokenEvent> events;
    bool idle = false;
};

struct BatchSchedulerConfig {
    std::uint32_t max_concurrent_requests = 4u;
    std::uint32_t max_seq_len = 2048u;
    std::uint32_t page_tokens = 16u;
    bool enable_prefix_cache = false;
    inference::prefix::PagedRadixPoolConfig prefix_pool_config{};
    inference::prefix::PagedRadixCacheConfig prefix_cache_config{};
};

struct BatchSchedulerDiagnostics {
    std::uint64_t active_requests = 0u;
    std::uint64_t queued_requests = 0u;
    std::uint64_t total_steps = 0u;
    std::uint64_t prefix_hits = 0u;
};

class BatchScheduler {
 public:
    static Result<std::unique_ptr<BatchScheduler>> create(
        IModelRunner& runner,
        const BatchSchedulerConfig& config = {});

    ~BatchScheduler() noexcept;

    BatchScheduler(const BatchScheduler&) = delete;
    BatchScheduler& operator=(const BatchScheduler&) = delete;

    Result<std::uint64_t> admit(BatchRequest&& request);
    Status cancel(std::uint64_t request_id);
    Result<BatchStepEvents> step();
    Status shutdown() noexcept;

    bool has_pending() const noexcept;
    std::size_t active_count() const noexcept { return active_.size(); }
    std::size_t queued_count() const noexcept { return queued_.size(); }
    BatchSchedulerDiagnostics diagnostics() const noexcept;
    const PrefixManager& prefix_manager() const noexcept { return prefix_mgr_; }

 private:
    struct ActiveSlot {
        std::uint64_t request_id = 0u;
        std::uint32_t slot_id = 0u;
        std::vector<std::int32_t> tokens;
        std::uint32_t prompt_len = 0u;
        std::uint32_t cursor = 0u;
        std::uint32_t max_new_tokens = 0u;
        std::uint32_t generated = 0u;
        std::int32_t last_token = -1;
        bool prefill_done = false;
        bool ignore_eos = false;
        scheduling::SamplingConfig sampling{};
    };

    struct QueuedEntry {
        std::uint64_t request_id = 0u;
        BatchRequest request;
    };

    BatchScheduler(IModelRunner& runner, BatchSchedulerConfig config);

    Status try_admit_queued();
    bool is_stop_token(std::int32_t token) const noexcept;
    void release_slot_id(std::uint32_t slot_id);

    IModelRunner* runner_ = nullptr;
    BatchSchedulerConfig config_{};
    PrefixManager prefix_mgr_{};
    bool use_prefix_mgr_ = false;
    std::vector<std::uint8_t> local_slot_used_;
    std::deque<QueuedEntry> queued_;
    std::vector<ActiveSlot> active_;
    std::uint64_t next_request_id_ = 1u;
    std::uint64_t total_steps_ = 0u;
    std::uint64_t prefix_hits_ = 0u;
    bool shut_down_ = false;
};

}
