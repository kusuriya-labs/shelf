#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/executor.h>

#include <cstdint>
#include <span>
#include <vector>

namespace shelf {
namespace runtime {

struct TpAuxRank {
    Executor* executor = nullptr;
    std::vector<PagedSequenceState*> sequences;
};

class TpBatchHook {
public:
    virtual ~TpBatchHook() = default;

    virtual bool has_sequence_registration(const PagedSequenceState&) const { return false; }
    virtual Status on_sequence_created(const PagedSequenceState& source) = 0;

    virtual Status on_sequence_restored(const PagedSequenceState& source) {
        (void)source;
        return Status::make_ok();
    }

    virtual Status on_prefix_restored(const PagedSequenceState& source,
                                      std::span<const int32_t> tokens) {
        (void)source;
        (void)tokens;
        return Status::make_ok();
    }

    virtual uint32_t on_prefix_rank_count() { return 1u; }
    virtual uint32_t tp_rank_count() const { return 1u; }
    virtual int tp_rank_device(uint32_t rank) const {
        (void)rank;
        return 0;
    }
    virtual hipStream_t tp_rank_stream(uint32_t rank) const {
        (void)rank;
        return nullptr;
    }

    virtual Status release_resident_decode() noexcept { return Status::make_ok(); }

    virtual PagedSequenceState* on_prefix_rank_sequence(
        const PagedSequenceState& source, uint32_t rank) {
        (void)source;
        (void)rank;
        return nullptr;
    }

    virtual Status on_sequence_released(const PagedSequenceState& source) = 0;

    virtual Result<BatchExecutionOutput> on_execute(const ScheduledBatch& batch) = 0;

    virtual Result<BatchExecutionOutput> on_execute(
        const ScheduledBatch& batch, const ExecuteBatchOptions* per_rank) = 0;

    virtual Status attach_aux_executor(Executor& executor, std::uint32_t rank) {
        (void)executor;
        (void)rank;
        return Status::unsupported("tp coordinator has no auxiliary executor",
                                   __FILE__, __LINE__);
    }

    virtual Result<BatchExecutionOutput> on_execute_aux(
        const ScheduledBatch& batch, std::span<const TpAuxRank> ranks,
        const ExecuteBatchOptions* per_rank) {
        (void)batch;
        (void)ranks;
        (void)per_rank;
        return Status::unsupported("tp coordinator has no auxiliary execution",
                                   __FILE__, __LINE__);
    }
};

}  // namespace runtime
}  // namespace shelf
