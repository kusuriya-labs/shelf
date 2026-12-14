#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>

#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace shelf {
namespace qwen_backbone {

// Builds the PLE external input for one scheduled batch. Token history is kept per
// sequence slot; a prefix cache that restores tokens this history never saw must seed it
// through `external_prefix_restore`.
class PleInputRuntime {
 public:
    static std::shared_ptr<PleInputRuntime> create(
        std::shared_ptr<const PleTable> table, std::uint32_t hidden);

    Status prepare(const ::shelf::scheduling::ScheduledBatch& batch,
                   std::vector<bf16_t>& out);

    Status prepare_row_ids(const ::shelf::scheduling::ScheduledBatch& batch,
                           std::uint64_t* out_row_ids,
                           std::size_t capacity);

    Status prepare_device_slices(const ::shelf::scheduling::ScheduledBatch& batch,
                                 void* out_slices,
                                 std::size_t capacity);

    Status append_history(std::uint32_t slot,
                          std::uint32_t position,
                          std::span<const std::int32_t> tokens);

    void reset_sequence(std::uint32_t slot);
    Status seed(std::uint32_t slot, std::span<const std::int32_t> tokens);
    bool copy_history_tail(std::uint32_t slot, std::uint32_t position,
                           std::int32_t* out, std::uint32_t max_len,
                           std::uint32_t& out_len) const noexcept;
    void advance_history(std::uint32_t slot, std::uint32_t base_position,
                         std::span<const std::int32_t> tokens);

 private:
    PleInputRuntime(std::shared_ptr<const PleTable> table, std::uint32_t hidden)
        : table_(std::move(table)), hidden_(hidden) {}

    std::shared_ptr<const PleTable> table_;
    std::uint32_t hidden_ = 0;
    std::unordered_map<std::uint32_t, std::vector<std::int32_t>> history_;
};

}  // namespace qwen_backbone
}  // namespace shelf
