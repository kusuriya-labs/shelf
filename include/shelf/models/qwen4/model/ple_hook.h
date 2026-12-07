#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/qwen_backbone/ple/input.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/runtime/executor.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf {
namespace qwen4 {

// The PLE pre-embedding hook every Qwen4 checkpoint installs on its executor. It is the
// same gather / prefix-restore / stateless path for every checkpoint, so it lives here
// rather than in each Definition producer.
inline void install_ple_input_hook(
    ::shelf::runtime::ModelDefinition& definition,
    const std::shared_ptr<const ::shelf::qwen_backbone::PleTable>& ple_table,
    std::uint32_t hidden) {
    definition.post_create = [ple_table, hidden](::shelf::runtime::Executor& ex) -> Status {
        auto runtime = ::shelf::qwen_backbone::PleInputRuntime::create(ple_table, hidden);
        if (runtime == nullptr) {
            return Status::invalid_state("PLE input runtime is empty", __FILE__, __LINE__);
        }
        ex.external_input_preparer =
            [runtime](const ::shelf::scheduling::ScheduledBatch& batch,
                      std::vector<bf16_t>& out) { return runtime->prepare(batch, out); };
        ex.external_prefix_restore = [runtime](::shelf::state::SequenceSlotId slot,
                                               std::span<const int32_t> tokens) {
            return runtime->seed(slot, tokens);
        };
        ex.external_input_history_tokens = ple_table->history_tokens();
        ex.external_input_stateless = [ple_table](std::span<const std::int32_t> prefix_tail,
                                                  std::span<const std::int32_t> tokens,
                                                  std::vector<bf16_t>& out) {
            std::vector<std::int32_t> tail(prefix_tail.begin(), prefix_tail.end());
            auto rows = ple_table->gather_bf16_stateless(tail, tokens);
            if (!rows.ok()) return rows.status();
            out = std::move(rows.value());
            return Status::make_ok();
        };
        return Status::make_ok();
    };
}

}  // namespace qwen4
}  // namespace shelf
