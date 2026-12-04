#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/model_geometry.h>
#include <shelf/runtime/parallel/stage_range.h>
#include <shelf/weights/model_load_options.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace shelf {
namespace runtime {

class PipelineStageModel {
public:
    PipelineStageModel(const PipelineStageModel&) = delete;
    PipelineStageModel& operator=(const PipelineStageModel&) = delete;
    virtual ~PipelineStageModel() = default;

    virtual const ModelGeometry& geometry() const = 0;
    virtual const KvGeometry& kv_geometry() const = 0;
    virtual const state::GdnStatePoolLayout& gdn_layout() const = 0;
    virtual const scheduling::StopTokens& stop_tokens() const = 0;

    virtual std::uint64_t weight_bytes() const = 0;
    virtual std::uint64_t host_pinned_bytes() const { return 0u; }
    virtual std::size_t token_row_ffn_size() const = 0;
    virtual std::size_t ffn_workspace_reserve_bytes(std::size_t max_batch_rows) const = 0;
    virtual bool uses_exl3_linear() const = 0;
    virtual std::uint32_t pipeline_hidden_width() const { return 0u; }

    virtual shelf::Result<ExecutorPlan> plan_executor(
        std::uint32_t max_sequences,
        const ExecutorConfig& config) const = 0;

    virtual shelf::Result<Executor> create_executor(
        SequenceSlotPool& sequence_pool,
        GdnStatePool& gdn_state_pool,
        PagedKVPool& kv_pool,
        gpu::GpuArena& arena,
        const ExecutorConfig& config) const = 0;

protected:
    PipelineStageModel() = default;
};

using PipelineStageModelBuilder =
    shelf::Result<std::unique_ptr<PipelineStageModel>> (*)(
        const std::string& model_dir,
        const PipelineStage& stage,
        gpu::GpuArena& arena,
        hipStream_t stream,
        const shelf::weights::ModelLoadOptions& load_options);

}  // namespace runtime
}  // namespace shelf
