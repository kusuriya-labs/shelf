#pragma once

#include <shelf/runtime/tp/sequence_mirrors.h>

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/gpu_memory_manager.h>
#include <shelf/runtime/rope_profile.h>
#include <shelf/runtime/parallel/stage_range.h>
#include <shelf/runtime/tp/pipeline_stage_model.h>
#include <shelf/weights/model_load_options.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/local_runtime.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/runtime/tp/tp_batch_hook.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace shelf {
namespace runtime {

using ::shelf::runtime::PipelineStage;
using ::shelf::runtime::StageRange;


struct PipelineStageRuntimeConfig {
    std::string model_dir;
    PipelineStage stage;
    int device_id = 0;
    std::uint32_t max_batch_rows = 0;
    std::uint32_t max_scheduled_requests = 0;
    std::uint32_t max_scheduled_output_rows = 0;
    std::uint32_t max_seq_len = 16;
    bool allow_auto_shrink_context = false;
    std::uint32_t page_tokens = 16;
    std::uint32_t pipeline_hidden_width = 0;
    KVCacheDType kv_cache_dtype = KVCacheDType::BF16;
    ::shelf::kernel::RotG4KVCacheFormat rotg4_kv_format{};
    gpu::GpuArena* arena = nullptr;
    hipStream_t stream = nullptr;
    std::size_t working_set_reserve_bytes = 0;
    std::uint32_t kv_pool_pages = 0;
    std::uint32_t kv_vram_tokens = state::kv_vram_tokens_override();
    std::uint32_t kv_vram_sink_tokens = state::kDefaultVramSinkTokens;
    state::FarLruConfig kv_l2_cache{};
    ::shelf::runtime::EffectiveRopeProfile rope_profile;
    ::shelf::weights::ModelLoadOptions load_options;
    PipelineStageModelBuilder build_stage_model = nullptr;
    // Empty devices keeps the stage on a single executor. A populated config runs the stage
    // as a tensor-parallel group; the group width is tp.devices.size().
    TpCoordinatorConfig tp;
};

class PipelineStageRuntime {
public:
    static Result<std::unique_ptr<PipelineStageRuntime>> create(
        const PipelineStageRuntimeConfig& config);
    ~PipelineStageRuntime() noexcept;

    PipelineStageRuntime(const PipelineStageRuntime&) = delete;
    PipelineStageRuntime& operator=(const PipelineStageRuntime&) = delete;

    int device_id() const noexcept { return device_id_; }
    hipStream_t stream() const noexcept { return stream_; }
    gpu::GpuArena& arena() { return tp_ ? tp_->rank(0).arena() : local_.arena(); }
    const PipelineStageModel& model() const { return *model_; }
    const ModelGeometry& geometry() const;
    const KvGeometry& kv_geometry() const;
    const state::GdnStatePoolLayout& gdn_layout() const;
    const scheduling::StopTokens& stop_tokens() const;
    std::size_t host_pinned_bytes() const;
    SequenceSlotPool& sequence_pool() {
        return tp_ ? tp_->rank(0).sequence_pool() : local_.sequence_pool();
    }
    GdnStatePool& gdn_pool() {
        return tp_ ? tp_->rank(0).gdn_pool() : local_.gdn_pool();
    }
    PagedKVPool& kv_pool() { return tp_ ? tp_->rank(0).kv_pool() : local_.kv_pool(); }
    Executor& executor() { return tp_ ? tp_->rank(0).executor() : local_.executor(); }
    // The local execution unit this stage owns; null when the stage runs as a TP group.
    LocalRuntime* local() noexcept { return tp_ ? nullptr : &local_; }
    const LocalRuntime* local() const noexcept { return tp_ ? nullptr : &local_; }
    TpCoordinator* tp() { return tp_.get(); }
    const TpCoordinator* tp() const { return tp_.get(); }
    const PipelineStage& stage() const noexcept { return stage_; }
    std::uint32_t kv_pool_pages() const;
    // The usable KV tokens this stage's pool can address, excluding the sink page.
    std::uint32_t kv_usable_tokens() const;
    // Arena bytes free for this stage's KV pool once the executor and other future reserves
    // are subtracted. It excludes the topology's planning safety margin, so it is the real
    // ceiling an inherited page count must fit.
    std::size_t kv_budget_bytes() const noexcept { return kv_budget_bytes_; }

private:
    PipelineStageRuntime() = default;

    int device_id_ = -1;
    hipStream_t stream_ = nullptr;
    std::unique_ptr<PipelineStageModel> model_;
    LocalRuntime local_;
    std::unique_ptr<TpCoordinator> tp_;
    PipelineStage stage_;
    std::size_t kv_budget_bytes_ = 0;
};

struct PipelineParallelConfig {
    std::string model_dir;
    std::vector<int> devices;
    std::vector<StageRange> stages;
    // One entry per stage. An empty entry keeps that stage on a single device; a populated
    // entry runs the stage as a tensor-parallel group.
    std::vector<TpCoordinatorConfig> stage_tp;
    std::uint32_t max_batch_rows = 0;
    std::uint32_t max_scheduled_requests = 0;
    std::uint32_t max_scheduled_output_rows = 0;
    std::uint32_t max_seq_len = 16;
    bool allow_auto_shrink_context = false;
    std::uint32_t page_tokens = 16;
    std::uint32_t pipeline_hidden_width = 0;
    KVCacheDType kv_cache_dtype = KVCacheDType::BF16;
    ::shelf::kernel::RotG4KVCacheFormat rotg4_kv_format{};
    gpu::GpuMemoryManager* memory = nullptr;
    std::size_t working_set_reserve_bytes = 0;
    std::uint32_t kv_vram_tokens = state::kv_vram_tokens_override();
    std::uint32_t kv_vram_sink_tokens = state::kDefaultVramSinkTokens;
    state::FarLruConfig kv_l2_cache{};
    ::shelf::runtime::EffectiveRopeProfile rope_profile;
    ::shelf::weights::ModelLoadOptions load_options;
    PipelineStageModelBuilder build_stage_model = nullptr;
};

class PipelineParallelCoordinator final : public TpBatchHook {
public:
    static Result<std::unique_ptr<PipelineParallelCoordinator>> create(
        const PipelineParallelConfig& config);
    ~PipelineParallelCoordinator() noexcept;

    PipelineParallelCoordinator(const PipelineParallelCoordinator&) = delete;
    PipelineParallelCoordinator& operator=(const PipelineParallelCoordinator&) = delete;

    std::size_t stage_count() const noexcept { return stages_.size(); }
    PipelineStageRuntime& stage(std::size_t index) { return *stages_[index]; }
    const PipelineStageRuntime& stage(std::size_t index) const { return *stages_[index]; }

    bool has_sequence_registration(const PagedSequenceState& source) const override;
    Status on_sequence_created(const PagedSequenceState& source) override;
    Status on_sequence_released(const PagedSequenceState& source) override;
    Result<BatchExecutionOutput> on_execute(const ScheduledBatch& batch) override;
    Result<BatchExecutionOutput> on_execute(
        const ScheduledBatch& batch, const ExecuteBatchOptions* per_rank) override;

    std::string debug_report() const;

private:

    PipelineParallelCoordinator() = default;

    Status initialize(const PipelineParallelConfig& config);
    Status sync_mirror_state(const ScheduledBatch& batch);
    Result<BatchExecutionOutput> run_stages(std::span<const ScheduledBatch> batches, uint32_t rows);
    Status run_stage(std::size_t index, const ScheduledBatch& batch,
                     const uint16_t* input_hidden, std::size_t rows,
                     BatchExecutionOutput& output);

    std::vector<int> devices_;
    std::vector<std::unique_ptr<PipelineStageRuntime>> stages_;
    std::vector<MirrorRankPools> mirror_ranks_;
    SequenceMirrorMap mirrors_;
    void* host_hidden_ = nullptr;
    std::size_t host_hidden_bytes_ = 0;
    void* host_sampled_ = nullptr;
    std::size_t host_sampled_bytes_ = 0;
    std::uint32_t hidden_size_ = 0;
    std::uint32_t max_rows_ = 0;
    std::uint32_t max_outputs_ = 0;
    std::uint32_t page_tokens_ = 0;
    std::uint32_t usable_tokens_ = 0;
public:
    // The capacity every stage shares. It is the smallest usable capacity across the stages,
    // because all stages address the same sequence and page numbers.
    std::uint32_t usable_tokens() const noexcept { return usable_tokens_; }
    std::uint32_t page_tokens() const noexcept { return page_tokens_; }
};

}  // namespace runtime
}  // namespace shelf
