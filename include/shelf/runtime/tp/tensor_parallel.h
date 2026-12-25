#pragma once

#include <shelf/runtime/tp/sequence_mirrors.h>

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/gpu_memory_manager.h>
#include <shelf/runtime/tp/parallel_topology.h>
#include <shelf/runtime/tp/tp_rank_model.h>
#include <shelf/weights/model_load_options.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/runtime/tp/tensor_parallel_context.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/local_runtime.h>
#include <shelf/runtime/memory_plan.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/tp/tp_batch_hook.h>
#include <shelf/runtime/dflash2/dflash2_reserve.h>
#include <shelf/runtime/dflash2/dflash2_spec_config.h>
#include <shelf/runtime/rope_profile.h>
#include <shelf/runtime/tp/tp_barrier_group.h>
#include <shelf/runtime/tp/tp_transports.h>

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <condition_variable>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace shelf {
namespace runtime {

using PrivateWeightLoader = std::function<Status(
    gpu::GpuArena&, hipStream_t, weights::MatrixWeight&, weights::MatrixWeight&)>;

using DrafterFootprintFn = std::function<::shelf::runtime::DFlash2Footprint(
    const ::shelf::runtime::DFlash2Config&,
    const ::shelf::runtime::DFlash2SpecDecoderConfig&,
    ::shelf::state::GdnStatePool&,
    std::size_t,
    std::size_t,
    uint32_t,
    std::size_t,
    bool,
    const ExecutorPlan&)>;

using MtpBatchReserveFn = std::function<std::size_t(
    const TpRankModel&,
    const ::shelf::runtime::mtp::MtpDraftGeometry&,
    const struct MtpBatchReserveConfig&,
    const ::shelf::state::GdnStatePoolLayout&,
    uint32_t)>;

using TpRankModelBuilder =
    ::shelf::Result<std::unique_ptr<TpRankModel>> (*)(
        const struct TpRankRuntimeConfig&, gpu::GpuArena&, hipStream_t);

// The batched MTP serve's arena, added to the rank's working-set reserve after the target
// executor estimate. The rank runtime computes it from the rank model it just loaded, so
// the app does not have to know the model's MTP geometry before the group exists.
struct MtpBatchReserveConfig {
    bool enabled = false;
    std::uint32_t num_drafts = 0;
    std::uint32_t max_seq_len = 0;
    std::uint32_t page_tokens = 0;
    std::uint32_t max_batch_rows = 0;
    std::uint32_t window_tokens = 0;
    std::uint32_t sink_tokens = 0;
    KVCacheDType kv_dtype = KVCacheDType::BF16;
    std::uint32_t max_requests = 0;
};

struct TpRankRuntimeConfig {
    std::string model_dir;
    TpRankModelBuilder build_rank_model = nullptr;
    DrafterFootprintFn drafter_footprint;
    MtpBatchReserveFn mtp_reserve;
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
    int device_id = 0;
    std::uint32_t max_batch_rows = 0;
    std::uint32_t max_scheduled_requests = 0;
    std::uint32_t max_scheduled_output_rows = 0;
    std::uint32_t max_seq_len = 16;
    bool allow_auto_shrink_context = false;
    std::uint32_t page_tokens = 16;
    KVCacheDType kv_cache_dtype = KVCacheDType::BF16;
    ::shelf::kernel::RotG4KVCacheFormat rotg4_kv_format{};
    gpu::GpuArena* arena = nullptr;
    hipStream_t stream = nullptr;
    std::size_t working_set_reserve_bytes = 0;
    std::uint32_t kv_pool_pages = 0;
    std::uint32_t kv_vram_tokens = state::kv_vram_tokens_override();
    std::uint32_t kv_vram_sink_tokens = state::kDefaultVramSinkTokens;
    state::FarLruConfig kv_l2_cache{};
    const DFlash2Config* drafter_config = nullptr;
    std::size_t drafter_weights_bytes = 0;
    std::uint32_t drafter_drafts = 0;
    std::uint32_t drafter_copy_drafts = 0;
    bool drafter_tree = false;
    std::uint32_t drafter_tree_extra = 0;
    std::uint32_t drafter_tree_budget = 0;
    std::uint32_t drafter_sessions = 0;
    std::uint32_t drafter_prefill_rows = 0;
    bool require_exact_logits = false;
    std::size_t drafter_lm_head_k = 0;
    bool prefix_cache = false;
    std::uint32_t prefix_checkpoints = 0;
    std::uint32_t prefix_spec_ring_bytes = 0;
    PrefixCacheStrategy prefix_strategy = PrefixCacheStrategy::Radix;
    PrefixCachePolicy prefix_policy = PrefixCachePolicy::Geometric;
    std::uint32_t prefix_slot_count = 0;
    std::uint32_t prefix_save_interval = 4096;
    PrivateWeightLoader load_private_weights;
    std::array<std::uint32_t, kMaxTargetHiddenTaps> target_hidden_taps{};
    std::uint32_t target_hidden_tap_count = 0;
    std::uint32_t tp_combine_f32 = 0;
    bool emit_normed_token_hidden = false;
    bool enable_vision = false;
    std::size_t vision_reserve_bytes = 0u;
    ::shelf::runtime::EffectiveRopeProfile rope_profile;
    ::shelf::weights::ModelLoadOptions load_options;
    bool load_mtp_layers = false;
    bool mtp_split = false;
    MtpBatchReserveConfig mtp_batch;
};

// One rank's memory plan. It is the same report the single-device runtime prints, so a
// tensor-parallel launch accounts for every rank through one contract.
using TpRankMemoryPlan = MemoryPlanReport;

class TpRankRuntime {
public:
    static Result<std::unique_ptr<TpRankRuntime>> create(
        const TpRankRuntimeConfig& config);
    ~TpRankRuntime() noexcept;

    TpRankRuntime(const TpRankRuntime&) = delete;
    TpRankRuntime& operator=(const TpRankRuntime&) = delete;

    int device_id() const noexcept { return local_.device_id(); }
    hipStream_t stream() const noexcept { return local_.stream(); }
    gpu::GpuArena& arena() { return local_.arena(); }
    // The rank's model, which owns the weights and states the rank's local geometry.
    const TpRankModel* rank_model() const { return model_.get(); }
    // The geometry the backbone, the state pools and the footprint are sized by. It is the
    // same whatever the FFN of a layer is.
    const ModelGeometry& geometry() const;
    const KvGeometry& kv_geometry() const;
    const state::GdnStatePoolLayout& gdn_layout() const;
    const scheduling::StopTokens& stop_tokens() const;
    const TensorParallelContext& context() const;
    SequenceSlotPool& sequence_pool() { return local_.sequence_pool(); }
    GdnStatePool& gdn_pool() { return local_.gdn_pool(); }
    PagedKVPool& kv_pool() { return local_.kv_pool(); }
    Executor& executor() { return local_.executor(); }
    // The one local execution unit this rank owns.
    LocalRuntime& local() noexcept { return local_; }
    const LocalRuntime& local() const noexcept { return local_; }

    weights::MatrixWeight& private_lm_head() { return private_lm_head_; }
    weights::MatrixWeight& private_embed_tokens() { return private_embed_tokens_; }

    std::uint64_t weight_bytes() const;
    std::uint64_t kv_bytes() const;
    std::size_t kv_budget_bytes() const noexcept { return kv_budget_bytes_; }
    std::uint64_t gdn_state_bytes() const;
    const TpRankMemoryPlan& memory_plan() const noexcept { return local_.memory_plan(); }
    // Usable KV tokens this rank can address, excluding the sink page.
    std::uint32_t kv_usable_tokens() const noexcept {
        return local_.memory_plan().kv_tokens;
    }

private:
    friend class TpCoordinator;
    struct PreparedRank;
    static Result<std::unique_ptr<PreparedRank>> prepare(const TpRankRuntimeConfig& config);
    static Result<std::unique_ptr<TpRankRuntime>> finalize(std::unique_ptr<PreparedRank> prepared);

    TpRankRuntime() = default;
    std::size_t kv_budget_bytes_ = 0;

    std::unique_ptr<TpRankModel> model_;
    LocalRuntime local_;
    weights::MatrixWeight private_lm_head_;
    weights::MatrixWeight private_embed_tokens_;
};

// The dense family's rank model builder: loads one rank through the dense tensor parallel
// weight load and states the rank's local widths from the dense config.


using TpRankModelPrefetch = void (*)(const std::string&);
using TpRankModelRelease = void (*)();

struct TpCoordinatorConfig {
    std::string model_dir;
    TpRankModelBuilder build_rank_model = nullptr;
    DrafterFootprintFn drafter_footprint;
    MtpBatchReserveFn mtp_reserve;
    TpRankModelPrefetch prefetch_rank_model = nullptr;
    TpRankModelRelease release_rank_model = nullptr;
    std::vector<int> devices;
    std::uint32_t tensor_parallel = 0;
    std::uint32_t max_batch_rows = 0;
    std::uint32_t max_scheduled_requests = 0;
    std::uint32_t max_scheduled_output_rows = 0;
    std::uint32_t max_seq_len = 16;
    bool allow_auto_shrink_context = false;
    std::uint32_t page_tokens = 16;
    KVCacheDType kv_cache_dtype = KVCacheDType::BF16;
    ::shelf::kernel::RotG4KVCacheFormat rotg4_kv_format{};
    gpu::GpuMemoryManager* memory = nullptr;
    std::size_t working_set_reserve_bytes = 0;
    std::uint32_t kv_pool_pages = 0;
    std::uint32_t kv_vram_tokens = state::kv_vram_tokens_override();
    std::uint32_t kv_vram_sink_tokens = state::kDefaultVramSinkTokens;
    state::FarLruConfig kv_l2_cache{};
    const DFlash2Config* drafter_config = nullptr;
    std::size_t drafter_weights_bytes = 0;
    std::uint32_t drafter_drafts = 0;
    std::uint32_t drafter_copy_drafts = 0;
    bool drafter_tree = false;
    std::uint32_t drafter_tree_extra = 0;
    std::uint32_t drafter_tree_budget = 0;
    std::uint32_t drafter_sessions = 0;
    std::uint32_t drafter_prefill_rows = 0;
    bool require_exact_logits = false;
    std::size_t drafter_lm_head_k = 0;
    bool prefix_cache = false;
    std::uint32_t prefix_checkpoints = 0;
    std::uint32_t prefix_spec_ring_bytes = 0;
    PrefixCacheStrategy prefix_strategy = PrefixCacheStrategy::Radix;
    PrefixCachePolicy prefix_policy = PrefixCachePolicy::Geometric;
    std::uint32_t prefix_slot_count = 0;
    std::uint32_t prefix_save_interval = 4096;
    PrivateWeightLoader load_private_weights;
    std::array<std::uint32_t, kMaxTargetHiddenTaps> target_hidden_taps{};
    std::uint32_t target_hidden_tap_count = 0;
    std::uint32_t tp_combine_f32 = 0;
    TpCombineBackend combine_backend = TpCombineBackend::Event;
    bool emit_normed_token_hidden = false;
    bool enable_vision = false;
    std::size_t vision_reserve_bytes = 0u;
    std::vector<std::size_t> vision_reserve_bytes_per_rank;
    ::shelf::runtime::EffectiveRopeProfile rope_profile;
    ::shelf::weights::ModelLoadOptions load_options;
    bool load_mtp_layers = false;
    bool mtp_split = false;
    MtpBatchReserveConfig mtp_batch;
};

class TpCoordinator final : public TpBatchHook {
public:
    static Result<std::unique_ptr<TpCoordinator>> create(
        const TpCoordinatorConfig& config);
    ~TpCoordinator() noexcept;
    Status shutdown();

    TpCoordinator(const TpCoordinator&) = delete;
    TpCoordinator& operator=(const TpCoordinator&) = delete;

    int tp_size() const noexcept { return static_cast<int>(ranks_.size()); }
    TpRankRuntime& rank(std::size_t index) { return *ranks_[index]; }
    bool peer_writable(std::size_t from, std::size_t to) const noexcept;
    const char* transport_name() const noexcept;
    // The capacity all ranks share after the per-rank plans are reconciled.
    std::uint32_t usable_kv_tokens() const noexcept { return kv_usable_tokens_; }
    std::size_t kv_budget_bytes() const noexcept { return kv_budget_bytes_; }
    std::uint32_t usable_kv_pages() const noexcept { return kv_usable_pages_; }

    Status on_prefix_restored(const PagedSequenceState& source,
                              std::span<const int32_t> tokens) override;

    uint32_t on_prefix_rank_count() override;
    uint32_t tp_rank_count() const override { return static_cast<uint32_t>(ranks_.size()); }
    int tp_rank_device(uint32_t rank) const override {
        return rank < ranks_.size() ? ranks_[rank]->device_id() : 0;
    }
    hipStream_t tp_rank_stream(uint32_t rank) const override {
        return rank < ranks_.size() ? ranks_[rank]->stream() : nullptr;
    }
    Status release_resident_decode() noexcept override;
    PagedSequenceState* on_prefix_rank_sequence(
        const PagedSequenceState& source, uint32_t rank) override;
    bool has_sequence_registration(const PagedSequenceState& source) const override;
    Status on_sequence_created(const PagedSequenceState& source) override;
    Status fork_sequence_mirrors(
        const PagedSequenceState& source,
        const PagedSequenceState& dst,
        std::uint32_t shared_prefix_limit_tokens);
    Status on_sequence_released(const PagedSequenceState& source) override;
    Result<BatchExecutionOutput> on_execute(const ScheduledBatch& batch) override;
    Result<BatchExecutionOutput> on_execute(const ScheduledBatch& batch,
                                            const ExecuteBatchOptions* per_rank) override;
    Status attach_aux_executor(Executor& executor, std::uint32_t rank) override;
    Result<BatchExecutionOutput> on_execute_aux(
        const ScheduledBatch& batch, std::span<const TpAuxRank> ranks,
        const ExecuteBatchOptions* per_rank) override;

    Status draft_sum(const shelf::runtime::TpSumTarget& target, hipStream_t stream, int rank);

    void abort(const Status& reason) noexcept;
    std::string debug_report() const;

private:
    struct Worker {
        std::mutex mutex;
        std::condition_variable cv;
        const ScheduledBatch* job = nullptr;
        Executor* executor = nullptr;
        const ExecuteBatchOptions* options = nullptr;
        bool job_pending = false;
        bool stop = false;
        bool done = true;
        Status status{Status::make_ok()};
        BatchExecutionOutput output;
        std::thread thread;

        Worker() : status(Status::make_ok()) {}
    };


    TpCoordinator() = default;

    Status initialize(const TpCoordinatorConfig& config);
    void worker_loop(std::size_t rank);
    Status sync_mirror_state(const ScheduledBatch& batch);
    Status run_rank_step(std::size_t rank, const ScheduledBatch& batch,
                         BatchExecutionOutput& output, Executor* executor,
                         const ExecuteBatchOptions* options);

    std::vector<int> devices_;
    std::vector<std::unique_ptr<TpRankRuntime>> ranks_;

    struct ReduceGroup {
        std::vector<int> devices;
        std::unique_ptr<::shelf::runtime::TpTransport> transport;
        std::unique_ptr<::shelf::runtime::TpBarrierGroup> barrier;
    };

    std::optional<ParallelTopology> topology_;
    std::vector<ReduceGroup> tp_groups_;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::vector<MirrorRankPools> mirror_ranks_;
    SequenceMirrorMap mirrors_;
    std::uint32_t kv_usable_tokens_ = 0;
    std::size_t kv_budget_bytes_ = 0;
    std::uint32_t kv_usable_pages_ = 0;
};

}
}
