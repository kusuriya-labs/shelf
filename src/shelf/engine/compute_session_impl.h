#pragma once

#include <shelf/core/memory/gpu_memory_manager.h>
#include <shelf/engine/compute_session.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/clef_head.h>
#include <shelf/models/vision_encoder.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/models/tp_group.h>
#include <shelf/runtime/continuous_batcher.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/local_runtime.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/runtime/tp/parallel_topology.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <memory>
#include <optional>
#include <string>

namespace shelf::engine {

struct MuseKvForkScratch {
    int device = -1;
    void* d_topk = nullptr;
    int32_t* d_yes_ids = nullptr;
    int32_t* d_no_ids = nullptr;
    void* d_judge_out = nullptr;
    void* h_topk_pinned = nullptr;
    int32_t* h_yes_ids_pinned = nullptr;
    int32_t* h_no_ids_pinned = nullptr;
    void* h_judge_out_pinned = nullptr;
    int32_t* h_sampled_pinned = nullptr;
    uint32_t max_branches = 0u;
    bool initialized = false;
};

Status ensure_muse_kv_fork_scratch(MuseKvForkScratch& scratch, int device) noexcept;
Status shutdown_muse_kv_fork_scratch(MuseKvForkScratch& scratch) noexcept;

struct ComputeSession::Impl {
    ComputeConfig config_;
    uint32_t exec_max_tokens_ = 0;
    double model_load_ms_ = 0.0;
    bool shutdown_ = false;
    bool auto_arena_ = false;
    runtime::JaLangMixHandle langmix_;
    runtime::LogitBiasHandle logit_bias_;
    std::size_t startup_available_bytes_ = 0;
    MuseKvForkScratch kv_fork_scratch_;

    std::optional<runtime::ParallelTopology> topology_;
    std::optional<gpu::GpuMemoryManager> memory_;

    std::unique_ptr<models::TpGroup> tp_group_;
    std::vector<std::size_t> parallel_case_marks_;
    runtime::TpCoordinator* tp_coordinator_ = nullptr;
    runtime::LocalRuntime* borrowed_local_ = nullptr;

    hipStream_t stream_ = nullptr;
    gpu::GpuArena* arena_ = nullptr;
    std::unique_ptr<models::LoadedModel> model_;
    const models::LoadedModel* borrowed_model_ = nullptr;
    runtime::LocalRuntime local_;
    std::unique_ptr<runtime::ContinuousBatcher> batcher_;
    std::optional<runtime::PrefixCache> prefix_cache_;
    std::string prefix_cache_error_;
    std::unique_ptr<models::ClefHeadSession> clef_head_;
    std::unique_ptr<models::VisionEncoderSession> vision_encoder_;
    bool vision_available_ = false;
    bool vision_uses_mrope_ = true;

    runtime::LocalRuntime& local_runtime() {
        return borrowed_local_ != nullptr ? *borrowed_local_ : local_;
    }

    runtime::Executor& executor() { return local_runtime().executor(); }

    const models::LoadedModel& model() const {
        if (borrowed_model_ != nullptr) return *borrowed_model_;
        return tp_group_ != nullptr ? tp_group_->model() : *model_;
    }

    state::SequenceSlotPool& slot_pool() { return local_runtime().sequence_pool(); }

    state::GdnStatePool& gdn_pool() { return local_runtime().gdn_pool(); }

    state::PagedKVPool& kv_pool() { return local_runtime().kv_pool(); }

    gpu::GpuArena& arena() { return local_runtime().arena(); }

    hipStream_t stream() const noexcept {
        return const_cast<Impl*>(this)->local_runtime().stream();
    }

    state::SequenceSlotPool& slot_pool() const {
        return const_cast<Impl*>(this)->slot_pool();
    }
    state::GdnStatePool& gdn_pool() const {
        return const_cast<Impl*>(this)->gdn_pool();
    }
    state::PagedKVPool& kv_pool() const {
        return const_cast<Impl*>(this)->kv_pool();
    }
    gpu::GpuArena& arena() const {
        return const_cast<Impl*>(this)->arena();
    }
};

}  // namespace shelf::engine
