#pragma once

#include <shelf/core/memory/gpu_memory_manager.h>
#include <shelf/engine/compute_session.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/clef_head.h>
#include "shelf/models/qwen4/vision/vision_encoder.h" 
#include <shelf/models/tp_rank_model.h>
#include <shelf/models/tp_group.h>
#include <shelf/runtime/continuous_batcher.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/local_runtime.h>
#include <shelf/runtime/logit_bias.h>
#include <shelf/runtime/parallel/parallel_topology.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/tp/pipeline_parallel.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <memory>
#include <optional>
#include <string>

namespace shelf::engine {

struct ComputeSession::Impl {
    ComputeConfig config_;
    uint32_t exec_max_tokens_ = 0;
    double model_load_ms_ = 0.0;
    bool shutdown_ = false;
    bool auto_arena_ = false;
    runtime::JaLangMixHandle langmix_;
    runtime::LogitBiasHandle logit_bias_;
    std::size_t startup_available_bytes_ = 0;

    std::optional<runtime::ParallelTopology> topology_;
    std::optional<gpu::GpuMemoryManager> memory_;

    std::unique_ptr<models::TpGroup> tp_group_;
    std::vector<std::size_t> parallel_case_marks_;
    runtime::TpCoordinator* tp_coordinator_ = nullptr;
    std::unique_ptr<runtime::PipelineParallelCoordinator> pp_coordinator_;
    std::unique_ptr<models::LoadedModel> pp_model_;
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
    std::unique_ptr<models::qwen4::vision::VisionEncoder> vision_encoder_;

    runtime::LocalRuntime& local_runtime() {
        if (pp_coordinator_ != nullptr) {
            runtime::PipelineStageRuntime& stage = pp_coordinator_->stage(0);
            if (stage.local() != nullptr) return *stage.local();
            return stage.tp()->rank(0).local();
        }
        return borrowed_local_ != nullptr ? *borrowed_local_ : local_;
    }

    runtime::Executor& executor() { return local_runtime().executor(); }

    const models::LoadedModel& model() const {
        if (borrowed_model_ != nullptr) return *borrowed_model_;
        if (pp_model_ != nullptr) return *pp_model_;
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
