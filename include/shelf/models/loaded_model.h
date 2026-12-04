#pragma once
#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/hunyuan_dense/model/config.h>
#include <shelf/models/hunyuan_dense/weights/model_weights.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35/runtime/executor.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/models/qwen35moe/model/qwen35moe_model.h>
#include <shelf/models/qwen4exp/model/qwen4exp_model.h>
#include <shelf/models/qwen4moe/model/qwen4moe_model.h>
#include <shelf/models/qwen4exp/runtime/moe_expert_cache.h>
#include <shelf/models/qwen35qsa/model/qwen35qsa_model.h>
#include <shelf/runtime/loop_gate.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace shelf::models {

class TpRankModel;
class PipelineStageModel;

struct HostMemoryBytes {
    std::uint64_t embedding = 0;
    std::uint64_t ple_table = 0;
    std::uint64_t offload_experts = 0;
};

// A loaded model and the one runtime entry that runs it. The family is decided once, when
// the directory is read; from there the model is lowered by its own family and handed to the
// executor as the shared lowered form, so the executor and the scheduler name no family.
//
// A borrowed instance (a tensor-parallel rank's model, which the coordinator owns) does not
// keep the weights alive: the caller must outlive it.
class LoadedModel final {
public:
    LoadedModel(const LoadedModel&) = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;
    LoadedModel(LoadedModel&&) noexcept = default;
    LoadedModel& operator=(LoadedModel&&) noexcept = default;
    ~LoadedModel() = default;

    // Reads config.json, loads with that family's loader, and validates it.
    static Result<LoadedModel> load(
        const std::string& model_dir,
        gpu::GpuArena& arena,
        hipStream_t stream,
        bool verify_payload_crc = false,
        bool load_mtp = false, const std::string& mtp_dir = {});

    static LoadedModel borrow(const shelf::qwen35::Qwen35Model& model);
    static LoadedModel borrow(const shelf::qwen35moe::Qwen35MoeModel& model);
    static LoadedModel borrow(const shelf::qwen4exp::Qwen4ExpModel& model);
    static LoadedModel borrow(const shelf::qwen4moe::Qwen4MoeModel& model);
    static LoadedModel borrow(const shelf::qwen35qsa::Qwen35QsaModel& model);

    // Family selection for a rank / stage model stays here; callers outside this layer
    // receive a borrowed handle and never branch on the family.
    static LoadedModel borrow_rank_model(const TpRankModel& model);
    static LoadedModel borrow_stage_model(const PipelineStageModel& model);

    [[nodiscard]]
    ModelFamily family() const noexcept {
        if (inkling2_ != nullptr) return ModelFamily::Inkling2;
        if (hunyuan_ != nullptr) return ModelFamily::HunyuanDense;
        if (plamo_ != nullptr) return ModelFamily::Plamo3;
        if (qwen4moe_ != nullptr) return ModelFamily::Qwen4Moe;
        if (qwen4exp_ != nullptr) return ModelFamily::Qwen4Exp;
        if (qsa_ != nullptr) return ModelFamily::Qsa;
        return dense_ != nullptr ? ModelFamily::Dense : ModelFamily::Moe;
    }

    // True when the model's FFN runs on grouped expert rows, which is the case the executor
    // workspace estimate cannot take from a dense intermediate width.
    [[nodiscard]]
    bool runs_grouped_experts() const noexcept {
        return moe_ != nullptr || qwen4exp_ != nullptr || qwen4moe_ != nullptr;
    }

    [[nodiscard]]
    const shelf::qwen_hybrid::QwenHybridConfig& hybrid_config() const noexcept;

    [[nodiscard]]
    const shelf::weights::MatrixWeight& embed_tokens() const noexcept;

    [[nodiscard]]
    const shelf::weights::MatrixWeight& lm_head() const noexcept;

    // Null unless the model is the dense family. Tensor parallel and the drafter's target
    // glue use it; a model with grouped experts has no dense model to reach.
    [[nodiscard]]
    const shelf::qwen35::Qwen35Model* dense_model() const noexcept {
        return dense_;
    }

    // Null unless the model's FFN runs on grouped expert rows.
    [[nodiscard]]
    const shelf::qwen35moe::Qwen35MoeModel* moe_model() const noexcept {
        return moe_;
    }

    [[nodiscard]]
    const shelf::qwen4exp::Qwen4ExpModel* qwen4exp_model() const noexcept {
        return qwen4exp_;
    }

    [[nodiscard]]
    const shelf::qwen4moe::Qwen4MoeModel* qwen4moe_model() const noexcept {
        return qwen4moe_;
    }

    // Null unless the model declares QSA block-sparse attention.
    [[nodiscard]]
    const shelf::qwen35qsa::Qwen35QsaModel* qsa_model() const noexcept {
        return qsa_;
    }

    Status load_looped_adapter(
        const std::string& adapter_path,
        const std::string& model_dir,
        std::uint32_t loop_depth,
        gpu::GpuArena& arena,
        hipStream_t stream);

    [[nodiscard]]
    const shelf::qwen35::LoopedAdapterWeights* looped_adapter() const noexcept {
        return dense_ != nullptr ? dense_->looped_adapter() : nullptr;
    }

    [[nodiscard]]
    const shelf::qwen4exp::Qwen4ExpLoopedAdapterWeights* qwen4exp_looped_adapter() const noexcept {
        return qwen4exp_ != nullptr ? qwen4exp_->looped_adapter() : nullptr;
    }

    [[nodiscard]]
    bool has_looped_adapter() const noexcept {
        return looped_adapter() != nullptr || qwen4exp_looped_adapter() != nullptr;
    }

    [[nodiscard]]
    float resolve_loop_cd_alpha(
        std::uint32_t loop_depth,
        shelf::runtime::LoopGateMode gate,
        float requested_alpha) const noexcept;

    [[nodiscard]]
    std::uint32_t effective_attention_layers(std::uint32_t loop_depth) const noexcept;

    [[nodiscard]]
    std::uint32_t effective_gdn_layers(std::uint32_t loop_depth) const noexcept;

    // Largest rotated-domain linear this model runs, which sizes the EXL3 staging planes.
    [[nodiscard]]
    shelf::weights::Exl3LinearShape exl3_linear_shape() const;

    // Page-locked host bytes the model holds outside the arena: the embedding table today.
    [[nodiscard]]
    std::uint64_t host_pinned_bytes() const noexcept;

    // Host bytes held outside the arena, split by purpose for the memory plan.
    [[nodiscard]]
    HostMemoryBytes host_memory_bytes() const noexcept;

    // The arena bytes the executor needs: the shared part plus, for grouped experts, the
    // group-row planes and the routing plan.
    [[nodiscard]]
    std::size_t executor_reserve_bytes(std::size_t max_batch_rows,
                                       std::size_t max_scheduled_requests,
                                       std::size_t max_scheduled_output_rows,
                                       std::size_t target_hidden_tap_count,
                                       std::size_t tp_size,
                                       std::size_t max_context_tokens) const;

    // Arena bytes the prefix cache allocates for the state it captures, on top of what
    // prefix_cache_bytes() reports. The plan must include it before the KV pool is sized,
    // because the capture pool is allocated after the KV pool is fixed.
    [[nodiscard]]
    std::size_t prefix_capture_state_bytes(std::size_t capture_slots,
                                           std::size_t max_context_tokens) const;

    Result<shelf::qwen35::ExecutorPlan> plan_executor(
        std::uint32_t max_sequences,
        const shelf::qwen35::ExecutorConfig& config) const;

    Result<shelf::qwen35::Executor> create_executor_from_plan(
        shelf::qwen35::ExecutorPlan&& plan,
        shelf::qwen35::SequenceSlotPool& sequence_pool,
        shelf::qwen35::GdnStatePool& gdn_state_pool,
        shelf::qwen35::PagedKVPool& kv_pool,
        gpu::GpuArena& arena) const;

    Result<shelf::qwen35::Executor> create_executor(
        shelf::qwen35::SequenceSlotPool& sequence_pool,
        shelf::qwen35::GdnStatePool& gdn_state_pool,
        shelf::qwen35::PagedKVPool& kv_pool,
        gpu::GpuArena& arena,
        const shelf::qwen35::ExecutorConfig& config) const;

    const shelf::inkling2::ModelWeights& inkling2_weights() const noexcept { return *inkling2_; }
    Result<shelf::inkling2::Executor> create_inkling2_executor(
        gpu::GpuArena& arena, std::size_t max_tokens, hipStream_t stream) const;

    // True when the checkpoint's own MTP block was loaded. That block is the drafter for
    // speculative decode; a model that was loaded without it has none.
    [[nodiscard]]
    bool has_mtp_block() const noexcept;

    // Width of the hidden the model exposes to the MTP block. Zero means the model's
    // hidden size. Qwen4Exp exposes the pre-mixer wide residual (hc * hidden).
    [[nodiscard]]
    std::uint32_t mtp_token_hidden_width() const noexcept;

    // The drafter input: this model's geometry and embedding, and its MTP block lowered by
    // the family that loaded it. Fails when there is no block, so a caller cannot ask for
    // speculative decode on a checkpoint that does not carry one.
    Result<shelf::runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const shelf::runtime::mtp::MtpDrafterConfig& options,
        const shelf::weights::MatrixWeight* lm_head_override = nullptr) const;

    // Arena bytes the drafter needs, with the executor terms this model's FFN adds at the
    // drafter's row count.
    [[nodiscard]]
    std::size_t mtp_drafter_reserve_bytes(
        const shelf::runtime::mtp::MtpDrafterConfig& options) const;

    // The arena the batched MTP serve needs: one drafter per concurrent request plus the
    // shared per-rank history / compact log.
    [[nodiscard]]
    std::size_t mtp_spec_batch_reserve_bytes(
        const shelf::runtime::mtp::MtpDrafterConfig& options,
        std::size_t max_requests) const;

private:
    LoadedModel() = default;

    std::shared_ptr<const shelf::inkling2::ModelWeights> inkling2_;
    shelf::qwen_hybrid::QwenHybridConfig inkling2_geometry_;
    struct HunyuanDenseModel {
        shelf::hunyuan_dense::Config config;
        shelf::qwen_hybrid::QwenHybridConfig hybrid;
        shelf::hunyuan_dense::ModelWeights weights;
    };
    std::unique_ptr<HunyuanDenseModel> hunyuan_;
    struct PlamoModel {
        shelf::plamo3::Config config;
        shelf::qwen_hybrid::QwenHybridConfig hybrid;
        shelf::plamo3::ModelWeights weights;
    };
    std::unique_ptr<PlamoModel> plamo_;
    std::unique_ptr<shelf::qwen35::Qwen35Model> owns_dense_;
    std::unique_ptr<shelf::qwen35moe::Qwen35MoeModel> owns_moe_;
    std::unique_ptr<shelf::qwen4exp::Qwen4ExpModel> owns_qwen4exp_;
    std::unique_ptr<shelf::qwen4moe::Qwen4MoeModel> owns_qwen4moe_;
    std::shared_ptr<shelf::qwen4exp::MoeExpertCache> moe_cache_;
    std::unique_ptr<shelf::qwen35qsa::Qwen35QsaModel> owns_qsa_;
    const shelf::qwen35::Qwen35Model* dense_ = nullptr;
    const shelf::qwen35moe::Qwen35MoeModel* moe_ = nullptr;
    const shelf::qwen4exp::Qwen4ExpModel* qwen4exp_ = nullptr;
    const shelf::qwen4moe::Qwen4MoeModel* qwen4moe_ = nullptr;
    const shelf::qwen35qsa::Qwen35QsaModel* qsa_ = nullptr;
};

}  // namespace shelf::models
