#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/model_descriptor.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/loop_gate.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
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

class LoadedModel final {
public:
    LoadedModel(const LoadedModel&) = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;
    LoadedModel(LoadedModel&&) noexcept = default;
    LoadedModel& operator=(LoadedModel&&) noexcept = default;
    ~LoadedModel() = default;

    static Result<LoadedModel> load(
        const ModelLoadConfig& config,
        gpu::GpuArena& arena,
        hipStream_t stream);

    static Result<LoadedModel> load(
        const std::string& model_dir,
        gpu::GpuArena& arena,
        hipStream_t stream,
        bool verify_payload_crc = false,
        bool load_mtp = false,
        const std::string& mtp_dir = {});

    static LoadedModel from_instance(std::unique_ptr<IModelInstance> instance);

    static LoadedModel borrow(const shelf::qwen35::Qwen35Model& model);
    static LoadedModel borrow(const shelf::qwen35::moe::Qwen35MoeModel& model);
    static LoadedModel borrow(const shelf::qwen4::exp::Qwen4ExpModel& model);
    static LoadedModel borrow(const shelf::qwen4::moe::Qwen4MoeModel& model);

    static LoadedModel borrow_rank_model(const TpRankModel& model);
    static LoadedModel borrow_stage_model(const PipelineStageModel& model);

    [[nodiscard]] const IModelInstance& instance() const noexcept { return *instance_; }
    [[nodiscard]] const ModelCapabilities& capabilities() const noexcept {
        return instance_->capabilities();
    }
    [[nodiscard]] const runtime::ModelGeometry& geometry() const noexcept {
        return instance_->geometry();
    }
    [[nodiscard]] ModelFamily family() const noexcept { return instance_->family(); }
    [[nodiscard]] bool runs_grouped_experts() const noexcept {
        return instance_->runs_grouped_experts();
    }
    [[nodiscard]] const shelf::qwen_hybrid::QwenHybridConfig& hybrid_config() const noexcept {
        return instance_->hybrid_config();
    }
    [[nodiscard]] const shelf::weights::MatrixWeight& embed_tokens() const noexcept {
        return instance_->embed_tokens();
    }
    [[nodiscard]] const shelf::weights::MatrixWeight& lm_head() const noexcept {
        return instance_->lm_head();
    }

    [[nodiscard]] const shelf::qwen35::Qwen35Model* dense_model() const noexcept {
        return instance_ != nullptr ? instance_->dense_model() : nullptr;
    }
    [[nodiscard]] const shelf::qwen35::moe::Qwen35MoeModel* moe_model() const noexcept {
        return instance_ != nullptr ? instance_->moe_model() : nullptr;
    }
    [[nodiscard]] const shelf::qwen4::exp::Qwen4ExpModel* qwen4exp_model() const noexcept {
        return instance_ != nullptr ? instance_->qwen4exp_model() : nullptr;
    }
    [[nodiscard]] const shelf::qwen4::moe::Qwen4MoeModel* qwen4moe_model() const noexcept {
        return instance_ != nullptr ? instance_->qwen4moe_model() : nullptr;
    }

    Status load_looped_adapter(
        const std::string& adapter_path,
        const std::string& model_dir,
        std::uint32_t loop_depth,
        gpu::GpuArena& arena,
        hipStream_t stream);

    [[nodiscard]] const shelf::qwen35::LoopedAdapterWeights* looped_adapter() const noexcept {
        return instance_ != nullptr ? instance_->looped_adapter() : nullptr;
    }
    [[nodiscard]] const shelf::qwen4::exp::Qwen4ExpLoopedAdapterWeights*
    qwen4exp_looped_adapter() const noexcept {
        return instance_ != nullptr ? instance_->qwen4exp_looped_adapter() : nullptr;
    }
    [[nodiscard]] bool has_looped_adapter() const noexcept {
        return instance_ != nullptr && instance_->has_looped_adapter();
    }

    [[nodiscard]] float resolve_loop_cd_alpha(
        std::uint32_t loop_depth,
        shelf::runtime::LoopGateMode gate,
        float requested_alpha) const noexcept;

    [[nodiscard]] std::uint32_t effective_attention_layers(
        std::uint32_t loop_depth) const noexcept;
    [[nodiscard]] std::uint32_t effective_gdn_layers(
        std::uint32_t loop_depth) const noexcept;

    [[nodiscard]] shelf::weights::Exl3LinearShape exl3_linear_shape() const;
    [[nodiscard]] std::uint64_t host_pinned_bytes() const noexcept;
    [[nodiscard]] HostMemoryBytes host_memory_bytes() const noexcept;
    [[nodiscard]] std::size_t prefix_capture_state_bytes(
        std::size_t capture_slots,
        std::size_t max_context_tokens) const;

    Result<shelf::runtime::ModelDefinition> build_model_definition(
        const shelf::runtime::ExecutorConfig& config) const;

    [[nodiscard]] bool has_mtp_block() const noexcept;
    [[nodiscard]] std::uint32_t mtp_token_hidden_width() const noexcept;

    Result<shelf::runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const shelf::runtime::mtp::MtpDrafterConfig& options,
        const shelf::weights::MatrixWeight* lm_head_override = nullptr) const;

    [[nodiscard]] std::size_t mtp_drafter_reserve_bytes(
        const shelf::runtime::mtp::MtpDrafterConfig& options) const;

    [[nodiscard]] std::size_t mtp_spec_batch_reserve_bytes(
        const shelf::runtime::mtp::MtpDrafterConfig& options,
        std::size_t max_requests) const;
    [[nodiscard]] std::size_t mtp_spec_state_extra_bytes(
        std::uint32_t max_seq_len,
        std::size_t spec_rows) const noexcept {
        return instance_ != nullptr
            ? instance_->mtp_spec_state_extra_bytes(max_seq_len, spec_rows)
            : 0u;
    }

private:
    LoadedModel() = default;

    std::unique_ptr<IModelInstance> instance_;
};

}
