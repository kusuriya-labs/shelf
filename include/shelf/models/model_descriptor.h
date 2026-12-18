#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/runtime_tuning.h>
#include <shelf/core/status.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/loop_gate.h>
#include <shelf/runtime/model_geometry.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/rope_profile.h>
#include <shelf/runtime/tp/pipeline_stage_model.h>
#include <shelf/runtime/tp/tp_execution.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/pinned_host_arena.h>
#include <shelf/weights/weight_store.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace shelf::qwen35 {
class Qwen35Model;
struct LoopedAdapterWeights;
}
namespace shelf::qwen35::moe {
class Qwen35MoeModel;
}
namespace shelf::qwen4 {
struct Qwen4LoopedAdapterWeights;
}
namespace shelf::qwen4::exp {
class Qwen4ExpModel;
using Qwen4ExpLoopedAdapterWeights = ::shelf::qwen4::Qwen4LoopedAdapterWeights;
}
namespace shelf::qwen4::moe {
class Qwen4MoeModel;
}
namespace shelf::runtime {
struct TpCoordinatorConfig;
}

namespace shelf::models {

struct ParallelCapabilities {
    bool supports_tp = false;
    bool supports_pp = false;
    bool supports_ep = false;
    std::uint32_t pipeline_hidden_width = 0u;
    runtime::TpCombineBackend preferred_tp_combine = runtime::TpCombineBackend::Event;
};

struct SpecDecodeCapabilities {
    bool supports_dflash2 = false;
    bool dflash2_requires_host_token_ids = false;
    bool dflash2_supports_private_weights = true;
    std::uint32_t dflash2_max_drafts = 0u;
    bool supports_embedded_drafter = false;
    bool has_embedded_mtp_weights = false;
    std::uint32_t default_mtp_drafts = 7u;
    std::uint32_t embedded_drafter_hidden_width = 0u;
    bool embedded_drafter_per_rank = false;
};

struct ModelCapabilities {
    std::string family_id;
    std::string display_name;
    ParallelCapabilities parallel{};
    SpecDecodeCapabilities spec{};
    bool supports_prefix_cache = true;
    bool supports_looped_adapter = false;
    bool supports_rotg4_kv = true;
    std::uint32_t max_context_limit = 0u;
    bool fixed_auto_context = false;
    bool allow_rope_override = true;
    std::string embed_tensor_name;
    std::string lm_head_tensor_name;
    bool tie_word_embeddings = false;
};

struct ModelProbeResult {
    ModelCapabilities capabilities{};
    runtime::ModelGeometry geometry{};
    ModelClass model_class = ModelClass::Dense;
    std::vector<runtime::EffectiveRopeProfile> default_rope_profiles;
    std::vector<state::StateSpec> required_states;
};

struct ModelLoadConfig {
    std::string model_dir;
    bool verify_payload_crc = false;
    bool load_embedded_drafter = false;
    std::string external_drafter_dir;
    std::string loop_adapter_path;
    std::uint32_t loop_depth = 1u;
    std::uint32_t moe_host_experts = 0u;
    bool moe_cpu_hybrid = false;
    std::optional<bool> lm_head_int8_w32;
    std::uint64_t ple_hot_cache_bytes = 0u;
    core::RuntimeTuning tuning{};
};

struct ModelMemoryReport {
    std::uint64_t vram_weight_bytes = 0u;
    std::uint64_t host_pinned_embedding_bytes = 0u;
    std::uint64_t host_pinned_table_bytes = 0u;
    std::uint64_t host_offload_expert_bytes = 0u;
};

class IModelInstance {
public:
    virtual ~IModelInstance() = default;

    virtual const ModelCapabilities& capabilities() const noexcept = 0;
    virtual const runtime::ModelGeometry& geometry() const noexcept = 0;
    virtual ModelFamily family() const noexcept = 0;
    virtual bool runs_grouped_experts() const noexcept = 0;
    virtual const shelf::qwen_hybrid::QwenHybridConfig& hybrid_config() const noexcept = 0;

    virtual std::vector<state::StateSpec> state_specs(std::uint32_t max_seq_len) const = 0;
    virtual ModelMemoryReport memory_report() const noexcept = 0;
    virtual shelf::weights::Exl3LinearShape exl3_linear_shape() const = 0;
    virtual std::vector<weights::FormatWorkspaceRequirement> workspace_requirements(
        std::uint32_t max_batch_rows) const = 0;

    virtual Result<runtime::ModelDefinition> build_model_definition(
        const runtime::ExecutorConfig& config) const = 0;

    virtual const weights::MatrixWeight& embed_tokens() const noexcept = 0;
    virtual const weights::MatrixWeight& lm_head() const noexcept = 0;

    virtual bool has_mtp_block() const noexcept { return false; }
    virtual std::uint32_t mtp_token_hidden_width() const noexcept { return 0u; }
    virtual Result<runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const runtime::mtp::MtpDrafterConfig& options,
        const weights::MatrixWeight* lm_head_override = nullptr) const {
        (void)options;
        (void)lm_head_override;
        return Status::unsupported("model has no embedded drafter", __FILE__, __LINE__);
    }
    virtual std::size_t mtp_drafter_reserve_bytes(
        const runtime::mtp::MtpDrafterConfig& options) const {
        (void)options;
        return 0u;
    }
    virtual std::size_t mtp_spec_batch_reserve_bytes(
        const runtime::mtp::MtpDrafterConfig& options,
        std::size_t max_requests) const {
        (void)options;
        (void)max_requests;
        return 0u;
    }
    virtual std::size_t mtp_spec_state_extra_bytes(
        std::uint32_t max_seq_len,
        std::size_t spec_rows) const noexcept {
        (void)max_seq_len;
        (void)spec_rows;
        return 0u;
    }

    virtual Status load_looped_adapter(
        const std::string& adapter_path,
        const std::string& model_dir,
        std::uint32_t loop_depth,
        gpu::GpuArena& arena,
        hipStream_t stream) {
        (void)adapter_path;
        (void)model_dir;
        (void)loop_depth;
        (void)arena;
        (void)stream;
        return Status::unsupported("model does not support looped adapter", __FILE__, __LINE__);
    }
    virtual bool has_looped_adapter() const noexcept { return false; }
    virtual float resolve_loop_cd_alpha(
        std::uint32_t loop_depth,
        runtime::LoopGateMode gate,
        float requested_alpha) const noexcept {
        if (loop_depth < 2u || gate == runtime::LoopGateMode::Off) return 0.0f;
        return runtime::resolve_effective_loop_cd_alpha(loop_depth, gate, requested_alpha);
    }
    virtual std::uint32_t effective_attention_layers(std::uint32_t loop_depth) const noexcept = 0;
    virtual std::uint32_t effective_gdn_layers(std::uint32_t loop_depth) const noexcept = 0;

    virtual const shelf::qwen35::Qwen35Model* dense_model() const noexcept { return nullptr; }
    virtual const shelf::qwen35::moe::Qwen35MoeModel* moe_model() const noexcept { return nullptr; }
    virtual const shelf::qwen4::exp::Qwen4ExpModel* qwen4exp_model() const noexcept { return nullptr; }
    virtual const shelf::qwen4::moe::Qwen4MoeModel* qwen4moe_model() const noexcept { return nullptr; }
    virtual const shelf::qwen35::LoopedAdapterWeights* looped_adapter() const noexcept {
        return nullptr;
    }
    virtual const shelf::qwen4::exp::Qwen4ExpLoopedAdapterWeights*
    qwen4exp_looped_adapter() const noexcept {
        return nullptr;
    }
};

struct ConfigJsonDocument;

struct ModelDescriptor {
    const char* family_id = "";
    bool (*matches_config)(const ConfigJsonDocument& config_json) = nullptr;
    Result<ModelProbeResult> (*probe)(const std::string& model_dir,
                                      const ConfigJsonDocument& config_json) = nullptr;
    Result<std::optional<runtime::EffectiveRopeProfile>> (*resolve_rope)(
        const std::string& model_dir,
        const std::string& rope_factor,
        std::uint32_t max_seq_len) = nullptr;
    Result<std::unique_ptr<IModelInstance>> (*load)(
        const ModelLoadConfig& config,
        gpu::GpuArena& arena,
        weights::PinnedHostArena* host_arena,
        hipStream_t stream) = nullptr;
    Status (*select_tp_rank_builder)(
        const std::string& model_dir,
        runtime::TpCoordinatorConfig& config) = nullptr;
    Result<runtime::PipelineStageModelBuilder> (*select_pipeline_stage_builder)(
        const std::string& model_dir) = nullptr;
    Result<AutoParallelConfig> (*resolve_auto_parallel)(
        const std::string& model_dir,
        std::uint32_t device_count) = nullptr;
};

const std::vector<const ModelDescriptor*>& registered_model_descriptors();

Result<const ModelDescriptor*> find_model_descriptor(const std::string& model_dir);

Status validate_backbone_tp(const std::string& model_dir, std::uint32_t degree);

Result<ModelProbeResult> probe_model(const std::string& model_dir, bool inspect_mtp = false);

Result<std::unique_ptr<IModelInstance>> load_model_instance(
    const ModelLoadConfig& config,
    gpu::GpuArena& arena,
    weights::PinnedHostArena* host_arena,
    hipStream_t stream);

ModelCapabilities default_capabilities_for_class(ModelClass model_class);

Status validate_session_config(const ModelCapabilities& caps,
                               const ModelRuntimeRequest& request);

std::unique_ptr<IModelInstance> borrow_model_instance(const shelf::qwen35::Qwen35Model& model);
std::unique_ptr<IModelInstance> borrow_model_instance(const shelf::qwen35::moe::Qwen35MoeModel& model);
std::unique_ptr<IModelInstance> borrow_model_instance(const shelf::qwen4::exp::Qwen4ExpModel& model);
std::unique_ptr<IModelInstance> borrow_model_instance(const shelf::qwen4::moe::Qwen4MoeModel& model);

}
