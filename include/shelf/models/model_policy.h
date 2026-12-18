#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/runtime/rope_profile.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf::models {

class TpRankModel;
class LoadedModel;

// The family classification the compute side may see without opening a family header.
enum class ModelClass : std::uint8_t {
    Dense,
    Moe,
    Qwen4Exp,
    Qwen4Moe,
    Plamo3,
    HunyuanDense,
};

enum class MtpMode : std::uint8_t {
    Auto = 0,
    ForceOn = 1,
    ForceOff = 2,
};

struct ModelRuntimeRequest {
    std::string model_dir;
    std::string rope_factor = "auto";
    std::uint32_t max_seq_len = 512;
    std::uint32_t tensor_parallel = 1;
    std::uint32_t expert_parallel = 1;
    std::uint32_t pipeline_parallel = 1;
    bool mtp = false;
    std::uint32_t mtp_drafts = 0;
    bool dflash2 = false;
    std::uint32_t dflash2_drafts = 7;
    bool private_target_weights = false;
    bool private_target_lm_head = true;
};

// The normalized configuration a model family hands back to the execution layer. The
// application never decides a family, a RoPE profile or a family-specific limit.
struct ResolvedModelOptions {
    ModelClass model_class = ModelClass::Dense;
    std::string display_family;
    std::uint32_t plamo_max_seq_len = 0;
    bool has_rope_profile = false;
    runtime::EffectiveRopeProfile rope_profile{};
    std::uint32_t max_seq_len = 512;
    std::uint32_t native_max_seq_len = 0;
    bool supports_rotg4_kv = false;
    bool supports_embedded_mtp = false;
    bool embedded_mtp_per_rank = false;
    bool has_embedded_mtp_weights = false;
    bool fixed_auto_context = false;
    bool dflash2_host_token_ids = false;
    bool supports_looped_adapter = false;
    bool private_target_weights = false;
    bool private_target_lm_head = true;
    std::uint32_t mtp_drafts = 7;
    std::uint32_t dflash2_drafts = 7;
    std::vector<std::string> notices;
};

struct AutoParallelConfig {
    std::uint32_t tensor_parallel = 1u;
    std::uint32_t expert_parallel = 1u;
    std::uint32_t backbone_tp = 0u;
};

Result<AutoParallelConfig> resolve_auto_parallel_config(const std::string& model_dir,
                                                        std::uint32_t device_count);

Result<ResolvedModelOptions> resolve_model_options(const ModelRuntimeRequest& request);

Status validate_model_runtime_options(const ModelRuntimeRequest& request,
                                      const ResolvedModelOptions& resolved);

// Family-specific checkpoint reads the execution layer needs but must not name.
std::uint32_t pipeline_hidden_width(const std::string& model_dir, ModelClass model_class);

std::size_t mtp_batch_reserve_bytes(
    const runtime::TpRankModel& model,
    const runtime::mtp::MtpDraftGeometry& draft_geometry,
    const runtime::MtpBatchReserveConfig& config,
    const state::GdnStatePoolLayout& layout,
    std::uint32_t tp_rank);

std::uint32_t max_mtp_drafts() noexcept;
std::uint32_t max_mtp_prefill_rows() noexcept;

struct MtpReserveRequest {
    std::uint32_t num_drafts = 7;
    std::uint32_t max_seq_len = 0;
    std::uint32_t page_tokens = 16;
    std::uint32_t max_batch_rows = 0;
    std::uint32_t window_tokens = 0;
    std::uint32_t sink_tokens = 0;
    kernel::KVCacheDType kv_dtype = kernel::KVCacheDType::BF16;
    runtime::EffectiveRopeProfile rope_profile{};
    std::uint32_t copy_drafts = 0u;
};

std::size_t mtp_drafter_reserve_bytes(const LoadedModel& model,
                                      const MtpReserveRequest& request,
                                      bool batched, std::size_t max_requests);

}  // namespace shelf::models
