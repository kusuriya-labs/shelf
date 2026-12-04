#pragma once

#include <shelf/models/common/qwen4_hybrid/weights.h>
#include <shelf/models/qwen4exp/model/qwen4exp_config.h>
#include <vector>

namespace shelf {
namespace qwen4exp {

// Qwen3.8-Flash-Next and Qwen4-35B-A3B hold the same rank weight layout; only the routed
// expert plane encoding differs. The historical Qwen4Exp names stay as aliases.
using Qwen4ExpHyperConnectionWeights = ::shelf::qwen4_hybrid::Qwen4HyperConnectionWeights;
using Qwen4ExpAttentionWeights = ::shelf::qwen4_hybrid::Qwen4AttentionWeights;
using Qwen4ExpPleWeights = ::shelf::qwen4_hybrid::Qwen4PleWeights;
using Qwen4ExpExpertRange = ::shelf::qwen4_hybrid::Qwen4ExpertRange;
using Qwen4ExpMoeWeights = ::shelf::qwen4_hybrid::Qwen4MoeWeights;
using Qwen4ExpLayerWeights = ::shelf::qwen4_hybrid::Qwen4LayerWeights;
using Qwen4ExpMtpWeights = ::shelf::qwen4_hybrid::Qwen4MtpWeights;
using Qwen4ExpRankWeights = ::shelf::qwen4_hybrid::Qwen4RankWeights;
using Qwen4ExpLoadOptions = ::shelf::qwen4_hybrid::Qwen4LoadOptions;

std::vector<std::string> qwen4exp_rank_logical_names(
    const Qwen4ExpTextConfig& config, std::uint32_t tp_size, std::uint32_t tp_rank,
    bool load_mtp = false, bool mtp_only = false,
    const shelf::qwen_hybrid::PipelineStage& stage = {},
    std::uint32_t ep_size = 0u, std::uint32_t ep_rank = 0u, bool mtp_split = false);

using ::shelf::qwen4_hybrid::exl3_linear_shape;
using ::shelf::qwen4_hybrid::mtp_exl3_linear_shape;

// Loads one tensor-parallel rank of a Qwen4Exp checkpoint. The routed expert plane is
// EXL3 or MXFP4; a Qwen4-MoE checkpoint with FP8 E4M3 experts has its own loader.
Result<Qwen4ExpRankWeights> load_qwen4exp_rank(const std::string& model_dir,
                                               gpu::GpuArena& arena,
                                               hipStream_t stream,
                                               const Qwen4ExpLoadOptions& options = {});

Status validate_qwen4exp_rank(const Qwen4ExpRankWeights& weights,
                              const Qwen4ExpTextConfig& config,
                              std::uint32_t tp_size, std::uint32_t tp_rank,
                              std::uint32_t ep_size = 0u, std::uint32_t ep_rank = 0u,
                              std::uint32_t expert_tp_size = 0u);

Status validate_qwen4exp_stage(const Qwen4ExpRankWeights& weights,
                               const Qwen4ExpTextConfig& config,
                               const shelf::qwen_hybrid::PipelineStage& stage);

}  // namespace qwen4exp
}  // namespace shelf
