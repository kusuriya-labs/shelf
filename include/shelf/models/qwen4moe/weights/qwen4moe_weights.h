#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen4_hybrid/config.h>
#include <shelf/models/common/qwen_hybrid/stage_range.h>
#include <shelf/models/qwen4exp/weights/qwen4exp_weights.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4moe {

// Qwen4 MoE reuses the Qwen4Exp weight layout: the backbone and hyper-connections are
// format-neutral MatrixWeight/Tensor values, so only the routed-expert loader differs
// (FP8 E4M3 with 128x128 block scales instead of EXL3/MXFP4).
using RankWeights = qwen4exp::Qwen4ExpRankWeights;
using LayerWeights = qwen4exp::Qwen4ExpLayerWeights;
using MoeWeights = qwen4exp::Qwen4ExpMoeWeights;
using MtpWeights = qwen4exp::Qwen4ExpMtpWeights;

struct LoadOptions {
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
    std::uint32_t ep_size = 1;
    std::uint32_t ep_rank = 0;
    bool ep_enabled = false;
    std::uint32_t backbone_tp_size = 0;
    std::uint32_t backbone_tp_rank = 0;
    bool verify_quantized_payload_crc = false;
    bool load_mtp = false;
    bool mtp_split = false;
    bool mtp_only = false;
    bool quantize_lm_head_int8_w32 = true;
    shelf::qwen_hybrid::PipelineStage stage;
};

// Converts the shared Qwen4 config into the Qwen4Exp lowering/config type. The lowering
// code is format-neutral; this keeps one geometry implementation for both checkpoints.
qwen4exp::Qwen4ExpTextConfig lowering_config(const qwen4_hybrid::Qwen4TextConfig& config);

// Logical checkpoint names this rank asks the HF reader for, excluding the PLE table.
std::vector<std::string> rank_logical_names(
    const qwen4_hybrid::Qwen4TextConfig& config, std::uint32_t tp_size,
    std::uint32_t tp_rank, bool load_mtp = false, bool mtp_only = false,
    const shelf::qwen_hybrid::PipelineStage& stage = {}, std::uint32_t ep_size = 0u,
    std::uint32_t ep_rank = 0u, bool mtp_split = false);

Result<RankWeights> load_rank(const std::string& model_dir, gpu::GpuArena& arena,
                              hipStream_t stream, const LoadOptions& options = {});

Status validate_rank(const RankWeights& weights,
                     const qwen4_hybrid::Qwen4TextConfig& config,
                     std::uint32_t tp_size, std::uint32_t tp_rank,
                     std::uint32_t ep_size = 0u, std::uint32_t ep_rank = 0u,
                     std::uint32_t expert_tp_size = 0u);

}  // namespace qwen4moe
}  // namespace shelf
