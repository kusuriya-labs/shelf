#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen35/model/looped_adapter.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/model/rope_profile.h>
#include <shelf/models/qwen35/model/tensor_parallel_context.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/loop_gate.h>
#include <shelf/runtime/execution/weight_table.h>

#include <cstdint>
#include <span>
#include <vector>

namespace shelf::qwen35 {

struct Qwen35DirectOptions {
    std::span<const uint32_t> hidden_taps;
    const Qwen35TensorParallelContext* tp = nullptr;
    bool tp_combine_f32 = false;
    EffectiveRopeProfile rope_profile;
    bool emit_normed_token_hidden = false;
    const LoopedAdapterWeights* looped_adapter = nullptr;
    uint32_t loop_depth = 1u;
    shelf::runtime::LoopGateMode loop_gate = shelf::runtime::LoopGateMode::Think;
    float loop_cd_alpha = 0.0f;
    uint32_t max_batch_rows = 16u;
    uint32_t max_output_rows = 16u;
};

struct DirectBuildResult {
    shelf::runtime::DirectForwardHooks hooks;
    std::vector<shelf::runtime::WeightSlot> weights;
    std::vector<shelf::runtime::StaticParameterSlot> parameters;
};

Result<DirectBuildResult> build_qwen35_direct_forward(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const Qwen35DirectOptions& options = {});

Result<DirectBuildResult> build_qwen35_mtp_direct_forward(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const EffectiveRopeProfile& rope_profile = {},
    const shelf::weights::MatrixWeight* lm_head_override = nullptr,
    uint32_t max_batch_rows = 16u,
    uint32_t max_output_rows = 16u);

}
