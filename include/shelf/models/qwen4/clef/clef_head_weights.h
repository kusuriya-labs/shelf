#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/clef/clef_head_config.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf::qwen4::clef {

struct ClefNormHost {
    std::vector<bf16_t> weight;
    std::vector<bf16_t> bias;
};

struct ClefLinearHost {
    std::vector<bf16_t> weight;
    std::vector<bf16_t> bias;
};

struct ClefEvidenceLayerHost {
    ClefNormHost query_norm;
    ClefNormHost memory_norm;
    ClefLinearHost attn_in_proj;
    ClefLinearHost attn_out_proj;
    ClefNormHost ff_norm;
    ClefLinearHost ff_0;
    ClefLinearHost ff_3;
};

struct ClefDecoderLayerHost {
    ClefNormHost norm1;
    ClefLinearHost self_attn_in_proj;
    ClefLinearHost self_attn_out_proj;
    ClefNormHost norm2;
    ClefLinearHost cross_attn_in_proj;
    ClefLinearHost cross_attn_out_proj;
    ClefNormHost norm3;
    ClefLinearHost linear1;
    ClefLinearHost linear2;
};

struct ClefHeadHostWeights {
    ClefHeadConfig config{};
    ClefNormHost hidden_norm;
    std::vector<bf16_t> memory_projection;
    std::vector<bf16_t> question_projection;
    std::vector<bf16_t> option_question_projection;
    std::vector<bf16_t> global_projection;
    std::vector<bf16_t> option_context_projection;
    std::vector<bf16_t> option_lexical_projection;
    std::vector<bf16_t> type_embedding;
    std::vector<ClefEvidenceLayerHost> evidence_layers;
    ClefNormHost option_summary_norm;
    std::vector<ClefDecoderLayerHost> layers;
    ClefNormHost field_norm;
    ClefNormHost option_norm;
    ClefLinearHost residual_scorer_0;
    ClefLinearHost residual_scorer_3;
    float prior_logit_scale = 0.0f;
    float joint_logit_scale = 0.0f;
    float residual_gate = 0.0f;
};

struct ClefNormGpu {
    gpu::Tensor weight;
    gpu::Tensor bias;
};

struct ClefLinearGpu {
    gpu::Tensor weight;
    gpu::Tensor bias;
};

struct ClefEvidenceLayerGpu {
    ClefNormGpu query_norm;
    ClefNormGpu memory_norm;
    ClefLinearGpu attn_in_proj;
    ClefLinearGpu attn_out_proj;
    ClefNormGpu ff_norm;
    ClefLinearGpu ff_0;
    ClefLinearGpu ff_3;
};

struct ClefDecoderLayerGpu {
    ClefNormGpu norm1;
    ClefLinearGpu self_attn_in_proj;
    ClefLinearGpu self_attn_out_proj;
    ClefNormGpu norm2;
    ClefLinearGpu cross_attn_in_proj;
    ClefLinearGpu cross_attn_out_proj;
    ClefNormGpu norm3;
    ClefLinearGpu linear1;
    ClefLinearGpu linear2;
};

struct ClefHeadGpuWeights {
    ClefHeadConfig config{};
    ClefNormGpu hidden_norm;
    gpu::Tensor memory_projection;
    gpu::Tensor question_projection;
    gpu::Tensor option_question_projection;
    gpu::Tensor global_projection;
    gpu::Tensor option_context_projection;
    gpu::Tensor option_lexical_projection;
    gpu::Tensor type_embedding;
    std::vector<ClefEvidenceLayerGpu> evidence_layers;
    ClefNormGpu option_summary_norm;
    std::vector<ClefDecoderLayerGpu> layers;
    ClefNormGpu field_norm;
    ClefNormGpu option_norm;
    ClefLinearGpu residual_scorer_0;
    ClefLinearGpu residual_scorer_3;
    float prior_logit_scale = 0.0f;
    float joint_logit_scale = 0.0f;
    float residual_gate = 0.0f;
    std::size_t resident_bytes = 0;
};

std::size_t clef_head_expected_tensor_count(const ClefHeadConfig& config) noexcept;
std::size_t clef_head_weights_bytes(const ClefHeadConfig& config) noexcept;

Result<ClefHeadHostWeights> load_clef_head_host_weights(
    const std::string& model_dir,
    std::uint32_t expected_hidden_size = 0u);

Result<ClefHeadGpuWeights> load_clef_head_gpu_weights(
    const std::string& model_dir,
    std::uint32_t expected_hidden_size,
    gpu::GpuArena& arena,
    hipStream_t stream);

}
