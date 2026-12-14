#include <shelf/models/qwen4/model/megakernel_eligibility.h>

#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_options.h>
#include <shelf/kernels/fused/qwen4_35b/megakernel.h>
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>

namespace shelf {
namespace qwen4 {
namespace {

bool exl3_or_bf16(const shelf::weights::MatrixWeight& w) noexcept {
    return w.encoding == shelf::weights::MatrixEncoding::Bf16 ||
           w.encoding == shelf::weights::MatrixEncoding::Exl3;
}

bool embed_bf16_or_int8w32(const shelf::weights::MatrixWeight& w) noexcept {
    return w.encoding == shelf::weights::MatrixEncoding::Bf16 ||
           w.encoding == shelf::weights::MatrixEncoding::Int8W32;
}

bool lm_head_supported(const shelf::weights::MatrixWeight& w) noexcept {
    return exl3_or_bf16(w) ||
           (w.encoding == shelf::weights::MatrixEncoding::Int8W32 &&
            shelf::runtime::gpu_mcu::mcu_batch_decode_enabled());
}

}  // namespace

bool qwen4_35b_megakernel_capable(const Qwen4TextConfig& config,
                                  const moe::Qwen4MoeRankWeights& weights) noexcept {
    using namespace shelf::kernel;
    if (config.hidden_size != kQwen4_35bHidden ||
        config.num_hidden_layers != kQwen4_35bLayers ||
        config.hc_count != kQwen4_35bHc || config.hc_lowrank != kQwen4_35bLowrank ||
        config.ffn.num_experts != kQwen4_35bExperts ||
        config.ffn.num_experts_per_tok != kQwen4_35bTopK ||
        config.ffn.moe_intermediate_size != kQwen4_35bMoeInter ||
        config.ffn.shared_expert_intermediate_size != kQwen4_35bSharedInter) {
        return false;
    }
    if (weights.layers.size() != kQwen4_35bLayers ||
        weights.ffn.size() != kQwen4_35bLayers) {
        return false;
    }
    if (!embed_bf16_or_int8w32(weights.embed_tokens) || !lm_head_supported(weights.lm_head)) {
        return false;
    }
    for (std::size_t layer = 0; layer < weights.ffn.size(); ++layer) {
        const auto& ffn = weights.ffn[layer];
        if (ffn.experts.global_experts != kQwen4_35bExperts) return false;
        if (!exl3_or_bf16(ffn.router) || !exl3_or_bf16(ffn.gate_experts) ||
            !exl3_or_bf16(ffn.up_experts) || !exl3_or_bf16(ffn.down_experts)) {
            return false;
        }
    }
    return true;
}

bool qwen4_flashnext_megakernel_capable(const Qwen4TextConfig& config,
                                        const moe::Qwen4MoeRankWeights& weights) noexcept {
    using namespace shelf::kernel;
    if (config.hidden_size != kQwen4FlashNextHidden ||
        config.num_hidden_layers != kQwen4FlashNextLayers ||
        config.hc_count != kQwen4FlashNextHc ||
        config.hc_lowrank != kQwen4FlashNextLowrank ||
        config.ffn.num_experts != kQwen4FlashNextExperts ||
        config.ffn.num_experts_per_tok != kQwen4FlashNextTopK ||
        config.ffn.moe_intermediate_size != kQwen4FlashNextMoeInter ||
        config.ffn.shared_expert_intermediate_size != kQwen4FlashNextSharedInter ||
        config.linear_num_key_heads != kQwen4FlashNextGdnKeyHeads ||
        config.linear_num_value_heads != kQwen4FlashNextGdnValHeads ||
        config.linear_key_head_dim != kQwen4FlashNextGdnHeadDim ||
        config.linear_value_head_dim != kQwen4FlashNextGdnHeadDim ||
        config.num_attention_heads != kQwen4FlashNextQHeads ||
        config.num_key_value_heads != kQwen4FlashNextKvHeads ||
        config.attention_head_dim != kQwen4FlashNextHeadDim) {
        return false;
    }
    if (weights.layers.size() != kQwen4FlashNextLayers ||
        weights.ffn.size() != kQwen4FlashNextLayers) {
        return false;
    }
    if (!embed_bf16_or_int8w32(weights.embed_tokens) || !exl3_or_bf16(weights.lm_head)) {
        return false;
    }
    for (std::size_t layer = 0; layer < weights.ffn.size(); ++layer) {
        const auto& ffn = weights.ffn[layer];
        if (ffn.experts.global_experts != kQwen4FlashNextExperts) return false;
        if (!exl3_or_bf16(ffn.router) || !exl3_or_bf16(ffn.gate_experts) ||
            !exl3_or_bf16(ffn.up_experts) || !exl3_or_bf16(ffn.down_experts)) {
            return false;
        }
    }
    return true;
}

}  // namespace qwen4
}  // namespace shelf
