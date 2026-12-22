#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/dflash2/batch.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kDflash2SelectorThreads = 256u;
inline constexpr uint32_t kDflash2SelectorMaxTopK = 16u;
inline constexpr uint32_t kDflash2TreeRetained = 4u;
inline constexpr uint32_t kDflash2AdaptiveTreeMaxNodes = 16u;
inline constexpr uint32_t kDflash2AdaptiveTreeMaxAnc = 136u;
inline constexpr uint32_t kDflash2AdaptiveTreeRetained = 4u;

struct alignas(64) DFlash2AdaptiveTreeDeviceOut {
    int32_t verify_tokens[kDflash2AdaptiveTreeMaxNodes];
    int32_t tree_parent[kDflash2AdaptiveTreeMaxNodes];
    uint32_t has_tree_mask;
    uint32_t num_nodes;
    uint32_t primary_chain_len;
    uint32_t reserved0;
    uint32_t tree_depth[kDflash2AdaptiveTreeMaxNodes];
    uint32_t tree_rope_positions[kDflash2AdaptiveTreeMaxNodes];
    uint32_t tree_anc_offsets[kDflash2AdaptiveTreeMaxNodes + 1u];
    uint32_t tree_anc_positions[kDflash2AdaptiveTreeMaxAnc];
    uint32_t tree_committed_end[kDflash2AdaptiveTreeMaxNodes];
};

struct DFlash2AdaptiveTreeArgs {
    const bf16_t* hidden_proj = nullptr;
    const int32_t* topk_ids = nullptr;
    const float* topk_logits = nullptr;
    const bf16_t* predecessor_codebook = nullptr;
    const bf16_t* successor_codebook = nullptr;
    const int8_t* predecessor_codes = nullptr;
    const fp16_t* predecessor_scales = nullptr;
    const int8_t* successor_codes = nullptr;
    const fp16_t* successor_scales = nullptr;
    int32_t anchor_token = 0;
    int32_t* output_tokens = nullptr;
    DFlash2AdaptiveTreeDeviceOut* tree_out = nullptr;
    uint32_t draft_rows = 0u;
    uint32_t rank = 0u;
    uint32_t top_k = 0u;
    uint32_t vocab_size = 0u;
    uint32_t position = 0u;
    uint32_t max_nodes = kDflash2AdaptiveTreeMaxNodes;
    uint32_t force_chain = 0u;
    float p_lock = 0.85f;
    float ext_gamma = 0.75f;
    uint32_t* error_word = nullptr;
};

hipError_t launch_dflash2_adaptive_tree_builder(
    const DFlash2AdaptiveTreeArgs& args,
    hipStream_t stream);

struct DFlash2TreeProbabilities {
    int32_t ids[kDflash2TreeRetained];
    float probabilities[kDflash2TreeRetained];
    float residual;
};

hipError_t launch_dflash2_tree_probabilities(
    const float* logits, const int32_t* topk_ids, const float* topk_logits,
    DFlash2TreeProbabilities* output, uint32_t rows, uint32_t vocab,
    uint32_t top_k, hipStream_t stream);

// Turns a merged top-k list into tree probabilities with a normalizer that was
// computed over the full vocabulary. `normalizers` holds rows * 2 floats laid
// out as [max, denominator].
hipError_t launch_dflash2_topk_probabilities(
    const int32_t* topk_ids,
    const float* topk_logits,
    const float* normalizers,
    DFlash2TreeProbabilities* output,
    uint32_t rows,
    uint32_t top_k,
    hipStream_t stream);

struct DFlash2SelectorSamplingParams {
    uint8_t coupling_mode = 0u;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint32_t sampling_top_k = 0u;
    uint64_t seed = 0u;
    uint64_t sample_index = 0u;
};

struct DFlash2CandidateSelectorArgs {
    const bf16_t* hidden_proj = nullptr;
    const int32_t* topk_ids = nullptr;
    const float* topk_logits = nullptr;
    const bf16_t* predecessor_codebook = nullptr;
    const bf16_t* successor_codebook = nullptr;
    int32_t anchor_token = 0;
    const int32_t* row_predecessors = nullptr;
    int32_t* output_tokens = nullptr;
    float* output_scores = nullptr;
    uint32_t draft_rows = 0;
    uint32_t rank = 0;
    uint32_t top_k = 0;
    uint32_t vocab_size = 0;
    const DFlash2RequestDescriptor* requests = nullptr;
    uint32_t request_count = 0;
    uint32_t first_draft_row = 1u;
    bool compact_draft_rows = false;
    const int8_t* predecessor_codes = nullptr;
    const fp16_t* predecessor_scales = nullptr;
    const int8_t* successor_codes = nullptr;
    const fp16_t* successor_scales = nullptr;
    uint32_t* error_word = nullptr;
    DFlash2SelectorSamplingParams sampling{};
};

hipError_t launch_dflash2_candidate_selector(
    const DFlash2CandidateSelectorArgs& args,
    hipStream_t stream);

}  // namespace shelf::kernel
