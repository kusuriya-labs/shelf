#pragma once
#include <shelf/weights/matrix_weight.h>

namespace shelf {
namespace qwen35 {
namespace moe {

// The FFN of one MoE layer: a router over the routed experts, the routed experts as two
// rank-3 native SoA planes, and one shared expert. expert_w13 fuses gate and up with the
// gate rows first; expert_w2 is down_proj. rows / cols / k_padded and the row strides of
// those two planes describe one expert, and codes_batch_stride_bytes /
// scales_batch_stride_bytes separate experts inside one arena allocation, so an expert is
// never its own GPU allocation. Nothing here is a dense FFN: an MoE layer has no
// intermediate_size-wide gate / up / down triple.
struct MoeFfnWeights {
    ::shelf::weights::MatrixWeight router;
    ::shelf::weights::MatrixWeight expert_w13;
    ::shelf::weights::MatrixWeight expert_gate;
    ::shelf::weights::MatrixWeight expert_up;
    ::shelf::weights::MatrixWeight expert_w2;
    // Cold experts of the same layer in pinned host memory. Empty when the rank keeps every
    // expert in VRAM. A host plane's expert index is the local expert index minus the VRAM
    // plane's expert count.
    ::shelf::weights::MatrixWeight expert_w13_host;
    ::shelf::weights::MatrixWeight expert_gate_host;
    ::shelf::weights::MatrixWeight expert_up_host;
    ::shelf::weights::MatrixWeight expert_w2_host;
    ::shelf::weights::MatrixWeight shared_gate;
    ::shelf::weights::MatrixWeight shared_gate_proj;
    ::shelf::weights::MatrixWeight shared_up_proj;
    ::shelf::weights::MatrixWeight shared_down_proj;
};

inline bool ffn_uses_exl3_experts(const MoeFfnWeights& ffn) noexcept {
    return ffn.expert_gate.encoding == ::shelf::weights::MatrixEncoding::Exl3;
}

inline bool ffn_uses_exl3_linear(const MoeFfnWeights& ffn) noexcept {
    const ::shelf::weights::MatrixWeight* projections[] = {
        &ffn.router,        &ffn.expert_w13,       &ffn.expert_gate,
        &ffn.expert_up,     &ffn.expert_w2,        &ffn.shared_gate,
        &ffn.shared_gate_proj, &ffn.shared_up_proj, &ffn.shared_down_proj};
    for (const ::shelf::weights::MatrixWeight* w : projections) {
        if (w->encoding == ::shelf::weights::MatrixEncoding::Exl3) return true;
    }
    return false;
}

inline void note_ffn_exl3_linear(const MoeFfnWeights& ffn,
                                 ::shelf::weights::Exl3LinearShape& shape) noexcept {
    const ::shelf::weights::MatrixWeight* projections[] = {
        &ffn.router,        &ffn.expert_w13,       &ffn.expert_gate,
        &ffn.expert_up,     &ffn.expert_w2,        &ffn.shared_gate,
        &ffn.shared_gate_proj, &ffn.shared_up_proj, &ffn.shared_down_proj};
    for (const ::shelf::weights::MatrixWeight* w : projections) {
        ::shelf::weights::note_exl3_linear(*w, shape);
    }
}
}  // namespace moe
}  // namespace qwen35
}  // namespace shelf
