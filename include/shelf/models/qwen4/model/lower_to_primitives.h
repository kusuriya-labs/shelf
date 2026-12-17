#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/graph/lowered_primitives.h>
#include <shelf/runtime/parallel/stage_range.h>
#include <shelf/models/qwen4/model/looped_adapter_types.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/weights.h>
#include <shelf/runtime/loop_gate.h>

#include <cstdint>
#include <span>

namespace shelf {
namespace qwen4 {

struct Qwen4LowerOptions {
    // QSA indexer capacity. The graph sizes its block scores, top-k and expanded token
    // mask from this value, so it must be the runtime's maximum context length.
    std::uint32_t max_context_tokens = 512;
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
    std::uint32_t ep_size = 1;
    std::uint32_t ep_rank = 0;
    bool ep_enabled = false;
    // The routed expert matrix TP. In axes_overlap this is 1 while tp_size is the EP size.
    // Zero means "same as tp_size / tp_rank".
    std::uint32_t expert_tp_size = 0;
    std::uint32_t expert_tp_rank = 0;
    std::uint32_t lm_head_tp_size = 0;
    std::uint32_t lm_head_tp_rank = 0;
    bool lm_head_ep_scope = false;
    float rope_attention_factor = 1.0f;
    // Target layers whose completed output, averaged over the hyper-connection streams,
    // is exposed as a DFlash2 target feature. Appended after the head's four outputs.
    std::span<const std::uint32_t> hidden_taps;
    // Expose the pre-mixer wide residual (hc * hidden) after the hidden taps. The MTP
    // drafter consumes it; the Qwen4Exp trunk has no separate post-norm hidden.
    bool expose_wide_hidden = false;
    shelf::runtime::PipelineStage stage;
    const Qwen4LoopedAdapterWeights* looped_adapter = nullptr;
    std::uint32_t loop_depth = 1u;
    ::shelf::runtime::LoopGateMode loop_gate = ::shelf::runtime::LoopGateMode::Think;
    float loop_cd_alpha = 0.0f;
    bool enable_cvec = false;
};

// Lowers one loaded rank: embedding repeated into the hc stream stack, every decoder layer
// (HyperConnection, GDN or QSA, PLE, MoE), the final mixer, and the LM head. The PLE
// embedding rows are the second external input when the model has PLE.
Result<::shelf::runtime::LoweredPrimitives> lower_qwen4_to_primitives(
    const Qwen4TextConfig& config,
    const moe::Qwen4MoeRankWeights& weights,
    const Qwen4LowerOptions& options = {});

// Lowers the rank-local MTP draft head. The graph reads the target token id and the wide
// hyper-connection residual (hc * hidden) and writes the next-token logits. The block
// attends densely: the target verify remains exact, and the draft head does not own a QSA
// key-state pool.
Result<::shelf::runtime::LoweredPrimitives> lower_qwen4_mtp_to_primitives(
    const Qwen4TextConfig& config,
    const moe::Qwen4MoeRankWeights& weights,
    const Qwen4LowerOptions& options = {},
    const shelf::weights::MatrixWeight* lm_head_override = nullptr);

}  // namespace qwen4
}  // namespace shelf
