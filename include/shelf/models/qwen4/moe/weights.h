#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/weights.h>
#include <shelf/runtime/parallel/stage_range.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/pinned_host_arena.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4 {
namespace moe {

// One routed-expert projection of one rank is the shared rank-3 MatrixWeight form:
// experts are contiguous global indices [expert_begin, expert_begin + experts), and the
// encoding-specific plane (EXL3 trellis / MXFP4 native) is described by MatrixWeight.
struct Qwen4ExpertRange {
    std::uint32_t global_experts = 0;
    std::uint32_t local_experts = 0;
    std::uint32_t expert_begin = 0;
};

// The routed-expert FFN of one layer: a router, the routed planes and the shared expert.
// This is the FFN weight view; the body view of the same layer is Qwen4LayerWeights.
struct Qwen4MoeWeights {
    shelf::weights::MatrixWeight router;       // [global experts, hidden] replicated
    shelf::weights::MatrixWeight shared_gate;  // [1, hidden] replicated
    shelf::weights::MatrixWeight shared_gate_proj;
    shelf::weights::MatrixWeight shared_up_proj;
    shelf::weights::MatrixWeight shared_down_proj;

    shelf::weights::MatrixWeight gate_experts;
    shelf::weights::MatrixWeight up_experts;
    shelf::weights::MatrixWeight down_experts;
    // Cold experts of the same layer. Empty when the rank keeps every expert in VRAM.
    // A host plane's expert index is the local expert index minus `vram_experts`.
    shelf::weights::MatrixWeight gate_experts_host;
    shelf::weights::MatrixWeight up_experts_host;
    shelf::weights::MatrixWeight down_experts_host;
    Qwen4ExpertRange experts;
};

inline void note_exl3_linear(const Qwen4MoeWeights& w,
                             shelf::weights::Exl3LinearShape& shape) noexcept {
    shelf::weights::note_exl3_linear(w.router, shape);
    shelf::weights::note_exl3_linear(w.shared_gate, shape);
    shelf::weights::note_exl3_linear(w.shared_gate_proj, shape);
    shelf::weights::note_exl3_linear(w.shared_up_proj, shape);
    shelf::weights::note_exl3_linear(w.shared_down_proj, shape);
    shelf::weights::note_exl3_linear(w.gate_experts, shape);
    shelf::weights::note_exl3_linear(w.up_experts, shape);
    shelf::weights::note_exl3_linear(w.down_experts, shape);
}

// One rank of a routed-expert Qwen4 checkpoint: the shared body plus the per-layer FFN
// view and the expert residency. The body fields stay reachable through the base, so a
// body consumer never names this type.
struct Qwen4MoeRankWeights : Qwen4RankWeights {
    // One FFN per decoder layer, indexed like the base `layers`.
    std::vector<Qwen4MoeWeights> ffn;
    // The draft head's FFN. Empty when the checkpoint has no MTP block.
    Qwen4MoeWeights mtp_ffn;
    // Cold routed experts of every layer. Pinned host memory, device-readable.
    shelf::weights::PinnedHostArena expert_host;
    // Device int32 [layers][local_experts]: >= 0 is a VRAM slot, -1 - slot is a host
    // slot. Empty when no expert is offloaded.
    shelf::gpu::Tensor expert_slot_map;
    // Device uint32 [layers][local_experts]: routes observed in the current batch.
    // The expert cache reads and clears it between steps.
    shelf::gpu::Tensor expert_route_freq;
    std::uint32_t vram_experts = 0;
    std::uint32_t host_experts = 0;

    [[nodiscard]] std::uint64_t resident_bytes() const noexcept;
    [[nodiscard]] std::uint64_t host_expert_bytes() const noexcept {
        return expert_host.used();
    }
};

inline std::uint64_t Qwen4MoeRankWeights::resident_bytes() const noexcept {
    std::uint64_t total = Qwen4RankWeights::resident_bytes();
    const auto add_ffn = [&total](const Qwen4MoeWeights& w) {
        ::shelf::qwen4::detail::add_matrix(total, w.router);
        ::shelf::qwen4::detail::add_matrix(total, w.shared_gate);
        ::shelf::qwen4::detail::add_matrix(total, w.shared_gate_proj);
        ::shelf::qwen4::detail::add_matrix(total, w.shared_up_proj);
        ::shelf::qwen4::detail::add_matrix(total, w.shared_down_proj);
        ::shelf::qwen4::detail::add_matrix(total, w.gate_experts);
        ::shelf::qwen4::detail::add_matrix(total, w.up_experts);
        ::shelf::qwen4::detail::add_matrix(total, w.down_experts);
    };
    for (const Qwen4MoeWeights& layer : ffn) add_ffn(layer);
    add_ffn(mtp_ffn);
    return total;
}

using RankWeights = Qwen4MoeRankWeights;
using LayerWeights = Qwen4LayerWeights;
using MoeWeights = Qwen4MoeWeights;
using MtpWeights = Qwen4MtpWeights;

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
    shelf::runtime::PipelineStage stage;
};

// The staging-plane geometry of this rank's linears. The FFN view is added on top of the
// body's shape.
inline shelf::weights::Exl3LinearShape exl3_linear_shape(
    const Qwen4MoeRankWeights& weights) noexcept {
    shelf::weights::Exl3LinearShape shape = ::shelf::qwen4::exl3_linear_shape(weights);
    for (const Qwen4MoeWeights& layer : weights.ffn) note_exl3_linear(layer, shape);
    return shape;
}

inline shelf::weights::Exl3LinearShape mtp_exl3_linear_shape(
    const Qwen4MoeRankWeights& weights) noexcept {
    shelf::weights::Exl3LinearShape shape = ::shelf::qwen4::mtp_exl3_linear_shape(weights);
    note_exl3_linear(weights.mtp_ffn, shape);
    return shape;
}

// Logical checkpoint names this rank asks the HF reader for, excluding the PLE table.
std::vector<std::string> rank_logical_names(
    const qwen4::Qwen4TextConfig& config, std::uint32_t tp_size,
    std::uint32_t tp_rank, bool load_mtp = false, bool mtp_only = false,
    const shelf::runtime::PipelineStage& stage = {}, std::uint32_t ep_size = 0u,
    std::uint32_t ep_rank = 0u, bool mtp_split = false);

Result<RankWeights> load_rank(const std::string& model_dir, gpu::GpuArena& arena,
                              hipStream_t stream, const LoadOptions& options = {});

Status validate_rank(const RankWeights& weights,
                     const qwen4::Qwen4TextConfig& config,
                     std::uint32_t tp_size, std::uint32_t tp_rank,
                     std::uint32_t ep_size = 0u, std::uint32_t ep_rank = 0u,
                     std::uint32_t expert_tp_size = 0u);

}  // namespace moe
}  // namespace qwen4
}  // namespace shelf
