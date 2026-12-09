#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/weights.h>
#include <shelf/models/qwen4/weights/weight_load_helpers.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/pinned_host_arena.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace shelf {
namespace qwen4 {
namespace moe {

// The router and shared expert of one layer. Their tensor names, order and partition
// options are identical for both Qwen4 checkpoint contracts; only the routed plane
// encoding differs. `tag` is the diagnostic prefix of the calling contract.
inline Status load_shared_expert(const quantization::bundle::QuantizedModelReader& reader,
                                 const std::string& prefix, gpu::GpuArena& arena,
                                 hipStream_t stream,
                                 const weights::WeightLoadOptions& options,
                                 Qwen4MoeWeights& out, const char* tag,
                                 bool load_shared_weights = true) {
    Status st = load_qwen4_matrix(reader, prefix + "mlp.gate.weight", arena, stream,
                                  options, out.router, tag);
    if (!st.ok()) return st;
    if (!load_shared_weights) return Status::make_ok();
    st = load_qwen4_matrix(reader, prefix + "mlp.shared_expert_gate.weight", arena, stream,
                           options, out.shared_gate, tag);
    if (!st.ok()) return st;
    st = load_qwen4_matrix(reader, prefix + "mlp.shared_expert.gate_proj.weight", arena,
                           stream, options, out.shared_gate_proj, tag);
    if (!st.ok()) return st;
    st = load_qwen4_matrix(reader, prefix + "mlp.shared_expert.up_proj.weight", arena,
                           stream, options, out.shared_up_proj, tag);
    if (!st.ok()) return st;
    return load_qwen4_matrix(reader, prefix + "mlp.shared_expert.down_proj.weight", arena,
                             stream, options, out.shared_down_proj, tag);
}

struct Qwen4RoutedExpertRange {
    std::uint32_t global_experts = 0;
    std::uint32_t local_experts = 0;
    std::uint32_t expert_begin = 0;
};

// Resolves the routed expert range this rank owns. Both contracts apply the same
// divisibility rule; the encoding-specific loader only sees the resolved range.
inline Result<Qwen4RoutedExpertRange> resolve_routed_expert_range(
    const Qwen4TextConfig& config, std::uint32_t ep_size, std::uint32_t ep_rank,
    const char* who) {
    const std::uint32_t global_experts =
        static_cast<std::uint32_t>(config.ffn.num_experts);
    if (ep_size == 0u) ep_size = 1u;
    if (ep_rank >= ep_size || (global_experts % ep_size) != 0u) {
        return Status::unsupported(
            (std::string(who) + " experts must divide by ep_size").c_str(), __FILE__,
            __LINE__);
    }
    const std::uint32_t local_experts = global_experts / ep_size;
    return Qwen4RoutedExpertRange{global_experts, local_experts, ep_rank * local_experts};
}

// `load_plane` loads one projection of this rank's routed expert range. Signature:
//   Result<MatrixWeight>(const char* projection, std::uint32_t local_experts,
//                        std::uint32_t expert_begin, std::uint32_t rows,
//                        std::uint32_t cols, MatrixWeight& host_plane,
//                        std::uint32_t tp_size, std::uint32_t tp_rank)
// gate/up split N, down splits K. The shared orchestration here fixes the projection
// order, shape arguments and the expert range; the encoding stays with the caller.
template <typename PlaneLoader>
Status load_routed_experts(const Qwen4TextConfig& config, std::uint32_t tp_size,
                           std::uint32_t tp_rank, std::uint32_t ep_size,
                           std::uint32_t ep_rank, Qwen4MoeWeights& out,
                           PlaneLoader load_plane) {
    if (tp_size == 0u) {
        return Status::invalid_argument("Qwen4 routed expert tp_size is zero", __FILE__,
                                        __LINE__);
    }
    auto range = resolve_routed_expert_range(config, ep_size, ep_rank, "Qwen4");
    if (!range.ok()) return range.status();
    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    const std::uint32_t intermediate =
        static_cast<std::uint32_t>(config.ffn.moe_intermediate_size);
    if ((intermediate % tp_size) != 0u) {
        return Status::unsupported(
            "Qwen4 routed expert intermediate size must divide by tp_size", __FILE__,
            __LINE__);
    }
    out.experts.global_experts = range.value().global_experts;
    out.experts.local_experts = range.value().local_experts;
    out.experts.expert_begin = range.value().expert_begin;

    auto gate = load_plane("gate_proj", range.value().local_experts,
                           range.value().expert_begin, hidden, intermediate,
                           out.gate_experts_host, tp_size, tp_rank);
    if (!gate.ok()) return gate.status();
    out.gate_experts = gate.release();
    auto up = load_plane("up_proj", range.value().local_experts,
                         range.value().expert_begin, hidden, intermediate,
                         out.up_experts_host, tp_size, tp_rank);
    if (!up.ok()) return up.status();
    out.up_experts = up.release();
    auto down = load_plane("down_proj", range.value().local_experts,
                           range.value().expert_begin, intermediate, hidden,
                           out.down_experts_host, tp_size, tp_rank);
    if (!down.ok()) return down.status();
    out.down_experts = down.release();
    return Status::make_ok();
}

}  // namespace moe
}  // namespace qwen4
}  // namespace shelf
