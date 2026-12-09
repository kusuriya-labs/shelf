#include <shelf/models/qwen4/moe/moe_lowering.h>

#include <optional>
#include <string>

namespace shelf {
namespace qwen4 {

namespace RT = ::shelf::runtime;
using ::shelf::models::Emitter;
using ::shelf::weights::MatrixWeight;

namespace {

Status require_matrix(const MatrixWeight& weight, std::uint32_t rows, std::uint32_t cols,
                      const char* what) {
    if (weight.rows != rows || weight.cols != cols) {
        return Status::invalid_argument(
            (std::string("Qwen4 MoE matrix mismatch: ") + what).c_str(), __FILE__,
            __LINE__);
    }
    return Status::make_ok();
}

Status require_experts(const MatrixWeight& weight, const MatrixWeight& host,
                       std::uint32_t local_experts, std::uint32_t rows,
                       std::uint32_t cols, const char* what) {
    const bool host_exl3 = host.encoding == shelf::weights::MatrixEncoding::Exl3;
    const void* host_s = host_exl3 ? host.host_exl3_suh : host.host_scales;
    const void* host_r = host_exl3 ? host.host_exl3_svh : host.host_row_ref;
    if (weight.experts + host.experts != local_experts || weight.rows != rows ||
        weight.cols != cols || host.rows != rows || host.cols != cols ||
        (host.experts != 0u &&
         (!host.host_resident || host.host_codes == nullptr ||
          host_s == nullptr || host_r == nullptr))) {
        return Status::invalid_argument(
            (std::string("Qwen4 MoE expert plane mismatch: ") + what).c_str(), __FILE__,
            __LINE__);
    }
    return Status::make_ok();
}

}  // namespace

Result<RT::ValueId> emit_qwen4_moe(Emitter& em,
                                     const Qwen4MoeLoweringGeometry& geometry,
                                     const moe::Qwen4MoeWeights& weights,
                                     const Qwen4MoeLoweringIndices& indices,
                                     RT::ValueId post_norm,
                                     const char* debug_prefix) {
    (void)debug_prefix;
    if (geometry.global_experts == 0u || geometry.local_experts == 0u ||
        geometry.top_k == 0u || geometry.top_k > geometry.global_experts ||
        geometry.expert_begin + geometry.local_experts > geometry.global_experts ||
        geometry.hidden == 0u || geometry.intermediate == 0u ||
        geometry.shared_intermediate == 0u) {
        return Status::invalid_argument("Qwen4 MoE geometry is invalid", __FILE__,
                                        __LINE__);
    }
    if (em.pg.value_features(post_norm) != geometry.hidden) {
        return Status::invalid_argument("Qwen4 MoE input is not hidden width", __FILE__,
                                        __LINE__);
    }
    if (em.pg.grouped_row_shape.experts != geometry.local_experts ||
        em.pg.grouped_row_shape.top_k != geometry.top_k) {
        return Status::invalid_argument("Qwen4 grouped row shape differs from the plan",
                                        __FILE__, __LINE__);
    }

    const bool fold_shared_in_ep =
        geometry.ep_enabled && (geometry.axes_overlap || geometry.ep_folds_shared);
    const bool skip_shared_for_tp_rank =
        !geometry.ep_enabled && geometry.shared_scale == 0.0f;
    const bool skip_shared_for_ep_rank =
        fold_shared_in_ep && geometry.shared_scale == 0.0f;
    const bool skip_shared = geometry.shared_scale == 0.0f;

    Status st = require_matrix(weights.router, geometry.global_experts, geometry.hidden,
                               "router");
    if (!st.ok()) return st;
    if (!skip_shared) {
        if (indices.w_shared_gate == UINT32_MAX ||
            indices.w_shared_gate_proj == UINT32_MAX ||
            indices.w_shared_up_proj == UINT32_MAX ||
            indices.w_shared_down_proj == UINT32_MAX) {
            return Status::invalid_argument("Qwen4 MoE shared expert weights not loaded",
                                            __FILE__, __LINE__);
        }
        st = require_matrix(weights.shared_gate, 1u, geometry.hidden, "shared_gate");
        if (!st.ok()) return st;
        st = require_matrix(weights.shared_gate_proj, geometry.shared_intermediate,
                            geometry.hidden, "shared_gate_proj");
        if (!st.ok()) return st;
        st = require_matrix(weights.shared_up_proj, geometry.shared_intermediate,
                            geometry.hidden, "shared_up_proj");
        if (!st.ok()) return st;
        st = require_matrix(weights.shared_down_proj, geometry.hidden,
                            geometry.shared_intermediate, "shared_down_proj");
        if (!st.ok()) return st;
    }
    st = require_experts(weights.gate_experts, weights.gate_experts_host,
                         geometry.local_experts, geometry.intermediate, geometry.hidden,
                         "gate_experts");
    if (!st.ok()) return st;
    st = require_experts(weights.up_experts, weights.up_experts_host,
                         geometry.local_experts, geometry.intermediate, geometry.hidden,
                         "up_experts");
    if (!st.ok()) return st;
    st = require_experts(weights.down_experts, weights.down_experts_host,
                         geometry.local_experts, geometry.hidden, geometry.intermediate,
                         "down_experts");
    if (!st.ok()) return st;

    const RT::ValueId logits = em.linear_with_lora(
        weights.router, indices.w_router, post_norm, indices.lora_router,
        std::string(debug_prefix) + "moe_router_logits", RT::ValueDType::F32);
    std::optional<RT::ValueId> shared_logit;
    if (!skip_shared) {
        shared_logit = em.linear(weights.shared_gate, indices.w_shared_gate, post_norm,
                                 RT::ValueDType::F32);
    }
    {
        RT::MoeRouterNode route;
        route.experts = geometry.global_experts;
        route.top_k = geometry.top_k;
        route.local_experts = geometry.local_experts;
        route.expert_begin = geometry.expert_begin;
        route.slot_map_parameter_index = indices.p_expert_slot_map;
        route.route_freq_parameter_index = indices.p_route_freq;
        em.emit(RT::PrimitiveNode{route}, {logits}, {});
    }

    const RT::ValueId gate = em.pg.alloc_grouped_value(geometry.intermediate);
    {
        RT::MoeGroupedLinearNode n;
        n.shape = RT::MatrixwiseShapeKey{geometry.intermediate, geometry.hidden};
        n.weight_index = indices.w_gate_experts;
        n.host_weight_index = indices.w_gate_experts_host;
        n.out_dtype = RT::ValueDType::BF16;
        em.emit(RT::PrimitiveNode{n}, {post_norm}, {gate});
    }
    const RT::ValueId up = em.pg.alloc_grouped_value(geometry.intermediate);
    {
        RT::MoeGroupedLinearNode n;
        n.shape = RT::MatrixwiseShapeKey{geometry.intermediate, geometry.hidden};
        n.weight_index = indices.w_up_experts;
        n.host_weight_index = indices.w_up_experts_host;
        n.out_dtype = RT::ValueDType::BF16;
        em.emit(RT::PrimitiveNode{n}, {post_norm}, {up});
    }
    const RT::ValueId act = em.pg.alloc_grouped_value(geometry.intermediate);
    {
        RT::SwiGluNode n{RT::RowwiseShapeKey{geometry.intermediate}};
        em.emit(RT::PrimitiveNode{n}, {gate, up}, {act});
    }
    const RT::ValueId expert_out = em.pg.alloc_grouped_value(geometry.hidden);
    {
        RT::MoeGroupedLinearNode n;
        n.shape = RT::MatrixwiseShapeKey{geometry.hidden, geometry.intermediate};
        n.weight_index = indices.w_down_experts;
        n.host_weight_index = indices.w_down_experts_host;
        n.out_dtype = RT::ValueDType::BF16;
        em.emit(RT::PrimitiveNode{n}, {act}, {expert_out});
        em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_expert_out";
    }

    if (skip_shared_for_tp_rank || skip_shared_for_ep_rank) {
        RT::ValueId output = em.value(geometry.hidden);
        RT::MoeCombineNode n;
        n.shape = RT::RowwiseShapeKey{geometry.hidden};
        n.top_k = geometry.top_k;
        n.include_shared = false;
        em.emit(RT::PrimitiveNode{n}, {expert_out, post_norm, logits}, {output});
        em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_combine";
        em.pg.nodes.back().tp_combine = skip_shared_for_tp_rank ? 1u : 0u;
        em.pg.nodes.back().ep_combine = skip_shared_for_ep_rank ? 1u : 0u;
        return output;
    }
    RT::ValueId shared_out = post_norm;
    RT::ValueId shared_weight = logits;
    if (!skip_shared) {
        const RT::ValueId shared_gate = em.linear_with_lora(
            weights.shared_gate_proj, indices.w_shared_gate_proj, post_norm,
            indices.lora_shared_gate_proj, std::string(debug_prefix) + "moe_shared_gate");
        const RT::ValueId shared_up = em.linear_with_lora(
            weights.shared_up_proj, indices.w_shared_up_proj, post_norm,
            indices.lora_shared_up_proj, std::string(debug_prefix) + "moe_shared_up");
        const RT::ValueId shared_act = em.value(geometry.shared_intermediate);
        {
            RT::SwiGluNode n{RT::RowwiseShapeKey{geometry.shared_intermediate}};
            em.emit(RT::PrimitiveNode{n}, {shared_gate, shared_up}, {shared_act});
        }
        em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_shared_act";
        shared_out = em.linear_with_lora(
            weights.shared_down_proj, indices.w_shared_down_proj, shared_act,
            indices.lora_shared_down_proj, std::string(debug_prefix) + "moe_shared_out");
        if (geometry.shared_scale != 1.0f) {
            RT::ValueId scaled = em.value(geometry.hidden);
            em.emit(RT::PrimitiveNode{RT::ScaleNode{RT::RowwiseShapeKey{geometry.hidden},
                                                    geometry.shared_scale}},
                    {shared_out}, {scaled});
            shared_out = scaled;
        }
        em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_shared_out";
        shared_weight = em.value(1u, RT::ValueDType::F32);
        {
            RT::SigmoidNode n{RT::RowwiseShapeKey{1u}};
            em.emit(RT::PrimitiveNode{n}, {*shared_logit}, {shared_weight});
        }
    }

    RT::ValueId output = em.value(geometry.hidden);
    if (!geometry.ep_enabled) {
        RT::MoeCombineNode n;
        n.shape = RT::RowwiseShapeKey{geometry.hidden};
        n.top_k = geometry.top_k;
        em.emit(RT::PrimitiveNode{n}, {expert_out, shared_out, shared_weight}, {output});
        em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_combine";
        em.pg.nodes.back().tp_combine = 1;
        return output;
    }
    if (fold_shared_in_ep) {
        RT::MoeCombineNode n;
        n.shape = RT::RowwiseShapeKey{geometry.hidden};
        n.top_k = geometry.top_k;
        em.emit(RT::PrimitiveNode{n}, {expert_out, shared_out, shared_weight}, {output});
        em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_combine";
        em.pg.nodes.back().tp_combine = 0u;
        em.pg.nodes.back().ep_combine = 1u;
        return output;
    }
    RT::ValueId routed = em.value(geometry.hidden);
    {
        RT::MoeCombineNode n;
        n.shape = RT::RowwiseShapeKey{geometry.hidden};
        n.top_k = geometry.top_k;
        n.include_shared = false;
        em.emit(RT::PrimitiveNode{n}, {expert_out, shared_out, shared_weight}, {routed});
        em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_routed_combine";
    }
    if (geometry.expert_tp_size < geometry.tp_size) {
        RT::ValueId scaled = em.value(geometry.hidden);
        em.emit(RT::PrimitiveNode{RT::ScaleNode{RT::RowwiseShapeKey{geometry.hidden},
                                                1.0f / geometry.tp_size}},
                {routed}, {scaled});
        em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_routed_tp_scale";
        routed = scaled;
    }
    em.pg.nodes.back().tp_combine = geometry.tp_size > 1u ? 1u : 0u;
    em.pg.nodes.back().ep_combine = 1;
    RT::ValueId shared_contribution = em.value(geometry.hidden);
    if (skip_shared) {
        em.emit(RT::PrimitiveNode{RT::ScaleNode{RT::RowwiseShapeKey{geometry.hidden}, 0.0f}},
                {post_norm}, {shared_contribution});
    } else {
        RT::MoeCombineNode n;
        n.shape = RT::RowwiseShapeKey{geometry.hidden};
        n.top_k = geometry.top_k;
        n.include_experts = false;
        em.emit(RT::PrimitiveNode{n}, {expert_out, shared_out, shared_weight},
                {shared_contribution});
    }
    em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_shared_combine";
    em.pg.nodes.back().tp_combine = 1;
    {
        RT::ResidualAddNode add{RT::RowwiseShapeKey{geometry.hidden}};
        em.emit(RT::PrimitiveNode{add}, {routed, shared_contribution}, {output});
        em.pg.nodes.back().debug_name = std::string(debug_prefix) + "moe_combine";
    }
    return output;
}

Result<::shelf::runtime::ValueId> emit_qwen4_moe_layer(Emitter& em,
                                                       const Qwen4MoeLayerLowering& layer,
                                                       RT::ValueId hyper,
                                                       const char* debug_prefix) {
    auto body = emit_qwen4_layer_body(em, layer, hyper, debug_prefix);
    if (!body.ok()) return body.status();
    auto ffn = emit_qwen4_moe(em, layer.moe_geometry, layer.moe_weights, layer.moe_indices,
                              body.value().ffn_input, debug_prefix);
    if (!ffn.ok()) return ffn.status();
    if (layer.trace != nullptr) {
        layer.trace->emplace_back(std::string(debug_prefix) + "moe_out", ffn.value());
    }
    return emit_qwen4_layer_apply(em, layer, body.value(), ffn.value(), debug_prefix);
}

}  // namespace qwen4
}  // namespace shelf
