#include <shelf/models/common/qwen_backbone/block_geometry.h>
#include <shelf/models/common/emitter.h>
#include <shelf/models/qwen35/moe/model/lower_to_primitives.h>
#include <shelf/models/common/qwen_backbone/block_lowering.h>
#include <shelf/models/common/qwen_backbone/head_lowering.h>
#include <shelf/models/common/geometry_check.h>
#include <shelf/models/common/qwen_backbone/weight_slot.h>
#include <shelf/models/qwen35/moe/weights/moe_ffn_weights.h>
#include <shelf/models/qwen35/moe/weights/moe_weight_plan.h>
#include <shelf/runtime/graph/primitive_node.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace shelf::qwen35::moe {

namespace {

namespace RT = ::shelf::runtime;
namespace QH = ::shelf::qwen_hybrid;

using ::shelf::qwen_backbone::make_weight_slot;
using MW = ::shelf::weights::MatrixWeight;

struct LayerWeightIndices {
    uint32_t attn_q = 0;
    uint32_t attn_k = 0;
    uint32_t attn_v = 0;
    uint32_t attn_o = 0;
    uint32_t gdn_qkv = 0;
    uint32_t gdn_z = 0;
    uint32_t gdn_b = 0;
    uint32_t gdn_a = 0;
    uint32_t gdn_out = 0;

    uint32_t router = 0;
    uint32_t expert_w13 = 0;
    uint32_t expert_gate = UINT32_MAX;
    uint32_t expert_up = UINT32_MAX;
    uint32_t expert_w2 = 0;
    uint32_t expert_w13_host = UINT32_MAX;
    uint32_t expert_gate_host = UINT32_MAX;
    uint32_t expert_up_host = UINT32_MAX;
    uint32_t expert_w2_host = UINT32_MAX;
    uint32_t shared_gate = 0;
    uint32_t shared_up = 0;
    uint32_t shared_down = 0;
    uint32_t shared_scale = 0;
};

struct LayerParamIndices {
    uint32_t input_norm = UINT32_MAX;
    uint32_t post_norm = UINT32_MAX;
    uint32_t q_norm = UINT32_MAX;
    uint32_t k_norm = UINT32_MAX;
    uint32_t conv = UINT32_MAX;
    uint32_t gdn_norm = UINT32_MAX;
    uint32_t dt_bias = UINT32_MAX;
    uint32_t a_log = UINT32_MAX;
    uint32_t expert_slot_map = UINT32_MAX;
    uint32_t route_freq = UINT32_MAX;
};

Status validate_hidden_taps(const Qwen35MoeLowerOptions& options, std::size_t layers) {
    for (std::size_t t = 0; t < options.hidden_taps.size(); ++t) {
        const std::size_t layer = options.hidden_taps[t];
        if (layer >= layers) {
            return Status::invalid_argument("hidden tap layer index out of range", __FILE__,
                                            __LINE__);
        }
        for (std::size_t u = 0; u < t; ++u) {
            if (static_cast<std::size_t>(options.hidden_taps[u]) == layer) {
                return Status::invalid_argument("duplicate hidden tap layer index", __FILE__,
                                                __LINE__);
            }
        }
    }
    return Status::make_ok();
}

// The one MoE FFN of one layer: a router over the routed experts, the two grouped expert
// projections with the gate / up fusion read as views, a shared expert of its own width,
// and the combine that folds the selected expert rows and the shared expert back into one
// row per token.
struct MoeFfnOutput {
    RT::ValueId layer_output;
};

Status emit_moe_ffn(
    ::shelf::models::Emitter& em,
    const MoeExpertGroupPlan& plan,
    const LayerWeightIndices& weights,
    const LayerParamIndices& params,
    const MoeFfnWeights& ffn,
    RT::ValueId post_norm,
    RT::ValueId attention_residual,
    const RT::RowwiseShapeKey& hidden_key,
    uint32_t moe_intermediate,
    uint32_t shared_intermediate,
    uint32_t experts,
    uint32_t global_experts,
    uint32_t top_k,
    const std::string& layer_prefix,
    bool ep_enabled,
    MoeFfnOutput& out) {

    auto& pg = em.pg;
    const auto name_last = [&](const char* suffix) {
        pg.nodes.back().debug_name = layer_prefix + suffix;
    };

    RT::ValueId logits = em.linear(ffn.router, weights.router, post_norm, RT::ValueDType::F32);
    name_last("router");

    {
        RT::MoeRouterNode route;
        // The logits and the selection cover every expert of the model on every rank; only
        // the plan arrays and the grouped rows are this rank's range.
        route.experts = global_experts;
        route.top_k = top_k;
        route.local_experts = experts;
        route.expert_begin = plan.expert_begin;
        route.slot_map_parameter_index = params.expert_slot_map;
        route.route_freq_parameter_index = params.route_freq;
        em.emit(RT::PrimitiveNode{route}, {logits}, {});
        name_last("route");
    }

    RT::ValueId gate_rows{};
    RT::ValueId up_rows{};
    if (weights.expert_gate != UINT32_MAX) {
        gate_rows = pg.alloc_value(moe_intermediate, RT::ValueDType::BF16,
                                   RT::ValueRowDomain::GROUPED_ROWS);
        {
            RT::MoeGroupedLinearNode n;
            n.shape = RT::MatrixwiseShapeKey{moe_intermediate, plan.w13_cols};
            n.weight_index = weights.expert_gate;
            n.host_weight_index = weights.expert_gate_host;
            n.out_dtype = RT::ValueDType::BF16;
            em.emit(RT::PrimitiveNode{n}, {post_norm}, {gate_rows});
            name_last("expert_gate");
        }
        up_rows = pg.alloc_value(moe_intermediate, RT::ValueDType::BF16,
                                 RT::ValueRowDomain::GROUPED_ROWS);
        {
            RT::MoeGroupedLinearNode n;
            n.shape = RT::MatrixwiseShapeKey{moe_intermediate, plan.w13_cols};
            n.weight_index = weights.expert_up;
            n.host_weight_index = weights.expert_up_host;
            n.out_dtype = RT::ValueDType::BF16;
            em.emit(RT::PrimitiveNode{n}, {post_norm}, {up_rows});
            name_last("expert_up");
        }
    } else {
        const RT::ValueId y13 = pg.alloc_value(plan.w13_rows, RT::ValueDType::BF16,
                                               RT::ValueRowDomain::GROUPED_ROWS);
        {
            RT::MoeGroupedLinearNode n;
            n.shape = RT::MatrixwiseShapeKey{plan.w13_rows, plan.w13_cols};
            n.weight_index = weights.expert_w13;
            n.host_weight_index = weights.expert_w13_host;
            n.out_dtype = RT::ValueDType::BF16;
            em.emit(RT::PrimitiveNode{n}, {post_norm}, {y13});
            name_last("expert_gate_up");
        }
        gate_rows = pg.alloc_value(moe_intermediate, RT::ValueDType::BF16,
                                   RT::ValueRowDomain::GROUPED_ROWS);
        up_rows = pg.alloc_value(moe_intermediate, RT::ValueDType::BF16,
                                 RT::ValueRowDomain::GROUPED_ROWS);
        pg.views.push_back(RT::PrimitiveValueView{gate_rows, y13, 0u, moe_intermediate});
        pg.views.push_back(RT::PrimitiveValueView{up_rows, y13, moe_intermediate,
                                                  moe_intermediate});
    }

    const RT::ValueId expert_act = pg.alloc_value(moe_intermediate, RT::ValueDType::BF16,
                                                  RT::ValueRowDomain::GROUPED_ROWS);
    {
        RT::SwiGluNode n{RT::RowwiseShapeKey{moe_intermediate}};
        em.emit(RT::PrimitiveNode{n}, {gate_rows, up_rows}, {expert_act});
        name_last("expert_swiglu");
    }

    RT::ValueId expert_out = pg.alloc_value(plan.w2_rows, RT::ValueDType::BF16,
                                                  RT::ValueRowDomain::GROUPED_ROWS);
    {
        RT::MoeGroupedLinearNode n;
        n.shape = RT::MatrixwiseShapeKey{plan.w2_rows, plan.w2_cols};
        n.weight_index = weights.expert_w2;
        n.host_weight_index = weights.expert_w2_host;
        n.out_dtype = RT::ValueDType::BF16;
        em.emit(RT::PrimitiveNode{n}, {expert_act}, {expert_out});
        name_last("expert_down");
    }

    const RT::ValueId shared_gate = em.linear(ffn.shared_gate_proj, weights.shared_gate,
                                              post_norm);
    name_last("shared_gate");
    const RT::ValueId shared_up = em.linear(ffn.shared_up_proj, weights.shared_up, post_norm);
    name_last("shared_up");
    RT::ValueId shared_act = em.value(shared_intermediate);
    {
        RT::SwiGluNode n{RT::RowwiseShapeKey{shared_intermediate}};
        em.emit(RT::PrimitiveNode{n}, {shared_gate, shared_up}, {shared_act});
        name_last("shared_swiglu");
    }
    const RT::ValueId shared_out = em.linear(ffn.shared_down_proj, weights.shared_down,
                                             shared_act);
    name_last("shared_down");

    const RT::ValueId shared_logit =
        em.linear(ffn.shared_gate, weights.shared_scale, post_norm);
    name_last("shared_scale");
    RT::ValueId shared_weight = em.unary(RT::PrimitiveNode{RT::SigmoidNode{RT::RowwiseShapeKey{1u}}},
                                         shared_logit, 1u, RT::ValueDType::F32);
    name_last("shared_gate_act");

    RT::ValueId ffn_out = em.value(static_cast<uint32_t>(hidden_key.features));
    if (!ep_enabled) {
        RT::MoeCombineNode n;
        n.shape = hidden_key;
        n.top_k = top_k;
        em.emit(RT::PrimitiveNode{n}, {expert_out, shared_out, shared_weight}, {ffn_out});
        name_last("combine");
        pg.nodes.back().tp_combine = 1;
    } else {
        RT::ValueId routed = em.value(static_cast<uint32_t>(hidden_key.features));
        {
            RT::MoeCombineNode n;
            n.shape = hidden_key;
            n.top_k = top_k;
            n.include_shared = false;
            em.emit(RT::PrimitiveNode{n}, {expert_out, shared_out, shared_weight}, {routed});
            name_last("routed_combine");
        }
        pg.nodes.back().tp_combine = 1;
        pg.nodes.back().ep_combine = 1;
        RT::ValueId shared_contribution = em.value(static_cast<uint32_t>(hidden_key.features));
        {
            RT::MoeCombineNode n;
            n.shape = hidden_key;
            n.top_k = top_k;
            n.include_experts = false;
            em.emit(RT::PrimitiveNode{n}, {expert_out, shared_out, shared_weight},
                    {shared_contribution});
            name_last("shared_combine");
            pg.nodes.back().tp_combine = 1;
        }
        RT::ResidualAddNode ra{hidden_key};
        em.emit(RT::PrimitiveNode{ra}, {routed, shared_contribution}, {ffn_out});
        name_last("combine");
    }

    RT::ValueId layer_output = em.value(static_cast<uint32_t>(hidden_key.features));
    {
        RT::ResidualAddNode ra{hidden_key};
        em.emit(RT::PrimitiveNode{ra}, {ffn_out, attention_residual}, {layer_output});
        name_last("output");
    }

    out.layer_output = layer_output;
    return Status::make_ok();
}

}  // namespace

static Result<::shelf::runtime::LoweredPrimitives> lower_blocks(
    const Qwen35MoeTextConfig& config,
    const Qwen35MoeModelWeights& weights,
    const Qwen35MoeLowerOptions& options, const Qwen35MoeMtpWeights* mtp) {

    if (options.tp_size == 0u || options.tp_rank >= options.tp_size) {
        return Status::invalid_argument("MoE lowering: tp_size / tp_rank out of range",
                                        __FILE__, __LINE__);
    }
    const std::uint32_t ep_size = options.ep_size == 0u ? 1u : options.ep_size;
    const std::uint32_t ep_rank = options.ep_rank;
    const bool ep_enabled = options.ep_enabled;
    Status status = validate_qwen35moe_weights(weights, config, ep_size, ep_rank,
                                               options.tp_size, options.tp_rank,
                                               options.stage);
    if (!status.ok()) return status;

    const bool stage_load = options.stage.enabled;
    const std::size_t num_layers = weights.layers.size();
    const std::size_t layer_lo = stage_load ? options.stage.layers.layer_lo : 0u;
    const std::size_t layer_hi = stage_load ? options.stage.layers.layer_hi : num_layers;
    const bool first_stage = !stage_load || options.stage.first();
    const bool last_stage =
        !stage_load || options.stage.last(static_cast<uint32_t>(num_layers));
    if (stage_load && !options.hidden_taps.empty()) {
        return Status::unsupported(
            "pipeline stage lowering does not accept hidden taps", __FILE__, __LINE__);
    }
    if (stage_load && !options.override_layers.empty()) {
        return Status::unsupported(
            "pipeline stage lowering does not accept layer overrides", __FILE__, __LINE__);
    }

    status = validate_hidden_taps(options, weights.layers.size());
    if (!status.ok()) return status;

    uint32_t experts = 0;
    uint32_t top_k = 0;
    uint32_t moe_intermediate = 0;
    uint32_t shared_intermediate = 0;
    uint32_t hidden_size = 0;
    status = ::shelf::models::checked_u32(config.ffn.num_experts, "invalid expert count", experts);
    if (!status.ok()) return status;
    status = ::shelf::models::checked_u32(config.ffn.num_experts_per_tok, "invalid expert selection width",
                             top_k);
    if (!status.ok()) return status;
    if ((config.ffn.moe_intermediate_size % options.tp_size) != 0u) {
        return Status::unsupported(
            "MoE lowering: moe_intermediate_size must divide by tp_size", __FILE__,
            __LINE__);
    }
    status = ::shelf::models::checked_u32(config.ffn.moe_intermediate_size / options.tp_size,
                             "invalid routed expert width", moe_intermediate);
    if (!status.ok()) return status;
    status = ::shelf::models::checked_u32(config.ffn.shared_expert_intermediate_size,
                             "invalid shared expert width", shared_intermediate);
    if (!status.ok()) return status;
    status = ::shelf::models::checked_u32(config.hidden_size, "invalid hidden size", hidden_size);
    if (!status.ok()) return status;
    if (top_k > experts) {
        return Status::invalid_argument("more experts are selected than exist", __FILE__,
                                        __LINE__);
    }
    uint32_t fused_rows = 0;
    status = ::shelf::models::checked_double(moe_intermediate, "invalid fused expert width", fused_rows);
    if (!status.ok()) return status;

    // The rank's own widths. The routed experts keep their per-expert geometry and divide
    // along the expert axis; the shared expert and the backbone's heads divide in width.
    const uint32_t tp_size = options.tp_size;
    if ((experts % ep_size) != 0u) {
        return Status::unsupported("MoE lowering: num_experts must divide by ep_size",
                                   __FILE__, __LINE__);
    }
    if ((shared_intermediate % tp_size) != 0u) {
        return Status::unsupported(
            "MoE lowering: shared_expert_intermediate_size must divide by tp_size", __FILE__,
            __LINE__);
    }
    const uint32_t local_experts = experts / ep_size;
    const uint32_t local_shared_intermediate = shared_intermediate / tp_size;
    auto divide_heads = [&](std::size_t heads, const char* what) -> Result<uint32_t> {
        if (heads == 0u || (heads % tp_size) != 0u) {
            return Status::unsupported(what, __FILE__, __LINE__);
        }
        return static_cast<uint32_t>(heads / tp_size);
    };
    auto local_query_heads = divide_heads(config.num_attention_heads,
                                          "MoE lowering: num_attention_heads must divide by tp_size");
    if (!local_query_heads.ok()) return local_query_heads.status();
    auto local_kv_heads = divide_heads(config.num_key_value_heads,
                                       "MoE lowering: num_key_value_heads must divide by tp_size");
    if (!local_kv_heads.ok()) return local_kv_heads.status();
    auto local_key_heads = divide_heads(config.linear_num_key_heads,
                                        "MoE lowering: linear_num_key_heads must divide by tp_size");
    if (!local_key_heads.ok()) return local_key_heads.status();
    auto local_value_heads = divide_heads(config.linear_num_value_heads,
                                          "MoE lowering: linear_num_value_heads must divide by tp_size");
    if (!local_value_heads.ok()) return local_value_heads.status();

    ::shelf::runtime::LoweredPrimitives lowered;
    RT::PrimitiveGraph& pg = lowered.graph;
    pg.grouped_row_shape = RT::GroupedRowShape{local_experts, top_k};

    std::vector<const MW*> weight_pointers;
    auto add_weight = [&](const MW& w) -> uint32_t {
        weight_pointers.push_back(&w);
        lowered.weights.push_back(make_weight_slot(w));
        pg.weight_table.push_back(RT::MatrixwiseShapeKey{w.rows, w.cols});
        return static_cast<uint32_t>(weight_pointers.size() - 1);
    };

    std::vector<MoeExpertGroupPlan> plans(weights.layers.size());
    std::vector<LayerWeightIndices> layer_weights(weights.layers.size());
    const bool embed_loaded = first_stage || (last_stage && weights.lm_head_tied);
    const uint32_t embed_index = embed_loaded ? add_weight(weights.embed_tokens) : UINT32_MAX;
    for (std::size_t li = layer_lo; li < layer_hi; ++li) {
        auto plan_result = build_moe_expert_group_plan(config, li, ep_size, ep_rank, tp_size,
                                                        options.tp_rank);
        if (!plan_result.ok()) return plan_result.status();
        plans[li] = plan_result.release();

        const auto& lw = weights.layers[li];
        auto& idx = layer_weights[li];
        if (lw.is_gdn) {
            idx.gdn_qkv = add_weight(lw.attn_in_proj_qkv);
            idx.gdn_z = add_weight(lw.attn_in_proj_z);
            idx.gdn_b = add_weight(lw.attn_in_proj_b);
            idx.gdn_a = add_weight(lw.attn_in_proj_a);
            idx.gdn_out = add_weight(lw.attn_out_proj);
        } else {
            idx.attn_q = add_weight(lw.attn_q_proj);
            idx.attn_k = add_weight(lw.attn_k_proj);
            idx.attn_v = add_weight(lw.attn_v_proj);
            idx.attn_o = add_weight(lw.attn_o_proj);
        }
        idx.router = add_weight(lw.ffn.router);
        if (ffn_uses_exl3_experts(lw.ffn)) {
            idx.expert_gate = add_weight(lw.ffn.expert_gate);
            idx.expert_up = add_weight(lw.ffn.expert_up);
            if (lw.ffn.expert_gate_host.host_codes != nullptr) {
                idx.expert_gate_host = add_weight(lw.ffn.expert_gate_host);
                idx.expert_up_host = add_weight(lw.ffn.expert_up_host);
            }
        } else {
            idx.expert_w13 = add_weight(lw.ffn.expert_w13);
            if (lw.ffn.expert_w13_host.host_codes != nullptr) {
                idx.expert_w13_host = add_weight(lw.ffn.expert_w13_host);
            }
        }
        idx.expert_w2 = add_weight(lw.ffn.expert_w2);
        if (lw.ffn.expert_w2_host.host_codes != nullptr) {
            idx.expert_w2_host = add_weight(lw.ffn.expert_w2_host);
        }
        idx.shared_gate = add_weight(lw.ffn.shared_gate_proj);
        idx.shared_up = add_weight(lw.ffn.shared_up_proj);
        idx.shared_down = add_weight(lw.ffn.shared_down_proj);
        idx.shared_scale = add_weight(lw.ffn.shared_gate);
    }
    const bool lm_tied = weights.lm_head_tied;
    const uint32_t lm_index =
        last_stage ? (lm_tied ? embed_index : add_weight(weights.lm_head)) : UINT32_MAX;

    float eps = config.rms_norm_eps;
    float rope_theta = config.rope_theta;
    float partial = config.partial_rotary_factor;
    if (eps == 0) eps = 1e-6f;
    if (rope_theta == 0) rope_theta = 10000000.0f;
    if (partial == 0) partial = 0.25f;
    const uint32_t head_dim = static_cast<uint32_t>(config.attention_head_dim);
    const uint32_t rotary_dim = static_cast<uint32_t>((double)head_dim * (double)partial);

    auto reg_param = [&](const gpu::Tensor& t) -> uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = t.data<void>();
        std::size_t n = 1;
        for (std::size_t i = 0; i < t.ndim(); ++i) n *= t.dim(i);
        s.elements = static_cast<uint32_t>(n);
        s.dtype = t.element_size() == 2 ? RT::ValueDType::BF16 : RT::ValueDType::F32;
        lowered.parameters.push_back(s);
        return static_cast<uint32_t>(lowered.parameters.size() - 1);
    };
    auto reg_raw_param = [&](const void* ptr, std::uint32_t elements,
                             RT::ValueDType dtype) -> std::uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = ptr;
        s.elements = elements;
        s.dtype = dtype;
        lowered.parameters.push_back(s);
        return static_cast<std::uint32_t>(lowered.parameters.size() - 1);
    };
    std::vector<LayerParamIndices> layer_params(weights.layers.size());
    for (std::size_t li = layer_lo; li < layer_hi; ++li) {
        const auto& lw = weights.layers[li];
        auto& lp = layer_params[li];
        if (weights.host_experts_per_layer != 0u &&
            weights.expert_slot_map.ndim() != 0u && weights.expert_route_freq.ndim() != 0u) {
            const auto local_experts = static_cast<std::uint32_t>(
                weights.vram_experts_per_layer + weights.host_experts_per_layer);
            lp.expert_slot_map = reg_raw_param(
                weights.expert_slot_map.data<std::int32_t>() +
                    static_cast<std::size_t>(li) * local_experts,
                local_experts, RT::ValueDType::I32);
            lp.route_freq = reg_raw_param(
                weights.expert_route_freq.data<std::int32_t>() +
                    static_cast<std::size_t>(li) * local_experts,
                local_experts, RT::ValueDType::I32);
        }
        if (lw.input_layernorm_weight.ndim() > 0)
            lp.input_norm = reg_param(lw.input_layernorm_weight);
        if (lw.post_attention_layernorm_weight.ndim() > 0)
            lp.post_norm = reg_param(lw.post_attention_layernorm_weight);
        if (lw.is_gdn) {
            if (lw.attn_conv1d_weight.ndim() > 0) lp.conv = reg_param(lw.attn_conv1d_weight);
            if (lw.attn_norm_weight.ndim() > 0) lp.gdn_norm = reg_param(lw.attn_norm_weight);
            if (lw.attn_dt_bias.ndim() > 0) lp.dt_bias = reg_param(lw.attn_dt_bias);
            if (lw.attn_A_log.ndim() > 0) lp.a_log = reg_param(lw.attn_A_log);
        } else {
            if (lw.attn_q_norm_weight.ndim() > 0) lp.q_norm = reg_param(lw.attn_q_norm_weight);
            if (lw.attn_k_norm_weight.ndim() > 0) lp.k_norm = reg_param(lw.attn_k_norm_weight);
        }
    }
    const uint32_t final_norm_param =
        weights.final_norm_weight.ndim() > 0 ? reg_param(weights.final_norm_weight) : UINT32_MAX;

    ::shelf::models::Emitter em{pg};
    const RT::RowwiseShapeKey hidden_key{hidden_size};

    RT::ValueId layer_input = em.value(hidden_size);
    if (first_stage) {
        RT::ValueId tokens = em.value(0, RT::ValueDType::I32);
        RT::EmbeddingLookupNode n;
        n.vocab_size = weights.embed_tokens.rows;
        n.hidden_size = hidden_size;
        n.weight_shape =
            RT::MatrixwiseShapeKey{weights.embed_tokens.rows, weights.embed_tokens.cols};
        n.weight_index = embed_index;
        em.emit(RT::PrimitiveNode{n}, {tokens}, {layer_input});
        pg.nodes.back().debug_name = "embedding";
        pg.external_inputs.push_back(tokens);
    } else {
        pg.external_inputs.push_back(layer_input);
    }

    if (mtp != nullptr) {
        RT::ValueId previous = em.value(hidden_size);
        pg.external_inputs.push_back(previous);
        auto norm = [&](RT::ValueId v, const gpu::Tensor& weight) {
            RT::RmsNormNode n;
            n.shape = hidden_key;
            n.eps = eps;
            n.group_size = hidden_size;
            n.parameter_index = reg_param(weight);
            n.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
            return em.unary(RT::PrimitiveNode{n}, v, hidden_size);
        };
        RT::ValueId e = norm(layer_input, mtp->embed_norm);
        RT::ValueId h = norm(previous, mtp->hidden_norm);
        RT::ValueId cat = em.value(2u * hidden_size);
        RT::ConcatNode cn;
        cn.shape = RT::RowwiseShapeKey{2u * hidden_size};
        cn.input_shape_a = cn.input_shape_b = hidden_key;
        em.emit(RT::PrimitiveNode{cn}, {e, h}, {cat});
        layer_input = em.linear(mtp->fc, add_weight(mtp->fc), cat);
    }

    std::vector<RT::ValueId> hidden_tap_values(options.hidden_taps.size());
    std::vector<uint8_t> hidden_tap_found(options.hidden_taps.size(), 0);

    uint32_t next_gdn_state_index = 0;
    uint32_t next_attention_state_index = 0;

    for (std::size_t li = layer_lo; li < layer_hi; ++li) {
        const auto& lw = weights.layers[li];
        const auto& lw_idx = layer_weights[li];
        const auto& lp = layer_params[li];
        const std::string layer_prefix = "L" + std::to_string(li) + ".";

        ::shelf::qwen_backbone::HybridBlockLowering block;
        block.weight_input_norm = lp.input_norm;
        block.weight_post_norm = lp.post_norm;
        ::shelf::qwen_backbone::LayerGeometryInputs geometry_inputs;
        geometry_inputs.local_key_heads = local_key_heads.value();
        geometry_inputs.local_value_heads = local_value_heads.value();
        geometry_inputs.local_query_heads = local_query_heads.value();
        geometry_inputs.local_kv_heads = local_kv_heads.value();
        geometry_inputs.key_head_dim = static_cast<uint32_t>(config.linear_key_head_dim);
        geometry_inputs.value_head_dim = static_cast<uint32_t>(config.linear_value_head_dim);
        geometry_inputs.conv_kernel = static_cast<uint32_t>(config.linear_conv_kernel_dim);
        geometry_inputs.attention_head_dim = head_dim;
        geometry_inputs.rotary_dim = rotary_dim;
        geometry_inputs.rope_theta = rope_theta;
        geometry_inputs.rope_attention_factor = options.rope_attention_factor;
        geometry_inputs.eps = eps;
        ::shelf::qwen_backbone::fill_block_geometry(geometry_inputs, lw.is_gdn, false,
                                                    block);
        if (lw.is_gdn) {
            block.gdn_weights.qkv = weight_pointers[lw_idx.gdn_qkv];
            block.gdn_weights.z = weight_pointers[lw_idx.gdn_z];
            block.gdn_weights.b = weight_pointers[lw_idx.gdn_b];
            block.gdn_weights.a = weight_pointers[lw_idx.gdn_a];
            block.gdn_weights.out = weight_pointers[lw_idx.gdn_out];
            block.gdn_indices.w_qkv = lw_idx.gdn_qkv;
            block.gdn_indices.w_z = lw_idx.gdn_z;
            block.gdn_indices.w_b = lw_idx.gdn_b;
            block.gdn_indices.w_a = lw_idx.gdn_a;
            block.gdn_indices.w_out = lw_idx.gdn_out;
            block.gdn_indices.p_conv = lp.conv;
            block.gdn_indices.p_dt_bias = lp.dt_bias;
            block.gdn_indices.p_a_log = lp.a_log;
            block.gdn_indices.p_gdn_norm = lp.gdn_norm;
            block.gdn_indices.state_index = next_gdn_state_index++;
        } else {
            block.attention_weights.q = weight_pointers[lw_idx.attn_q];
            block.attention_weights.k = weight_pointers[lw_idx.attn_k];
            block.attention_weights.v = weight_pointers[lw_idx.attn_v];
            block.attention_weights.o = weight_pointers[lw_idx.attn_o];
            block.attention_indices.w_q = lw_idx.attn_q;
            block.attention_indices.w_k = lw_idx.attn_k;
            block.attention_indices.w_v = lw_idx.attn_v;
            block.attention_indices.w_o = lw_idx.attn_o;
            block.attention_indices.p_q_norm = lp.q_norm;
            block.attention_indices.p_k_norm = lp.k_norm;
            block.attention_indices.state_index = next_attention_state_index++;
        }

        for (std::size_t o = 0; o < options.override_layers.size(); ++o) {
            if (static_cast<std::size_t>(options.override_layers[o]) == li)
                lowered.layer_input_values.emplace_back(static_cast<uint32_t>(li),
                                                        layer_input);
        }

        const ::shelf::qwen_backbone::HybridBlockOutput blk =
            ::shelf::qwen_backbone::emit_hybrid_block(em, hidden_key, block, layer_input, layer_prefix);

        MoeFfnOutput ffn_out;
        status = emit_moe_ffn(em, plans[li], lw_idx, lp, lw.ffn, blk.post_norm,
                              blk.attention_residual, hidden_key, moe_intermediate,
                              local_shared_intermediate, local_experts, experts, top_k,
                              layer_prefix, ep_enabled, ffn_out);
        if (!status.ok()) return status;
        layer_input = ffn_out.layer_output;

        for (std::size_t t = 0; t < options.hidden_taps.size(); ++t) {
            if (static_cast<std::size_t>(options.hidden_taps[t]) == li) {
                hidden_tap_values[t] = layer_input;
                hidden_tap_found[t] = 1;
            }
        }
    }

    if (!last_stage) {
        pg.external_outputs.push_back(layer_input);
    } else {
        const MW* lmw = lm_tied ? &weights.embed_tokens : &weights.lm_head;
        if (lmw->rows != config.vocab_size) {
            return Status::unsupported("MoE lowering requires an unsharded lm_head", __FILE__,
                                       __LINE__);
        }
        ::shelf::qwen_backbone::HybridHeadLowering head;
        head.hidden_features = hidden_size;
        head.eps = eps;
        head.final_norm_param = final_norm_param;
        head.lm_shape = RT::MatrixwiseShapeKey{lmw->rows, lmw->cols};
        head.lm_weight_index = lm_index;
        head.out_vocab = lmw->rows;
        head.tail_output_is_normed_hidden = mtp != nullptr;
        ::shelf::qwen_backbone::emit_hybrid_head(em, head, layer_input);
    }

    for (std::size_t t = 0; t < hidden_tap_values.size(); ++t) {
        if (hidden_tap_found[t] == 0) {
            return Status::invalid_state("hidden tap layer was not lowered", __FILE__,
                                         __LINE__);
        }
        pg.external_outputs.push_back(hidden_tap_values[t]);
    }

    if (options.emit_normed_token_hidden) {
        if (final_norm_param == UINT32_MAX) {
            return Status::invalid_argument("the normed token hidden needs the final norm",
                                            __FILE__, __LINE__);
        }
        RT::RmsNormNode token_rms;
        token_rms.shape = hidden_key;
        token_rms.eps = eps;
        token_rms.group_size = hidden_size;
        token_rms.parameter_index = final_norm_param;
        token_rms.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
        RT::ValueId normed_tokens = em.unary(RT::PrimitiveNode{token_rms}, layer_input,
                                             hidden_size);
        pg.nodes.back().debug_name = "normed_token_hidden";
        pg.external_outputs.push_back(normed_tokens);
    }

    status = RT::validate_primitive_graph(pg);
    if (!status.ok()) return status;

    return lowered;
}

Result<::shelf::runtime::LoweredPrimitives> lower_qwen35_moe_to_primitives(
    const Qwen35MoeTextConfig& config, const Qwen35MoeModelWeights& weights,
    const Qwen35MoeLowerOptions& options) {
    return lower_blocks(config, weights, options, nullptr);
}

Result<::shelf::runtime::LoweredPrimitives> lower_qwen35_moe_mtp_to_primitives(
    const Qwen35MoeTextConfig& config, const Qwen35MoeModelWeights& weights,
    float rope_factor, const MW* head) {
    if (!weights.mtp) return Status::invalid_state("MoE MTP block missing", __FILE__, __LINE__);
    const auto& m = *weights.mtp;
    if (m.fc.rows != config.hidden_size || m.fc.cols != 2u * config.hidden_size ||
        m.embed_norm.ndim() != 1 || m.embed_norm.dim(0) != config.hidden_size ||
        m.hidden_norm.ndim() != 1 || m.hidden_norm.dim(0) != config.hidden_size)
        return Status::invalid_argument("MoE MTP projection shape mismatch", __FILE__, __LINE__);
    Qwen35MoeTextConfig draft = config;
    draft.num_hidden_layers = draft.full_attention_interval = 1;
    draft.layer_types = {1};
    Qwen35MoeModelWeights block;
    block.embed_tokens = weights.embed_tokens;
    block.lm_head_tied = weights.lm_head_tied && head == nullptr;
    block.lm_head = head ? *head : weights.lm_head;
    block.final_norm_weight = m.final_norm;
    block.layers = {m.layer};
    Qwen35MoeLowerOptions options;
    options.rope_attention_factor = rope_factor;
    return lower_blocks(draft, block, options, &m);
}

}  // namespace ::shelf::qwen35::moe
