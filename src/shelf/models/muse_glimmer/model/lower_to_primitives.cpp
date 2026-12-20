#include <shelf/models/muse_glimmer/model/lower_to_primitives.h>

#include <shelf/models/common/emitter.h>
#include <shelf/models/common/qwen_backbone/weight_slot.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace shelf::muse_glimmer {
namespace RT = shelf::runtime;

Result<RT::LoweredPrimitives> lower_to_primitives(
    const Config& c, const ModelWeights& w, const LowerOptions& options) {
    if (w.layers.size() != c.num_hidden_layers || c.head_dim == 0 ||
        c.num_key_value_heads == 0 || c.num_attention_heads == 0 ||
        c.num_attention_heads % c.num_key_value_heads != 0 ||
        c.hidden_size == 0 || c.intermediate_size == 0 || c.vocab_size == 0 ||
        c.hidden_size > UINT32_MAX || c.intermediate_size > UINT32_MAX / 2 ||
        c.vocab_size > UINT32_MAX || w.lm_head.rows < c.vocab_size ||
        c.num_attention_heads > UINT32_MAX / c.head_dim ||
        c.num_key_value_heads > UINT32_MAX / c.head_dim ||
        c.is_sliding_layer.size() != c.num_hidden_layers ||
        c.layer_rope_theta.size() != c.num_hidden_layers) {
        return Status::invalid_argument(
            "muse_glimmer: invalid lowering geometry", __FILE__, __LINE__);
    }

    for (std::size_t t = 0; t < options.hidden_taps.size(); ++t) {
        const std::size_t layer = options.hidden_taps[t];
        if (layer >= w.layers.size()) {
            return Status::invalid_argument(
                "muse_glimmer: hidden tap layer index out of range", __FILE__, __LINE__);
        }
        for (std::size_t u = 0; u < t; ++u) {
            if (static_cast<std::size_t>(options.hidden_taps[u]) == layer) {
                return Status::invalid_argument(
                    "muse_glimmer: duplicate hidden tap layer index", __FILE__, __LINE__);
            }
        }
    }

    const std::uint32_t h = static_cast<std::uint32_t>(c.hidden_size);
    const std::uint32_t d = static_cast<std::uint32_t>(c.head_dim);
    const std::uint32_t q = static_cast<std::uint32_t>(c.num_attention_heads * c.head_dim);
    const std::uint32_t kv = static_cast<std::uint32_t>(c.num_key_value_heads * c.head_dim);
    const std::uint32_t f = static_cast<std::uint32_t>(c.intermediate_size);

    std::vector<RT::EffectiveRopeProfile> rope_profiles;
    auto register_rope_theta = [&](double theta) -> std::uint32_t {
        for (std::size_t idx = 0; idx < rope_profiles.size(); ++idx) {
            if (rope_profiles[idx].theta == theta) return static_cast<std::uint32_t>(idx);
        }
        RT::EffectiveRopeProfile prof;
        prof.type = RT::EffectiveRopeProfile::Type::Default;
        prof.theta = theta;
        prof.rotary_dim = d;
        prof.float32_frequencies = true;
        rope_profiles.push_back(prof);
        return static_cast<std::uint32_t>(rope_profiles.size() - 1u);
    };
    register_rope_theta(c.rope_theta);

    RT::LoweredPrimitives lowered;
    auto& pg = lowered.graph;
    ::shelf::models::Emitter em{pg};

    std::vector<RT::ValueId> hidden_tap_values(options.hidden_taps.size());
    std::vector<std::uint8_t> hidden_tap_found(options.hidden_taps.size(), 0u);

    auto weight = [&](const shelf::weights::MatrixWeight& m) {
        pg.weight_table.push_back(RT::MatrixwiseShapeKey{m.rows, m.cols});
        lowered.weights.push_back(::shelf::qwen_backbone::make_weight_slot(m));
        return static_cast<std::uint32_t>(lowered.weights.size() - 1);
    };
    auto param = [&](const gpu::Tensor& t) {
        RT::StaticParameterSlot p{};
        p.device_ptr = t.data();
        p.elements = t.ndim() == 1 ? static_cast<std::uint32_t>(t.dim(0)) : 0;
        p.dtype = RT::ValueDType::BF16;
        lowered.parameters.push_back(p);
        return static_cast<std::uint32_t>(lowered.parameters.size() - 1);
    };
    auto norm_weighted = [&](RT::ValueId input, std::uint32_t width, std::uint32_t group,
                             const gpu::Tensor& tensor, RT::RmsNormWeightMode mode,
                             double eps, const std::string& name) {
        RT::RmsNormNode node;
        node.shape = RT::RowwiseShapeKey{width};
        node.eps = static_cast<float>(eps);
        node.group_size = group;
        node.parameter_index = param(tensor);
        node.weight_mode = mode;
        node.weight_offset = 0.0f;
        RT::ValueId out = em.value(width, RT::ValueDType::BF16, pg.value_row_domain(input));
        em.emit(RT::PrimitiveNode{node}, {input}, {out});
        pg.nodes.back().debug_name = name;
        return out;
    };
    auto norm_weightless = [&](RT::ValueId input, std::uint32_t width, std::uint32_t group,
                               RT::ValueDType out_dtype, double eps, const std::string& name) {
        RT::RmsNormNode node;
        node.shape = RT::RowwiseShapeKey{width};
        node.eps = static_cast<float>(eps);
        node.group_size = group;
        node.parameter_index = RT::kNoParameter;
        node.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
        node.weight_offset = 0.0f;
        RT::ValueId out = em.value(width, out_dtype, pg.value_row_domain(input));
        em.emit(RT::PrimitiveNode{node}, {input}, {out});
        pg.nodes.back().debug_name = name;
        return out;
    };
    auto residual = [&](RT::ValueId a, RT::ValueId b, const std::string& name) {
        auto out = em.value(h);
        em.emit(RT::PrimitiveNode{RT::ResidualAddNode{RT::RowwiseShapeKey{h}}}, {a, b}, {out});
        pg.nodes.back().debug_name = name;
        return out;
    };

    auto tokens = em.value(0, RT::ValueDType::I32);
    auto emb_raw = em.value(h);
    RT::EmbeddingLookupNode emb;
    emb.vocab_size = w.embed_tokens.rows;
    emb.hidden_size = h;
    emb.weight_shape = {w.embed_tokens.rows, w.embed_tokens.cols};
    emb.weight_index = weight(w.embed_tokens);
    em.emit(RT::PrimitiveNode{emb}, {tokens}, {emb_raw});
    pg.nodes.back().debug_name = "embedding";
    pg.external_inputs.push_back(tokens);

    auto x = norm_weightless(emb_raw, h, h, RT::ValueDType::BF16, c.rms_norm_eps, "embed_norm");

    const RT::AttentionShapeKey attn{
        static_cast<std::uint32_t>(c.num_attention_heads),
        static_cast<std::uint32_t>(c.num_key_value_heads),
        d,
        d,
    };
    const float sm_scale =
        static_cast<float>(c.qk_scale_factor / std::sqrt(static_cast<double>(d)));

    for (std::uint32_t i = 0; i < w.layers.size(); ++i) {
        const auto& l = w.layers[i];
        const std::string p = "L" + std::to_string(i) + ".";
        lowered.layer_input_values.emplace_back(i, x);

        auto n = norm_weighted(
            x, h, h, l.input_layernorm, RT::RmsNormWeightMode::ONE_PLUS,
            c.rms_norm_eps, p + "input_layernorm");

        auto qraw = em.linear(l.q_proj, weight(l.q_proj), n);
        pg.nodes.back().debug_name = p + "q_proj";
        auto kraw = em.linear(l.k_proj, weight(l.k_proj), n);
        pg.nodes.back().debug_name = p + "k_proj";
        auto v = em.linear(l.v_proj, weight(l.v_proj), n);
        pg.nodes.back().debug_name = p + "v_proj";
        auto attn_gate = em.linear(l.attn_gate_proj, weight(l.attn_gate_proj), n);
        pg.nodes.back().debug_name = p + "attn_gate_proj";

        const double layer_theta = c.rope_theta_for(i);
        RT::ValueId q_ready;
        RT::ValueId k_ready;
        if (layer_theta > 0.0) {
            const std::uint32_t rope_idx = register_rope_theta(layer_theta);
            auto qn = norm_weightless(
                qraw, q, d, RT::ValueDType::F32, c.rms_norm_eps, p + "q_norm");
            auto kn = norm_weightless(
                kraw, kv, d, RT::ValueDType::F32, c.rms_norm_eps, p + "k_norm");
            RT::RoPENode rope{attn, d, d, static_cast<float>(layer_theta), 1.0f, rope_idx, false};
            q_ready = em.unary(RT::PrimitiveNode{rope}, qn, q);
            pg.nodes.back().debug_name = p + "q_rope";
            k_ready = em.unary(RT::PrimitiveNode{rope}, kn, kv);
            pg.nodes.back().debug_name = p + "k_rope";
        } else {
            q_ready = norm_weightless(
                qraw, q, d, RT::ValueDType::BF16, c.rms_norm_eps, p + "q_norm");
            k_ready = norm_weightless(
                kraw, kv, d, RT::ValueDType::BF16, c.rms_norm_eps, p + "k_norm");
        }

        auto state = pg.alloc_state(RT::PrimitiveStateKind::KV_CACHE, i);
        em.emit(RT::PrimitiveNode{RT::KvAppendNode{attn, i}}, {k_ready, v}, {}, {}, {state});
        pg.nodes.back().debug_name = p + "kv_append";

        auto context = em.value(q, RT::ValueDType::F32);
        RT::PagedAttentionNode pan;
        pan.attention = attn;
        pan.scale = sm_scale;
        pan.state_index = i;
        pan.sliding_window =
            c.is_sliding(i) ? static_cast<std::uint32_t>(c.sliding_window) : 0u;
        em.emit(RT::PrimitiveNode{pan}, {q_ready}, {context}, {state});
        pg.nodes.back().debug_name = p + "attention";

        auto gate_sig = em.value(q, RT::ValueDType::F32);
        em.emit(RT::PrimitiveNode{RT::SigmoidNode{RT::RowwiseShapeKey{q}}},
                {attn_gate}, {gate_sig});
        pg.nodes.back().debug_name = p + "attn_gate_sigmoid";

        auto gated_ctx = em.value(q, RT::ValueDType::BF16);
        em.emit(RT::PrimitiveNode{RT::MulNode{RT::RowwiseShapeKey{q}}},
                {context, gate_sig}, {gated_ctx});
        pg.nodes.back().debug_name = p + "attn_gated";

        auto o_out = em.linear(l.o_proj, weight(l.o_proj), gated_ctx);
        pg.nodes.back().debug_name = p + "o_proj";
        auto attn_post = norm_weighted(
            o_out, h, h, l.post_attention_layernorm, RT::RmsNormWeightMode::ONE_PLUS,
            c.post_norm_eps, p + "post_attention_layernorm");
        auto ar = residual(x, attn_post, p + "attention_residual");

        auto fn = norm_weighted(
            ar, h, h, l.pre_feedforward_layernorm, RT::RmsNormWeightMode::ONE_PLUS,
            c.rms_norm_eps, p + "pre_feedforward_layernorm");
        auto mlp_gate = em.linear(l.mlp_gate_proj, weight(l.mlp_gate_proj), fn);
        pg.nodes.back().debug_name = p + "mlp_gate_proj";
        auto mlp_up = em.linear(l.mlp_up_proj, weight(l.mlp_up_proj), fn);
        pg.nodes.back().debug_name = p + "mlp_up_proj";

        auto mlp_prod = em.value(f);
        em.emit(RT::PrimitiveNode{RT::SwiGluNode{RT::RowwiseShapeKey{f}, false}},
                {mlp_gate, mlp_up}, {mlp_prod});
        pg.nodes.back().debug_name = p + "mlp_product";

        auto mlp_down = em.linear(l.mlp_down_proj, weight(l.mlp_down_proj), mlp_prod);
        pg.nodes.back().debug_name = p + "mlp_down_proj";
        auto mlp_post = norm_weighted(
            mlp_down, h, h, l.post_feedforward_layernorm, RT::RmsNormWeightMode::ONE_PLUS,
            c.post_norm_eps, p + "post_feedforward_layernorm");
        x = residual(ar, mlp_post, p + "output");
        lowered.layer_output_values.emplace_back(i, x);

        for (std::size_t t = 0; t < options.hidden_taps.size(); ++t) {
            if (static_cast<std::size_t>(options.hidden_taps[t]) == i) {
                hidden_tap_values[t] = x;
                hidden_tap_found[t] = 1u;
            }
        }
    }

    auto selected = em.value(h, RT::ValueDType::BF16, RT::ValueRowDomain::OUTPUT_ROWS);
    em.emit(RT::PrimitiveNode{RT::OutputGatherNode{RT::RowwiseShapeKey{h}}}, {x}, {selected});
    pg.nodes.back().debug_name = "selected_hidden";

    auto normalized = norm_weighted(
        selected, h, h, w.final_norm, RT::RmsNormWeightMode::DIRECT,
        c.rms_norm_eps, "final_norm");
    auto raw_logits = em.linear(w.lm_head, weight(w.lm_head), normalized, RT::ValueDType::F32);
    pg.nodes.back().debug_name = "raw_logits";

    RT::ValueId logits = raw_logits;
    if (c.output_multiplier != 1.0 || c.final_logit_softcapping > 0.0) {
        logits = em.value(w.lm_head.rows, RT::ValueDType::F32, RT::ValueRowDomain::OUTPUT_ROWS);
        RT::ScaleNode sc;
        sc.shape = RT::RowwiseShapeKey{w.lm_head.rows};
        sc.scale = static_cast<float>(c.output_multiplier);
        sc.softcap = static_cast<float>(c.final_logit_softcapping);
        em.emit(RT::PrimitiveNode{sc}, {raw_logits}, {logits});
        pg.nodes.back().debug_name = "logits";
    } else {
        pg.nodes.back().debug_name = "logits";
    }

    auto sampled = em.value(1, RT::ValueDType::I32, RT::ValueRowDomain::OUTPUT_ROWS);
    em.emit(RT::PrimitiveNode{RT::SamplingNode{static_cast<std::uint32_t>(c.vocab_size)}},
            {logits}, {sampled});
    pg.nodes.back().debug_name = "sampled";
    pg.external_outputs = {selected, logits, sampled, x};

    for (std::size_t t = 0; t < hidden_tap_values.size(); ++t) {
        if (hidden_tap_found[t] == 0u) {
            return Status::invalid_state(
                "muse_glimmer: hidden tap layer was not lowered", __FILE__, __LINE__);
        }
        pg.external_outputs.push_back(hidden_tap_values[t]);
    }

    for (const auto& node : pg.nodes) {
        if ((node.debug_name == "embed_norm" || node.debug_name.rfind("L0.", 0) == 0) &&
            !node.outputs.empty()) {
            lowered.trace_values.emplace_back(node.debug_name, node.outputs[0]);
        }
    }

    Status st = RT::validate_primitive_graph(pg);
    if (!st.ok()) return st;
    if (options.rope_profiles_out != nullptr) {
        *options.rope_profiles_out = std::move(rope_profiles);
    }
    return lowered;
}

}
