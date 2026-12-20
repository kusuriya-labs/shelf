#include <shelf/models/muse_glimmer/model/lower_to_primitives.h>
#include <shelf/runtime/graph/primitive_node.h>
#include <shelf/runtime/program/program.h>

#include <cmath>
#include <cstdio>
#include <variant>

int main() {
    shelf::muse_glimmer::Config c;
    c.num_hidden_layers = 4;
    c.hidden_size = 6656;
    c.intermediate_size = 19968;
    c.num_attention_heads = 32;
    c.num_key_value_heads = 2;
    c.head_dim = 128;
    c.vocab_size = 202048;
    c.max_position_embeddings = 1048576;
    c.sliding_window = 2048;
    c.rms_norm_eps = 1e-5;
    c.post_norm_eps = 1e-8;
    c.qk_scale_factor = 3.87;
    c.output_multiplier = 0.19611613513818404;
    c.final_logit_softcapping = 20.0;
    c.rope_theta = 500000.0;
    c.tie_word_embeddings = false;
    c.is_sliding_layer = {1, 1, 1, 0};
    c.layer_rope_theta = {500000.0, 500000.0, 500000.0, 0.0};

    shelf::muse_glimmer::ModelWeights w;
    w.layers.resize(4);
    auto shape = [](auto& m, std::uint32_t rows, std::uint32_t cols) {
        m.rows = rows;
        m.cols = cols;
        m.k_padded = cols;
    };
    shape(w.embed_tokens, 202048, 6656);
    shape(w.lm_head, 202048, 6656);
    for (auto& l : w.layers) {
        shape(l.q_proj, 4096, 6656);
        shape(l.k_proj, 256, 6656);
        shape(l.v_proj, 256, 6656);
        shape(l.attn_gate_proj, 4096, 6656);
        shape(l.o_proj, 6656, 4096);
        shape(l.mlp_gate_proj, 19968, 6656);
        shape(l.mlp_up_proj, 19968, 6656);
        shape(l.mlp_down_proj, 6656, 19968);
        for (auto* m : {&l.q_proj, &l.k_proj, &l.v_proj, &l.attn_gate_proj, &l.o_proj,
                        &l.mlp_gate_proj, &l.mlp_up_proj, &l.mlp_down_proj}) {
            m->quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
            m->exl3_ka = 4;
        }
    }

    const std::uint32_t taps[2] = {1u, 2u};
    shelf::muse_glimmer::LowerOptions lopts;
    lopts.hidden_taps = std::span<const std::uint32_t>(taps, 2);
    auto lowered = shelf::muse_glimmer::lower_to_primitives(c, w, lopts);
    if (!lowered.ok()) {
        std::fprintf(stderr, "lower failed: %s\n", lowered.status().message().c_str());
        return 1;
    }

    const auto& g = lowered.value().graph;
    int l0_q_norm = -1, l0_q_rope = -1, l0_k_norm = -1, l0_k_rope = -1;
    int l3_q_norm = -1, l3_q_rope = -1, l3_k_norm = -1, l3_k_rope = -1;
    bool checked_embed_norm = false;
    bool checked_final_norm = false;
    bool checked_scale_softcap = false;
    bool checked_l0_attn = false;
    bool checked_l3_attn = false;
    bool checked_l0_gate = false;
    unsigned one_plus_norms = 0;

    const float expected_sm_scale = static_cast<float>(3.87 / std::sqrt(128.0));

    for (int idx = 0; idx < static_cast<int>(g.nodes.size()); ++idx) {
        const auto& n = g.nodes[static_cast<std::size_t>(idx)];
        if (n.debug_name == "embed_norm") {
            const auto* norm = std::get_if<shelf::runtime::RmsNormNode>(&n.node);
            if (!norm || norm->parameter_index != shelf::runtime::kNoParameter ||
                std::abs(norm->eps - 1e-5f) > 1e-9f) {
                std::fprintf(stderr, "embed_norm contract mismatch\n");
                return 1;
            }
            checked_embed_norm = true;
        }
        if (n.debug_name == "final_norm") {
            const auto* norm = std::get_if<shelf::runtime::RmsNormNode>(&n.node);
            if (!norm || norm->parameter_index == shelf::runtime::kNoParameter ||
                norm->weight_mode != shelf::runtime::RmsNormWeightMode::DIRECT ||
                norm->weight_offset != 0.0f ||
                std::abs(norm->eps - 1e-5f) > 1e-9f) {
                std::fprintf(stderr, "final_norm must be DIRECT (0+w), eps=1e-5\n");
                return 1;
            }
            checked_final_norm = true;
        }
        if (const auto* norm = std::get_if<shelf::runtime::RmsNormNode>(&n.node)) {
            if (norm->parameter_index != shelf::runtime::kNoParameter &&
                norm->weight_mode == shelf::runtime::RmsNormWeightMode::ONE_PLUS) {
                if (n.debug_name.find("post_") != std::string::npos) {
                    if (std::abs(norm->eps - 1e-8f) > 1e-12f) {
                        std::fprintf(stderr, "%s must use post_norm_eps=1e-8\n",
                                     n.debug_name.c_str());
                        return 1;
                    }
                } else {
                    if (std::abs(norm->eps - 1e-5f) > 1e-9f) {
                        std::fprintf(stderr, "%s must use rms_norm_eps=1e-5\n",
                                     n.debug_name.c_str());
                        return 1;
                    }
                }
                ++one_plus_norms;
            }
        }
        if (n.debug_name == "L0.q_norm") l0_q_norm = idx;
        if (n.debug_name == "L0.q_rope") l0_q_rope = idx;
        if (n.debug_name == "L0.k_norm") l0_k_norm = idx;
        if (n.debug_name == "L0.k_rope") l0_k_rope = idx;
        if (n.debug_name == "L3.q_norm") l3_q_norm = idx;
        if (n.debug_name == "L3.q_rope") l3_q_rope = idx;
        if (n.debug_name == "L3.k_norm") l3_k_norm = idx;
        if (n.debug_name == "L3.k_rope") l3_k_rope = idx;
        if (n.debug_name == "L0.attn_gate_sigmoid") {
            if (!std::holds_alternative<shelf::runtime::SigmoidNode>(n.node)) return 1;
            checked_l0_gate = true;
        }
        if (n.debug_name == "L0.attention") {
            const auto* attn = std::get_if<shelf::runtime::PagedAttentionNode>(&n.node);
            if (!attn || attn->sliding_window != 2048u ||
                std::abs(attn->scale - expected_sm_scale) > 1e-5f) {
                std::fprintf(stderr, "L0 sliding attention contract mismatch\n");
                return 1;
            }
            checked_l0_attn = true;
        }
        if (n.debug_name == "L3.attention") {
            const auto* attn = std::get_if<shelf::runtime::PagedAttentionNode>(&n.node);
            if (!attn || attn->sliding_window != 0u ||
                std::abs(attn->scale - expected_sm_scale) > 1e-5f) {
                std::fprintf(stderr, "L3 global attention contract mismatch\n");
                return 1;
            }
            checked_l3_attn = true;
        }
        if (n.debug_name == "logits") {
            const auto* sc = std::get_if<shelf::runtime::ScaleNode>(&n.node);
            if (!sc || std::abs(sc->scale - static_cast<float>(c.output_multiplier)) > 1e-6f ||
                std::abs(sc->softcap - 20.0f) > 1e-5f) {
                std::fprintf(stderr, "logits ScaleNode contract mismatch\n");
                return 1;
            }
            checked_scale_softcap = true;
        }
    }

    if (!checked_embed_norm || !checked_final_norm || !checked_scale_softcap ||
        !checked_l0_attn || !checked_l3_attn || !checked_l0_gate ||
        one_plus_norms != 16u ||
        l0_q_norm < 0 || l0_q_rope <= l0_q_norm ||
        l0_k_norm < 0 || l0_k_rope <= l0_k_norm ||
        l3_q_norm < 0 || l3_q_rope >= 0 ||
        l3_k_norm < 0 || l3_k_rope >= 0 ||
        g.external_outputs.size() != 6u) {
        std::fprintf(stderr, "muse_glimmer graph topology check failed\n");
        return 1;
    }

    shelf::runtime::ProgramBuildOptions opts;
    opts.max_token_rows = 16;
    opts.max_output_rows = 16;
    auto prefill = shelf::runtime::build_program(
        g, {lowered.value().weights.data(), lowered.value().weights.size()},
        shelf::runtime::RowBucket::R16, shelf::runtime::ExecutionClass::PREFILL, opts);
    if (!prefill.ok()) {
        std::fprintf(stderr, "build_program prefill failed: %s\n",
                     prefill.status().message().c_str());
        return 1;
    }
    auto decode = shelf::runtime::build_program(
        g, {lowered.value().weights.data(), lowered.value().weights.size()},
        shelf::runtime::RowBucket::R16, shelf::runtime::ExecutionClass::DECODE, opts);
    if (!decode.ok()) {
        std::fprintf(stderr, "build_program decode failed: %s\n",
                     decode.status().message().c_str());
        return 1;
    }

    bool saw_local_swa = false;
    bool saw_global_full = false;
    bool saw_softcap = false;
    for (const auto& b : prefill.value().dispatches) {
        if (b.kernel_id == shelf::runtime::KernelId::PAGED_ATTENTION) {
            if (b.flags == 2048u) saw_local_swa = true;
            if (b.flags == 0u) saw_global_full = true;
        }
        if (b.kernel_id == shelf::runtime::KernelId::SCALE &&
            std::abs(b.scalar_b - 20.0f) < 1e-5f) {
            saw_softcap = true;
        }
    }
    if (!saw_local_swa || !saw_global_full || !saw_softcap) {
        std::fprintf(stderr, "program dispatch bindings mismatch\n");
        return 1;
    }

    std::printf("test_muse_glimmer_lowering: PASS\n");
    return 0;
}
