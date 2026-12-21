#include <shelf/models/muse_glimmer/model/direct_forward.h>
#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/runtime/executor.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>

namespace {

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL:%d: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

}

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
            m->encoding = shelf::weights::MatrixEncoding::Exl3;
            m->quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
            m->exl3_ka = 4;
        }
    }

    const std::uint32_t taps[2] = {1u, 2u};
    auto direct = shelf::muse_glimmer::build_direct_forward(
        c, w, std::span<const std::uint32_t>(taps, 2), 16u, 16u);
    CHECK(direct.ok());
    CHECK(direct.value().hooks.active());
    CHECK(direct.value().hooks.plan_spec.external_output_count == 6u);
    CHECK(direct.value().hooks.plan_spec.logits_width == 202048u);
    CHECK(direct.value().hooks.plan_spec.needs_exl3_workspace);
    CHECK(direct.value().rope_profiles.size() == 1u);
    CHECK(direct.value().parameters.size() == 17u);

    const std::uint32_t dup_taps[2] = {1u, 1u};
    CHECK(!shelf::muse_glimmer::build_direct_forward(
        c, w, std::span<const std::uint32_t>(dup_taps, 2), 16u, 16u).ok());
    const std::uint32_t oob_taps[1] = {4u};
    CHECK(!shelf::muse_glimmer::build_direct_forward(
        c, w, std::span<const std::uint32_t>(oob_taps, 1), 16u, 16u).ok());

    shelf::runtime::ExecutorConfig ecfg;
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 1u;
    ecfg.max_scheduled_output_rows = 16u;
    ecfg.target_hidden_tap_count = 2u;
    ecfg.target_hidden_taps[0] = 1u;
    ecfg.target_hidden_taps[1] = 2u;
    shelf::weights::Exl3LinearShape exl3;
    auto def = shelf::muse_glimmer::build_model_definition(c, w, ecfg, exl3);
    CHECK(def.ok());
    CHECK(def.value().input.lowered.graph.nodes.empty());
    CHECK(def.value().config.direct_forward.active());
    CHECK(def.value().config.rope_profiles.size() == 1u);

    auto plan = shelf::runtime::plan_executor(def.release(), 2u);
    CHECK(plan.ok());
    CHECK(plan.value().direct_only);
    CHECK(plan.value().program_set.programs[0].dispatches.empty());
    CHECK(plan.value().external_output_count == 6u);
    CHECK(plan.value().logits_width == 202048u);
    CHECK(plan.value().rope_table_count == 1u);
    CHECK(plan.value().direct_needs_exl3_workspace);

    std::printf("test_muse_glimmer_direct_contract: PASS\n");
    return 0;
}
