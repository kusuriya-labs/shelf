#include <shelf/models/hunyuan_dense/model/direct_forward.h>
#include <shelf/models/hunyuan_dense/model/executor_definition.h>
#include <shelf/runtime/executor.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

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
    shelf::hunyuan_dense::Config c;
    c.num_hidden_layers = 2;
    c.hidden_size = 2048;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 4;
    c.head_dim = 128;
    c.intermediate_size = 6144;
    c.vocab_size = 120818;
    c.max_position_embeddings = 262144;
    c.rms_norm_eps = 1e-5;
    c.rope_theta = 10000.0;
    c.tie_word_embeddings = true;
    c.rope_scaling.type = "dynamic";
    c.rope_scaling.alpha = 1000.0;

    shelf::hunyuan_dense::ModelWeights w;
    w.layers.resize(2);
    auto shape = [](auto& m, std::uint32_t rows, std::uint32_t cols) {
        m.rows = rows;
        m.cols = cols;
        m.k_padded = cols;
    };
    shape(w.embed_tokens, 120818, 2048);
    shape(w.lm_head, 120832, 2048);
    w.lm_head.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.lm_head.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    w.lm_head.exl3_ka = 6;
    for (auto& l : w.layers) {
        shape(l.q_proj, 2048, 2048);
        shape(l.k_proj, 512, 2048);
        shape(l.v_proj, 512, 2048);
        shape(l.o_proj, 2048, 2048);
        shape(l.gate_proj, 6144, 2048);
        shape(l.up_proj, 6144, 2048);
        shape(l.down_proj, 2048, 6144);
        for (auto* m : {&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj,
                        &l.gate_proj, &l.up_proj, &l.down_proj}) {
            m->encoding = shelf::weights::MatrixEncoding::Exl3;
            m->quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
            m->exl3_ka = 4;
        }
    }

    auto direct = shelf::hunyuan_dense::build_direct_forward(c, w, 16u, 16u);
    CHECK(direct.ok());
    CHECK(direct.value().hooks.active());
    CHECK(direct.value().hooks.plan_spec.logits_width == 120832u);
    CHECK(direct.value().hooks.plan_spec.external_output_count == 4u);
    CHECK(direct.value().hooks.plan_spec.needs_exl3_workspace);
    CHECK(direct.value().parameters.size() == 9u);
    for (const auto& ws : direct.value().weights) {
        CHECK(!ws.has_exl3_linear_dense2b());
    }

    shelf::runtime::ExecutorConfig ecfg;
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 1u;
    ecfg.max_scheduled_output_rows = 16u;
    shelf::weights::Exl3LinearShape exl3;
    auto def = shelf::hunyuan_dense::build_model_definition(c, w, ecfg, exl3);
    CHECK(def.ok());
    CHECK(def.value().input.lowered.graph.nodes.empty());
    CHECK(def.value().config.direct_forward.active());
    CHECK(def.value().config.custom_decode.whole_program_dispatch != nullptr);
    CHECK(def.value().config.custom_decode.layer_dispatch == nullptr);

    auto plan = shelf::runtime::plan_executor(def.release(), 2u);
    CHECK(plan.ok());
    CHECK(plan.value().direct_only);
    CHECK(plan.value().program_set.programs[0].dispatches.empty());
    CHECK(plan.value().logits_width == 120832u);
    CHECK(plan.value().rope_table_count == 1u);
    CHECK(plan.value().direct_needs_exl3_workspace);

    std::printf("test_hunyuan_dense_direct_contract: PASS\n");
    return 0;
}
