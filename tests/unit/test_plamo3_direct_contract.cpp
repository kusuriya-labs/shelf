#include <shelf/models/plamo3/model/direct_forward.h>
#include <shelf/models/plamo3/model/executor_definition.h>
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
    shelf::plamo3::Config c;
    c.hidden_size = 1536;
    c.head_dim = 128;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 1;
    c.intermediate_size = 6144;
    c.vocab_size = 107520;
    c.num_hidden_layers = 8;
    c.sliding_window_pattern = 8;
    c.rms_norm_eps = 1e-6;
    c.local_rope.theta = 10000;
    c.full_rope.theta = 1000000;
    c.full_rope.factor = 256;

    shelf::plamo3::ModelWeights w;
    w.layers.resize(8);
    auto shape = [](auto& m, std::uint32_t rows, std::uint32_t cols) {
        m.rows = rows;
        m.cols = cols;
        m.k_padded = cols;
    };
    shape(w.embed_tokens, 107520, 1536);
    shape(w.lm_head, 107520, 1536);
    for (auto& l : w.layers) {
        shape(l.qkv, 2304, 1536);
        shape(l.o_proj, 1536, 2048);
        shape(l.gate_up, 12288, 1536);
        shape(l.down, 1536, 6144);
    }

    auto fused = shelf::plamo3::build_direct_forward(c, w, 16u, 16u);
    CHECK(fused.ok());
    CHECK(fused.value().hooks.active());
    CHECK(fused.value().weights.size() == 2u + 8u * 4u);
    CHECK(fused.value().parameters.size() == 49u);
    CHECK(fused.value().hooks.plan_spec.external_output_count == 4u);
    CHECK(!fused.value().hooks.plan_spec.needs_exl3_workspace);

    shelf::runtime::ExecutorConfig ecfg;
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 1u;
    ecfg.max_scheduled_output_rows = 16u;
    shelf::weights::Exl3LinearShape exl3;
    auto def = shelf::plamo3::build_model_definition(c, w, ecfg, exl3);
    CHECK(def.ok());
    auto plan = shelf::runtime::plan_executor(def.release(), 2u);
    CHECK(plan.ok());
    CHECK(plan.value().direct_only);
    CHECK(plan.value().program_set.programs[0].dispatches.empty());
    CHECK(plan.value().rope_table_count == 2u);

    for (auto& l : w.layers) {
        l.split_projections = true;
        shape(l.q, 2048, 1536);
        shape(l.k, 128, 1536);
        shape(l.v, 128, 1536);
        shape(l.gate, 6144, 1536);
        shape(l.up, 6144, 1536);
    }
    auto separate = shelf::plamo3::build_direct_forward(c, w, 16u, 16u);
    CHECK(separate.ok());
    CHECK(separate.value().weights.size() == 2u + 8u * 7u);

    c.hidden_size = 2560;
    c.intermediate_size = 10240;
    c.num_hidden_layers = 24;
    c.num_attention_heads = 24;
    c.num_key_value_heads = 4;
    w.layers.resize(24);
    for (auto& l : w.layers) {
        l.split_projections = true;
        shape(l.q, 3072, 2560);
        shape(l.k, 512, 2560);
        shape(l.v, 512, 2560);
        shape(l.o_proj, 2560, 3072);
        shape(l.gate, 10240, 2560);
        shape(l.up, 10240, 2560);
        shape(l.down, 2560, 10240);
        for (auto* matrix : {&l.q, &l.k, &l.v, &l.o_proj, &l.gate, &l.up, &l.down}) {
            matrix->encoding = shelf::weights::MatrixEncoding::Exl3;
            matrix->quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
            matrix->exl3_ka = 4;
        }
    }
    w.layers[0].q.exl3_ka = 5;
    w.layers[0].down.exl3_ka = 4;
    w.lm_head.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.lm_head.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    w.lm_head.exl3_ka = 8;
    auto target = shelf::plamo3::build_direct_forward(c, w, 16u, 16u);
    CHECK(target.ok());
    CHECK(target.value().hooks.plan_spec.needs_exl3_workspace);

    unsigned split4_weights = 0u;
    unsigned projection_weights = 0u;
    for (const auto& slot : target.value().weights) {
        if (slot.has_exl3_split4()) {
            CHECK(slot.rows == 2560u && slot.cols == 10240u);
            ++split4_weights;
        }
        if (slot.has_exl3_linear_dense2b()) ++projection_weights;
    }
    CHECK(split4_weights == 24u);
    CHECK(projection_weights == 169u);

    w.lm_head.encoding = shelf::weights::MatrixEncoding::Bf16;
    w.lm_head.quant_spec = shelf::quantization::QuantSpecId::BF16_V1;
    auto other = shelf::plamo3::build_direct_forward(c, w, 16u, 16u);
    CHECK(other.ok());
    for (const auto& slot : other.value().weights) {
        CHECK(!slot.has_exl3_split4() && !slot.has_exl3_linear_dense2b());
    }

    std::printf("test_plamo3_direct_contract: PASS\n");
    return 0;
}
