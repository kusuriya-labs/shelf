#include <shelf/models/hunyuan_dense/model/executor_definition.h>
#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/plamo3/model/executor_definition.h>
#include <shelf/runtime/executor.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace rt = shelf::runtime;

namespace {

int g_failed = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failed;
    }
}

shelf::weights::MatrixWeight shape(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.encoding = shelf::weights::MatrixEncoding::Bf16;
    w.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
    return w;
}

shelf::plamo3::Config plamo_config() {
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
    return c;
}

shelf::plamo3::ModelWeights plamo_weights(const shelf::plamo3::Config& c) {
    shelf::plamo3::ModelWeights w;
    w.layers.resize(c.num_hidden_layers);
    w.embed_tokens = shape(static_cast<std::uint32_t>(c.vocab_size),
                           static_cast<std::uint32_t>(c.hidden_size));
    w.lm_head = shape(static_cast<std::uint32_t>(c.vocab_size),
                      static_cast<std::uint32_t>(c.hidden_size));
    for (auto& l : w.layers) {
        l.qkv = shape(2304, 1536);
        l.o_proj = shape(1536, 2048);
        l.gate_up = shape(12288, 1536);
        l.down = shape(1536, 6144);
    }
    return w;
}

shelf::hunyuan_dense::Config hunyuan_config() {
    shelf::hunyuan_dense::Config c;
    c.num_hidden_layers = 32;
    c.hidden_size = 2048;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 4;
    c.head_dim = 128;
    c.intermediate_size = 6144;
    c.vocab_size = 120818;
    c.max_position_embeddings = 262144;
    c.rms_norm_eps = 1e-5;
    c.rope_theta = 10000.0;
    c.rope_scaling.type = "dynamic";
    c.rope_scaling.alpha = 1000.0;
    c.stop_tokens = {127960, 127967};
    return c;
}

shelf::hunyuan_dense::ModelWeights hunyuan_weights(const shelf::hunyuan_dense::Config& c) {
    shelf::hunyuan_dense::ModelWeights w;
    w.layers.resize(c.num_hidden_layers);
    w.embed_tokens = shape(static_cast<std::uint32_t>(c.vocab_size),
                           static_cast<std::uint32_t>(c.hidden_size));
    w.lm_head = shape(static_cast<std::uint32_t>(c.vocab_size),
                      static_cast<std::uint32_t>(c.hidden_size));
    for (auto& l : w.layers) {
        l.q_proj = shape(2048, 2048);
        l.k_proj = shape(512, 2048);
        l.v_proj = shape(512, 2048);
        l.o_proj = shape(2048, 2048);
        l.gate_proj = shape(6144, 2048);
        l.up_proj = shape(6144, 2048);
        l.down_proj = shape(2048, 6144);
    }
    return w;
}

shelf::muse_glimmer::Config muse_config() {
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
    c.is_sliding_layer = {1, 1, 1, 0};
    c.layer_rope_theta = {500000.0, 500000.0, 500000.0, 0.0};
    return c;
}

shelf::muse_glimmer::ModelWeights muse_weights(const shelf::muse_glimmer::Config& c) {
    shelf::muse_glimmer::ModelWeights w;
    w.layers.resize(c.num_hidden_layers);
    w.embed_tokens = shape(202048, 6656);
    w.lm_head = shape(202048, 6656);
    for (auto& l : w.layers) {
        l.q_proj = shape(4096, 6656);
        l.k_proj = shape(256, 6656);
        l.v_proj = shape(256, 6656);
        l.attn_gate_proj = shape(4096, 6656);
        l.o_proj = shape(6656, 4096);
        l.mlp_gate_proj = shape(19968, 6656);
        l.mlp_up_proj = shape(19968, 6656);
        l.mlp_down_proj = shape(6656, 19968);
    }
    return w;
}

rt::ExecutorConfig exec_config() {
    rt::ExecutorConfig config;
    config.max_batch_rows = 16u;
    config.max_scheduled_requests = 1u;
    config.max_scheduled_output_rows = 1u;
    return config;
}

}

int main() {
    const rt::ExecutorConfig config = exec_config();

    {
        const auto cfg = plamo_config();
        const auto weights = plamo_weights(cfg);
        shelf::weights::Exl3LinearShape exl3;
        auto definition = shelf::plamo3::build_model_definition(cfg, weights, config, exl3);
        check(definition.ok(), "plamo definition");
        if (!definition.ok()) return 1;
        check(definition.value().config.direct_forward.active(), "plamo direct_forward active");
        check(definition.value().input.lowered.graph.nodes.empty(), "plamo graph empty");
        check(definition.value().config.custom_decode.whole_program_dispatch != nullptr,
              "plamo megakernel hook installed");
        check(definition.value().config.custom_decode.restrict_graph_to_single_decode,
              "plamo hip graph policy");
        check(definition.value().config.rope_profiles.size() == 2u, "plamo rope profile count");
        auto unified = rt::plan_executor(std::move(definition.value()), 2u);
        check(unified.ok(), "plamo definition plan");
        if (!unified.ok()) return 1;
        check(unified.value().direct_only, "plamo direct_only plan");
        check(unified.value().program_set.programs[0].dispatches.empty(), "plamo program_set empty");
        check(unified.value().arena_bytes > 0u, "plamo arena bytes");
        check(unified.value().logits_width == cfg.vocab_size, "plamo logits width");
        check(unified.value().rope_table_count == 2u, "plamo rope table count");
    }

    {
        const auto cfg = hunyuan_config();
        const auto weights = hunyuan_weights(cfg);
        shelf::weights::Exl3LinearShape exl3;
        auto definition = shelf::hunyuan_dense::build_model_definition(cfg, weights, config, exl3);
        check(definition.ok(), "hunyuan definition");
        if (!definition.ok()) return 1;
        check(definition.value().config.direct_forward.active(), "hunyuan direct_forward active");
        check(definition.value().input.lowered.graph.nodes.empty(), "hunyuan graph empty");
        check(definition.value().config.stop_tokens == cfg.stop_tokens, "hunyuan stop tokens");
        check(definition.value().config.custom_decode.whole_program_dispatch != nullptr,
              "hunyuan megakernel hook installed");
        check(definition.value().config.custom_decode.layer_dispatch == nullptr,
              "hunyuan legacy layer_dispatch removed");
        auto unified = rt::plan_executor(std::move(definition.value()), 2u);
        check(unified.ok(), "hunyuan definition plan");
        if (!unified.ok()) return 1;
        check(unified.value().direct_only, "hunyuan direct_only plan");
        check(unified.value().program_set.programs[0].dispatches.empty(), "hunyuan program_set empty");
        check(unified.value().arena_bytes > 0u, "hunyuan arena bytes");
        check(unified.value().logits_width == cfg.vocab_size, "hunyuan logits width");
        check(unified.value().rope_table_count == 1u, "hunyuan rope table count");
    }

    {
        const auto cfg = muse_config();
        const auto weights = muse_weights(cfg);
        shelf::weights::Exl3LinearShape exl3;
        auto definition = shelf::muse_glimmer::build_model_definition(cfg, weights, config, exl3);
        check(definition.ok(), "muse definition");
        if (!definition.ok()) return 1;
        check(definition.value().config.direct_forward.active(), "muse direct_forward active");
        check(definition.value().input.lowered.graph.nodes.empty(), "muse graph empty");
        auto unified = rt::plan_executor(std::move(definition.value()), 2u);
        check(unified.ok(), "muse definition plan");
        if (!unified.ok()) return 1;
        check(unified.value().direct_only, "muse direct_only plan");
        check(unified.value().program_set.programs[0].dispatches.empty(), "muse program_set empty");
        check(unified.value().logits_width == cfg.vocab_size, "muse logits width");
        check(unified.value().rope_table_count == 1u, "muse rope table count");
    }

    std::printf("test_family_definition_contract: %s\n", g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
