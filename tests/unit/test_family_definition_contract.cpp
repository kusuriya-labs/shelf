#include <shelf/models/hunyuan_dense/model/executor_definition.h>
#include <shelf/models/hunyuan_dense/model/lower_to_primitives.h>
#include <shelf/models/plamo3/model/executor_definition.h>
#include <shelf/models/plamo3/model/lower_to_primitives.h>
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

rt::ExecutorConfig exec_config() {
    rt::ExecutorConfig config;
    config.max_batch_rows = 16u;
    config.max_scheduled_requests = 1u;
    config.max_scheduled_output_rows = 1u;
    return config;
}

}  // namespace

int main() {
    const rt::ExecutorConfig config = exec_config();

    {
        const auto cfg = plamo_config();
        const auto weights = plamo_weights(cfg);
        shelf::weights::Exl3LinearShape exl3;
        auto legacy_lowered = shelf::plamo3::lower_to_primitives(cfg, weights);
        check(legacy_lowered.ok(), "plamo legacy lowering");
        if (!legacy_lowered.ok()) return 1;

        rt::ExecutorModelInput legacy_input;
        legacy_input.model.geometry.hidden_size = cfg.hidden_size;
        legacy_input.model.geometry.vocab_size = cfg.vocab_size;
        legacy_input.model.geometry.num_layers = static_cast<std::uint32_t>(
            cfg.num_hidden_layers);
        legacy_input.model.embed_tokens = &weights.embed_tokens;
        legacy_input.lowered = legacy_lowered.release();

        rt::ExecutorConfig legacy_config = config;
        legacy_config.exl3_linear_shape = exl3;
        rt::EffectiveRopeProfile local;
        local.theta = cfg.local_rope.theta;
        local.rotary_dim = static_cast<std::uint32_t>(cfg.head_dim);
        local.float32_frequencies = true;
        rt::EffectiveRopeProfile full;
        full.type = cfg.full_rope.factor > 1.0 ? rt::EffectiveRopeProfile::Type::Yarn
                                               : rt::EffectiveRopeProfile::Type::Default;
        full.theta = cfg.full_rope.theta;
        full.rotary_dim = static_cast<std::uint32_t>(cfg.head_dim);
        full.factor = cfg.full_rope.factor;
        full.original_max_position_embeddings =
            static_cast<std::uint32_t>(cfg.full_rope.original_max_position_embeddings);
        full.beta_fast = cfg.full_rope.beta_fast;
        full.beta_slow = cfg.full_rope.beta_slow;
        full.truncate = cfg.full_rope.truncate;
        full.float32_frequencies = true;
        legacy_config.rope_profiles = {local, full};
        legacy_config.rope.rotary_dim = static_cast<std::uint32_t>(cfg.head_dim);
        legacy_config.rope.legacy_theta = static_cast<float>(cfg.local_rope.theta);
        legacy_config.kv.head_dim = static_cast<std::uint32_t>(cfg.head_dim);
        legacy_config.kv.kv_heads = static_cast<std::uint32_t>(cfg.num_key_value_heads);
        legacy_config.kv.num_attention_layers = static_cast<std::uint32_t>(
            cfg.num_hidden_layers);
        legacy_config.gdn_key_heads = 16u;
        legacy_config.stop_tokens = {1, 16};
        legacy_config.plamo_megakernel = true;
        legacy_config.plamo_hip_graph = true;

        auto legacy = rt::plan_executor(std::move(legacy_input), 2u, legacy_config);
        check(legacy.ok(), "plamo legacy plan");
        auto definition = shelf::plamo3::build_model_definition(cfg, weights, config, exl3);
        check(definition.ok(), "plamo definition");
        if (!legacy.ok() || !definition.ok()) {
            if (!legacy.ok()) std::printf("legacy: %s\n", legacy.status().message().c_str());
            if (!definition.ok())
                std::printf("definition: %s\n", definition.status().message().c_str());
            return 1;
        }
        check(legacy.value().config.plamo_megakernel ==
                  definition.value().config.plamo_megakernel,
              "plamo megakernel policy");
        check(legacy.value().config.plamo_hip_graph == definition.value().config.plamo_hip_graph,
              "plamo hip graph policy");
        check(legacy.value().config.rope_profiles.size() ==
                  definition.value().config.rope_profiles.size(),
              "plamo rope profile count");
        auto unified = rt::plan_executor(std::move(definition.value()), 2u);
        check(unified.ok(), "plamo definition plan");
        if (!unified.ok()) {
            std::printf("unified: %s\n", unified.status().message().c_str());
            return 1;
        }
        check(legacy.value().arena_bytes == unified.value().arena_bytes, "plamo arena bytes");
        check(legacy.value().logits_width == unified.value().logits_width,
              "plamo logits width");
        check(legacy.value().rope_table_count == unified.value().rope_table_count,
              "plamo rope table count");
        check(legacy.value().program_set.programs[0].dispatches.size() ==
                  unified.value().program_set.programs[0].dispatches.size(),
              "plamo dispatch count");
    }

    {
        const auto cfg = hunyuan_config();
        const auto weights = hunyuan_weights(cfg);
        shelf::weights::Exl3LinearShape exl3;
        auto profile = shelf::hunyuan_dense::resolve_rope_profile(cfg);
        check(profile.ok(), "hunyuan rope profile");
        auto legacy_lowered = shelf::hunyuan_dense::lower_to_primitives(cfg, weights);
        check(legacy_lowered.ok(), "hunyuan legacy lowering");
        if (!profile.ok() || !legacy_lowered.ok()) return 1;

        rt::ExecutorModelInput legacy_input;
        legacy_input.model.geometry.hidden_size = cfg.hidden_size;
        legacy_input.model.geometry.vocab_size = cfg.vocab_size;
        legacy_input.model.geometry.num_layers = static_cast<std::uint32_t>(
            cfg.num_hidden_layers);
        legacy_input.model.embed_tokens = &weights.embed_tokens;
        legacy_input.lowered = legacy_lowered.release();

        rt::ExecutorConfig legacy_config = config;
        legacy_config.exl3_linear_shape = exl3;
        legacy_config.rope_profiles = {profile.value()};
        legacy_config.rope.rotary_dim = static_cast<std::uint32_t>(cfg.head_dim);
        legacy_config.rope.legacy_theta = static_cast<float>(cfg.rope_theta);
        legacy_config.kv.head_dim = static_cast<std::uint32_t>(cfg.head_dim);
        legacy_config.kv.kv_heads = static_cast<std::uint32_t>(cfg.num_key_value_heads);
        legacy_config.kv.num_attention_layers = static_cast<std::uint32_t>(
            cfg.num_hidden_layers);
        legacy_config.gdn_key_heads = 16u;
        legacy_config.stop_tokens = cfg.stop_tokens;
        legacy_config.hunyuan_decode_fusion = true;

        auto legacy = rt::plan_executor(std::move(legacy_input), 2u, legacy_config);
        check(legacy.ok(), "hunyuan legacy plan");
        auto definition =
            shelf::hunyuan_dense::build_model_definition(cfg, weights, config, exl3);
        check(definition.ok(), "hunyuan definition");
        if (!legacy.ok() || !definition.ok()) {
            if (!legacy.ok()) std::printf("legacy: %s\n", legacy.status().message().c_str());
            if (!definition.ok())
                std::printf("definition: %s\n", definition.status().message().c_str());
            return 1;
        }
        check(legacy.value().config.stop_tokens == definition.value().config.stop_tokens,
              "hunyuan stop tokens");
        check(legacy.value().config.hunyuan_decode_fusion ==
                  definition.value().config.hunyuan_decode_fusion,
              "hunyuan decode fusion");
        auto unified = rt::plan_executor(std::move(definition.value()), 2u);
        check(unified.ok(), "hunyuan definition plan");
        if (!unified.ok()) {
            std::printf("unified: %s\n", unified.status().message().c_str());
            return 1;
        }
        check(legacy.value().arena_bytes == unified.value().arena_bytes,
              "hunyuan arena bytes");
        check(legacy.value().logits_width == unified.value().logits_width,
              "hunyuan logits width");
        check(legacy.value().rope_table_count == unified.value().rope_table_count,
              "hunyuan rope table count");
        check(legacy.value().program_set.programs[0].dispatches.size() ==
                  unified.value().program_set.programs[0].dispatches.size(),
              "hunyuan dispatch count");
    }

    std::printf("test_family_definition_contract: %s\n", g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
