#include <shelf/models/model_descriptor.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/model_classification.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/dflash2/weights.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include "support/temp_dir.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

namespace {

bool write_text(const fs::path& path, const std::string& content) {
    return shelf_test::write_text_file(path, content);
}

std::string make_wrapped_config(const std::string& extra_text = {}) {
    std::string json = R"({
  "architectures": ["MuseGlimmerForConditionalGeneration"],
  "model_type": "muse_glimmer",
  "image_token_id": 200092,
  "video_token_id": 200091,
  "vision_config": {
    "model_type": "muse_glimmer_vision",
    "hidden_size": 1152
  },
  "text_config": {
    "model_type": "muse_glimmer_text",
    "vocab_size": 202048,
    "hidden_size": 6656,
    "intermediate_size": 19968,
    "num_hidden_layers": 4,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 1048576,
    "sliding_window": 2048,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "qk_scale_factor": 3.87,
    "output_multiplier": 0.19611613513818404,
    "final_logit_softcapping": 20.0,
    "tie_word_embeddings": false,
    "hidden_activation": "silu",
    "attention_bias": false,
    "mlp_bias": false,
    "eos_token_id": [200001, 200008],
    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0])";
    if (!extra_text.empty()) {
        json += ",\n    " + extra_text;
    }
    json += "\n  }\n}\n";
    return json;
}

std::string make_text_only_config() {
    return R"({
  "architectures": ["MuseGlimmerForCausalLM"],
  "model_type": "muse_glimmer_text",
  "vocab_size": 1024,
  "hidden_size": 256,
  "intermediate_size": 512,
  "num_hidden_layers": 4,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "max_position_embeddings": 4096,
  "sliding_window": 16,
  "rms_norm_eps": 1e-5,
  "post_norm_eps": 1e-8,
  "qk_scale_factor": 3.87,
  "output_multiplier": 0.25,
  "final_logit_softcapping": 20.0,
  "tie_word_embeddings": false,
  "hidden_activation": "silu",
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
  "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
  "eos_token_id": 1
}
)";
}

}

int main() {
    shelf_test::ScopedTempDir temp_dir("shelf_test_muse_glimmer_config_");
    if (!temp_dir.ok()) return 1;
    const fs::path& root = temp_dir.path();

    const fs::path wrapped = root / "wrapped";
    fs::create_directories(wrapped);
    if (!write_text(wrapped / "config.json", make_wrapped_config())) return 1;
    if (!write_text(wrapped / "generation_config.json", R"({"eos_token_id": [200001, 200015]})")) {
        return 1;
    }

    auto detected = shelf::muse_glimmer::is_muse_glimmer_config(wrapped.string());
    if (!detected.ok() || !detected.value()) return 1;

    auto cfg = shelf::muse_glimmer::read_config(wrapped.string());
    if (!cfg.ok()) {
        std::fprintf(stderr, "read_config failed: %s\n", cfg.status().message().c_str());
        return 1;
    }
    const auto& c = cfg.value();
    if (c.num_hidden_layers != 4 || c.hidden_size != 6656 || c.intermediate_size != 19968 ||
        c.num_attention_heads != 32 || c.num_key_value_heads != 2 || c.head_dim != 128 ||
        c.vocab_size != 202048 || c.sliding_window != 2048 ||
        c.tensor_prefix != "model.language_model." || !c.has_vision_config ||
        c.tie_word_embeddings ||
        std::abs(c.rms_norm_eps - 1e-5) > 1e-12 ||
        std::abs(c.post_norm_eps - 1e-8) > 1e-15 ||
        std::abs(c.qk_scale_factor - 3.87) > 1e-6 ||
        std::abs(c.output_multiplier - 0.19611613513818404) > 1e-12 ||
        std::abs(c.final_logit_softcapping - 20.0) > 1e-6) {
        std::fprintf(stderr, "wrapped config fields mismatch\n");
        return 1;
    }
    if (!c.is_sliding(0) || !c.is_sliding(1) || !c.is_sliding(2) || c.is_sliding(3)) return 1;
    if (std::abs(c.rope_theta_for(0) - 500000.0) > 1e-6 || c.rope_theta_for(3) != 0.0) return 1;
    if (c.stop_tokens.size() != 2 || c.stop_tokens[0] != 200001 || c.stop_tokens[1] != 200015) {
        std::fprintf(stderr, "stop_tokens mismatch\n");
        return 1;
    }

    auto cls = shelf::models::classify_model_dir(wrapped.string());
    if (!cls.ok() || cls.value().architecture != shelf::models::ModelArchitecture::MuseGlimmer ||
        cls.value().checkpoint != shelf::models::CheckpointContract::MuseGlimmer ||
        cls.value().ffn != shelf::models::FfnKind::Dense ||
        shelf::models::family_of(cls.value()) != shelf::models::ModelFamily::MuseGlimmer) {
        std::fprintf(stderr, "classify_model_dir mismatch\n");
        return 1;
    }

    auto probe = shelf::models::probe_model(wrapped.string());
    if (!probe.ok()) {
        std::fprintf(stderr, "probe_model failed: %s\n", probe.status().message().c_str());
        return 1;
    }
    const auto& p = probe.value();
    if (p.model_class != shelf::models::ModelClass::MuseGlimmer ||
        p.capabilities.family_id != "muse_glimmer" ||
        !p.capabilities.parallel.supports_tp ||
        !p.capabilities.spec.supports_dflash2 ||
        p.capabilities.spec.dflash2_max_drafts != 15u ||
        p.capabilities.spec.supports_embedded_drafter ||
        !p.capabilities.supports_prefix_cache ||
        !p.capabilities.supports_rotg4_kv ||
        p.capabilities.allow_rope_override ||
        std::abs(p.capabilities.output_multiplier - 0.19611613513818404f) > 1e-6f ||
        std::abs(p.capabilities.final_logit_softcapping - 20.0f) > 1e-5f ||
        p.required_states.size() != 2u ||
        p.required_states[0].state_id != shelf::state::kStateIdKvCache ||
        p.required_states[0].num_layers != 1u ||
        p.required_states[1].state_id != shelf::state::kStateIdSwaRing ||
        p.required_states[1].num_layers != 3u) {
        std::fprintf(stderr, "probe_model capabilities mismatch\n");
        return 1;
    }

    shelf::models::ModelRuntimeRequest req;
    req.model_dir = wrapped.string();
    req.max_seq_len = 4096;
    req.dflash2 = true;
    req.dflash2_drafts = 0;
    auto resolved = shelf::models::resolve_model_options(req);
    if (!resolved.ok() || resolved.value().dflash2_drafts != 15u || !resolved.value().supports_rotg4_kv) {
        std::fprintf(stderr, "resolve_model_options default dflash2_drafts failed\n");
        return 1;
    }
    req.dflash2_drafts = 7;
    auto resolved_explicit = shelf::models::resolve_model_options(req);
    if (!resolved_explicit.ok() || resolved_explicit.value().dflash2_drafts != 7u) {
        std::fprintf(stderr, "resolve_model_options explicit dflash2_drafts failed\n");
        return 1;
    }
    req.dflash2_drafts = 15;
    if (!shelf::models::validate_model_runtime_options(req, resolved.value()).ok()) return 1;

    req.tensor_parallel = 2;
    if (!shelf::models::validate_model_runtime_options(req, resolved.value()).ok()) return 1;
    auto auto_tp2 = shelf::models::resolve_auto_parallel_config(wrapped.string(), 2);
    if (!auto_tp2.ok() || auto_tp2.value().tensor_parallel != 2u) return 1;
    if (shelf::models::resolve_auto_parallel_config(wrapped.string(), 3).ok()) return 1;

    const fs::path text_only = root / "text_only";
    fs::create_directories(text_only);
    if (!write_text(text_only / "config.json", make_text_only_config())) return 1;
    auto tcfg = shelf::muse_glimmer::read_config(text_only.string());
    if (!tcfg.ok() || tcfg.value().tensor_prefix != "model." || tcfg.value().has_vision_config) {
        std::fprintf(stderr, "text-only config failed\n");
        return 1;
    }

    const fs::path dflash = root / "dflash_draft";
    fs::create_directories(dflash);
    if (!write_text(dflash / "config.json", R"({
  "architectures": ["DFlash2DraftModel"],
  "model_type": "qwen3",
  "hidden_size": 6656,
  "num_hidden_layers": 5,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "intermediate_size": 19968,
  "vocab_size": 202048,
  "sliding_window": 2048,
  "block_size": 16,
  "mask_token_id": 201818,
  "target_layer_ids": [1, 13, 25, 37, 49]
})")) {
        return 1;
    }
    auto dflash_is_muse = shelf::muse_glimmer::is_muse_glimmer_config(dflash.string());
    if (!dflash_is_muse.ok() || dflash_is_muse.value()) return 1;
    if (shelf::models::classify_model_dir(dflash.string()).ok()) return 1;

    const char* bad_cases[] = {
        R"("attention_bias": true)",
        R"("mlp_bias": true)",
        R"("hidden_activation": "gelu")",
        R"("sliding_window": 0)",
        R"("qk_scale_factor": 0.0)",
        R"("layer_types": ["sliding_attention", "full_attention"])",
        R"("layer_rope_theta": [500000.0, 0.0])",
        R"("layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "unknown_attention"])",
    };
    for (std::size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); ++i) {
        const fs::path bad_dir = root / ("bad_" + std::to_string(i));
        fs::create_directories(bad_dir);
        std::string json = R"({
  "architectures": ["MuseGlimmerForConditionalGeneration"],
  "model_type": "muse_glimmer",
  "text_config": {
    "model_type": "muse_glimmer_text",
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "max_position_embeddings": 4096,
    "sliding_window": 16,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "qk_scale_factor": 3.87,
    "output_multiplier": 0.25,
    "final_logit_softcapping": 20.0,
    "hidden_activation": "silu",
    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
    )" + std::string(bad_cases[i]) + "\n  }\n}\n";
        if (!write_text(bad_dir / "config.json", json)) return 1;
        if (shelf::muse_glimmer::read_config(bad_dir.string()).ok()) {
            std::fprintf(stderr, "bad case %zu unexpectedly succeeded\n", i);
            return 1;
        }
    }

    const fs::path real_base = "/home/homelab1/datapool/ai_models/safetensors/Muse-Glimmer-1.5-30B";
    if (fs::exists(real_base / "config.json")) {
        auto rcfg = shelf::muse_glimmer::read_config(real_base.string());
        if (!rcfg.ok()) {
            std::fprintf(stderr, "real MuseGlimmer read_config failed: %s\n",
                         rcfg.status().message().c_str());
            return 1;
        }
        const auto& rc = rcfg.value();
        if (rc.num_hidden_layers != 52 || rc.hidden_size != 6656 ||
            rc.intermediate_size != 19968 || rc.num_attention_heads != 32 ||
            rc.num_key_value_heads != 2 || rc.head_dim != 128 || rc.vocab_size != 202048 ||
            rc.sliding_window != 2048 || rc.tie_word_embeddings ||
            std::abs(rc.rms_norm_eps - 1e-5) > 1e-12 ||
            std::abs(rc.post_norm_eps - 1e-8) > 1e-15 ||
            std::abs(rc.qk_scale_factor - 3.87) > 1e-6 ||
            std::abs(rc.output_multiplier - 0.19611613513818404) > 1e-12 ||
            std::abs(rc.final_logit_softcapping - 20.0) > 1e-6) {
            std::fprintf(stderr, "real MuseGlimmer config contract mismatch\n");
            return 1;
        }
        for (std::size_t i = 0; i < 52; ++i) {
            const bool expect_sliding = (i % 4 != 3);
            if (rc.is_sliding(i) != expect_sliding) {
                std::fprintf(stderr, "real layer %zu sliding mismatch\n", i);
                return 1;
            }
            const double expect_theta = expect_sliding ? 500000.0 : 0.0;
            if (std::abs(rc.rope_theta_for(i) - expect_theta) > 1e-6) {
                std::fprintf(stderr, "real layer %zu rope_theta mismatch\n", i);
                return 1;
            }
        }
        auto meta = shelf::muse_glimmer::validate_checkpoint_metadata(real_base.string(), rc);
        if (!meta.ok()) {
            std::fprintf(stderr, "real MuseGlimmer checkpoint metadata validation failed: %s\n",
                         meta.message().c_str());
            return 1;
        }
        auto real_probe = shelf::models::probe_model(real_base.string());
        if (!real_probe.ok() || real_probe.value().model_class != shelf::models::ModelClass::MuseGlimmer) {
            std::fprintf(stderr, "real MuseGlimmer probe failed\n");
            return 1;
        }
    }

    const fs::path real_draft = "/home/homelab1/datapool/ai_models/safetensors/Muse-Glimmer-1.5-30B-assistant";
    if (fs::exists(real_draft / "config.json")) {
        auto dcfg = shelf::runtime::read_dflash2_config(real_draft.string());
        if (!dcfg.ok()) {
            std::fprintf(stderr, "real DFlash2 read_dflash2_config failed: %s\n",
                         dcfg.status().message().c_str());
            return 1;
        }
        const auto& dc = dcfg.value();
        if (dc.num_hidden_layers != 5 || dc.hidden_size != 6656 ||
            dc.intermediate_size != 19968 || dc.num_attention_heads != 32 ||
            dc.num_key_value_heads != 8 || dc.head_dim != 128 || dc.vocab_size != 202048 ||
            dc.sliding_window != 2048 || dc.block_size != 16 || dc.mask_token_id != 201818 ||
            dc.num_target_layer_ids != 5 ||
            dc.target_layer_ids[0] != 1 || dc.target_layer_ids[1] != 13 ||
            dc.target_layer_ids[2] != 25 || dc.target_layer_ids[3] != 37 ||
            dc.target_layer_ids[4] != 49 ||
            dc.conv_kernel_size != 2 || dc.conv_group_size != 16 ||
            dc.selector_rank != 256 || dc.selector_top_k != 16) {
            std::fprintf(stderr, "real DFlash2 config contract mismatch\n");
            return 1;
        }
        auto expected = shelf::runtime::dflash2::dflash2_expected_tensors(dc);
        if (expected.size() != 81u) {
            std::fprintf(stderr, "real DFlash2 expected tensor count %zu != 81\n", expected.size());
            return 1;
        }
    }

    const fs::path real_draft_exl3 =
        "/home/homelab1/datapool/ai_models/exl3/Muse-Glimmer-1.5-30B-assistant-exl3-int8-4bpw";
    if (fs::exists(real_draft_exl3 / "config.json")) {
        auto dcfg = shelf::runtime::read_dflash2_config(real_draft_exl3.string());
        if (!dcfg.ok()) {
            std::fprintf(stderr, "real EXL3 DFlash2 read_dflash2_config failed: %s\n",
                         dcfg.status().message().c_str());
            return 1;
        }
        auto expected = shelf::runtime::dflash2::dflash2_expected_tensors(dcfg.value());
        if (expected.size() != 81u) {
            std::fprintf(stderr, "real EXL3 DFlash2 expected tensor count %zu != 81\n",
                         expected.size());
            return 1;
        }
        auto contract = shelf::runtime::dflash2::validate_dflash2_tensor_contract(
            real_draft_exl3.string(), dcfg.value());
        if (!contract.ok()) {
            std::fprintf(stderr, "real EXL3 DFlash2 tensor contract failed: %s\n",
                         contract.message().c_str());
            return 1;
        }
    }

    const fs::path dflash_muse_type = root / "dflash_muse_type";
    fs::create_directories(dflash_muse_type);
    if (!write_text(dflash_muse_type / "config.json", R"({
  "architectures": ["DFlash2DraftModel"],
  "model_type": "muse_glimmer",
  "hidden_size": 6656,
  "num_hidden_layers": 5,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "intermediate_size": 19968,
  "vocab_size": 202048,
  "sliding_window": 2048,
  "block_size": 16,
  "mask_token_id": 201818,
  "target_layer_ids": [1, 13, 25, 37, 49]
})")) {
        return 1;
    }
    if (shelf::models::probe_model(dflash_muse_type.string()).ok()) {
        std::fprintf(stderr, "DFlash2DraftModel with model_type=muse_glimmer must not match\n");
        return 1;
    }

    const char* bad_dflash_cases[] = {
        R"("selector_softcap_mode": "after_correction")",
        R"("final_logit_softcapping": -1.0)",
        R"("output_multiplier": 0.0)",
    };
    for (std::size_t i = 0; i < sizeof(bad_dflash_cases) / sizeof(bad_dflash_cases[0]); ++i) {
        const fs::path bad_df = root / ("bad_dflash_" + std::to_string(i));
        fs::create_directories(bad_df);
        std::string json = R"({
  "architectures": ["DFlash2DraftModel"],
  "model_type": "qwen3",
  "hidden_size": 8,
  "num_hidden_layers": 1,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 4,
  "intermediate_size": 16,
  "num_target_layers": 4,
  "vocab_size": 32,
  "sliding_window": 8,
  "is_causal": false,
  "tie_word_embeddings": false,
  "layer_types": ["sliding_attention"],
  "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
  "dflash_config": {
    "block_size": 4,
    "conv_group_size": 2,
    "conv_kernel_size": 2,
    "mask_token_id": 7,
    "selector_rank": 4,
    "selector_top_k": 2,
    "target_layer_ids": [1, 2],
    )" + std::string(bad_dflash_cases[i]) + "\n  }\n}\n";
        if (!write_text(bad_df / "config.json", json)) return 1;
        if (shelf::runtime::read_dflash2_config(bad_df.string()).ok()) {
            std::fprintf(stderr, "bad dflash case %zu unexpectedly succeeded\n", i);
            return 1;
        }
    }

    {
        auto probe_res = shelf::models::probe_model(wrapped.string(), true);
        if (!probe_res.ok() ||
            std::string(probe_res.value().capabilities.default_rotg4_kv_dtype) != "rotg4:k5v4") {
            std::fprintf(stderr, "muse_glimmer default_rotg4_kv_dtype must be rotg4:k5v4\n");
            return 1;
        }
        shelf::models::ModelRuntimeRequest req;
        req.model_dir = wrapped.string();
        auto opt_res = shelf::models::resolve_model_options(req);
        if (!opt_res.ok() || opt_res.value().default_rotg4_kv_dtype != "rotg4:k5v4") {
            std::fprintf(stderr, "resolve_model_options default_rotg4_kv_dtype must be rotg4:k5v4\n");
            return 1;
        }
    }

    std::printf("test_muse_glimmer_config: PASS\n");
    return 0;
}
