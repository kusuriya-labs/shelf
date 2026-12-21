#include <shelf/models/vision_encoder.h>
#include "shelf/models/muse_glimmer/vision/vision_weights.h"
#include <shelf/io/safetensors_writer.h>
#include <shelf/core/memory/types.h>

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace shelf::models::muse_glimmer::vision;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name, const std::string& detail = {}) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s%s%s\n", name, detail.empty() ? "" : " -> ", detail.c_str());
    }
}

void write_mini_bf16_checkpoint(const fs::path& dir, bool use_ij, bool exl3_linear) {
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "config.json");
        f << R"({
  "architectures": ["MuseGlimmerForConditionalGeneration"],
  "model_type": "muse_glimmer",
  "image_token_id": 200092,
  "video_token_id": 200091,
  "out_hidden_size": 512,
  "projector_hidden_act": "gelu",
  "projector_hidden_size": 256,
  "text_config": {
    "hidden_size": 256,
    "rms_norm_eps": 1e-5
  },
  "vision_config": {
    "model_type": "muse_glimmer_vision",
    "hidden_act": "gelu",
    "hidden_size": 128,
    "intermediate_size": 256,
    "layer_norm_eps": 1e-5,
    "layer_types": ["window_attention", "full_attention"],
    "max_position_embeddings": 16,
    "merge_size": 2,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "patch_size": 4,
    "patch_temporal": 2,
    "pos_emb_height": 4,
    "pos_emb_width": 4,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "use_ij_pos_encoding": )"
          << (use_ij ? "true" : "false") << R"(
  }
})";
    }

    auto wres = shelf::io::SafetensorsWriter::create((dir / "model.safetensors").string());
    if (!wres.ok()) {
        check(false, "create_writer", wres.status().message());
        return;
    }
    auto writer = wres.release();
    struct Planned {
        std::string name;
        std::vector<uint8_t> bytes;
    };
    std::vector<Planned> tensors;

    auto add_bf16 = [&](const std::string& name, std::vector<std::size_t> shape) {
        std::size_t n = 1u;
        for (std::size_t d : shape) n *= d;
        check(writer.plan_tensor(name, shelf::io::SType::BF16, shape).ok(), name.c_str());
        tensors.push_back({name, std::vector<uint8_t>(n * 2u, 0u)});
    };
    auto add_linear = [&](const std::string& prefix, std::size_t out_d, std::size_t in_d, bool bias) {
        if (exl3_linear) {
            const std::size_t kt = in_d / 16u;
            const std::size_t nt = out_d / 16u;
            const std::size_t stride16 = 6u * 16u;  // 6-bit EXL3
            check(writer.plan_tensor(prefix + ".trellis", shelf::io::SType::I16, {kt, nt, stride16}).ok(),
                  (prefix + ".trellis").c_str());
            tensors.push_back({prefix + ".trellis", std::vector<uint8_t>(kt * nt * stride16 * 2u, 0u)});
            check(writer.plan_tensor(prefix + ".suh", shelf::io::SType::F16, {in_d}).ok(),
                  (prefix + ".suh").c_str());
            tensors.push_back({prefix + ".suh", std::vector<uint8_t>(in_d * 2u, 0u)});
            check(writer.plan_tensor(prefix + ".svh", shelf::io::SType::F16, {out_d}).ok(),
                  (prefix + ".svh").c_str());
            tensors.push_back({prefix + ".svh", std::vector<uint8_t>(out_d * 2u, 0u)});
            check(writer.plan_tensor(prefix + ".mul1", shelf::io::SType::I32, {}).ok(),
                  (prefix + ".mul1").c_str());
            std::vector<uint8_t> mul_bytes(4u, 0u);
            const uint32_t mul1 = 0x00DCD12Du;
            std::memcpy(mul_bytes.data(), &mul1, 4u);
            tensors.push_back({prefix + ".mul1", std::move(mul_bytes)});
        } else {
            add_bf16(prefix + ".weight", {out_d, in_d});
        }
        if (bias) add_bf16(prefix + ".bias", {out_d});
    };

    // patch_dim = 3 * 2 * 4 * 4 = 96
    add_bf16("model.vision_tower.patch_embedder.patch_embedding.weight", {128u, 96u});
    add_bf16("model.vision_tower.patch_embedder.position_embedding_table.weight", {16u, 128u});
    add_bf16("model.vision_tower.ln_pre.weight", {128u});
    add_bf16("model.vision_tower.ln_pre.bias", {128u});
    add_bf16("model.vision_tower.ln_post.weight", {128u});
    add_bf16("model.vision_tower.ln_post.bias", {128u});

    for (int i = 0; i < 2; ++i) {
        const std::string bp = "model.vision_tower.layers." + std::to_string(i);
        add_bf16(bp + ".norm1.weight", {128u});
        add_bf16(bp + ".norm1.bias", {128u});
        add_bf16(bp + ".norm2.weight", {128u});
        add_bf16(bp + ".norm2.bias", {128u});
        add_linear(bp + ".attn.q_proj", 128u, 128u, true);
        add_linear(bp + ".attn.k_proj", 128u, 128u, true);
        add_linear(bp + ".attn.v_proj", 128u, 128u, true);
        add_linear(bp + ".attn.proj", 128u, 128u, true);
        add_linear(bp + ".mlp.fc1", 256u, 128u, true);
        add_linear(bp + ".mlp.fc2", 128u, 256u, true);
    }
    add_linear("model.vision_adapter.fc1", 256u, 512u, false);
    add_linear("model.vision_adapter.fc2", 256u, 256u, false);
    add_linear("model.vision_projection", 256u, 256u, false);

    check(writer.write_header().ok(), "write_header");
    for (const auto& t : tensors) {
        check(writer.write_tensor(t.name, t.bytes.data(), t.bytes.size()).ok(), t.name.c_str());
    }
    check(writer.finish().ok(), "writer_finish");
}

void test_config_validation() {
    VisionConfig ok{};
    ok.is_full_attention.assign(ok.num_hidden_layers, 0u);
    ok.is_full_attention.back() = 1u;
    check(validate_vision_config(ok, 6656u).ok(), "default_1p5_config_valid");
    check(ok.head_dim() == 96u, "default_head_dim_96");
    check(ok.patch_dim() == 1176u, "default_patch_dim_1176");
    check(ok.patch_dim_padded() == 1184u, "default_patch_dim_padded_1184");

    VisionConfig bad_hd = ok;
    bad_hd.hidden_size = 1600u;  // head_dim = 100 > 96
    bad_hd.out_hidden_size = 1600u * 4u;
    check(!validate_vision_config(bad_hd).ok(), "reject_head_dim_100");

    VisionConfig bad_merge = ok;
    bad_merge.merge_size = 5u;
    bad_merge.out_hidden_size = bad_merge.hidden_size * 25u;
    check(!validate_vision_config(bad_merge).ok(), "reject_merge_5");

    VisionConfig bad_pos = ok;
    bad_pos.max_position_embeddings = 1000u;
    check(!validate_vision_config(bad_pos).ok(), "reject_pos_mismatch");

    VisionConfig bad_layers = ok;
    bad_layers.is_full_attention.pop_back();
    check(!validate_vision_config(bad_layers).ok(), "reject_layer_types_len");

    VisionConfig bad_out = ok;
    bad_out.out_hidden_size = 4096u;
    check(!validate_vision_config(bad_out).ok(), "reject_out_hidden_mismatch");

    check(!validate_vision_config(ok, 4096u).ok(), "reject_text_hidden_mismatch");
}

void test_plan_reserve(const fs::path& tmp) {
    const fs::path bf16_dir = tmp / "mini_bf16";
    write_mini_bf16_checkpoint(bf16_dir, true, false);
    auto plan_bf16 = shelf::models::VisionEncoderSession::plan_reserve(bf16_dir.string(), 256u, 64u);
    check(plan_bf16.ok(), "plan_bf16_ok", plan_bf16.ok() ? "" : plan_bf16.status().message());
    if (plan_bf16.ok()) {
        check(plan_bf16.value().enabled, "plan_bf16_enabled");
        check(!plan_bf16.value().uses_mrope, "plan_bf16_no_mrope");
        check(plan_bf16.value().patch_dim == 96u, "plan_bf16_patch_dim");
        check(plan_bf16.value().spatial_merge_size == 2u, "plan_bf16_merge_size");
        check(plan_bf16.value().out_hidden_size == 256u, "plan_bf16_out_hidden");
        check(plan_bf16.value().reserve_bytes > 0u, "plan_bf16_reserve_bytes");
    }

    const fs::path exl3_dir = tmp / "mini_exl3";
    write_mini_bf16_checkpoint(exl3_dir, false, true);
    auto plan_exl3 = shelf::models::VisionEncoderSession::plan_reserve(exl3_dir.string(), 256u, 64u);
    check(plan_exl3.ok(), "plan_exl3_ok", plan_exl3.ok() ? "" : plan_exl3.status().message());
    if (plan_exl3.ok()) {
        check(plan_exl3.value().enabled, "plan_exl3_enabled");
        check(!plan_exl3.value().uses_mrope, "plan_exl3_no_mrope");
        check(plan_exl3.value().out_hidden_size == 256u, "plan_exl3_out_hidden");
        check(plan_exl3.value().reserve_bytes > 0u, "plan_exl3_reserve_bytes");
    }

    // Check text-only / language_model_only is cleanly skipped
    const fs::path lm_only = tmp / "lm_only";
    fs::create_directories(lm_only);
    {
        std::ofstream f(lm_only / "config.json");
        f << R"({"language_model_only": true, "vision_config": {"model_type": "muse_glimmer_vision"}})";
    }
    auto plan_lm = shelf::models::VisionEncoderSession::plan_reserve(lm_only.string(), 256u, 64u);
    check(plan_lm.ok() && !plan_lm.value().enabled, "plan_lm_only_disabled");
}

}  // namespace

int main() {
    std::string tmpl = (fs::temp_directory_path() / "shelf_muse_vision_cpu_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    char* created = ::mkdtemp(tmpl_buf.data());
    if (created == nullptr) {
        std::perror("mkdtemp");
        return 1;
    }
    fs::path tmp(created);
    std::error_code ec;

    test_config_validation();
    test_plan_reserve(tmp);

    fs::remove_all(tmp, ec);
    std::printf("test_muse_glimmer_vision_cpu: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
