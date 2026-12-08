#pragma once
#include <shelf/core/memory/types.h>
#include <shelf/io/safetensors_writer.h>
#include <shelf/models/qwen35/moe/weights/moe_weight_plan.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include "moe_expert_fixture.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace exl3_moe_fixture {

namespace fs = std::filesystem;

inline constexpr std::uint32_t kRoutedIntermediate = 512u;
inline constexpr std::uint32_t kGateKa = 1u;
inline constexpr std::uint32_t kUpKa = 2u;
inline constexpr std::uint32_t kDownKa = 1u;

struct Fixture {
    fs::path dir;
    shelf::qwen35::moe::Qwen35MoeTextConfig config;
    bool mcg = false;
};

inline std::uint16_t f16_bits(float value) {
    const shelf::fp16_t h = shelf::f32_to_fp16(value);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline std::string config_json(bool mcg) {
    std::string json = R"json({"model_type":"qwen3_5_moe","tie_word_embeddings":false,"text_config":{)json";
    json += R"json("model_type":"qwen3_5_moe_text","vocab_size":1024,)json";
    json += R"json("hidden_size":256,"num_hidden_layers":2,"num_experts":4,)json";
    json += R"json("num_experts_per_tok":2,"moe_intermediate_size":)json" +
            std::to_string(kRoutedIntermediate) + ",";
    json += R"json("shared_expert_intermediate_size":128,"num_attention_heads":4,)json";
    json += R"json("num_key_value_heads":2,"head_dim":128,)json";
    json += R"json("linear_num_key_heads":2,"linear_key_head_dim":128,)json";
    json += R"json("linear_num_value_heads":4,"linear_value_head_dim":128,)json";
    json += R"json("linear_conv_kernel_dim":4,"full_attention_interval":2,)json";
    json += R"json("layer_types":["linear_attention","full_attention"]},)json";
    json += R"json("quantization_config":{"quant_method":"exl3","version":"0.0.22",)json";
    json += mcg ? R"json("bits":4.09,"codebook":"mcg"}})json"
                : R"json("bits":4.09,"codebook":"mul24"}})json";
    return json;
}

inline bool write_fixture(Fixture& f, const fs::path& dir, bool mcg = false, bool mixed = false,
                          bool exl3_shared_4bit = false) {
    f.dir = dir;
    f.mcg = mcg;
    f.config = moe_expert_fixture::text_config(128u, kRoutedIntermediate);
    std::error_code ec;
    fs::create_directories(dir, ec);

    using moe_expert_fixture::PlannedTensor;
    std::vector<PlannedTensor> planned;
    planned.push_back({"model.language_model.embed_tokens.weight", shelf::io::SType::BF16,
                       {1024u, 256u}, moe_expert_fixture::make_bf16(1024u * 256u, 3u)});
    planned.push_back({"model.language_model.lm_head.weight", shelf::io::SType::BF16,
                       {1024u, 256u}, moe_expert_fixture::make_bf16(1024u * 256u, 5u)});
    planned.push_back({"model.language_model.norm.weight", shelf::io::SType::BF16, {256u},
                       moe_expert_fixture::make_bf16(256u, 11u)});

    const auto push_exl3 = [&](const std::string& logical, std::uint32_t k, std::uint32_t n,
                               std::uint32_t ka, std::uint32_t seed, bool half = false) {
        const std::string prefix = logical.substr(0, logical.size() - 7u);
        const std::uint64_t kt = k / 16u;
        const std::uint64_t nt = n / 16u;
        const std::uint32_t words = 16u * ka + 8u * half;
        std::vector<std::uint16_t> trellis(static_cast<std::size_t>(kt * nt * words));
        for (std::size_t i = 0; i < trellis.size(); ++i)
            trellis[i] = static_cast<std::uint16_t>((i * 37u + seed) & 0xFFFFu);
        std::vector<std::uint8_t> trellis_bytes(trellis.size() * 2u);
        std::memcpy(trellis_bytes.data(), trellis.data(), trellis_bytes.size());
        planned.push_back({prefix + ".trellis", shelf::io::SType::I16,
                           {static_cast<std::size_t>(kt), static_cast<std::size_t>(nt), words},
                           std::move(trellis_bytes)});
        std::vector<std::uint16_t> suh(k);
        for (std::uint32_t i = 0; i < k; ++i)
            suh[i] = f16_bits((i & 1u) != 0u ? 1.0f : -1.0f);
        std::vector<std::uint8_t> suh_bytes(suh.size() * 2u);
        std::memcpy(suh_bytes.data(), suh.data(), suh_bytes.size());
        planned.push_back({prefix + ".suh", shelf::io::SType::F16, {k}, std::move(suh_bytes)});
        std::vector<std::uint16_t> svh(n);
        for (std::uint32_t i = 0; i < n; ++i)
            svh[i] = f16_bits(0.5f + static_cast<float>((i + seed) % 7u) * 0.125f);
        std::vector<std::uint8_t> svh_bytes(svh.size() * 2u);
        std::memcpy(svh_bytes.data(), svh.data(), svh_bytes.size());
        planned.push_back({prefix + ".svh", shelf::io::SType::F16, {n}, std::move(svh_bytes)});
        if (mcg) {
            const std::uint32_t codebook = 7u;
            std::vector<std::uint8_t> bytes(4u);
            std::memcpy(bytes.data(), &codebook, sizeof(codebook));
            planned.push_back({prefix + ".mcg", shelf::io::SType::I32, {}, std::move(bytes)});
        } else {
            const std::uint32_t multiplier = shelf::quantization::exl3::kExl3Mul24Multiplier;
            std::vector<std::uint8_t> bytes(4u);
            std::memcpy(bytes.data(), &multiplier, sizeof(multiplier));
            planned.push_back({prefix + ".mul1", shelf::io::SType::I32, {}, std::move(bytes)});
        }
    };

    for (std::size_t layer = 0; layer < 2u; ++layer) {
        const std::string prefix = "model.language_model.layers." + std::to_string(layer) + ".";
        moe_expert_fixture::add_layer_body(planned, prefix, layer % 2u == 0u,
                                           static_cast<std::uint32_t>(layer));
        const std::string mlp = prefix + "mlp.";
        planned.push_back({mlp + "gate.weight", shelf::io::SType::BF16, {4u, 256u},
                           moe_expert_fixture::make_bf16(4u * 256u, 7u)});
        planned.push_back({mlp + "shared_expert_gate.weight", shelf::io::SType::BF16, {1u, 256u},
                           moe_expert_fixture::make_bf16(256u, 13u)});
        if (exl3_shared_4bit) {
            push_exl3(mlp + "shared_expert.gate_proj.weight", 256u, 128u, 4u, 17u);
            push_exl3(mlp + "shared_expert.up_proj.weight", 256u, 128u, 4u, 19u);
            push_exl3(mlp + "shared_expert.down_proj.weight", 128u, 256u, 4u, 23u);
            for (std::uint32_t expert = 0; expert < 4u; ++expert) {
                const std::string base = mlp + "experts." + std::to_string(expert) + ".";
                push_exl3(base + "gate_proj.weight", 256u, kRoutedIntermediate, 4u, 200u + expert);
                push_exl3(base + "up_proj.weight", 256u, kRoutedIntermediate, 4u, 300u + expert);
                push_exl3(base + "down_proj.weight", kRoutedIntermediate, 256u, 4u, 100u + expert);
            }
        } else {
            planned.push_back({mlp + "shared_expert.gate_proj.weight", shelf::io::SType::BF16,
                               {128u, 256u}, moe_expert_fixture::make_bf16(128u * 256u, 17u)});
            planned.push_back({mlp + "shared_expert.up_proj.weight", shelf::io::SType::BF16,
                               {128u, 256u}, moe_expert_fixture::make_bf16(128u * 256u, 19u)});
            planned.push_back({mlp + "shared_expert.down_proj.weight", shelf::io::SType::BF16,
                               {256u, 128u}, moe_expert_fixture::make_bf16(256u * 128u, 23u)});
            for (std::uint32_t expert = 0; expert < 4u; ++expert) {
                const std::string base = mlp + "experts." + std::to_string(expert) + ".";
                push_exl3(base + "gate_proj.weight", 256u, kRoutedIntermediate, kGateKa, 200u + expert);
                push_exl3(base + "up_proj.weight", 256u, kRoutedIntermediate, kUpKa, 300u + expert, mixed);
                push_exl3(base + "down_proj.weight", kRoutedIntermediate, 256u, mixed ? 3u + expert % 2u : kDownKa, 100u + expert, mixed && expert == 2u);
            }
        }
    }

    auto writer = shelf::io::SafetensorsWriter::create((dir / "model.safetensors").string());
    if (!writer.ok()) return false;
    for (const auto& t : planned) {
        if (!writer.value().plan_tensor(t.name, t.dtype, t.shape).ok()) return false;
    }
    auto base = writer.value().write_header();
    if (!base.ok()) return false;
    for (const auto& t : planned) {
        if (!writer.value().write_tensor(t.name, t.bytes.data(), t.bytes.size()).ok()) return false;
    }
    if (!writer.value().finish().ok()) return false;
    std::ofstream cfg(dir / "config.json", std::ios::binary | std::ios::trunc);
    cfg << config_json(mcg);
    return cfg.good();
}

}
