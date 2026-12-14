#pragma once

#include "moe_expert_fixture.h"
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/scheduling_types.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <limits>

namespace pillar_hybrid_fixture {

using namespace moe_expert_fixture;
namespace rt = shelf::runtime;
namespace st = shelf::state;

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

inline std::vector<uint8_t> make_small_bf16(std::size_t count, uint32_t seed, float amp = 0.02f) {
    std::vector<uint8_t> out(count * 2u);
    for (std::size_t i = 0; i < count; ++i) {
        const float value = ((i + seed) % 7u == 0u) ? -amp : (amp * 0.5f);
        reinterpret_cast<uint16_t*>(out.data())[i] = shelf::f32_to_bf16_rne(value);
    }
    return out;
}

inline std::vector<uint8_t> make_const_bf16(std::size_t count, float value) {
    std::vector<uint8_t> out(count * 2u);
    const uint16_t raw = shelf::f32_to_bf16_rne(value);
    for (std::size_t i = 0; i < count; ++i) {
        reinterpret_cast<uint16_t*>(out.data())[i] = raw;
    }
    return out;
}

inline bool write_hybrid_moe_fixture(const fs::path& dir) {
    constexpr uint32_t key_heads = 8u;
    constexpr uint32_t value_heads = 16u;
    constexpr uint32_t key_dim = 128u;
    constexpr uint32_t value_dim = 128u;
    constexpr uint32_t qk_feat = key_heads * key_dim;
    constexpr uint32_t v_feat = value_heads * value_dim;
    constexpr uint32_t conv_feat = 2u * qk_feat + v_feat;

    std::error_code ec;
    fs::create_directories(dir, ec);
    std::vector<PlannedTensor> planned;
    planned.push_back({"model.language_model.embed_tokens.weight", shelf::io::SType::BF16,
                       {kVocab, kHidden}, make_small_bf16(kVocab * kHidden, 3u, 0.25f)});
    planned.push_back({"model.language_model.lm_head.weight", shelf::io::SType::BF16,
                       {kVocab, kHidden}, make_small_bf16(kVocab * kHidden, 5u, 0.1f)});
    planned.push_back({"model.language_model.norm.weight", shelf::io::SType::BF16, {kHidden},
                       make_const_bf16(kHidden, 1.0f)});

    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        for (uint32_t e = 0; e < kExperts; ++e) {
            const auto push = [&](const char* projection, std::size_t rows, std::size_t cols,
                                  uint32_t seed) {
                const std::string base =
                    shelf::qwen35::moe::moe_expert_tensor_name(layer, e, projection, false);
                planned.push_back({base, shelf::io::SType::U8, {rows, cols / 2u},
                                   make_codes(rows, cols / 2u, seed, true)});
                planned.push_back({base + "_scale", shelf::io::SType::U8, {rows, cols / 32u},
                                   make_scales(rows, cols / 32u, seed, true, false, false)});
            };
            push("down_proj", kHidden, kInter, 100u + e);
            push("gate_proj", kInter, kHidden, 200u + e);
            push("up_proj", kInter, kHidden, 300u + e);
        }
        const std::string mp = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
        planned.push_back({mp + "gate.weight", shelf::io::SType::BF16, {kExperts, kHidden},
                           make_small_bf16(kExperts * kHidden, 7u + static_cast<uint32_t>(layer))});
        planned.push_back({mp + "shared_expert_gate.weight", shelf::io::SType::BF16,
                           {1, kHidden}, make_small_bf16(kHidden, 13u)});
        planned.push_back({mp + "shared_expert.gate_proj.weight", shelf::io::SType::BF16,
                           {kInter, kHidden}, make_small_bf16(kInter * kHidden, 17u)});
        planned.push_back({mp + "shared_expert.up_proj.weight", shelf::io::SType::BF16,
                           {kInter, kHidden}, make_small_bf16(kInter * kHidden, 19u)});
        planned.push_back({mp + "shared_expert.down_proj.weight", shelf::io::SType::BF16,
                           {kHidden, kInter}, make_small_bf16(kHidden * kInter, 23u)});

        const std::string lp = "model.language_model.layers." + std::to_string(layer) + ".";
        planned.push_back({lp + "input_layernorm.weight", shelf::io::SType::BF16, {kHidden},
                           make_const_bf16(kHidden, 1.0f)});
        planned.push_back({lp + "post_attention_layernorm.weight", shelf::io::SType::BF16,
                           {kHidden}, make_const_bf16(kHidden, 1.0f)});
        if (layer % 2u == 0u) {
            planned.push_back({lp + "linear_attn.in_proj_a.weight", shelf::io::SType::BF16,
                               {value_heads, kHidden}, make_small_bf16(value_heads * kHidden, 41u)});
            planned.push_back({lp + "linear_attn.in_proj_b.weight", shelf::io::SType::BF16,
                               {value_heads, kHidden}, make_small_bf16(value_heads * kHidden, 43u)});
            planned.push_back({lp + "linear_attn.in_proj_qkv.weight", shelf::io::SType::BF16,
                               {conv_feat, kHidden}, make_small_bf16(conv_feat * kHidden, 47u)});
            planned.push_back({lp + "linear_attn.in_proj_z.weight", shelf::io::SType::BF16,
                               {v_feat, kHidden}, make_small_bf16(v_feat * kHidden, 53u)});
            planned.push_back({lp + "linear_attn.conv1d.weight", shelf::io::SType::BF16,
                               {conv_feat, 1u, kConvKernel}, make_small_bf16(conv_feat * kConvKernel, 59u)});
            planned.push_back({lp + "linear_attn.out_proj.weight", shelf::io::SType::BF16,
                               {kHidden, v_feat}, make_small_bf16(kHidden * v_feat, 61u)});
            planned.push_back({lp + "linear_attn.norm.weight", shelf::io::SType::BF16,
                               {value_dim}, make_const_bf16(value_dim, 1.0f)});
            planned.push_back({lp + "linear_attn.dt_bias", shelf::io::SType::BF16,
                               {value_heads}, make_const_bf16(value_heads, -0.5f)});
            planned.push_back({lp + "linear_attn.A_log", shelf::io::SType::BF16,
                               {value_heads}, make_const_bf16(value_heads, -1.0f)});
        } else {
            planned.push_back({lp + "self_attn.q_proj.weight", shelf::io::SType::BF16,
                               {kAttnQRows, kHidden}, make_small_bf16(kAttnQRows * kHidden, 79u)});
            planned.push_back({lp + "self_attn.k_proj.weight", shelf::io::SType::BF16,
                               {kAttnKvRows, kHidden}, make_small_bf16(kAttnKvRows * kHidden, 83u)});
            planned.push_back({lp + "self_attn.v_proj.weight", shelf::io::SType::BF16,
                               {kAttnKvRows, kHidden}, make_small_bf16(kAttnKvRows * kHidden, 89u)});
            planned.push_back({lp + "self_attn.o_proj.weight", shelf::io::SType::BF16,
                               {kHidden, kAttnHeadFeatures}, make_small_bf16(kHidden * kAttnHeadFeatures, 97u)});
            planned.push_back({lp + "self_attn.q_norm.weight", shelf::io::SType::BF16,
                               {kAttnHeadDim}, make_const_bf16(kAttnHeadDim, 1.0f)});
            planned.push_back({lp + "self_attn.k_norm.weight", shelf::io::SType::BF16,
                               {kAttnHeadDim}, make_const_bf16(kAttnHeadDim, 1.0f)});
        }
    }

    auto writer = shelf::io::SafetensorsWriter::create((dir / "model.safetensors").string());
    if (!writer.ok()) return false;
    for (const auto& t : planned) {
        if (!writer.value().plan_tensor(t.name, t.dtype, t.shape).ok()) return false;
    }
    if (!writer.value().write_header().ok()) return false;
    for (const auto& t : planned) {
        if (!writer.value().write_tensor(t.name, t.bytes.data(), t.bytes.size()).ok()) return false;
    }
    if (!writer.value().finish().ok()) return false;

    std::string json = R"json({"model_type":"qwen3_5_moe","tie_word_embeddings":false,"text_config":{)json";
    json += R"json("model_type":"qwen3_5_moe_text","vocab_size":)json" + std::to_string(kVocab);
    json += R"json(,"hidden_size":)json" + std::to_string(kHidden);
    json += R"json(,"num_hidden_layers":)json" + std::to_string(kLayers);
    json += R"json(,"num_experts":)json" + std::to_string(kExperts);
    json += R"json(,"num_experts_per_tok":2,"moe_intermediate_size":)json" + std::to_string(kInter);
    json += R"json(,"shared_expert_intermediate_size":)json" + std::to_string(kInter);
    json += R"json(,"num_attention_heads":)json" + std::to_string(kAttnHeads);
    json += R"json(,"num_key_value_heads":)json" + std::to_string(kKvHeads);
    json += R"json(,"head_dim":)json" + std::to_string(kAttnHeadDim);
    json += R"json(,"linear_num_key_heads":)json" + std::to_string(key_heads);
    json += R"json(,"linear_key_head_dim":)json" + std::to_string(key_dim);
    json += R"json(,"linear_num_value_heads":)json" + std::to_string(value_heads);
    json += R"json(,"linear_value_head_dim":)json" + std::to_string(value_dim);
    json += R"json(,"linear_conv_kernel_dim":)json" + std::to_string(kConvKernel);
    json += R"json(,"full_attention_interval":2,"layer_types":["linear_attention","full_attention"]},)json";
    json += R"json("quantization_config":{"quant_method":"quark","version":"0.13","global_quant_config":{)json";
    json += R"json("weight":{"dtype":"fp4","qscheme":"per_group","group_size":32,"is_dynamic":false,"scale_format":"e8m0","ch_axis":-1},)json";
    json += R"json("input_tensors":{"dtype":"fp4","qscheme":"per_group","group_size":32,"is_dynamic":true,"scale_format":"e8m0"}},)json";
    json += R"json("export":{"weight_format":"real_quantized","pack_method":"reorder"}}})json";
    std::ofstream cfg(dir / "config.json", std::ios::binary | std::ios::trunc);
    cfg << json;
    return cfg.good();
}

inline rt::ScheduledBatch make_single_batch(
    st::PagedSequenceState& sequence,
    std::vector<rt::ScheduledRequest>& requests,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t output_rows,
    rt::ExecutionClass exec_class) {
    rt::ScheduledRequest req{};
    req.sequence = &sequence;
    req.handle = sequence.request_handle();
    req.execution_class = exec_class;
    req.token_begin = 0u;
    req.num_tokens = num_tokens;
    req.prefix_tokens = sequence.position;
    req.compute_logits = true;
    req.sample = true;
    req.num_output_rows = output_rows;
    requests.clear();
    requests.push_back(req);

    rt::ScheduledBatch batch{};
    batch.token_ids = tokens;
    batch.requests = requests;
    batch.num_tokens = num_tokens;
    batch.num_requests = 1u;
    batch.num_decode_requests = exec_class == rt::ExecutionClass::DECODE ? 1u : 0u;
    batch.num_verify_requests = exec_class == rt::ExecutionClass::SPEC_VERIFY ? 1u : 0u;
    batch.num_prefill_requests = exec_class == rt::ExecutionClass::PREFILL ? 1u : 0u;
    batch.speculative_verify = exec_class == rt::ExecutionClass::SPEC_VERIFY;
    return batch;
}

inline rt::ScheduledBatch make_multi_decode_batch(
    const std::vector<st::PagedSequenceState*>& seqs,
    const std::vector<int32_t>& tokens,
    std::vector<rt::ScheduledRequest>& requests) {
    requests.resize(seqs.size());
    for (std::size_t i = 0u; i < seqs.size(); ++i) {
        rt::ScheduledRequest req{};
        req.sequence = seqs[i];
        req.handle = seqs[i]->request_handle();
        req.execution_class = rt::ExecutionClass::DECODE;
        req.token_begin = static_cast<uint32_t>(i);
        req.num_tokens = 1u;
        req.prefix_tokens = seqs[i]->position;
        req.compute_logits = true;
        req.sample = true;
        req.num_output_rows = 1u;
        requests[i] = req;
    }
    rt::ScheduledBatch batch{};
    batch.token_ids = tokens.data();
    batch.requests = requests;
    batch.num_tokens = static_cast<uint32_t>(tokens.size());
    batch.num_requests = static_cast<uint32_t>(seqs.size());
    batch.num_decode_requests = static_cast<uint32_t>(seqs.size());
    return batch;
}

inline bool read_logits_and_tokens(
    const rt::BatchExecutionOutput& out,
    uint32_t rows,
    uint32_t vocab,
    std::vector<float>& logits,
    std::vector<int32_t>& tokens) {
    logits.resize(static_cast<std::size_t>(rows) * vocab);
    tokens.resize(rows);
    if (out.logits.element_size() == sizeof(float)) {
        if (hipMemcpy(logits.data(), out.logits.data<float>(), logits.size() * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
    } else {
        std::vector<shelf::bf16_t> raw(logits.size());
        if (hipMemcpy(raw.data(), out.logits.data<shelf::bf16_t>(), raw.size() * sizeof(shelf::bf16_t),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        for (std::size_t i = 0; i < raw.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(raw[i].data) << 16u;
            std::memcpy(&logits[i], &bits, sizeof(float));
        }
    }
    if (hipMemcpy(tokens.data(), out.sampled_tokens.data<int32_t>(), rows * sizeof(int32_t),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }
    return true;
}

inline double rel_l2_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double err = 0.0;
    double norm = 0.0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        err += d * d;
        norm += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return norm > 0.0 ? std::sqrt(err / norm) : std::sqrt(err);
}

}
