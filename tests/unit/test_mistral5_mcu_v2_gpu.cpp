#include "support/test_harness.h"

#include <shelf/core/memory/types.h>
#include <shelf/io/safetensors_writer.h>
#include <shelf/models/mistral5/backend.h>
#include <shelf/models/mistral5/mcu_v2/abi.h>
#include <shelf/models/mistral5/mcu_v2/runtime.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/mxfp4/mxfp4.h>

#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace shelf::mistral5;
using namespace shelf::mistral5::mcu_v2;
using Json = nlohmann::json;

std::uint16_t f32_to_bf16_bits(float x) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

std::uint16_t f32_to_fp16_bits(float x) noexcept {
    const shelf::fp16_t h = shelf::f32_to_fp16(x);
    std::uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

struct PlannedTensor {
    std::string name;
    shelf::io::SType dtype;
    std::vector<std::size_t> shape;
    std::vector<std::uint8_t> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<PlannedTensor>& planned) {
    auto wr_res = shelf::io::SafetensorsWriter::create(path.string());
    if (!wr_res.ok()) std::abort();
    auto writer = wr_res.release();
    for (const auto& pt : planned) {
        if (!writer.plan_tensor(pt.name, pt.dtype, pt.shape).ok()) std::abort();
    }
    if (!writer.write_header().ok()) std::abort();
    for (const auto& pt : planned) {
        if (!writer.write_tensor(pt.name, pt.bytes.data(), pt.bytes.size()).ok()) std::abort();
    }
    if (!writer.finish().ok()) std::abort();
}

void write_mini_native_mxfp4_model(
    const std::filesystem::path& dir,
    bool force_eos_on_tok7 = false,
    bool include_mtp = true) {
    std::filesystem::create_directories(dir);
    constexpr std::uint32_t V = 256u;
    constexpr std::uint32_t D = 256u;
    constexpr std::uint32_t FD = 512u;
    constexpr std::uint32_t H = 16u;
    constexpr std::uint32_t HD = 256u;
    constexpr std::uint32_t KVH = 1u;
    constexpr std::uint32_t GDP_H = 4u;
    constexpr std::uint32_t GDP_QKD = 128u;
    constexpr std::uint32_t GDP_VD = 64u;
    constexpr std::uint32_t NH = 3u;
    constexpr std::uint32_t CK = 4u;
    constexpr std::uint32_t E = 4u;
    constexpr std::uint32_t TOPK_E = 2u;
    constexpr std::uint32_t LD = 256u;
    constexpr std::uint32_t FE = 256u;
    constexpr std::uint32_t S = 4u;
    constexpr std::uint32_t DSA_H = 4u;
    constexpr std::uint32_t DSA_D = 128u;

    const std::string pat = "M-*E";
    const std::string sharing = "off,off,full,off";
    Json params = {
        {"dim", D},
        {"n_layers", pat.size()},
        {"head_dim", HD},
        {"hidden_dim", FD},
        {"n_heads", H},
        {"n_kv_heads", KVH},
        {"norm_eps", 1e-6},
        {"vocab_size", V},
        {"tied_embeddings", false},
        {"max_position_embeddings", 256},
        {"nope", "nope"},
        {"hybrid_layer_pattern", pat},
        {"layer_naming_convention", "megatron"},
        {"ffn_type", "squared_relu"},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"unemb_logits_in_fp32", true},
        {"dsa", {
            {"topk", 8},
            {"n_heads", DSA_H},
            {"head_dim", DSA_D},
            {"rope_head_dim", 0},
            {"match_nope", true},
            {"ssmax_scaling", false},
            {"norm_eps", 1e-6},
            {"sharing", sharing},
            {"fp8_indexer", false},
            {"fp8_kv_cache", false},
        }},
        {"moe", {
            {"num_experts", E},
            {"num_experts_per_tok", TOPK_E},
            {"routed_scale", 3.16},
            {"expert_hidden_dim", FE},
            {"num_shared_experts", 1},
            {"expert_latent_dim", LD},
            {"expert_latent_rms_norm", true},
            {"shortcut_moe_pos1", true},
            {"experts_fake_quant", "mxfp4"},
            {"renorm_strategy", "NORMALIZED_SIGMOID"},
            {"use_load_balancing_bias", true},
            {"router_bias_space", "score"},
        }},
        {"gdp", {
            {"n_qk_heads", GDP_H},
            {"n_v_heads", GDP_H},
            {"qk_head_dim", GDP_QKD},
            {"v_head_dim", GDP_VD},
            {"conv_kernel_size", CK},
            {"output_gate", "mamba2"},
            {"decay", {{"activation", "softplus"}, {"lower_bound", nullptr}}},
            {"num_householder", NH},
        }},
        {"residual", {
            {"wide_residual", {
                {"num_residuals", S},
                {"wide_embedding", false},
                {"write_init_scale", 0.01},
                {"retention", {{"init", 0.999}, {"max_forget", 0.1}}},
            }},
        }},
        {"quantization", {
            {"qformat_weight", "fp8_e4m3"},
            {"block_size_out", 1},
            {"block_size_in", 32},
            {"use_ue8m0_for_qscales", true},
            {"quantize_attn_projections", true},
            {"quantize_indexer_q_projection", true},
        }},
        {"converted", {{"PackMxfp4RoutedExperts", true}}},
    };
    if (include_mtp) {
        params["mtp"] = {
            {"n_layers", 1},
            {"depth", 3},
            {"norm_strategy", "megatron"},
            {"is_moe", true},
            {"shortcut_moe", true},
            {"dsa", {
                {"topk", 8},
                {"n_heads", DSA_H},
                {"head_dim", DSA_D},
                {"rope_head_dim", 0},
                {"match_nope", true},
                {"ssmax_scaling", false},
                {"norm_eps", 1e-6},
                {"sharing", nullptr},
                {"fp8_indexer", false},
                {"fp8_kv_cache", false},
            }},
        };
    }
    {
        std::ofstream pf(dir / "params.json");
        pf << params.dump(2);
    }

    std::mt19937 rng(force_eos_on_tok7 ? 77777u : 12345u);
    std::normal_distribution<float> nd(0.0f, 0.06f);
    std::vector<PlannedTensor> planned;

    auto push_bf16 = [&](const std::string& name, std::vector<std::size_t> shape, float base = 0.0f, float scale = 1.0f) {
        std::size_t n = 1u;
        for (const auto d : shape) n *= d;
        PlannedTensor pt{name, shelf::io::SType::BF16, shape, std::vector<std::uint8_t>(n * 2u)};
        auto* p = reinterpret_cast<std::uint16_t*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) p[i] = f32_to_bf16_bits(base + nd(rng) * scale);
        planned.push_back(std::move(pt));
    };
    auto push_f32 = [&](const std::string& name, std::vector<std::size_t> shape, float base = 0.0f, float scale = 1.0f) {
        std::size_t n = 1u;
        for (const auto d : shape) n *= d;
        PlannedTensor pt{name, shelf::io::SType::F32, shape, std::vector<std::uint8_t>(n * sizeof(float))};
        auto* p = reinterpret_cast<float*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) p[i] = base + nd(rng) * scale;
        planned.push_back(std::move(pt));
    };
    auto push_qscale = [&](const std::string& weight_name, std::uint32_t rows, std::uint32_t cols) {
        const std::string qn = weight_name.substr(0u, weight_name.size() - 7u) + ".qscale_weight";
        const std::size_t n = static_cast<std::size_t>(rows) * (cols / 32u);
        PlannedTensor pt{qn, shelf::io::SType::F32, {rows, cols / 32u}, std::vector<std::uint8_t>(n * sizeof(float))};
        auto* p = reinterpret_cast<float*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) p[i] = 0.000244140625f;
        planned.push_back(std::move(pt));
    };
    auto push_wide = [&](const std::string& prefix) {
        push_f32(prefix + ".reader.read_logit", {S}, 0.0f, 1.0f);
        push_f32(prefix + ".writer.write_logit", {S}, -1.0f, 1.0f);
        push_f32(prefix + ".writer.discount.retention_logit", {S}, 2.0f, 1.0f);
    };
    auto push_mxfp4 = [&](const std::string& prefix, std::uint32_t rows, std::uint32_t cols) {
        std::vector<float> vals(static_cast<std::size_t>(rows) * cols);
        for (auto& v : vals) v = nd(rng) * 1.2f;
        PlannedTensor pc{prefix + ".weight", shelf::io::SType::U8, {rows, cols / 2u},
                         std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * (cols / 2u))};
        PlannedTensor ps{prefix + ".weight_scale", shelf::io::SType::U8, {rows, cols / 32u},
                         std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * (cols / 32u))};
        shelf::quantization::mxfp4::quantize_mxfp4_matrix(
            vals.data(), cols, rows, cols, cols, pc.bytes.data(), ps.bytes.data());
        planned.push_back(std::move(pc));
        planned.push_back(std::move(ps));
    };

    push_bf16("tok_embeddings.weight", {V, D}, 0.0f, 2.0f);
    push_bf16("norm.weight", {D}, 1.0f, 0.1f);
    {
        PlannedTensor out_w{"output.weight", shelf::io::SType::BF16, {V, D},
                            std::vector<std::uint8_t>(static_cast<std::size_t>(V) * D * 2u)};
        auto* p = reinterpret_cast<std::uint16_t*>(out_w.bytes.data());
        for (std::uint32_t r = 0u; r < V; ++r) {
            for (std::uint32_t c = 0u; c < D; ++c) {
                float val = nd(rng);
                if (force_eos_on_tok7 && r == static_cast<std::uint32_t>(kMistral5EosTokenId)) {
                    val = 1.5f;
                }
                p[static_cast<std::size_t>(r) * D + c] = f32_to_bf16_bits(val);
            }
        }
        planned.push_back(std::move(out_w));
    }
    push_f32("wide_residual_readout.read_logit", {S}, 0.0f, 1.0f);

    auto cfg_r = read_config(dir.string());
    if (!cfg_r.ok()) {
        std::fprintf(stderr, "read_config native failed: %s\n", cfg_r.status().message().c_str());
        std::abort();
    }
    const auto cfg = cfg_r.value();
    for (const auto& b : cfg.blocks) {
        const std::string p = "layers." + std::to_string(b.layer_index) + ".";
        if (b.mixer == MixerKind::Gdp) {
            push_bf16(p + "attention_norm.weight", {D}, 1.0f, 0.1f);
            push_wide(p + "attention_connection");
            push_bf16(p + "attention.wq.weight", {GDP_H * GDP_QKD, D});
            push_bf16(p + "attention.wk.weight", {GDP_H * NH * GDP_QKD, D});
            push_bf16(p + "attention.wv.weight", {GDP_H * NH * GDP_VD, D});
            push_bf16(p + "attention.wo.weight", {D, GDP_H * GDP_VD});
            push_bf16(p + "attention.wo_gate.weight", {GDP_H * GDP_VD, D});
            push_bf16(p + "attention.w_beta.weight", {GDP_H * NH, D});
            push_bf16(p + "attention.w_decay.weight", {GDP_H, D});
            push_bf16(p + "attention.q_conv1d.weight", {GDP_H * GDP_QKD, CK});
            push_bf16(p + "attention.k_conv1d.weight", {GDP_H * NH * GDP_QKD, CK});
            push_bf16(p + "attention.v_conv1d.weight", {GDP_H * NH * GDP_VD, CK});
            push_f32(p + "attention.decay.A_log", {GDP_H}, -0.5f, 0.5f);
            push_f32(p + "attention.decay.dt_bias", {GDP_H}, -0.2f, 0.5f);
            push_bf16(p + "attention.o_norm.weight", {GDP_H * GDP_VD}, 1.0f, 0.1f);
        } else if (b.mixer == MixerKind::SparseMqa) {
            push_bf16(p + "attention_norm.weight", {D}, 1.0f, 0.1f);
            push_wide(p + "attention_connection");
            push_bf16(p + "attention.wq.weight", {H * HD, D});
            push_qscale(p + "attention.wq.weight", H * HD, D);
            push_bf16(p + "attention.wk.weight", {KVH * HD, D});
            push_qscale(p + "attention.wk.weight", KVH * HD, D);
            push_bf16(p + "attention.wv.weight", {KVH * HD, D});
            push_qscale(p + "attention.wv.weight", KVH * HD, D);
            push_bf16(p + "attention.wo.weight", {D, H * HD});
            push_qscale(p + "attention.wo.weight", D, H * HD);
            if (b.has_dsa_indexer) {
                const std::string ip = p + "attention.indexer.";
                push_bf16(ip + "q_input_norm.weight", {D}, 1.0f, 0.1f);
                push_bf16(ip + "q_input_norm.bias", {D}, 0.0f, 0.1f);
                push_bf16(ip + "wq_b.weight", {DSA_H * DSA_D, D});
                push_qscale(ip + "wq_b.weight", DSA_H * DSA_D, D);
                push_bf16(ip + "wk.weight", {DSA_D, D});
                push_bf16(ip + "k_norm.weight", {DSA_D}, 1.0f, 0.1f);
                push_bf16(ip + "k_norm.bias", {DSA_D}, 0.0f, 0.1f);
                push_bf16(ip + "weights_proj.weight", {DSA_H, D});
            }
        }
        if (b.ffn == FfnKind::Dense) {
            push_bf16(p + "ffn_norm.weight", {D}, 1.0f, 0.1f);
            push_wide(p + "ffn_connection");
            push_bf16(p + "ffn.ffn.w1.weight", {FD, D});
            push_qscale(p + "ffn.ffn.w1.weight", FD, D);
            push_bf16(p + "ffn.ffn.w2.weight", {D, FD});
            push_qscale(p + "ffn.ffn.w2.weight", D, FD);
        } else if (b.ffn == FfnKind::LatentShortcutMoE) {
            push_bf16(p + "ffn_norm.weight", {D}, 1.0f, 0.1f);
            push_wide(p + "ffn_connection");
            push_f32(p + "shortcut_moe_reader.read_logit", {S}, 0.0f, 1.0f);
            push_bf16(p + "shortcut_moe_pre_norm.weight", {D}, 1.0f, 0.1f);
            push_bf16(p + "gate.weight", {E, D});
            push_f32(p + "router_biases", {E}, 0.0f, 0.3f);
            push_bf16(p + "routed_expert_down_proj.weight", {LD, D});
            push_bf16(p + "routed_expert_norm.weight", {LD}, 1.0f, 0.1f);
            push_bf16(p + "routed_expert_up_proj.weight", {D, LD});
            push_bf16(p + "shared_experts.w1.weight", {FE, D});
            push_qscale(p + "shared_experts.w1.weight", FE, D);
            push_bf16(p + "shared_experts.w2.weight", {D, FE});
            push_qscale(p + "shared_experts.w2.weight", D, FE);
            for (std::uint32_t e = 0u; e < E; ++e) {
                const std::string ep = p + "experts." + std::to_string(e) + ".";
                push_mxfp4(ep + "w1", FE, LD);
                push_mxfp4(ep + "w2", LD, FE);
            }
        }
    }

    if (include_mtp) {
        push_bf16("mtp_norm_e.weight", {D}, 1.0f, 0.1f);
        push_bf16("mtp_norm_h.weight", {D}, 1.0f, 0.1f);
        push_bf16("mtp_linear.weight", {D, 2u * D});
        push_qscale("mtp_linear.weight", D, 2u * D);
        push_bf16("mtp_norm.weight", {D}, 1.0f, 0.1f);
        const std::string mp = "mtp_layers.0.";
        push_bf16(mp + "attention_norm.weight", {D}, 1.0f, 0.1f);
        push_bf16(mp + "attention.wq.weight", {H * HD, D});
        push_qscale(mp + "attention.wq.weight", H * HD, D);
        push_bf16(mp + "attention.wk.weight", {KVH * HD, D});
        push_qscale(mp + "attention.wk.weight", KVH * HD, D);
        push_bf16(mp + "attention.wv.weight", {KVH * HD, D});
        push_qscale(mp + "attention.wv.weight", KVH * HD, D);
        push_bf16(mp + "attention.wo.weight", {D, H * HD});
        push_qscale(mp + "attention.wo.weight", D, H * HD);
        const std::string ip = mp + "attention.indexer.";
        push_bf16(ip + "q_input_norm.weight", {D}, 1.0f, 0.1f);
        push_bf16(ip + "q_input_norm.bias", {D}, 0.0f, 0.1f);
        push_bf16(ip + "wq_b.weight", {DSA_H * DSA_D, D});
        push_qscale(ip + "wq_b.weight", DSA_H * DSA_D, D);
        push_bf16(ip + "wk.weight", {DSA_D, D});
        push_bf16(ip + "k_norm.weight", {DSA_D}, 1.0f, 0.1f);
        push_bf16(ip + "k_norm.bias", {DSA_D}, 0.0f, 0.1f);
        push_bf16(ip + "weights_proj.weight", {DSA_H, D});
        push_bf16(mp + "ffn_norm.weight", {D}, 1.0f, 0.1f);
        push_bf16(mp + "shortcut_moe_pre_norm.weight", {D}, 1.0f, 0.1f);
        push_bf16(mp + "gate.weight", {E, D});
        push_f32(mp + "router_biases", {E}, 0.0f, 0.3f);
        push_bf16(mp + "routed_expert_down_proj.weight", {LD, D});
        push_bf16(mp + "routed_expert_norm.weight", {LD}, 1.0f, 0.1f);
        push_bf16(mp + "routed_expert_up_proj.weight", {D, LD});
        push_bf16(mp + "shared_experts.w1.weight", {FE, D});
        push_qscale(mp + "shared_experts.w1.weight", FE, D);
        push_bf16(mp + "shared_experts.w2.weight", {D, FE});
        push_qscale(mp + "shared_experts.w2.weight", D, FE);
        for (std::uint32_t e = 0u; e < E; ++e) {
            const std::string ep = mp + "experts." + std::to_string(e) + ".";
            push_mxfp4(ep + "w1", FE, LD);
            push_mxfp4(ep + "w2", LD, FE);
        }
    }

    write_safetensors(dir / "consolidated.safetensors", planned);
}

void write_mini_exl3_model(const std::filesystem::path& dir, bool include_mtp = true) {
    std::filesystem::create_directories(dir);
    constexpr std::uint32_t V = 256u;
    constexpr std::uint32_t D = 256u;
    constexpr std::uint32_t FD = 512u;
    constexpr std::uint32_t H = 16u;
    constexpr std::uint32_t HD = 256u;
    constexpr std::uint32_t KVH = 1u;
    constexpr std::uint32_t GDP_H = 4u;
    constexpr std::uint32_t GDP_QKD = 128u;
    constexpr std::uint32_t GDP_VD = 64u;
    constexpr std::uint32_t NH = 3u;
    constexpr std::uint32_t CK = 4u;
    constexpr std::uint32_t E = 4u;
    constexpr std::uint32_t TOPK_E = 2u;
    constexpr std::uint32_t LD = 256u;
    constexpr std::uint32_t FE = 256u;
    constexpr std::uint32_t S = 4u;
    constexpr std::uint32_t DSA_H = 4u;
    constexpr std::uint32_t DSA_D = 128u;

    const std::string pat = "M-*E";
    const std::string sharing = "off,off,full,off";
    Json params = {
        {"dim", D},
        {"n_layers", pat.size()},
        {"head_dim", HD},
        {"hidden_dim", FD},
        {"n_heads", H},
        {"n_kv_heads", KVH},
        {"norm_eps", 1e-6},
        {"vocab_size", V},
        {"tied_embeddings", false},
        {"max_position_embeddings", 256},
        {"nope", "nope"},
        {"hybrid_layer_pattern", pat},
        {"layer_naming_convention", "megatron"},
        {"ffn_type", "squared_relu"},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"unemb_logits_in_fp32", true},
        {"dsa", {
            {"topk", 8},
            {"n_heads", DSA_H},
            {"head_dim", DSA_D},
            {"rope_head_dim", 0},
            {"match_nope", true},
            {"ssmax_scaling", false},
            {"norm_eps", 1e-6},
            {"sharing", sharing},
            {"fp8_indexer", false},
            {"fp8_kv_cache", false},
        }},
        {"moe", {
            {"num_experts", E},
            {"num_experts_per_tok", TOPK_E},
            {"routed_scale", 3.16},
            {"expert_hidden_dim", FE},
            {"num_shared_experts", 1},
            {"expert_latent_dim", LD},
            {"expert_latent_rms_norm", true},
            {"shortcut_moe_pos1", true},
            {"experts_fake_quant", "mxfp4"},
            {"renorm_strategy", "NORMALIZED_SIGMOID"},
            {"use_load_balancing_bias", true},
            {"router_bias_space", "score"},
        }},
        {"gdp", {
            {"n_qk_heads", GDP_H},
            {"n_v_heads", GDP_H},
            {"qk_head_dim", GDP_QKD},
            {"v_head_dim", GDP_VD},
            {"conv_kernel_size", CK},
            {"output_gate", "mamba2"},
            {"decay", {{"activation", "softplus"}, {"lower_bound", nullptr}}},
            {"num_householder", NH},
        }},
        {"residual", {
            {"wide_residual", {
                {"num_residuals", S},
                {"wide_embedding", false},
                {"write_init_scale", 0.01},
                {"retention", {{"init", 0.999}, {"max_forget", 0.1}}},
            }},
        }},
    };
    if (include_mtp) {
        params["mtp"] = {
            {"n_layers", 1},
            {"depth", 3},
            {"norm_strategy", "megatron"},
            {"is_moe", true},
            {"shortcut_moe", true},
            {"dsa", {
                {"topk", 8},
                {"n_heads", DSA_H},
                {"head_dim", DSA_D},
                {"rope_head_dim", 0},
                {"match_nope", true},
                {"ssmax_scaling", false},
                {"norm_eps", 1e-6},
                {"sharing", nullptr},
                {"fp8_indexer", false},
                {"fp8_kv_cache", false},
            }},
        };
    }
    {
        std::ofstream pf(dir / "params.json");
        pf << params.dump(2);
    }
    Json hf_cfg = {
        {"architectures", Json::array({"Mistral5ForCausalLM"})},
        {"model_type", "mistral5"},
        {"vocab_size", V},
        {"hidden_size", D},
        {"intermediate_size", FD},
        {"hybrid_layer_pattern", pat},
        {"mistral5_params", params},
        {"quantization_config", {
            {"quant_method", "exl3"},
            {"codebook", "mul1"},
            {"bits", 3.25},
        }},
    };
    {
        std::ofstream cf(dir / "config.json");
        cf << hf_cfg.dump(2);
    }

    std::mt19937 rng(54321u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<PlannedTensor> planned;
    Json storage = Json::object();

    auto push_bf16 = [&](const std::string& name, std::vector<std::size_t> shape, float base = 0.0f, float scale = 1.0f) {
        std::size_t n = 1u;
        for (const auto d : shape) n *= d;
        PlannedTensor pt{name, shelf::io::SType::BF16, shape, std::vector<std::uint8_t>(n * 2u)};
        auto* p = reinterpret_cast<std::uint16_t*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) p[i] = f32_to_bf16_bits(base + nd(rng) * scale);
        planned.push_back(std::move(pt));
    };
    auto push_f32 = [&](const std::string& name, std::vector<std::size_t> shape, float base = 0.0f, float scale = 1.0f) {
        std::size_t n = 1u;
        for (const auto d : shape) n *= d;
        PlannedTensor pt{name, shelf::io::SType::F32, shape, std::vector<std::uint8_t>(n * sizeof(float))};
        auto* p = reinterpret_cast<float*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) p[i] = base + nd(rng) * scale;
        planned.push_back(std::move(pt));
    };
    auto push_int8_w32 = [&](const std::string& prefix, std::uint32_t rows, std::uint32_t cols) {
        const std::uint32_t scols = cols / 32u;
        PlannedTensor pc{prefix + ".int8_w32", shelf::io::SType::I8, {rows, cols},
                         std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * cols)};
        PlannedTensor ps{prefix + ".int8_w32_scales", shelf::io::SType::F16, {rows, scols},
                         std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * scols * 2u)};
        auto* cp = reinterpret_cast<std::int8_t*>(pc.bytes.data());
        auto* sp = reinterpret_cast<std::uint16_t*>(ps.bytes.data());
        for (std::uint32_t r = 0u; r < rows; ++r) {
            for (std::uint32_t g = 0u; g < scols; ++g) {
                sp[static_cast<std::size_t>(r) * scols + g] = f32_to_fp16_bits(0.002f);
                for (std::uint32_t j = 0u; j < 32u; ++j) {
                    cp[static_cast<std::size_t>(r) * cols + g * 32u + j] =
                        static_cast<std::int8_t>(static_cast<int>(rng() % 121u) - 60);
                }
            }
        }
        storage[prefix] = {
            {"stored_tensors", {
                {prefix + ".int8_w32", {{"shape", {rows, cols}}, {"dtype", "torch.int8"}}},
                {prefix + ".int8_w32_scales", {{"shape", {rows, scols}}, {"dtype", "torch.float16"}}},
            }},
        };
        planned.push_back(std::move(pc));
        planned.push_back(std::move(ps));
    };
    auto push_exl3 = [&](const std::string& prefix, std::uint32_t out_n, std::uint32_t in_k, std::uint32_t rate_x2) {
        const std::size_t kt = in_k / 16u;
        const std::size_t nt = out_n / 16u;
        const std::size_t words_per_tile = 8u * rate_x2;
        PlannedTensor pt{prefix + ".trellis", shelf::io::SType::I16, {kt, nt, words_per_tile},
                         std::vector<std::uint8_t>(kt * nt * words_per_tile * 2u)};
        auto* tp = reinterpret_cast<std::uint16_t*>(pt.bytes.data());
        for (std::size_t i = 0u; i < kt * nt * words_per_tile; ++i) tp[i] = static_cast<std::uint16_t>(rng());
        PlannedTensor psuh{prefix + ".suh", shelf::io::SType::F16, {in_k},
                           std::vector<std::uint8_t>(static_cast<std::size_t>(in_k) * 2u)};
        auto* su = reinterpret_cast<std::uint16_t*>(psuh.bytes.data());
        for (std::uint32_t i = 0u; i < in_k; ++i) su[i] = f32_to_fp16_bits((rng() & 1u) ? 1.0f : -1.0f);
        PlannedTensor psvh{prefix + ".svh", shelf::io::SType::F16, {out_n},
                           std::vector<std::uint8_t>(static_cast<std::size_t>(out_n) * 2u)};
        auto* sv = reinterpret_cast<std::uint16_t*>(psvh.bytes.data());
        for (std::uint32_t i = 0u; i < out_n; ++i) sv[i] = f32_to_fp16_bits(((rng() & 1u) ? 1.0f : -1.0f) * 0.04f);
        PlannedTensor pmul{prefix + ".mul1", shelf::io::SType::I32, {1u},
                           std::vector<std::uint8_t>(sizeof(std::uint32_t))};
        const std::uint32_t mult = shelf::quantization::exl3::kExl3Mul24Multiplier;
        std::memcpy(pmul.bytes.data(), &mult, sizeof(mult));
        storage[prefix] = {
            {"quant_format", "exl3"},
            {"bits_per_weight", static_cast<double>(rate_x2) * 0.5},
            {"mul1_multiplier", mult},
        };
        planned.push_back(std::move(pt));
        planned.push_back(std::move(psuh));
        planned.push_back(std::move(psvh));
        planned.push_back(std::move(pmul));
    };
    auto push_wide = [&](const std::string& prefix) {
        push_f32(prefix + ".reader.read_logit", {S}, 0.0f, 1.0f);
        push_f32(prefix + ".writer.write_logit", {S}, -1.0f, 1.0f);
        push_f32(prefix + ".writer.discount.retention_logit", {S}, 2.0f, 1.0f);
    };

    push_int8_w32("tok_embeddings", V, D);
    push_bf16("norm.weight", {D}, 1.0f, 0.1f);
    push_f32("wide_residual_readout.read_logit", {S}, 0.0f, 1.0f);
    push_int8_w32("output", V, D);

    auto cfg_r = read_config(dir.string());
    if (!cfg_r.ok()) {
        std::fprintf(stderr, "read_config native failed: %s\n", cfg_r.status().message().c_str());
        std::abort();
    }
    const auto cfg = cfg_r.value();
    for (const auto& b : cfg.blocks) {
        const std::string p = "layers." + std::to_string(b.layer_index) + ".";
        if (b.mixer == MixerKind::Gdp) {
            push_bf16(p + "attention_norm.weight", {D}, 1.0f, 0.1f);
            push_wide(p + "attention_connection");
            push_exl3(p + "attention.wq", GDP_H * GDP_QKD, D, 12u);
            push_exl3(p + "attention.wk", GDP_H * NH * GDP_QKD, D, 12u);
            push_exl3(p + "attention.wv", GDP_H * NH * GDP_VD, D, 12u);
            push_exl3(p + "attention.wo", D, GDP_H * GDP_VD, 12u);
            push_exl3(p + "attention.wo_gate", GDP_H * GDP_VD, D, 12u);
            push_bf16(p + "attention.w_beta.weight", {GDP_H * NH, D});
            push_bf16(p + "attention.w_decay.weight", {GDP_H, D});
            push_bf16(p + "attention.q_conv1d.weight", {GDP_H * GDP_QKD, 1u, CK});
            push_bf16(p + "attention.k_conv1d.weight", {GDP_H * NH * GDP_QKD, 1u, CK});
            push_bf16(p + "attention.v_conv1d.weight", {GDP_H * NH * GDP_VD, 1u, CK});
            push_f32(p + "attention.decay.A_log", {GDP_H}, -0.5f, 0.5f);
            push_f32(p + "attention.decay.dt_bias", {GDP_H}, -0.2f, 0.5f);
            push_bf16(p + "attention.o_norm.weight", {GDP_H * GDP_VD}, 1.0f, 0.1f);
        } else if (b.mixer == MixerKind::SparseMqa) {
            push_bf16(p + "attention_norm.weight", {D}, 1.0f, 0.1f);
            push_wide(p + "attention_connection");
            push_exl3(p + "attention.wq", H * HD, D, 12u);
            push_exl3(p + "attention.wk", KVH * HD, D, 12u);
            push_exl3(p + "attention.wv", KVH * HD, D, 12u);
            push_exl3(p + "attention.wo", D, H * HD, 12u);
            if (b.has_dsa_indexer) {
                const std::string ip = p + "attention.indexer.";
                push_bf16(ip + "q_input_norm.weight", {D}, 1.0f, 0.1f);
                push_bf16(ip + "q_input_norm.bias", {D}, 0.0f, 0.1f);
                push_bf16(ip + "wq_b.weight", {DSA_H * DSA_D, D});
                push_bf16(ip + "wk.weight", {DSA_D, D});
                push_bf16(ip + "k_norm.weight", {DSA_D}, 1.0f, 0.1f);
                push_bf16(ip + "k_norm.bias", {DSA_D}, 0.0f, 0.1f);
                push_bf16(ip + "weights_proj.weight", {DSA_H, D});
            }
        }
        if (b.ffn == FfnKind::Dense) {
            push_bf16(p + "ffn_norm.weight", {D}, 1.0f, 0.1f);
            push_wide(p + "ffn_connection");
            push_exl3(p + "ffn.ffn.w1", FD, D, 12u);
            push_exl3(p + "ffn.ffn.w2", D, FD, 12u);
        } else if (b.ffn == FfnKind::LatentShortcutMoE) {
            push_bf16(p + "ffn_norm.weight", {D}, 1.0f, 0.1f);
            push_wide(p + "ffn_connection");
            push_f32(p + "shortcut_moe_reader.read_logit", {S}, 0.0f, 1.0f);
            push_bf16(p + "shortcut_moe_pre_norm.weight", {D}, 1.0f, 0.1f);
            push_bf16(p + "gate.weight", {E, D});
            push_f32(p + "router_biases", {E}, 0.0f, 0.3f);
            push_bf16(p + "routed_expert_down_proj.weight", {LD, D});
            push_bf16(p + "routed_expert_norm.weight", {LD}, 1.0f, 0.1f);
            push_bf16(p + "routed_expert_up_proj.weight", {D, LD});
            push_exl3(p + "shared_experts.w1", FE, D, 12u);
            push_exl3(p + "shared_experts.w2", D, FE, 12u);
            for (std::uint32_t e = 0u; e < E; ++e) {
                const std::string ep = p + "experts." + std::to_string(e) + ".";
                push_exl3(ep + "w1", FE, LD, (e % 2u == 0u) ? 6u : 8u);
                push_exl3(ep + "w2", LD, FE, (e % 2u == 0u) ? 7u : 9u);
            }
        }
    }

    if (include_mtp) {
        push_bf16("mtp_norm_e.weight", {D}, 1.0f, 0.1f);
        push_bf16("mtp_norm_h.weight", {D}, 1.0f, 0.1f);
        push_exl3("mtp_linear", D, 2u * D, 12u);
        push_bf16("mtp_norm.weight", {D}, 1.0f, 0.1f);
        const std::string mp = "mtp_layers.0.";
        push_bf16(mp + "attention_norm.weight", {D}, 1.0f, 0.1f);
        push_exl3(mp + "attention.wq", H * HD, D, 12u);
        push_exl3(mp + "attention.wk", KVH * HD, D, 12u);
        push_exl3(mp + "attention.wv", KVH * HD, D, 12u);
        push_exl3(mp + "attention.wo", D, H * HD, 12u);
        const std::string ip = mp + "attention.indexer.";
        push_bf16(ip + "q_input_norm.weight", {D}, 1.0f, 0.1f);
        push_bf16(ip + "q_input_norm.bias", {D}, 0.0f, 0.05f);
        push_bf16(ip + "wq_b.weight", {DSA_H * DSA_D, D});
        push_bf16(ip + "wk.weight", {DSA_D, D});
        push_bf16(ip + "k_norm.weight", {DSA_D}, 1.0f, 0.1f);
        push_bf16(ip + "k_norm.bias", {DSA_D}, 0.0f, 0.05f);
        push_bf16(ip + "weights_proj.weight", {DSA_H, D});
        push_bf16(mp + "ffn_norm.weight", {D}, 1.0f, 0.1f);
        push_bf16(mp + "shortcut_moe_pre_norm.weight", {D}, 1.0f, 0.1f);
        push_bf16(mp + "gate.weight", {E, D});
        push_f32(mp + "router_biases", {E}, 0.0f, 0.3f);
        push_bf16(mp + "routed_expert_down_proj.weight", {LD, D});
        push_bf16(mp + "routed_expert_norm.weight", {LD}, 1.0f, 0.1f);
        push_bf16(mp + "routed_expert_up_proj.weight", {D, LD});
        push_exl3(mp + "shared_experts.w1", FE, D, 12u);
        push_exl3(mp + "shared_experts.w2", D, FE, 12u);
        for (std::uint32_t e = 0u; e < E; ++e) {
            const std::string ep = mp + "experts." + std::to_string(e) + ".";
            push_exl3(ep + "w1", FE, LD, (e % 2u == 0u) ? 6u : 8u);
            push_exl3(ep + "w2", LD, FE, (e % 2u == 0u) ? 7u : 9u);
        }
    }

    write_safetensors(dir / "consolidated.safetensors", planned);
    Json manifest = {
        {"schema_version", 1},
        {"quant_method", "exl3"},
        {"codebook", "mul1"},
        {"tensors", storage},
    };
    std::ofstream mf(dir / "quantization_manifest.json");
    mf << manifest.dump(2);
}

shelf::scheduling::SamplingConfig make_greedy_sampling() {
    shelf::scheduling::SamplingConfig sc{};
    sc.temperature = 0.0f;
    return sc;
}

shelf::scheduling::SamplingConfig make_gumbel_minp_sampling(std::uint64_t seed) {
    shelf::scheduling::SamplingConfig sc{};
    sc.temperature = 1.0f;
    sc.top_p = 1.0f;
    sc.min_p = 0.005f;
    sc.seed = seed;
    return sc;
}

shelf::scheduling::SamplingConfig make_top_p_sampling(std::uint64_t seed) {
    shelf::scheduling::SamplingConfig sc{};
    sc.temperature = 0.8f;
    sc.top_p = 0.9f;
    sc.min_p = 0.005f;
    sc.seed = seed;
    return sc;
}

std::vector<std::int32_t> run_single_slot_gen(
    Executor& exec,
    const std::vector<std::int32_t>& prompt,
    std::uint32_t new_tokens,
    bool ignore_eos,
    bool allow_burst,
    const shelf::scheduling::SamplingConfig& sc,
    shelf_test::TestContext& ctx,
    const std::string& label) {
    ctx.check(exec.reset().ok(), label + ": reset");
    exec.reset_mtp_stats();
    auto first = exec.prefill_speculative(prompt, sc, 0u);
    ctx.check(first.ok(), label + ": prefill");
    if (!first.ok()) return {};
    std::vector<std::int32_t> out;
    out.push_back(first.value());
    std::int32_t cur = first.value();
    if (!ignore_eos && cur == kMistral5EosTokenId) return out;
    std::uint64_t sidx = 1u;
    while (out.size() < new_tokens) {
        const std::uint32_t rem = new_tokens - static_cast<std::uint32_t>(out.size());
        auto r = exec.speculative_decode_round(cur, rem, sc, sidx, {out}, ignore_eos, allow_burst);
        ctx.check(r.ok(), label + ": decode_round");
        if (!r.ok()) return out;
        for (const std::int32_t tok : r.value().emitted_tokens) {
            cur = tok;
            ++sidx;
            out.push_back(tok);
            if (!ignore_eos && tok == kMistral5EosTokenId) return out;
            if (out.size() >= new_tokens) return out;
        }
    }
    return out;
}

std::vector<std::vector<std::int32_t>> run_batched_gen(
    Executor& exec,
    const std::vector<std::vector<std::int32_t>>& prompts,
    std::uint32_t new_tokens,
    bool ignore_eos,
    bool allow_burst,
    bool use_mtp,
    const shelf::scheduling::SamplingConfig& sc,
    shelf_test::TestContext& ctx,
    const std::string& label) {
    ctx.check(exec.reset().ok(), label + ": reset");
    exec.reset_mtp_stats();
    const std::uint32_t B = static_cast<std::uint32_t>(prompts.size());
    std::vector<std::uint32_t> slots(B, 0u);
    std::vector<std::vector<std::int32_t>> outs(B);
    std::vector<std::int32_t> cur(B, 0);
    std::vector<bool> done(B, false);
    for (std::uint32_t i = 0u; i < B; ++i) {
        auto sr = exec.acquire_slot(static_cast<std::uint32_t>(prompts[i].size()), new_tokens);
        ctx.check(sr.ok(), label + ": acquire_slot");
        if (!sr.ok()) return outs;
        slots[i] = sr.value();
        auto fr = exec.prefill_slot(slots[i], prompts[i], sc, 0u, use_mtp);
        ctx.check(fr.ok(), label + ": prefill_slot");
        if (!fr.ok()) return outs;
        cur[i] = fr.value();
        outs[i].push_back(cur[i]);
        if ((!ignore_eos && cur[i] == kMistral5EosTokenId) || outs[i].size() >= new_tokens) {
            done[i] = true;
        }
    }
    while (true) {
        std::vector<BatchDecodeLaneInput> lanes;
        std::vector<std::uint32_t> lane_map;
        for (std::uint32_t i = 0u; i < B; ++i) {
            if (done[i]) continue;
            const std::uint32_t rem = new_tokens - static_cast<std::uint32_t>(outs[i].size());
            lanes.push_back({slots[i], cur[i], rem, sc, outs[i].size(), {}, ignore_eos});
            lane_map.push_back(i);
        }
        if (lanes.empty()) break;
        auto br = use_mtp ? exec.batched_speculative_decode_round(lanes, allow_burst)
                          : exec.batched_ar_decode_step(lanes, allow_burst);
        ctx.check(br.ok(), label + ": batched_decode_step");
        if (!br.ok()) break;
        for (std::size_t li = 0u; li < lanes.size(); ++li) {
            const std::uint32_t idx = lane_map[li];
            for (const std::int32_t tok : br.value()[li].emitted_tokens) {
                cur[idx] = tok;
                outs[idx].push_back(tok);
                if ((!ignore_eos && tok == kMistral5EosTokenId) || outs[idx].size() >= new_tokens) {
                    done[idx] = true;
                    break;
                }
            }
        }
    }
    for (std::uint32_t i = 0u; i < B; ++i) {
        ctx.check(exec.release_slot(slots[i]).ok(), label + ": release_slot");
    }
    ctx.check(exec.slot_pool().active_slots() == 0u, label + ": active_slots == 0 after release");
    return outs;
}

void verify_model_parity(
    const std::filesystem::path& model_dir,
    const std::vector<int>& devices,
    const std::string& tag,
    shelf_test::TestContext& ctx) {
    auto load_exec = [&](Mistral5McuMode mode, std::uint32_t max_conc, bool enable_mtp,
                         std::int32_t mtp_drafts, DynKMode dyn_k) -> std::unique_ptr<Executor> {
        ResidencyOptions ropts{};
        ropts.devices = devices;
        ropts.max_seq_len = 128u;
        ropts.max_batch_rows = 64u;
        ropts.max_concurrent_requests = max_conc;
        ropts.enable_mtp = enable_mtp;
        ropts.mcu_mode = mode;
        auto rr = Residency::load(model_dir.string(), ropts);
        ctx.check(rr.ok(), tag + ": Residency::load");
        if (!rr.ok()) return nullptr;
        auto er = Executor::create(rr.release());
        ctx.check(er.ok(), tag + ": Executor::create");
        if (!er.ok()) return nullptr;
        auto ex = er.release();
        if (enable_mtp) {
            ex->configure_mtp(mtp_drafts, dyn_k);
        }
        return ex;
    };

    const std::vector<std::int32_t> prompt1{1, 11, 22, 33, 44, 55};
    constexpr std::uint32_t kGenTokens = 18u;
    const auto sc_greedy = make_greedy_sampling();
    const auto sc_gumbel = make_gumbel_minp_sampling(4242u);
    const auto sc_topp = make_top_p_sampling(1337u);

    {
        auto ex_ref = load_exec(Mistral5McuMode::Off, 1u, false, 0, DynKMode::Off);
        auto ex_mcu = load_exec(Mistral5McuMode::On, 1u, false, 0, DynKMode::Off);
        ctx.check(ex_ref != nullptr && ex_mcu != nullptr, tag + ": single-slot AR executors created");
        if (ex_ref && ex_mcu) {
            ctx.check(!ex_ref->mcu_v2_enabled(), tag + ": MCU=0 disabled");
            ctx.check(ex_mcu->mcu_v2_enabled(), tag + ": MCU=1 enabled");
            const auto st0 = ex_mcu->mcu_v2_stats();
            ctx.check(st0.shared_wgp, tag + ": shared_wgp=1");
            ctx.check(st0.vram_bytes_per_rank <= 16ull * 1024ull * 1024ull,
                      tag + ": VRAM <= 16 MiB/rank");

            const auto ref_g = run_single_slot_gen(*ex_ref, prompt1, kGenTokens, true, false, sc_greedy, ctx, tag + " ar1_ref");
            const auto mcu_g1 = run_single_slot_gen(*ex_mcu, prompt1, kGenTokens, true, false, sc_greedy, ctx, tag + " ar1_1step");
            const auto mcu_gb = run_single_slot_gen(*ex_mcu, prompt1, kGenTokens, true, true, sc_greedy, ctx, tag + " ar1_burst");
            ctx.check(ref_g == mcu_g1, tag + ": AR single-slot 1-step Greedy exact ID match");
            ctx.check(ref_g == mcu_gb, tag + ": AR single-slot burst Greedy exact ID match");

            const auto ref_gm = run_single_slot_gen(*ex_ref, prompt1, kGenTokens, true, false, sc_gumbel, ctx, tag + " ar1_gumbel_ref");
            const auto mcu_gm = run_single_slot_gen(*ex_mcu, prompt1, kGenTokens, true, true, sc_gumbel, ctx, tag + " ar1_gumbel_mcu");
            ctx.check(ref_gm == mcu_gm, tag + ": AR single-slot Gumbel Min-P exact ID match");

            const auto ref_tp = run_single_slot_gen(*ex_ref, prompt1, kGenTokens, true, false, sc_topp, ctx, tag + " ar1_topp_ref");
            const auto mcu_tp = run_single_slot_gen(*ex_mcu, prompt1, kGenTokens, true, true, sc_topp, ctx, tag + " ar1_topp_mcu");
            ctx.check(ref_tp == mcu_tp, tag + ": AR single-slot Top-P exact ID match");

            std::size_t free_before = 0u, total_mem = 0u, free_after = 0u;
            std::vector<std::size_t> free_by_device;
            for (int device : devices) {
                ctx.check(hipSetDevice(device) == hipSuccess, tag + ": setDevice");
                ctx.check(hipMemGetInfo(&free_before, &total_mem) == hipSuccess, tag + ": memGetInfo before");
                free_by_device.push_back(free_before);
            }
            for (int rep = 0; rep < 3; ++rep) {
                const auto rep_ids = run_single_slot_gen(*ex_mcu, prompt1, kGenTokens, true, true, sc_greedy, ctx, tag + " ar1_rep");
                ctx.check(rep_ids == ref_g, tag + ": AR steady-state repeat exact match");
            }
            for (std::size_t i = 0; i < devices.size(); ++i) {
                ctx.check(hipSetDevice(devices[i]) == hipSuccess, tag + ": setDevice after");
                ctx.check(hipMemGetInfo(&free_after, &total_mem) == hipSuccess, tag + ": memGetInfo after");
                ctx.check(free_after == free_by_device[i], tag + ": AR steady-state 0 B VRAM leak");
            }

            const auto st1 = ex_mcu->mcu_v2_stats();
            ctx.check(st1.epochs > 0u, tag + ": AR epochs > 0");
            ctx.check(st1.burst_steps > st1.epochs, tag + ": AR burst >1 step/epoch");
            ctx.check(st1.sampling_epochs > 0u, tag + ": AR sampling_epochs > 0");
            ctx.check(st1.kicks == 0u, tag + ": AR kicks == 0");
            ctx.check(st1.fallbacks == 0u, tag + ": AR fallbacks == 0");
            ctx.check(st1.active_variants <= 128u, tag + ": AR active_variants <= 128");
            ctx.check(ex_mcu->shutdown().ok(), tag + ": ex_mcu AR shutdown");
            ctx.check(ex_ref->shutdown().ok(), tag + ": ex_ref AR shutdown");
        }
    }

    {
        auto ex_ref = load_exec(Mistral5McuMode::Off, 1u, true, 3, DynKMode::Off);
        auto ex_mcu = load_exec(Mistral5McuMode::On, 1u, true, 3, DynKMode::Off);
        ctx.check(ex_ref != nullptr && ex_mcu != nullptr, tag + ": single-slot MTP executors created");
        if (ex_ref && ex_mcu) {
            const auto ref_m = run_single_slot_gen(*ex_ref, prompt1, kGenTokens, true, false, sc_greedy, ctx, tag + " mtp1_k3_ref");
            const auto ref_st = ex_ref->mtp_stats();
            const auto mcu_m1 = run_single_slot_gen(*ex_mcu, prompt1, kGenTokens, true, false, sc_greedy, ctx, tag + " mtp1_k3_1round");
            const auto mcu_mb = run_single_slot_gen(*ex_mcu, prompt1, kGenTokens, true, true, sc_greedy, ctx, tag + " mtp1_k3_burst");
            const auto mcu_st = ex_mcu->mtp_stats();
            ctx.check(ref_m == mcu_m1, tag + ": MTP single-slot K=3 1-round Greedy exact ID match");
            ctx.check(ref_m == mcu_mb, tag + ": MTP single-slot K=3 burst Greedy exact ID match");
            ctx.check(ref_st.rounds == mcu_st.rounds && ref_st.draft_tokens == mcu_st.draft_tokens &&
                      ref_st.accepted_tokens == mcu_st.accepted_tokens,
                      tag + ": MTP single-slot K=3 stats exact match");

            const auto ref_gm = run_single_slot_gen(*ex_ref, prompt1, kGenTokens, true, false, sc_gumbel, ctx, tag + " mtp1_gumbel_ref");
            const auto mcu_gm = run_single_slot_gen(*ex_mcu, prompt1, kGenTokens, true, true, sc_gumbel, ctx, tag + " mtp1_gumbel_mcu");
            ctx.check(ref_gm == mcu_gm, tag + ": MTP single-slot K=3 Gumbel Min-P exact ID match");

            ex_ref->configure_mtp(3, DynKMode::On);
            ex_mcu->configure_mtp(3, DynKMode::On);
            const auto ref_dk = run_single_slot_gen(*ex_ref, prompt1, kGenTokens, true, false, sc_greedy, ctx, tag + " mtp1_dynk_ref");
            const auto mcu_dk = run_single_slot_gen(*ex_mcu, prompt1, kGenTokens, true, true, sc_greedy, ctx, tag + " mtp1_dynk_mcu");
            ctx.check(ref_dk == mcu_dk, tag + ": MTP single-slot Dyn-K Greedy exact ID match");

            const auto stm = ex_mcu->mcu_v2_stats();
            ctx.check(stm.mtp_epochs > 0u, tag + ": MTP single-slot mtp_epochs > 0");
            ctx.check(stm.mtp_rounds >= stm.mtp_epochs, tag + ": MTP single-slot mtp_rounds >= mtp_epochs");
            ctx.check(stm.sampling_epochs > 0u, tag + ": MTP single-slot sampling_epochs > 0");
            ctx.check(stm.kicks == 0u, tag + ": MTP single-slot kicks == 0");
            ctx.check(stm.fallbacks == 0u, tag + ": MTP single-slot fallbacks == 0");
            ctx.check(stm.active_variants <= 128u, tag + ": MTP single-slot active_variants <= 128");
            ctx.check(ex_mcu->shutdown().ok(), tag + ": ex_mcu MTP1 shutdown");
            ctx.check(ex_ref->shutdown().ok(), tag + ": ex_ref MTP1 shutdown");
        }
    }

    const std::vector<std::vector<std::int32_t>> prompts4{
        {1, 10, 20, 30, 40},
        {1, 15, 25, 35, 45, 55, 65},
        {1, 5, 6, 7},
        {1, 90, 91, 92, 93, 94},
    };
    {
        auto ex_ref = load_exec(Mistral5McuMode::Off, 4u, false, 0, DynKMode::Off);
        auto ex_mcu = load_exec(Mistral5McuMode::On, 4u, false, 0, DynKMode::Off);
        ctx.check(ex_ref != nullptr && ex_mcu != nullptr, tag + ": batched AR executors created");
        if (ex_ref && ex_mcu) {
            const auto ref_b = run_batched_gen(*ex_ref, prompts4, kGenTokens, true, false, false, sc_greedy, ctx, tag + " arb4_ref");
            const auto mcu_b1 = run_batched_gen(*ex_mcu, prompts4, kGenTokens, true, false, false, sc_greedy, ctx, tag + " arb4_1step");
            const auto mcu_bb = run_batched_gen(*ex_mcu, prompts4, kGenTokens, true, true, false, sc_greedy, ctx, tag + " arb4_burst");
            ctx.check(ref_b == mcu_b1, tag + ": batched AR B=4 1-step Greedy exact ID match");
            ctx.check(ref_b == mcu_bb, tag + ": batched AR B=4 burst Greedy exact ID match");

            const auto ref_bgm = run_batched_gen(*ex_ref, prompts4, kGenTokens, true, false, false, sc_gumbel, ctx, tag + " arb4_gumbel_ref");
            const auto mcu_bgm = run_batched_gen(*ex_mcu, prompts4, kGenTokens, true, true, false, sc_gumbel, ctx, tag + " arb4_gumbel_mcu");
            ctx.check(ref_bgm == mcu_bgm, tag + ": batched AR B=4 Gumbel Min-P exact ID match");

            const std::vector<std::vector<std::int32_t>> one{prompts4.front()};
            const auto ref_small = run_batched_gen(*ex_ref, one, kGenTokens, true, false, false, sc_topp, ctx, tag + " top_p_ref");
            const auto small = run_batched_gen(*ex_mcu, one, kGenTokens, true, true, false, sc_topp, ctx, tag + " top_p_before");
            ctx.check(ref_small == small, tag + ": Top-P B=1 拡張前の ID 一致");
            const auto ref_btp = run_batched_gen(*ex_ref, prompts4, kGenTokens, true, false, false, sc_topp, ctx, tag + " arb4_topp_ref");
            const auto mcu_btp = run_batched_gen(*ex_mcu, prompts4, kGenTokens, true, true, false, sc_topp, ctx, tag + " arb4_topp_mcu");
            ctx.check(ref_btp == mcu_btp, tag + ": batched AR B=4 Top-P exact ID match");

            const auto before = ex_mcu->mcu_v2_stats();
            const auto again = run_batched_gen(*ex_mcu, one, kGenTokens, true, true, false, sc_topp, ctx, tag + " top_p_after");
            ctx.check(ref_small == again, tag + ": Top-P B=1→4→1 の ID 一致");
            const auto stb = ex_mcu->mcu_v2_stats();
            if (devices.size() == 2u) {
                ctx.check(stb.plan_builds > before.plan_builds, tag + ": 拡張後に以前の Top-P 計画を再構築する");
                auto* abort = ex_mcu->residency().abort_host;
                ctx.check(abort != nullptr, tag + ": TP=2 の中断フラグを確保する");
                if (abort != nullptr) {
                    std::atomic_ref(abort->flag).store(1u, std::memory_order_release);
                    ctx.check(!ex_mcu->reset().ok() && !ex_mcu->acquire_slot(5u, 3u).ok(),
                              tag + ": 中断後のリセットとスロット再利用を拒否する");
                }
            }
            ctx.check(stb.epochs > 0u, tag + ": batched AR epochs > 0");
            ctx.check(stb.burst_steps > stb.epochs, tag + ": batched AR burst >1 step/epoch");
            ctx.check(stb.kicks == 0u, tag + ": batched AR kicks == 0");
            ctx.check(stb.fallbacks == 0u, tag + ": batched AR fallbacks == 0");
            ctx.check(stb.active_variants <= 128u, tag + ": batched AR active_variants <= 128");
            ctx.check(ex_mcu->shutdown().ok(), tag + ": ex_mcu batched AR shutdown");
            ctx.check(ex_mcu->shutdown().ok(), tag + ": 二重終了を許容する");
            ctx.check(ex_ref->shutdown().ok(), tag + ": ex_ref batched AR shutdown");
        }
    }

    {
        auto ex_ref = load_exec(Mistral5McuMode::Off, 4u, true, 2, DynKMode::Off);
        auto ex_mcu = load_exec(Mistral5McuMode::On, 4u, true, 2, DynKMode::Off);
        ctx.check(ex_ref != nullptr && ex_mcu != nullptr, tag + ": batched MTP executors created");
        if (ex_ref && ex_mcu) {
            const auto ref_bm = run_batched_gen(*ex_ref, prompts4, kGenTokens, true, false, true, sc_greedy, ctx, tag + " mtpb4_ref");
            const auto mcu_bm1 = run_batched_gen(*ex_mcu, prompts4, kGenTokens, true, false, true, sc_greedy, ctx, tag + " mtpb4_1round");
            const auto mcu_bmb = run_batched_gen(*ex_mcu, prompts4, kGenTokens, true, true, true, sc_greedy, ctx, tag + " mtpb4_burst");
            ctx.check(ref_bm == mcu_bm1, tag + ": batched MTP B=4 K=2 1-round Greedy exact ID match");
            ctx.check(ref_bm == mcu_bmb, tag + ": batched MTP B=4 K=2 burst Greedy exact ID match");

            const auto ref_bmg = run_batched_gen(*ex_ref, prompts4, kGenTokens, true, false, true, sc_gumbel, ctx, tag + " mtpb4_gumbel_ref");
            const auto mcu_bmg = run_batched_gen(*ex_mcu, prompts4, kGenTokens, true, true, true, sc_gumbel, ctx, tag + " mtpb4_gumbel_mcu");
            ctx.check(ref_bmg == mcu_bmg, tag + ": batched MTP B=4 K=2 Gumbel Min-P exact ID match");

            ex_ref->configure_mtp(3, DynKMode::On);
            ex_mcu->configure_mtp(3, DynKMode::On);
            const std::vector<std::vector<std::int32_t>> prompts1{prompts4[0]};
            const auto ref_b1dk = run_batched_gen(*ex_ref, prompts1, kGenTokens, true, false, true, sc_greedy, ctx, tag + " mtpb1_dynk_ref");
            const auto mcu_b1dk = run_batched_gen(*ex_mcu, prompts1, kGenTokens, true, true, true, sc_greedy, ctx, tag + " mtpb1_dynk_mcu");
            ctx.check(ref_b1dk == mcu_b1dk, tag + ": batched MTP B=1 Dyn-K exact ID match");

            const auto stbm = ex_mcu->mcu_v2_stats();
            ctx.check(stbm.mtp_epochs > 0u, tag + ": batched MTP mtp_epochs > 0");
            ctx.check(stbm.mtp_rounds >= stbm.mtp_epochs, tag + ": batched MTP mtp_rounds >= mtp_epochs");
            ctx.check(stbm.kicks == 0u, tag + ": batched MTP kicks == 0");
            ctx.check(stbm.fallbacks == 0u, tag + ": batched MTP fallbacks == 0");
            ctx.check(stbm.active_variants <= 128u, tag + ": batched MTP active_variants <= 128");
            ctx.check(ex_mcu->shutdown().ok(), tag + ": ex_mcu batched MTP shutdown");
            ctx.check(ex_ref->shutdown().ok(), tag + ": ex_ref batched MTP shutdown");
        }
    }
}

void verify_eos_early_stop(
    const std::filesystem::path& eos_dir,
    const std::vector<int>& devices,
    shelf_test::TestContext& ctx) {
    auto load_exec = [&](Mistral5McuMode mode, bool enable_mtp) -> std::unique_ptr<Executor> {
        ResidencyOptions ropts{};
        ropts.devices = devices;
        ropts.max_seq_len = 64u;
        ropts.max_batch_rows = 32u;
        ropts.max_concurrent_requests = 1u;
        ropts.enable_mtp = enable_mtp;
        ropts.mcu_mode = mode;
        auto rr = Residency::load(eos_dir.string(), ropts);
        if (!rr.ok()) return nullptr;
        auto er = Executor::create(rr.release());
        if (!er.ok()) return nullptr;
        auto ex = er.release();
        if (enable_mtp) ex->configure_mtp(3, DynKMode::Off);
        return ex;
    };
    const std::vector<std::int32_t> prompt{1, 12, 13, 14};
    const auto sc = make_greedy_sampling();
    for (const bool enable_mtp : {false, true}) {
        auto ex_ref = load_exec(Mistral5McuMode::Off, enable_mtp);
        auto ex_mcu = load_exec(Mistral5McuMode::On, enable_mtp);
        ctx.check(ex_ref != nullptr && ex_mcu != nullptr, enable_mtp ? "eos_mtp: executors created" : "eos_ar: executors created");
        if (!ex_ref || !ex_mcu) continue;
        const auto ref_stop = run_single_slot_gen(*ex_ref, prompt, 12u, false, false, sc, ctx, enable_mtp ? "eos_mtp ref" : "eos_ar ref");
        const auto mcu_stop = run_single_slot_gen(*ex_mcu, prompt, 12u, false, true, sc, ctx, enable_mtp ? "eos_mtp mcu" : "eos_ar mcu");
        ctx.check(ref_stop == mcu_stop, enable_mtp ? "eos_mtp: burst stops on exact EOS token" : "eos_ar: burst stops on exact EOS token");
        ctx.check(ex_mcu->shutdown().ok(), "eos: mcu shutdown");
        ctx.check(ex_ref->shutdown().ok(), "eos: ref shutdown");
    }
}

}

int main(int argc, char** argv) {
    int min_gpus = 1;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--min-gpus") {
            min_gpus = std::atoi(argv[i + 1]);
        }
    }

    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count < min_gpus) {
        std::fprintf(stderr, "test_mistral5_mcu_v2_gpu: need %d GPUs, found %d\n", min_gpus, dev_count);
        return 77;
    }

    shelf_test::TestContext ctx{};
    const char* suite_name =
        min_gpus >= 2 ? "test_mistral5_mcu_v2_tp2_gpu" : "test_mistral5_mcu_v2_gpu";
    const auto base_tmp = std::filesystem::temp_directory_path() /
        ("shelf_m5_mcu_v2_test_" + std::to_string(static_cast<unsigned>(::getpid())));
    const auto dir_mxfp4 = base_tmp / "native_mxfp4";
    const auto dir_exl3 = base_tmp / "exl3_int8";
    const auto dir_eos = base_tmp / "eos_mxfp4";
    write_mini_native_mxfp4_model(dir_mxfp4, false);
    write_mini_exl3_model(dir_exl3);
    write_mini_native_mxfp4_model(dir_eos, true);

    std::vector<int> devs;
    if (min_gpus >= 2) {
        devs = {0, 1};
    } else {
        devs = {0};
    }

    verify_model_parity(dir_mxfp4, devs, min_gpus >= 2 ? "tp2_mxfp4" : "gpu1_mxfp4", ctx);
    verify_model_parity(dir_exl3, devs, min_gpus >= 2 ? "tp2_exl3" : "gpu1_exl3", ctx);
    verify_eos_early_stop(dir_eos, devs, ctx);

    std::error_code ec;
    std::filesystem::remove_all(base_tmp, ec);
    return ctx.finish(suite_name);
}
