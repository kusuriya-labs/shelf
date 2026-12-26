#include "support/test_harness.h"
#include "support/mistral5_gather_fixture.h"

#include <shelf/io/safetensors_writer.h>
#include <shelf/models/mistral5/backend.h>
#include <shelf/models/mistral5/state/checkpoint.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/state/graph.h>
#include <shelf/models/mistral5/kernels/dsa.h>
#include <shelf/models/mistral5/kernels/moe.h>
#include <shelf/models/mistral5/kernels/mtp.h>
#include <shelf/models/mistral5/kernels/ops.h>
#include <shelf/models/mistral5/reference_cpu.h>
#include <shelf/models/mistral5/state/slot_pool.h>
#include "apps/compute/mistral5_serve_request.h"
#include <shelf/models/model_classification.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/mxfp4/mxfp4.h>
#include <shelf/components/spec/spec_sampling_coupling.h>
#include <shelf/components/spec/speculative_budget.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;
using namespace shelf::mistral5;

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& tag) {
        auto pattern = (fs::temp_directory_path() / ("shelf_mistral5_test_" + tag + "_XXXXXX")).string();
        if (!mkdtemp(pattern.data())) std::abort();
        path = pattern;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string build_real_72l_params_json() {
    std::string sharing;
    const std::string pat =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    for (std::size_t i = 0u; i < pat.size(); ++i) {
        if (i > 0u) sharing.push_back(',');
        sharing += (pat[i] == '*') ? "full" : "off";
    }
    Json j = {
        {"dim", 3072},
        {"n_layers", 72},
        {"head_dim", 256},
        {"hidden_dim", 12288},
        {"n_heads", 16},
        {"n_kv_heads", 1},
        {"norm_eps", 1e-5},
        {"vocab_size", 262144},
        {"tied_embeddings", false},
        {"max_position_embeddings", 1048576},
        {"nope", "nope"},
        {"hybrid_layer_pattern", pat},
        {"layer_naming_convention", "megatron"},
        {"ffn_type", "squared_relu"},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"unemb_logits_in_fp32", true},
        {"dsa", {
            {"topk", 2048},
            {"n_heads", 4},
            {"head_dim", 128},
            {"rope_head_dim", 0},
            {"match_nope", true},
            {"ssmax_scaling", false},
            {"norm_eps", 1e-6},
            {"sharing", sharing},
            {"fp8_indexer", true},
            {"fp8_kv_cache", true},
        }},
        {"moe", {
            {"num_experts", 512},
            {"num_experts_per_tok", 10},
            {"routed_scale", 3.16},
            {"expert_hidden_dim", 4096},
            {"num_shared_experts", 1},
            {"expert_latent_dim", 768},
            {"expert_latent_rms_norm", true},
            {"shortcut_moe_pos1", true},
            {"experts_fake_quant", "mxfp4"},
            {"renorm_strategy", "NORMALIZED_SIGMOID"},
            {"use_load_balancing_bias", true},
            {"router_bias_space", "score"},
        }},
        {"gdp", {
            {"n_qk_heads", 24},
            {"n_v_heads", 24},
            {"qk_head_dim", 128},
            {"v_head_dim", 64},
            {"conv_kernel_size", 4},
            {"output_gate", "mamba2"},
            {"decay", {{"activation", "softplus"}, {"lower_bound", nullptr}}},
            {"num_householder", 3},
        }},
        {"residual", {
            {"wide_residual", {
                {"num_residuals", 3},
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
        {"mtp", {
            {"n_layers", 1},
            {"depth", 3},
            {"norm_strategy", "megatron"},
            {"is_moe", true},
            {"shortcut_moe", true},
            {"dsa", {
                {"topk", 2048},
                {"n_heads", 4},
                {"head_dim", 128},
                {"rope_head_dim", 0},
                {"match_nope", true},
                {"ssmax_scaling", false},
                {"norm_eps", 1e-6},
                {"sharing", nullptr},
                {"fp8_indexer", true},
                {"fp8_kv_cache", false},
            }},
        }},
    };
    return j.dump();
}

void write_synthetic_mini_checkpoint(
    const fs::path& dir,
    bool corrupt_qscale = false,
    bool include_mtp = false) {
    const std::string pat = "M-M*EMEM-";
    std::string sharing;
    for (std::size_t i = 0u; i < pat.size(); ++i) {
        if (i > 0u) sharing.push_back(',');
        sharing += (pat[i] == '*') ? "full" : "off";
    }
    const std::uint32_t D = 64u;
    const std::uint32_t HD = 64u;
    const std::uint32_t H = 8u;
    const std::uint32_t KVH = 1u;
    const std::uint32_t FD = 128u;
    const std::uint32_t V = 128u;
    const std::uint32_t S = 3u;
    const std::uint32_t E = 8u;
    const std::uint32_t TOPK_E = 4u;
    const std::uint32_t LD = 64u;
    const std::uint32_t FE = 128u;
    const std::uint32_t GDP_H = 8u;
    const std::uint32_t GDP_QKD = 32u;
    const std::uint32_t GDP_VD = 16u;
    const std::uint32_t NH = 3u;
    const std::uint32_t CK = 4u;
    const std::uint32_t DSA_H = 4u;
    const std::uint32_t DSA_D = 32u;

    Json params = {
        {"dim", D},
        {"n_layers", pat.size()},
        {"head_dim", HD},
        {"hidden_dim", FD},
        {"n_heads", H},
        {"n_kv_heads", KVH},
        {"norm_eps", 1e-5},
        {"vocab_size", V},
        {"tied_embeddings", false},
        {"max_position_embeddings", 512},
        {"nope", "nope"},
        {"hybrid_layer_pattern", pat},
        {"layer_naming_convention", "megatron"},
        {"ffn_type", "squared_relu"},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"unemb_logits_in_fp32", true},
        {"dsa", {
            {"topk", 3},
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
                {"topk", 3},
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

    std::mt19937 rng(12345u);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    struct PlannedTensor {
        std::string name;
        shelf::io::SType dtype;
        std::vector<std::size_t> shape;
        std::vector<std::uint8_t> bytes;
    };
    std::vector<PlannedTensor> planned;
    auto push_bf16 = [&](const std::string& name, std::vector<std::size_t> shape, float base = 0.0f, float scale = 1.0f) {
        std::size_t n = 1u;
        for (const auto d : shape) n *= d;
        PlannedTensor pt{name, shelf::io::SType::BF16, shape, std::vector<std::uint8_t>(n * 2u)};
        auto* p = reinterpret_cast<std::uint16_t*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) {
            p[i] = cpu_ref::f32_to_bf16_bits(base + nd(rng) * scale);
        }
        planned.push_back(std::move(pt));
    };
    auto push_f32 = [&](const std::string& name, std::vector<std::size_t> shape, float base = 0.0f, float scale = 1.0f) {
        std::size_t n = 1u;
        for (const auto d : shape) n *= d;
        PlannedTensor pt{name, shelf::io::SType::F32, shape, std::vector<std::uint8_t>(n * sizeof(float))};
        auto* p = reinterpret_cast<float*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) {
            p[i] = base + nd(rng) * scale;
        }
        planned.push_back(std::move(pt));
    };
    auto push_qscale = [&](const std::string& weight_name, std::uint32_t rows, std::uint32_t cols, bool bad = false) {
        const std::string qn = weight_name.substr(0u, weight_name.size() - 7u) + ".qscale_weight";
        const std::size_t n = static_cast<std::size_t>(rows) * (cols / 32u);
        PlannedTensor pt{qn, shelf::io::SType::F32, {rows, cols / 32u}, std::vector<std::uint8_t>(n * sizeof(float))};
        auto* p = reinterpret_cast<float*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) {
            p[i] = (bad && i == 0u) ? -1.0f : 0.000244140625f;
        }
        planned.push_back(std::move(pt));
    };
    auto push_wide = [&](const std::string& prefix) {
        push_f32(prefix + ".reader.read_logit", {S}, 0.0f, 1.0f);
        push_f32(prefix + ".writer.write_logit", {S}, -1.0f, 1.0f);
        push_f32(prefix + ".writer.discount.retention_logit", {S}, 2.0f, 1.0f);
    };
    auto push_mxfp4 = [&](const std::string& prefix, std::uint32_t rows, std::uint32_t cols) {
        std::vector<float> vals(static_cast<std::size_t>(rows) * cols);
        for (auto& v : vals) v = nd(rng) * 1.5f;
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
    push_bf16("norm.weight", {D}, 1.0f, 0.2f);
    push_bf16("output.weight", {V, D}, 0.0f, 1.0f);
    push_f32("wide_residual_readout.read_logit", {S}, 0.0f, 1.0f);

    auto cfg = read_config(dir.string()).value();
    bool corrupted_one = false;
    for (const auto& b : cfg.blocks) {
        const std::string p = "layers." + std::to_string(b.layer_index) + ".";
        if (b.mixer == MixerKind::Gdp) {
            push_bf16(p + "attention_norm.weight", {D}, 1.0f, 0.2f);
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
            push_f32(p + "attention.decay.A_log", {GDP_H}, -0.5f, 1.0f);
            push_f32(p + "attention.decay.dt_bias", {GDP_H}, -0.2f, 1.0f);
            push_bf16(p + "attention.o_norm.weight", {GDP_H * GDP_VD}, 1.0f, 0.2f);
        } else if (b.mixer == MixerKind::SparseMqa) {
            push_bf16(p + "attention_norm.weight", {D}, 1.0f, 0.2f);
            push_wide(p + "attention_connection");
            push_bf16(p + "attention.wq.weight", {H * HD, D});
            push_qscale(p + "attention.wq.weight", H * HD, D, corrupt_qscale && !corrupted_one);
            corrupted_one = true;
            push_bf16(p + "attention.wk.weight", {KVH * HD, D});
            push_qscale(p + "attention.wk.weight", KVH * HD, D);
            push_bf16(p + "attention.wv.weight", {KVH * HD, D});
            push_qscale(p + "attention.wv.weight", KVH * HD, D);
            push_bf16(p + "attention.wo.weight", {D, H * HD});
            push_qscale(p + "attention.wo.weight", D, H * HD);
            if (b.has_dsa_indexer) {
                const std::string ip = p + "attention.indexer.";
                push_bf16(ip + "q_input_norm.weight", {D}, 1.0f, 0.2f);
                push_bf16(ip + "q_input_norm.bias", {D}, 0.0f, 0.2f);
                push_bf16(ip + "wq_b.weight", {DSA_H * DSA_D, D});
                push_qscale(ip + "wq_b.weight", DSA_H * DSA_D, D);
                push_bf16(ip + "wk.weight", {DSA_D, D});
                push_bf16(ip + "k_norm.weight", {DSA_D}, 1.0f, 0.2f);
                push_bf16(ip + "k_norm.bias", {DSA_D}, 0.0f, 0.2f);
                push_bf16(ip + "weights_proj.weight", {DSA_H, D});
            }
        }
        if (b.ffn == FfnKind::Dense) {
            push_bf16(p + "ffn_norm.weight", {D}, 1.0f, 0.2f);
            push_wide(p + "ffn_connection");
            push_bf16(p + "ffn.ffn.w1.weight", {FD, D});
            push_qscale(p + "ffn.ffn.w1.weight", FD, D);
            push_bf16(p + "ffn.ffn.w2.weight", {D, FD});
            push_qscale(p + "ffn.ffn.w2.weight", D, FD);
        } else if (b.ffn == FfnKind::LatentShortcutMoE) {
            push_bf16(p + "ffn_norm.weight", {D}, 1.0f, 0.2f);
            push_wide(p + "ffn_connection");
            push_f32(p + "shortcut_moe_reader.read_logit", {S}, 0.0f, 1.0f);
            push_bf16(p + "shortcut_moe_pre_norm.weight", {D}, 1.0f, 0.2f);
            push_bf16(p + "gate.weight", {E, D});
            push_f32(p + "router_biases", {E}, 0.0f, 0.5f);
            push_bf16(p + "routed_expert_down_proj.weight", {LD, D});
            push_bf16(p + "routed_expert_norm.weight", {LD}, 1.0f, 0.2f);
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
        push_bf16("mtp_norm_e.weight", {D}, 1.0f, 0.2f);
        push_bf16("mtp_norm_h.weight", {D}, 1.0f, 0.2f);
        push_bf16("mtp_linear.weight", {D, 2u * D});
        push_qscale("mtp_linear.weight", D, 2u * D);
        push_bf16("mtp_norm.weight", {D}, 1.0f, 0.2f);
        const std::string mp = "mtp_layers.0.";
        push_bf16(mp + "attention_norm.weight", {D}, 1.0f, 0.2f);
        push_bf16(mp + "attention.wq.weight", {H * HD, D});
        push_qscale(mp + "attention.wq.weight", H * HD, D);
        push_bf16(mp + "attention.wk.weight", {KVH * HD, D});
        push_qscale(mp + "attention.wk.weight", KVH * HD, D);
        push_bf16(mp + "attention.wv.weight", {KVH * HD, D});
        push_qscale(mp + "attention.wv.weight", KVH * HD, D);
        push_bf16(mp + "attention.wo.weight", {D, H * HD});
        push_qscale(mp + "attention.wo.weight", D, H * HD);
        const std::string ip = mp + "attention.indexer.";
        push_bf16(ip + "q_input_norm.weight", {D}, 1.0f, 0.2f);
        push_bf16(ip + "q_input_norm.bias", {D}, 0.0f, 0.1f);
        push_bf16(ip + "wq_b.weight", {DSA_H * DSA_D, D});
        push_qscale(ip + "wq_b.weight", DSA_H * DSA_D, D);
        push_bf16(ip + "wk.weight", {DSA_D, D});
        push_bf16(ip + "k_norm.weight", {DSA_D}, 1.0f, 0.2f);
        push_bf16(ip + "k_norm.bias", {DSA_D}, 0.0f, 0.1f);
        push_bf16(ip + "weights_proj.weight", {DSA_H, D});
        push_bf16(mp + "ffn_norm.weight", {D}, 1.0f, 0.2f);
        push_bf16(mp + "shortcut_moe_pre_norm.weight", {D}, 1.0f, 0.2f);
        push_bf16(mp + "gate.weight", {E, D});
        push_f32(mp + "router_biases", {E}, 0.0f, 0.5f);
        push_bf16(mp + "routed_expert_down_proj.weight", {LD, D});
        push_bf16(mp + "routed_expert_norm.weight", {LD}, 1.0f, 0.2f);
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

    auto wr_res = shelf::io::SafetensorsWriter::create((dir / "consolidated.safetensors").string());
    if (!wr_res.ok()) {
        std::fprintf(stderr, "writer create failed: %s\n", wr_res.status().message().c_str());
        std::abort();
    }
    auto writer = wr_res.release();
    for (const auto& pt : planned) {
        const auto st = writer.plan_tensor(pt.name, pt.dtype, pt.shape);
        if (!st.ok()) {
            std::fprintf(stderr, "plan failed: %s\n", st.message().c_str());
            std::abort();
        }
    }
    const auto hdr = writer.write_header();
    if (!hdr.ok()) {
        std::fprintf(stderr, "header failed: %s\n", hdr.status().message().c_str());
        std::abort();
    }
    for (const auto& pt : planned) {
        const auto st = writer.write_tensor(pt.name, pt.bytes.data(), pt.bytes.size());
        if (!st.ok()) {
            std::fprintf(stderr, "write failed: %s\n", st.message().c_str());
            std::abort();
        }
    }
    const auto fin = writer.finish();
    if (!fin.ok()) {
        std::fprintf(stderr, "finish failed: %s\n", fin.status().message().c_str());
        std::abort();
    }
}

std::uint16_t f32_to_fp16_bits(float x) noexcept {
    const shelf::fp16_t h = shelf::f32_to_fp16(x);
    std::uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

struct Exl3SynthOptions {
    std::string lm_head_mode = "int8_w32"; // "int8_w32", "bf16", "exl3"
    bool heterogeneous_experts = false;
    bool config_json_only = false;
    bool bad_mul1 = false;
    bool row_blocks = false;
    bool shifted_offsets = false;
    bool bad_int8_scale = false;
    bool f16_norm_test = true;
    bool include_mtp = false;
};

void write_synthetic_mini_exl3_checkpoint(const fs::path& dir, const Exl3SynthOptions& opt = {}) {
    const std::string pat = "M-M*EM-";
    std::string sharing;
    for (std::size_t i = 0u; i < pat.size(); ++i) {
        if (i > 0u) sharing.push_back(',');
        sharing += (pat[i] == '*') ? "full" : "off";
    }
    const std::uint32_t D = 128u;
    const std::uint32_t HD = 128u;
    const std::uint32_t H = 4u;
    const std::uint32_t KVH = 1u;
    const std::uint32_t FD = 512u;
    const std::uint32_t V = 512u;
    const std::uint32_t S = 3u;
    const std::uint32_t E = 4u;
    const std::uint32_t TOPK_E = 2u;
    const std::uint32_t LD = 128u;
    const std::uint32_t FE = 512u;
    const std::uint32_t GDP_H = 8u;
    const std::uint32_t GDP_QKD = 64u;
    const std::uint32_t GDP_VD = 64u;
    const std::uint32_t NH = 3u;
    const std::uint32_t CK = 4u;
    const std::uint32_t DSA_H = 4u;
    const std::uint32_t DSA_D = 32u;

    Json params = {
        {"dim", D},
        {"n_layers", pat.size()},
        {"head_dim", HD},
        {"hidden_dim", FD},
        {"n_heads", H},
        {"n_kv_heads", KVH},
        {"norm_eps", 1e-5},
        {"vocab_size", V},
        {"tied_embeddings", false},
        {"max_position_embeddings", 512},
        {"nope", "nope"},
        {"hybrid_layer_pattern", pat},
        {"layer_naming_convention", "megatron"},
        {"ffn_type", "squared_relu"},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"unemb_logits_in_fp32", true},
        {"dsa", {
            {"topk", 3},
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
        {"converted", {{"PackMxfp4RoutedExperts", true}}},
    };
    if (opt.include_mtp) {
        params["mtp"] = {
            {"n_layers", 1},
            {"depth", 3},
            {"norm_strategy", "megatron"},
            {"is_moe", true},
            {"shortcut_moe", true},
            {"dsa", {
                {"topk", 3},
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

    if (!opt.config_json_only) {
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

    struct PlannedTensor {
        std::string name;
        shelf::io::SType dtype;
        std::vector<std::size_t> shape;
        std::vector<std::uint8_t> bytes;
    };
    std::vector<PlannedTensor> planned;
    Json storage = Json::object();

    auto push_bf16 = [&](const std::string& name, std::vector<std::size_t> shape, float base = 0.0f, float scale = 1.0f) {
        std::size_t n = 1u;
        for (const auto d : shape) n *= d;
        PlannedTensor pt{name, shelf::io::SType::BF16, shape, std::vector<std::uint8_t>(n * 2u)};
        auto* p = reinterpret_cast<std::uint16_t*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) p[i] = cpu_ref::f32_to_bf16_bits(base + nd(rng) * scale);
        planned.push_back(std::move(pt));
    };
    auto push_f16 = [&](const std::string& name, std::vector<std::size_t> shape, float base = 0.0f, float scale = 1.0f) {
        std::size_t n = 1u;
        for (const auto d : shape) n *= d;
        PlannedTensor pt{name, shelf::io::SType::F16, shape, std::vector<std::uint8_t>(n * 2u)};
        auto* p = reinterpret_cast<std::uint16_t*>(pt.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) p[i] = f32_to_fp16_bits(base + nd(rng) * scale);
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
    auto push_int8_w32 = [&](const std::string& prefix, std::uint32_t rows, std::uint32_t cols, bool bad_scale = false) {
        const std::uint32_t scols = cols / 32u;
        PlannedTensor pc{prefix + ".int8_w32", shelf::io::SType::I8, {rows, cols},
                         std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * cols)};
        PlannedTensor ps{prefix + ".int8_w32_scales", shelf::io::SType::F16, {rows, scols},
                         std::vector<std::uint8_t>(static_cast<std::size_t>(rows) * scols * 2u)};
        auto* cp = reinterpret_cast<std::int8_t*>(pc.bytes.data());
        auto* sp = reinterpret_cast<std::uint16_t*>(ps.bytes.data());
        for (std::uint32_t r = 0u; r < rows; ++r) {
            for (std::uint32_t g = 0u; g < scols; ++g) {
                const float sc = (bad_scale && r == 0u && g == 0u) ? -0.5f : 0.002f;
                sp[static_cast<std::size_t>(r) * scols + g] = f32_to_fp16_bits(sc);
                for (std::uint32_t j = 0u; j < 32u; ++j) {
                    const int v = static_cast<int>(rng() % 121u) - 60;
                    cp[static_cast<std::size_t>(r) * cols + g * 32u + j] = static_cast<std::int8_t>(v);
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
    bool emitted_bad_mul = false;
    auto push_exl3 = [&](const std::string& prefix, std::uint32_t out_n, std::uint32_t in_k, std::uint32_t rate_x2) {
        const std::uint32_t kt = in_k / 16u;
        const std::uint32_t nt = out_n / 16u;
        const std::uint32_t words = 8u * rate_x2;
        PlannedTensor pt{prefix + ".trellis", shelf::io::SType::I16, {kt, nt, words},
                         std::vector<std::uint8_t>(static_cast<std::size_t>(kt) * nt * words * 2u)};
        auto* tp = reinterpret_cast<std::uint16_t*>(pt.bytes.data());
        for (std::size_t i = 0u; i < static_cast<std::size_t>(kt) * nt * words; ++i) {
            tp[i] = static_cast<std::uint16_t>(rng() & 0xFFFFu);
        }
        PlannedTensor psuh{prefix + ".suh", shelf::io::SType::F16, {in_k},
                           std::vector<std::uint8_t>(static_cast<std::size_t>(in_k) * 2u)};
        auto* su = reinterpret_cast<std::uint16_t*>(psuh.bytes.data());
        for (std::uint32_t i = 0u; i < in_k; ++i) {
            su[i] = f32_to_fp16_bits((rng() & 1u) ? 1.0f : -1.0f);
        }
        PlannedTensor psvh{prefix + ".svh", shelf::io::SType::F16, {out_n},
                           std::vector<std::uint8_t>(static_cast<std::size_t>(out_n) * 2u)};
        auto* sv = reinterpret_cast<std::uint16_t*>(psvh.bytes.data());
        for (std::uint32_t i = 0u; i < out_n; ++i) {
            const float sign = (rng() & 1u) ? 1.0f : -1.0f;
            sv[i] = f32_to_fp16_bits(sign * 0.04f);
        }
        PlannedTensor pmul{prefix + ".mul1", shelf::io::SType::I32, {1u},
                           std::vector<std::uint8_t>(sizeof(std::uint32_t))};
        std::uint32_t mult = shelf::quantization::exl3::kExl3Mul24Multiplier;
        if (opt.bad_mul1 && !emitted_bad_mul) {
            mult = 0xDEADBEEFu;
            emitted_bad_mul = true;
        }
        std::memcpy(pmul.bytes.data(), &mult, sizeof(mult));

        if (opt.row_blocks && prefix == "output") {
            const std::size_t blocks = out_n / 128u;
            pt.shape = {pt.bytes.size() / 2u};
            planned.push_back({prefix + ".rowblk_rates", shelf::io::SType::U8, {blocks},
                               std::vector<std::uint8_t>(blocks, static_cast<std::uint8_t>(rate_x2))});
            PlannedTensor offs{prefix + ".rowblk_word_offs", shelf::io::SType::I64, {blocks + 1u},
                               std::vector<std::uint8_t>((blocks + 1u) * sizeof(std::int64_t))};
            for (std::size_t b = 0; b <= blocks; ++b) {
                const std::int64_t offset = 2u * in_k * rate_x2 * b + (opt.shifted_offsets ? 1u : 0u);
                std::memcpy(offs.bytes.data() + b * sizeof(offset), &offset, sizeof(offset));
            }
            planned.push_back(std::move(offs));
        }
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

    push_int8_w32("tok_embeddings", V, D, opt.bad_int8_scale);
    if (opt.f16_norm_test) {
        push_f16("norm.weight", {D}, 1.0f, 0.1f);
    } else {
        push_bf16("norm.weight", {D}, 1.0f, 0.1f);
    }
    push_f32("wide_residual_readout.read_logit", {S}, 0.0f, 1.0f);
    if (opt.lm_head_mode == "int8_w32") {
        push_int8_w32("output", V, D, false);
    } else if (opt.lm_head_mode == "exl3") {
        push_exl3("output", V, D, 12u);
    } else {
        push_bf16("output.weight", {V, D}, 0.0f, 1.0f);
    }

    auto cfg = read_config(dir.string()).value();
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
            push_f32(p + "attention.decay.A_log", {GDP_H}, -0.5f, 1.0f);
            push_f32(p + "attention.decay.dt_bias", {GDP_H}, -0.2f, 1.0f);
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
            push_f32(p + "router_biases", {E}, 0.0f, 0.5f);
            push_bf16(p + "routed_expert_down_proj.weight", {LD, D});
            push_bf16(p + "routed_expert_norm.weight", {LD}, 1.0f, 0.1f);
            push_bf16(p + "routed_expert_up_proj.weight", {D, LD});
            push_exl3(p + "shared_experts.w1", FE, D, 12u);
            push_exl3(p + "shared_experts.w2", D, FE, 12u);
            for (std::uint32_t e = 0u; e < E; ++e) {
                const std::string ep = p + "experts." + std::to_string(e) + ".";
                const std::uint32_t w1_r = (opt.heterogeneous_experts && (e % 2u == 1u)) ? 8u : 6u; // 3.0 (or 4.0)
                const std::uint32_t w2_r = (opt.heterogeneous_experts && (e % 2u == 1u)) ? 9u : 7u; // 3.5 (or 4.5)
                push_exl3(ep + "w1", FE, LD, w1_r);
                push_exl3(ep + "w2", LD, FE, w2_r);
            }
        }
    }

    if (opt.include_mtp) {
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
            const std::uint32_t w1_r = opt.heterogeneous_experts ? ((e % 2u == 0u) ? 6u : 7u) : 6u;
            const std::uint32_t w2_r = opt.heterogeneous_experts ? ((e % 2u == 0u) ? 7u : 6u) : 7u;
            push_exl3(ep + "w1", FE, LD, w1_r);
            push_exl3(ep + "w2", LD, FE, w2_r);
        }
    } else {
        // Include MTP tensors to verify they are cleanly skipped without triggering unexpected_tensors.
        push_exl3("mtp_linear", D, 2u * D, 12u);
        push_bf16("mtp_norm.weight", {D}, 1.0f, 0.1f);
    }

    Json qcfg = {
        {"quant_method", "exl3"},
        {"codebook", "mul1"},
        {"tensor_storage", storage},
    };
    {
        std::ofstream qf(dir / "quantization_config.json");
        qf << qcfg.dump(2);
    }

    // Write across 2 sharded model-*.safetensors + model.safetensors.index.json (exact quantizer layout).
    const std::size_t mid = planned.size() / 2u;
    const std::string s1 = "model-00001-of-00002.safetensors";
    const std::string s2 = "model-00002-of-00002.safetensors";
    Json weight_map = Json::object();
    auto write_shard = [&](const std::string& fname, std::size_t begin, std::size_t end) {
        auto wr_res = shelf::io::SafetensorsWriter::create((dir / fname).string());
        if (!wr_res.ok()) std::abort();
        auto writer = wr_res.release();
        for (std::size_t i = begin; i < end; ++i) {
            if (!writer.plan_tensor(planned[i].name, planned[i].dtype, planned[i].shape).ok()) std::abort();
            weight_map[planned[i].name] = fname;
        }
        if (!writer.write_header().ok()) std::abort();
        for (std::size_t i = begin; i < end; ++i) {
            if (!writer.write_tensor(planned[i].name, planned[i].bytes.data(), planned[i].bytes.size()).ok()) std::abort();
        }
        if (!writer.finish().ok()) std::abort();
    };
    write_shard(s1, 0u, mid);
    write_shard(s2, mid, planned.size());

    Json idx_json = {
        {"metadata", {{"total_size", 0}}},
        {"weight_map", weight_map},
    };
    {
        std::ofstream idxf(dir / "model.safetensors.index.json");
        idxf << idx_json.dump(2);
    }
}

}

int main(int argc, char** argv) {
    shelf_test::TestContext ctx;

    if (argc == 4 && std::string(argv[1]) == "--verify-reference") {
        const std::string model_dir = argv[2];
        const std::string ref_logits_path = argv[3];
        std::ifstream rf(ref_logits_path, std::ios::binary);
        ctx.check(rf.is_open(), "open reference logits binary");
        std::vector<float> ref_logits;
        if (rf.is_open()) {
            rf.seekg(0, std::ios::end);
            const std::size_t n = static_cast<std::size_t>(rf.tellg()) / sizeof(float);
            rf.seekg(0, std::ios::beg);
            ref_logits.resize(n);
            rf.read(reinterpret_cast<char*>(ref_logits.data()), static_cast<std::streamsize>(n * sizeof(float)));
        }
        std::vector<std::int32_t> tokens;
        {
            std::ifstream mf(fs::path(model_dir) / "reference_meta.json");
            Json meta = Json::parse(mf);
            tokens = meta.at("tokens").get<std::vector<std::int32_t>>();
        }
        for (const std::uint32_t tp : {1u, 2u, 4u}) {
            std::vector<RankCheckpoint> ranks;
            for (std::uint32_t r = 0u; r < tp; ++r) {
                LoadCheckpointOptions opts{};
                opts.tp_size = tp;
                opts.tp_rank = r;
                opts.build_native_mxfp4 = true;
                opts.validate_qscales = (r == 0u);
                auto ck = load_rank_checkpoint(model_dir, opts);
                ctx.check(ck.ok(), "load ref mini tp=" + std::to_string(tp));
                if (ck.ok()) {
                    ctx.check(ck.value().stats.unexpected_tensors == 0u,
                              "zero unexpected tensors tp=" + std::to_string(tp));
                    ranks.push_back(ck.release());
                }
            }
            if (ranks.size() == tp) {
                auto out = cpu_ref::forward_sharded_cpu(ranks, tokens);
                ctx.check(out.ok() && out.value().size() == ref_logits.size(), "forward ref mini");
                if (out.ok() && out.value().size() == ref_logits.size()) {
                    float max_diff = 0.0f;
                    for (std::size_t i = 0u; i < ref_logits.size(); ++i) {
                        max_diff = std::max(max_diff, std::fabs(out.value()[i] - ref_logits[i]));
                    }
                    const auto top_cpp = std::distance(
                        out.value().begin(), std::max_element(out.value().begin(), out.value().end()));
                    const auto top_py = std::distance(
                        ref_logits.begin(), std::max_element(ref_logits.begin(), ref_logits.end()));
                    std::printf(
                        "verify-reference tp=%u max_abs_diff=%.6f top_cpp=%td top_py=%td\n",
                        tp, max_diff, top_cpp, top_py);
                    ctx.check(max_diff < 5e-2f, "C++ vs PyTorch ref max_abs_diff < 5e-2 tp=" + std::to_string(tp));
                    ctx.check(top_cpp == top_py, "C++ vs PyTorch ref argmax match tp=" + std::to_string(tp));
                }
            }
        }
        return ctx.finish("test_mistral5_cpu --verify-reference");
    }

    if (argc == 4 && std::string(argv[1]) == "--verify-mtp-reference") {
        const std::string model_dir = argv[2];
        const std::string ref_meta_path = argv[3];
        std::ifstream mf(ref_meta_path);
        ctx.check(mf.is_open(), "open MTP reference meta json");
        Json meta = Json::parse(mf);
        const std::vector<std::int32_t> tokens = meta.at("tokens").get<std::vector<std::int32_t>>();
        const std::int32_t ref_first_tok = meta.at("first_token").get<std::int32_t>();
        const std::vector<std::int32_t> ref_mtp_toks = meta.at("mtp_tokens").get<std::vector<std::int32_t>>();
        const std::vector<std::string> ref_logit_files = meta.at("mtp_logit_files").get<std::vector<std::string>>();
        const bool sparse_dcp_only_for_tp_gt1 = meta.value("sparse_dcp_only_for_tp_gt1", false);
        std::vector<std::vector<float>> ref_mtp_logits(ref_logit_files.size());
        for (std::size_t d = 0u; d < ref_logit_files.size(); ++d) {
            std::ifstream rf(ref_logit_files[d], std::ios::binary);
            ctx.check(rf.is_open(), "open MTP depth ref logits " + std::to_string(d));
            if (rf.is_open()) {
                rf.seekg(0, std::ios::end);
                const std::size_t n = static_cast<std::size_t>(rf.tellg()) / sizeof(float);
                rf.seekg(0, std::ios::beg);
                ref_mtp_logits[d].resize(n);
                rf.read(reinterpret_cast<char*>(ref_mtp_logits[d].data()),
                        static_cast<std::streamsize>(n * sizeof(float)));
            }
        }

        for (const std::uint32_t tp : {1u, 2u, 4u}) {
            std::vector<RankCheckpoint> ranks;
            for (std::uint32_t r = 0u; r < tp; ++r) {
                LoadCheckpointOptions opts{};
                opts.tp_size = tp;
                opts.tp_rank = r;
                opts.build_native_mxfp4 = true;
                opts.load_mtp = true;
                opts.validate_qscales = (r == 0u);
                auto ck = load_rank_checkpoint(model_dir, opts);
                ctx.check(ck.ok(), "load MTP ref mini tp=" + std::to_string(tp));
                if (ck.ok()) {
                    ctx.check(ck.value().mtp.loaded && ck.value().stats.unexpected_tensors == 0u,
                              "MTP loaded cleanly with 0 unexpected tensors tp=" + std::to_string(tp));
                    ranks.push_back(ck.release());
                }
            }
            if (ranks.size() != tp) continue;
            std::vector<std::vector<float>> nodcp_depth_logits;
            for (const bool dcp : (tp > 1u ? std::vector<bool>{false, true} : std::vector<bool>{false})) {
                auto st = cpu_ref::make_sharded_cpu_state(ranks, 128u, false, dcp, 4u);
                auto tr = cpu_ref::step_target_sharded_cpu(ranks, st, tokens, false);
                ctx.check(tr.ok(), "MTP ref target prefill tp=" + std::to_string(tp));
                if (!tr.ok()) continue;
                const std::size_t vocab = ranks[0].config.vocab_size;
                const std::size_t D = ranks[0].config.dim;
                const float* last_tl = tr.value().all_logits.data() + (tokens.size() - 1u) * vocab;
                const std::int32_t cpp_first = static_cast<std::int32_t>(
                    std::distance(last_tl, std::max_element(last_tl, last_tl + vocab)));
                if (!sparse_dcp_only_for_tp_gt1 || tp == 1u) {
                    ctx.check(cpp_first == ref_first_tok,
                              "MTP ref target first token match tp=" + std::to_string(tp));
                }

                std::vector<std::int32_t> mtp_in_1(tokens.begin() + 1, tokens.end());
                mtp_in_1.push_back(cpp_first);
                auto m1 = cpu_ref::step_mtp_sharded_cpu(ranks, st, mtp_in_1, tr.value().final_hidden.data(), true);
                ctx.check(m1.ok(), "MTP ref depth 1 step");
                if (!m1.ok()) continue;
                std::vector<float> cur_h(
                    m1.value().hidden_out.begin() + static_cast<std::ptrdiff_t>((mtp_in_1.size() - 1u) * D),
                    m1.value().hidden_out.end());
                std::vector<std::vector<float>> cpp_depth_logits;
                cpp_depth_logits.push_back(m1.value().last_logits);
                std::int32_t cur_dtok = static_cast<std::int32_t>(std::distance(
                    m1.value().last_logits.begin(),
                    std::max_element(m1.value().last_logits.begin(), m1.value().last_logits.end())));

                for (std::size_t d = 1u; d < ref_mtp_toks.size(); ++d) {
                    const std::array<std::int32_t, 1u> din{cur_dtok};
                    auto md = cpu_ref::step_mtp_sharded_cpu(ranks, st, din, cur_h.data(), true);
                    ctx.check(md.ok(), "MTP ref depth " + std::to_string(d + 1u));
                    if (!md.ok()) break;
                    cpp_depth_logits.push_back(md.value().last_logits);
                    cur_h = md.value().hidden_out;
                    cur_dtok = static_cast<std::int32_t>(std::distance(
                        md.value().last_logits.begin(),
                        std::max_element(md.value().last_logits.begin(), md.value().last_logits.end())));
                }
                if (!dcp) {
                    nodcp_depth_logits = cpp_depth_logits;
                }
                for (std::size_t d = 0u; d < cpp_depth_logits.size() && d < ref_mtp_logits.size(); ++d) {
                    float max_diff = 0.0f;
                    for (std::size_t i = 0u; i < vocab; ++i) {
                        max_diff = std::max(max_diff, std::fabs(cpp_depth_logits[d][i] - ref_mtp_logits[d][i]));
                    }
                    const std::int32_t cpp_t = static_cast<std::int32_t>(std::distance(
                        cpp_depth_logits[d].begin(),
                        std::max_element(cpp_depth_logits[d].begin(), cpp_depth_logits[d].end())));
                    std::printf(
                        "verify-mtp-reference tp=%u dcp=%u depth=%zu max_abs_diff=%.6f cpp_tok=%d py_tok=%d\n",
                        tp, dcp ? 1u : 0u, d + 1u, max_diff, cpp_t, ref_mtp_toks[d]);
                    if (!sparse_dcp_only_for_tp_gt1 || tp == 1u) {
                        const float tol = (tp == 1u) ? 1e-3f : 8e-2f;
                        ctx.check(max_diff < tol && cpp_t == ref_mtp_toks[d],
                                  "MTP C++ vs PyTorch ref parity depth=" + std::to_string(d + 1u) +
                                      " tp=" + std::to_string(tp) + " dcp=" + std::to_string(dcp ? 1 : 0));
                    } else if (dcp && d < nodcp_depth_logits.size()) {
                        float dcp_diff = 0.0f;
                        for (std::size_t i = 0u; i < vocab; ++i) {
                            dcp_diff = std::max(dcp_diff, std::fabs(cpp_depth_logits[d][i] - nodcp_depth_logits[d][i]));
                        }
                        ctx.check(dcp_diff < 1e-4f,
                                  "MTP sparse DCP=0 vs DCP=1 parity depth=" + std::to_string(d + 1u) +
                                      " tp=" + std::to_string(tp) + " diff=" + std::to_string(dcp_diff));
                    }
                }
            }
        }
        return ctx.finish("test_mistral5_cpu --verify-mtp-reference");
    }

    if (argc == 2 && std::string(argv[1]) == "--print-vram-table") {
        auto cfg_res = parse_config_json(build_real_72l_params_json());
        if (!cfg_res.ok()) {
            std::fprintf(stderr, "parse failed: %s\n", cfg_res.status().message().c_str());
            return 1;
        }
        auto print_row = [](const char* label, const Mistral5Config& c, std::uint32_t tp, std::uint32_t seq, bool fp8_kv, DcpMode dcp = DcpMode::Auto, std::uint32_t conc = 1u, bool include_mtp = false) {
            auto plan = plan_tp_sharding(c, tp, 0u);
            if (!plan.ok()) return;
            const std::uint32_t batch = ResidencyOptions{}.max_batch_rows;
            const auto br = estimate_rank_vram_breakdown(
                c, plan.value(), seq, batch, false, dcp, conc, include_mtp, kDcpPageSize, Mxfp8Mode::Auto,
                KvCacheSpec{fp8_kv ? KvCachePolicy::Fp8 : KvCachePolicy::Bf16});
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            std::printf(
                "%-34s TP=%u dcp=%u mtp=%u c=%-2u seq=%-7u | w=%.2f (mtp_w=%.2f) kv+dsa=%.2f (%.3f KiB/t) gdp=%.2f+ring=%.2f ws=%.2f total=%.2f GiB (free32=%.2f)\n",
                label, tp, br.dcp_enabled ? 1u : 0u, include_mtp ? 1u : 0u, conc, seq,
                br.weight_bytes / kGiB, br.mtp_weight_bytes / kGiB,
                (br.kv_cache_bytes + br.dsa_indexer_bytes) / kGiB,
                br.kv_dsa_bytes_per_token_per_rank / 1024.0,
                br.gdp_state_bytes / kGiB, br.gdp_snapshot_ring_bytes / kGiB,
                br.workspace_bytes / kGiB,
                br.total_bytes / kGiB, 32.0 - (br.total_bytes / kGiB));
        };
        const Mistral5Config native_cfg = cfg_res.value();
        Mistral5Config exl3_325 = native_cfg;
        exl3_325.routed_expert_format = RoutedExpertFormat::Exl3Int8;
        exl3_325.exl3.detected = true;
        exl3_325.exl3.routed_w1_bpw = 3.0f;
        exl3_325.exl3.routed_w2_bpw = 3.5f;
        exl3_325.exl3.trunk_bpw = 6.0f;
        exl3_325.exl3.embed_format = MatrixStorageFormat::Int8W32;
        exl3_325.exl3.lm_head_format = MatrixStorageFormat::Int8W32;

        Mistral5Config exl3_325_bf16h = exl3_325;
        exl3_325_bf16h.exl3.lm_head_format = MatrixStorageFormat::Bf16;

        Mistral5Config exl3_300 = exl3_325;
        exl3_300.exl3.routed_w1_bpw = 3.0f;
        exl3_300.exl3.routed_w2_bpw = 3.0f;

        Mistral5Config exl3_350 = exl3_325;
        exl3_350.exl3.routed_w1_bpw = 3.5f;
        exl3_350.exl3.routed_w2_bpw = 3.5f;

        for (std::uint32_t tp : {2u, 4u}) {
            print_row("Native MXFP4+BF16", native_cfg, tp, 4096u, true);
            print_row("EXL3 3.25bpw (dcp=off)", exl3_325, tp, 262144u, true, DcpMode::Off, 1u);
            print_row("EXL3 3.25bpw (dcp=on)", exl3_325, tp, 262144u, true, DcpMode::On, 1u);
            print_row("EXL3 3.25bpw (dcp=off)", exl3_325, tp, 524288u, true, DcpMode::Off, 1u);
            print_row("EXL3 3.25bpw (dcp=on)", exl3_325, tp, 524288u, true, DcpMode::On, 1u);
            print_row("EXL3 3.25bpw (dcp=off)", exl3_325, tp, 1048576u, true, DcpMode::Off, 1u);
            print_row("EXL3 3.25bpw (dcp=on)", exl3_325, tp, 1048576u, true, DcpMode::On, 1u);
            print_row("EXL3 3.25bpw+MTP (dcp=on)", exl3_325, tp, 262144u, true, DcpMode::On, 1u, true);
            print_row("EXL3 3.25bpw+MTP (dcp=on)", exl3_325, tp, 524288u, true, DcpMode::On, 1u, true);
            print_row("EXL3 3.25bpw+MTP (dcp=on)", exl3_325, tp, 1048576u, true, DcpMode::On, 1u, true);
            if (tp == 4u) {
                print_row("EXL3 3.25bpw (dcp=on)", exl3_325, tp, 262144u, true, DcpMode::On, 32u);
                print_row("EXL3 3.25bpw+MTP (dcp=on)", exl3_325, tp, 262144u, true, DcpMode::On, 16u, true);
                print_row("EXL3 3.25bpw+MTP (dcp=on)", exl3_325, tp, 524288u, true, DcpMode::On, 8u, true);
                print_row("EXL3 3.25bpw+MTP (dcp=on)", exl3_325, tp, 1048576u, true, DcpMode::On, 4u, true);
                print_row("Native MXFP4+MTP (dcp=on)", native_cfg, tp, 1048576u, true, DcpMode::On, 4u, true);
                print_row("EXL3 3.25bpw (dcp=on)", exl3_325, tp, 524288u, true, DcpMode::On, 16u);
                print_row("EXL3 3.25bpw (dcp=on)", exl3_325, tp, 1048576u, true, DcpMode::On, 8u);
                print_row("Native MXFP4 (dcp=on)", native_cfg, tp, 1048576u, true, DcpMode::On, 4u);
            }
            print_row("EXL3 3.25bpw (bf16 head)", exl3_325_bf16h, tp, 4096u, true);
            print_row("EXL3 3.00bpw (int8 head)", exl3_300, tp, 4096u, true);
            print_row("EXL3 3.50bpw (int8 head)", exl3_350, tp, 4096u, true);
        }
        return 0;
    }

    {
        const Json params = Json::parse(build_real_72l_params_json());
        auto bad = params;
        bad["dim"] = 4294970368ull;
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject dimension truncation");
        bad.erase("dim");
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject missing dimension");
        bad = params;
        bad["moe"]["num_experts"] = 1025;
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject oversized router");
        bad = params;
        bad["moe"]["num_experts_per_tok"] = 257;
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject oversized route count");
        bad = params;
        bad["mtp"]["n_layers"] = 4294967295u;
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject oversized MTP layer count");
        bad = params;
        bad["dsa"]["topk"] = 2049;
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject invalid DSA top-k");
        bad = params;
        bad["head_dim"] = 257;
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject oversized attention head");
        bad = params;
        bad.erase("moe");
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject missing experts");
        auto disabled = params;
        disabled["dsa"]["enabled"] = false;
        disabled["mtp"]["enabled"] = false;
        auto disabled_cfg = parse_config_json(disabled.dump());
        ctx.check(disabled_cfg.ok() && !disabled_cfg.value().dsa.enabled &&
                      !disabled_cfg.value().mtp.enabled,
                  "explicit dsa and MTP enabled=false disables both features");
        auto default_cfg = parse_config_json(params.dump());
        ctx.check(default_cfg.ok() && default_cfg.value().dsa.enabled &&
                      default_cfg.value().mtp.enabled,
                  "omitted dsa and MTP enabled keys retain the enabled default");
        auto nested_disabled = params;
        nested_disabled["mtp"]["dsa"]["enabled"] = false;
        auto nested_cfg = parse_config_json(nested_disabled.dump());
        ctx.check(nested_cfg.ok() && !nested_cfg.value().mtp.dsa.enabled &&
                      nested_cfg.value().mtp.enabled,
                  "MTP DSA enabled=false is independent of the MTP block");
        auto cfg_res = parse_config_json(build_real_72l_params_json());
        ctx.check(cfg_res.ok(), "parse real 72-layer Mistral 5 params.json");
        if (cfg_res.ok()) {
            const auto& cfg = cfg_res.value();
            ctx.check(cfg.blocks.size() == 44u, "72 sublayers collapse to 44 physical blocks");
            ctx.check(cfg.num_gdp_layers == 32u, "32 GDP layers");
            ctx.check(cfg.num_attn_layers == 8u, "8 DSA MQA layers");
            ctx.check(cfg.num_dense_ffn_layers == 4u, "4 dense FFN layers");
            ctx.check(cfg.num_moe_layers == 28u, "28 Latent Shortcut MoE layers");
            std::uint32_t pure_gdp = 0u, gdp_moe = 0u, dsa_moe = 0u, pure_dense = 0u;
            for (const auto& b : cfg.blocks) {
                if (b.mixer == MixerKind::Gdp && b.ffn == FfnKind::None) ++pure_gdp;
                if (b.mixer == MixerKind::Gdp && b.ffn == FfnKind::LatentShortcutMoE) ++gdp_moe;
                if (b.mixer == MixerKind::SparseMqa && b.ffn == FfnKind::LatentShortcutMoE && b.has_dsa_indexer) ++dsa_moe;
                if (b.mixer == MixerKind::None && b.ffn == FfnKind::Dense) ++pure_dense;
            }
            ctx.check(pure_gdp == 12u && gdp_moe == 20u && dsa_moe == 8u && pure_dense == 4u,
                      "exact 12 pure-GDP, 20 GDP+MoE, 8 DSA+MoE, 4 dense counts");

            auto tp2 = plan_tp_sharding(cfg, 2u, 1u);
            ctx.check(tp2.ok() && tp2.value().local_attn_heads == 8u &&
                          tp2.value().replicate_kv && tp2.value().local_attn_kv_heads == 1u &&
                          tp2.value().local_gdp_v_heads == 12u &&
                          tp2.value().local_expert_hidden == 2048u &&
                          tp2.value().local_vocab_size == 131072u,
                      "TP=2 shard plan matches Mistral 5 95B geometry");

            auto tp4 = plan_tp_sharding(cfg, 4u, 3u);
            ctx.check(tp4.ok() && tp4.value().local_attn_heads == 4u &&
                          tp4.value().replicate_kv && tp4.value().local_gdp_v_heads == 6u &&
                          tp4.value().local_expert_hidden == 1024u &&
                          tp4.value().local_vocab_size == 65536u &&
                          tp4.value().vocab_offset == 196608u,
                      "TP=4 shard plan matches Mistral 5 95B geometry");

            auto bad_tp = plan_tp_sharding(cfg, 3u, 0u);
            ctx.check(!bad_tp.ok(), "rejects unsupported tp_size=3");

            if (tp2.ok() && tp4.ok()) {
                constexpr std::size_t kGiB = 1024ull * 1024ull * 1024ull;
                const auto tp1 = plan_tp_sharding(cfg, 1u, 0u);
                ctx.check(tp1.ok() && estimate_rank_vram_bytes(cfg, tp1.value(), 4096u, 64u, false) > 50u * kGiB,
                          "95B TP=1 requires more than one 32 GiB card");
                const std::size_t vram_tp2 = estimate_rank_vram_bytes(cfg, tp2.value(), 4096u, 64u, false);
                const std::size_t vram_tp4 = estimate_rank_vram_bytes(cfg, tp4.value(), 4096u, 64u, false);
                ctx.check(vram_tp2 > 28u * kGiB && vram_tp2 < 30u * kGiB,
                          "TP=2 auto arena fits comfortably on 32 GiB R9700");
                ctx.check(vram_tp4 > 15u * kGiB && vram_tp4 < 17u * kGiB,
                          "TP=4 auto arena fits comfortably on 32 GiB R9700");

                // Real 95B EXL3-INT8 3.25 bpw (w1=3.0 / w2=3.5 / trunk=6.0 / embed&head=int8_w32 / latent&dsa=bf16)
                Mistral5Config exl3_325 = cfg;
                exl3_325.routed_expert_format = RoutedExpertFormat::Exl3Int8;
                exl3_325.exl3.detected = true;
                exl3_325.exl3.routed_w1_bpw = 3.0f;
                exl3_325.exl3.routed_w2_bpw = 3.5f;
                exl3_325.exl3.trunk_bpw = 6.0f;
                exl3_325.exl3.latent_bf16 = true;
                exl3_325.exl3.dsa_wq_b_bf16 = true;
                exl3_325.exl3.embed_format = MatrixStorageFormat::Int8W32;
                exl3_325.exl3.lm_head_format = MatrixStorageFormat::Int8W32;

                const std::size_t exl3_tp2_4k = estimate_rank_vram_bytes(exl3_325, tp2.value(), 4096u, 64u, false);
                const std::size_t exl3_tp4_4k = estimate_rank_vram_bytes(exl3_325, tp4.value(), 4096u, 64u, false);
                const std::size_t exl3_tp2_1m = estimate_rank_vram_bytes(
                    exl3_325, tp2.value(), 1048576u, 1u, false, DcpMode::Auto, 1u, Mxfp8Mode::Auto,
                    KvCacheSpec{KvCachePolicy::Fp8});
                ctx.check(exl3_tp2_4k > 20u * kGiB && exl3_tp2_4k < 23u * kGiB,
                          "95B EXL3 3.25bpw TP=2 arena ~21-22 GiB/rank");
                ctx.check(exl3_tp4_4k > 10u * kGiB && exl3_tp4_4k < 13u * kGiB,
                          "95B EXL3 3.25bpw TP=4 arena ~11-12 GiB/rank");
                ctx.check(exl3_tp2_1m < 29u * kGiB,
                          "95B EXL3 3.25bpw TP=2 with 1M FP8 KV fits on 2x 32 GiB R9700");

                Mistral5Config exl3_300 = exl3_325;
                exl3_300.exl3.routed_w1_bpw = 3.0f;
                exl3_300.exl3.routed_w2_bpw = 3.0f;
                Mistral5Config exl3_350 = exl3_325;
                exl3_350.exl3.routed_w1_bpw = 3.5f;
                exl3_350.exl3.routed_w2_bpw = 3.5f;
                const std::size_t v300 = estimate_rank_vram_bytes(exl3_300, tp2.value(), 4096u, 64u, false);
                const std::size_t v350 = estimate_rank_vram_bytes(exl3_350, tp2.value(), 4096u, 64u, false);
                ctx.check(v300 < exl3_tp2_4k && exl3_tp2_4k < v350 && v350 < vram_tp2,
                          "VRAM strictly monotonic: EXL3 3.00 < 3.25 < 3.50 < Native MXFP4");
            }
        }
    }

    {
        float streams[3 * 4] = {1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6};
        float r_logit[3] = {0.0f, 0.0f, 0.0f};
        float w_norm[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float out[4] = {};
        cpu_ref::wide_residual_read_rms(streams, r_logit, w_norm, out, 1u, 4u, 3u, 1e-5f);
        const float expected_mix[4] = {3.0f, 4.5f, 6.0f, 7.5f};
        float sq = 0.0f;
        for (float v : expected_mix) sq += v * v;
        const float inv = 1.0f / std::sqrt(sq / 4.0f + 1e-5f);
        float max_diff = 0.0f;
        for (int i = 0; i < 4; ++i) {
            max_diff = std::max(max_diff, std::fabs(out[i] - expected_mix[i] * inv));
        }
        ctx.check(max_diff < 1e-2f, "Wide Residual read + RMSNorm analytic check");

        float upd[4] = {1.0f, -1.0f, 2.0f, -2.0f};
        float w_logit[3] = {0.0f, 0.0f, 0.0f};
        float ret_logit[3] = {0.0f, 0.0f, 0.0f};
        cpu_ref::wide_residual_write(streams, upd, nullptr, w_logit, ret_logit, 0.1f, 1u, 4u, 3u);
        ctx.check(std::fabs(streams[0] - (1.0f * 0.95f + 1.0f * 1.0f)) < 1e-5f,
                  "Wide Residual write retention=1-0.1*0.5=0.95 and write=2*0.5=1.0");
    }

    {
        float x[4] = {-5.0f, 0.0f, 2.0f, 100.0f};
        float y[4] = {};
        cpu_ref::clamped_squared_relu(x, y, 4u, 16.0f);
        ctx.check(y[0] == 0.0f && y[1] == 0.0f, "Clamped SqReLU zeros non-positive values");
        const float exp2 = std::pow(16.0f * std::tanh(2.0f / 16.0f), 2.0f);
        ctx.check(std::fabs(y[2] - exp2) < 0.05f, "Clamped SqReLU matches analytic value");
        ctx.check(std::fabs(y[3] - 256.0f) < 1.0f, "Clamped SqReLU saturates at scale^2=256");
    }

    {
        float logits[4] = {0.0f, 2.0f, -1.0f, 1.0f};
        float biases[4] = {0.9f, 0.0f, 0.0f, 0.0f};
        std::int32_t ids[2] = {};
        float ws[2] = {};
        cpu_ref::router_sigmoid_topk(logits, biases, ids, ws, 1u, 4u, 2u, 3.16f, RouterBiasSpace::Score);
        ctx.check(ids[0] == 0 && ids[1] == 1, "Score-space router bias promotes expert 0 over expert 1");
        ctx.check(std::fabs((ws[0] + ws[1]) - 3.16f) < 1e-4f, "Normalized sigmoid weights sum to routed_scale=3.16");

        std::int32_t ids_l[2] = {};
        float ws_l[2] = {};
        cpu_ref::router_sigmoid_topk(logits, biases, ids_l, ws_l, 1u, 4u, 2u, 3.16f, RouterBiasSpace::Logit);
        ctx.check(ids_l[0] == 1 && ids_l[1] == 3, "Logit-space router bias keeps expert 1, 3 ahead of 0");
    }

    {
        const std::uint32_t nh = 3u;
        const std::uint32_t qkd = 4u;
        const std::uint32_t vd = 2u;
        std::vector<float> q = {1.0f, 0.0f, 0.0f, 0.0f};
        std::vector<float> k = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
        };
        std::vector<float> v = {2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
        std::vector<float> log_dec = {-0.5f};
        std::vector<float> beta = {0.5f, 0.5f, 0.5f};
        std::vector<float> ssm(vd * qkd, 0.0f);
        std::vector<float> out(vd, 0.0f);
        cpu_ref::gdp_recurrence_step(q.data(), k.data(), v.data(), log_dec.data(), beta.data(),
                                     ssm.data(), out.data(), 1u, 1u, qkd, vd, nh);
        ctx.check(std::fabs(out[0] - 0.5f) < 0.02f && std::fabs(out[1] - 0.75f) < 0.02f,
                  "GDP n_h=3 orthogonal Householder updates yield exact readout");
    }

    {
        const std::uint32_t rows = 5u;
        const std::uint32_t nh = 2u;
        const std::uint32_t hd = 4u;
        std::vector<float> q(rows * nh * hd, 1.0f);
        std::vector<float> w(rows * nh, 1.0f);
        std::vector<float> kc(rows * hd, 0.0f);
        for (std::uint32_t t = 0u; t < rows; ++t) {
            for (std::uint32_t d = 0u; d < hd; ++d) {
                kc[t * hd + d] = static_cast<float>(t == 2u ? 10 : (t + 1u));
            }
        }
        std::vector<float> scores;
        std::vector<std::int32_t> topk_idx;
        std::vector<std::uint32_t> topk_cnt;
        cpu_ref::dsa_scores_and_topk(q.data(), w.data(), kc.data(), 0u, rows, nh, hd, 2u,
                                     scores, topk_idx, topk_cnt);
        ctx.check(topk_cnt[0] == 1u && topk_cnt[4] == 2u, "DSA causal top-k counts");
        ctx.check(topk_idx[4u * 2u + 0u] == 2 && topk_idx[4u * 2u + 1u] == 4,
                  "DSA top-2 selects highest scoring tokens (2, 4)");
    }

    {
        ctx.check(compute_dsa_score_rows(64u, 1048576u) == 16u,
                  "64 MiB DSA slice doubles the 1M-context row capacity");
        ctx.check(compute_dsa_score_rows(128u, 131072u) == 128u &&
                      compute_dsa_score_rows(128u, 262144u) == 64u &&
                      compute_dsa_score_rows(128u, 200000u) == 64u,
                  "DSA score slice honors the 64-row alignment and exact budget boundary");
        ctx.check(compute_dsa_score_rows(128u, 8192u) == 128u &&
                      compute_dsa_score_rows(128u, 0u) == 128u &&
                      compute_dsa_score_rows(1u, 16777217u) == 0u,
                  "DSA score slice preserves short inputs and rejects an unsupported stride");
        for (const std::uint32_t r : {1u, 32u, 64u, 128u}) {
            ctx.check(compute_dsa_score_rows(r, 8192u) == r &&
                          compute_dsa_score_rows(r, 131072u) == r &&
                          compute_dsa_score_rows(r, 1048576u) == std::min(r, 16u) &&
                          compute_dsa_score_rows(r, 262144u) == std::min(r, 64u),
                      "DSA 64 MiB boundary matrix C/R=" + std::to_string(r));
        }

        const std::uint32_t rows = 65u;
        const std::uint32_t stride = 257u;
        const std::uint32_t nh = 2u;
        const std::uint32_t hd = 8u;
        const std::uint32_t topk = 17u;
        std::vector<float> q(rows * nh * hd);
        std::vector<float> w(rows * nh);
        std::vector<float> k(stride * hd);
        for (std::uint32_t i = 0u; i < q.size(); ++i) {
            q[i] = static_cast<float>((i * 17u + 3u) % 29u) * 0.25f - 2.0f;
        }
        for (std::uint32_t i = 0u; i < w.size(); ++i) {
            w[i] = static_cast<float>((i * 11u) % 13u) * 0.125f;
        }
        for (std::uint32_t i = 0u; i < k.size(); ++i) {
            k[i] = static_cast<float>((i * 7u + 5u) % 31u) * 0.5f - 3.0f;
        }
        for (std::uint32_t d = 0u; d < hd; ++d) {
            k[33u * hd + d] = k[17u * hd + d];
            k[49u * hd + d] = k[17u * hd + d];
        }
        std::vector<float> ref_scores;
        std::vector<std::int32_t> ref_indices;
        std::vector<std::uint32_t> ref_counts;
        cpu_ref::dsa_scores_and_topk(q.data(), w.data(), k.data(), 0u, rows, nh, hd, topk,
                                     ref_scores, ref_indices, ref_counts);
        std::vector<std::int32_t> chunk_indices(rows * topk, -1);
        std::vector<std::uint32_t> chunk_counts(rows, 0u);
        bool scores_match = true;
        for (std::uint32_t r0 = 0u; r0 < rows; r0 += 7u) {
            const std::uint32_t count = std::min(7u, rows - r0);
            std::vector<float> scores;
            std::vector<std::int32_t> indices;
            std::vector<std::uint32_t> counts;
            cpu_ref::dsa_scores_and_topk(q.data() + static_cast<std::size_t>(r0) * nh * hd,
                                         w.data() + static_cast<std::size_t>(r0) * nh,
                                         k.data(), r0, count, nh, hd, topk, scores, indices, counts);
            for (std::uint32_t r = 0u; r < count; ++r) {
                chunk_counts[r0 + r] = counts[r];
                for (std::uint32_t m = 0u; m < topk; ++m) {
                    chunk_indices[(r0 + r) * topk + m] = indices[r * topk + m];
                }
                for (std::uint32_t j = 0u; j < r0 + r + 1u; ++j) {
                    const float a = ref_scores[(r0 + r) * rows + j];
                    const float b = scores[r * (r0 + count) + j];
                    if (a != b) scores_match = false;
                }
            }
        }
        ctx.check(chunk_counts == ref_counts && chunk_indices == ref_indices && scores_match,
                  "chunked DSA scoring and top-k exactly match the monolithic reference");
    }

    {
        TempDir td("mini_tp");
        write_synthetic_mini_checkpoint(td.path, false);

        auto probed = probe_config(td.path.string());
        ctx.check(probed.ok() && probed.value(), "probe_config detects synthetic Mistral 5 dir");

        auto cls = shelf::models::classify_model_dir(td.path.string());
        ctx.check(cls.ok() &&
                      cls.value().architecture == shelf::models::ModelArchitecture::Mistral5 &&
                      cls.value().checkpoint == shelf::models::CheckpointContract::Mistral5 &&
                      shelf::models::family_of(cls.value()) == shelf::models::ModelFamily::Mistral5,
                  "ModelWeightsFactory classifies synthetic Mistral 5 dir");

        auto load_ranks = [&](std::uint32_t tp_size) {
            std::vector<RankCheckpoint> ranks;
            for (std::uint32_t r = 0u; r < tp_size; ++r) {
                LoadCheckpointOptions opts{};
                opts.tp_size = tp_size;
                opts.tp_rank = r;
                opts.build_native_mxfp4 = true;
                opts.retain_canonical_mxfp4 = (tp_size == 1u && r == 0u);
                opts.validate_qscales = (r == 0u);
                auto ck = load_rank_checkpoint(td.path.string(), opts);
                ctx.check(ck.ok(), "load_rank_checkpoint tp=" + std::to_string(tp_size) +
                                       " rank=" + std::to_string(r));
                if (ck.ok()) ranks.push_back(ck.release());
            }
            return ranks;
        };

        auto r1 = load_ranks(1u);
        auto r2 = load_ranks(2u);
        auto r4 = load_ranks(4u);

        if (r1.size() == 1u && r2.size() == 2u && r4.size() == 4u) {
            ctx.check(r1[0].stats.unexpected_tensors == 0u, "Stage 1 native checkpoint has 0 unexpected tensors");
            ctx.check(r1[0].stats.qscale_tensors_validated > 0u, "validated qscale_weight tensors");
            ctx.check(r1[0].stats.mxfp4_expert_planes_loaded == 4u, "loaded 4 MXFP4 expert planes (2 MoE blocks x w1/w2)");

            bool native_matches_canonical = true;
            for (const auto& blk : r1[0].blocks) {
                if (blk.spec.ffn != FfnKind::LatentShortcutMoE) continue;
                const auto& w1 = blk.moe.routed.w1_mxfp4;
                const auto& nat = w1.native;
                const std::uint32_t N = static_cast<std::uint32_t>(nat.rows);
                const std::uint32_t K = static_cast<std::uint32_t>(nat.padded_k);
                const std::uint32_t kb_count = K / 32u;
                for (std::uint32_t e = 0u; e < w1.num_experts && native_matches_canonical; ++e) {
                    const std::uint8_t* cc = w1.canonical_codes.data() + static_cast<std::size_t>(e) * N * (K / 2u);
                    const std::uint8_t* cs = w1.canonical_scales.data() + static_cast<std::size_t>(e) * N * kb_count;
                    const std::uint8_t* nc = nat.codes.data() +
                        static_cast<std::uint64_t>(e) *
                            shelf::quantization::mxfp4::mxfp4_native_codes_batch_stride_bytes(N, K);
                    const std::uint8_t* ns = nat.scales.data() +
                        static_cast<std::uint64_t>(e) *
                            shelf::quantization::mxfp4::mxfp4_native_scale_batch_stride_bytes(N, K);
                    for (std::uint32_t n = 0u; n < N && native_matches_canonical; ++n) {
                        const std::uint32_t nt = n >> 4u;
                        const std::uint32_t ol = n & 15u;
                        for (std::uint32_t kb = 0u; kb < kb_count && native_matches_canonical; ++kb) {
                            if (cs[static_cast<std::size_t>(n) * kb_count + kb] !=
                                ns[static_cast<std::size_t>(n) * nat.scale_row_stride_bytes + kb]) {
                                native_matches_canonical = false;
                                break;
                            }
                            const std::size_t blk_off =
                                (static_cast<std::size_t>(nt) * kb_count + kb) * 256u + ol * 16u;
                            for (std::uint32_t b = 0u; b < 16u; ++b) {
                                const std::uint8_t nbyte = nc[blk_off + b];
                                const std::uint32_t k0 = kb * 32u + b;
                                const std::uint32_t k1 = kb * 32u + 16u + b;
                                const std::uint8_t c0 = (cc[static_cast<std::size_t>(n) * (K / 2u) + (k0 >> 1u)] >>
                                                         ((k0 & 1u) * 4u)) & 0xfu;
                                const std::uint8_t c1 = (cc[static_cast<std::size_t>(n) * (K / 2u) + (k1 >> 1u)] >>
                                                         ((k1 & 1u) * 4u)) & 0xfu;
                                if ((nbyte & 0xfu) != c0 || (nbyte >> 4u) != c1) {
                                    native_matches_canonical = false;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            ctx.check(native_matches_canonical, "native preshuffled MXFP4 matches canonical layout bit-for-bit");

            const std::vector<std::int32_t> tokens = {1, 5, 12, 7, 23, 3};
            auto l1 = cpu_ref::forward_sharded_cpu(r1, tokens);
            auto l2 = cpu_ref::forward_sharded_cpu(r2, tokens);
            auto l4 = cpu_ref::forward_sharded_cpu(r4, tokens);
            ctx.check(l1.ok() && l2.ok() && l4.ok(), "TP=1/2/4 CPU forward succeeded");
            if (l1.ok() && l2.ok() && l4.ok()) {
                float diff12 = 0.0f;
                float diff14 = 0.0f;
                for (std::size_t i = 0u; i < l1.value().size(); ++i) {
                    ctx.check(std::isfinite(l1.value()[i]), "finite logit");
                    diff12 = std::max(diff12, std::fabs(l1.value()[i] - l2.value()[i]));
                    diff14 = std::max(diff14, std::fabs(l1.value()[i] - l4.value()[i]));
                }
                const auto top1 = std::distance(
                    l1.value().begin(), std::max_element(l1.value().begin(), l1.value().end()));
                const auto top2 = std::distance(
                    l2.value().begin(), std::max_element(l2.value().begin(), l2.value().end()));
                const auto top4 = std::distance(
                    l4.value().begin(), std::max_element(l4.value().begin(), l4.value().end()));
                ctx.check(diff12 < 5e-2f, "TP=1 vs TP=2 max_abs_diff < 5e-2");
                ctx.check(diff14 < 5e-2f, "TP=1 vs TP=4 max_abs_diff < 5e-2");
                ctx.check(top1 == top2 && top1 == top4, "TP=1/2/4 greedy argmax identical");
            }
        }
    }

    {
        TempDir td_bad("mini_bad_qscale");
        write_synthetic_mini_checkpoint(td_bad.path, true);
        LoadCheckpointOptions opts{};
        opts.validate_qscales = true;
        auto ck = load_rank_checkpoint(td_bad.path.string(), opts);
        ctx.check(!ck.ok(), "rejects negative qscale_weight during validation");
    }

    {
        const std::vector<float> logits = {0.1f, 5.0f, 4.9f, -10.0f};
        shelf::scheduling::SamplingConfig sc{};
        sc.temperature = 0.0f;
        sc.seed = 42u;
        auto greedy = sample_logits_cpu(logits, sc, 0u);
        ctx.check(greedy.ok() && greedy.value() == 1, "greedy sampling picks argmax");
        const std::array<std::int32_t, 2> generated{1, 1};
        const std::array<std::int32_t, 2> draft{1, 2};
        SamplingContext history{generated};
        auto row = logits;
        ctx.check(history.apply(row, 1.0f, draft).ok() && row[1] == 4.0f && row[2] == logits[2] - 1.0f,
                  "presence is counted once across committed and tentative tokens");
        row = logits;
        ctx.check(history.apply(row, -1.0f).ok() && row[1] == 6.0f && row[2] == logits[2],
                  "discarded draft does not enter subsequent presence history");
        sc.presence_penalty = 1.0f;
        const auto adjusted = sample_logits_cpu(logits, sc, 1, history);
        ctx.check(adjusted.ok() && adjusted.value() == 2, "presence changes greedy argmax");
        const std::array<std::uint32_t, 1> mask{1u << 3};
        const std::array<std::uint32_t, 1> empty{};
        const auto constrained = sample_logits_cpu(logits, sc, 1, {generated, mask});
        ctx.check(constrained.ok() && constrained.value() == 3 &&
                  !sample_logits_cpu(logits, sc, 1, {generated, empty}).ok(), "grammar restricts greedy sampling");
        sc.temperature = 0.75f;
        sc.top_p = 0.9f;
        sc.top_k = 2;
        auto ref = logits;
        ref[1] -= 1.0f;
        for (std::uint64_t i = 0; i < 32; ++i) {
            const auto actual = sample_logits_cpu(logits, sc, i, history);
            std::int32_t expected = -1;
            auto base = sc;
            base.presence_penalty = 0.0f;
            ctx.check(shelf::runtime::sample_gumbel_coupled_host(
                          ref.data(), ref.size(), base, i, expected).ok() && actual.ok() && actual.value() == expected,
                      "presence precedes filtering and Gumbel coupling");
        }
        sc = {};
        sc.seed = 42u;
        const float inf = std::numeric_limits<float>::infinity();
        for (float bad : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
            const std::array<float, 2> invalid{bad, -inf};
            ctx.check(!sample_logits_cpu(invalid, sc, 0u).ok(), "invalid row rejected");
        }

        sc.temperature = 1.0f;
        sc.top_p = 1.0f;
        sc.min_p = 0.5f;
        bool only_top2 = true;
        for (int i = 0; i < 64; ++i) {
            auto tok = sample_logits_cpu(logits, sc, i);
            if (!tok.ok() || (tok.value() != 1 && tok.value() != 2)) only_top2 = false;
        }
        ctx.check(only_top2, "min_p filters out low-probability tokens");
    }

    // Stage 2c: EXL3-INT8 dequant + Hadamard linear parity across arbitrary bit rates (2.0..8.0 + half-bits)
    {
        std::mt19937 rng(98765u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        const std::uint32_t M = 3u, N = 256u, K = 256u;
        std::vector<float> x(M * K);
        for (auto& v : x) v = nd(rng);

        for (const std::uint32_t rate_x2 : {4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u, 16u}) {
            const std::uint32_t kt = K / 16u, nt = N / 16u, words = 8u * rate_x2;
            HostMatrix mat{};
            mat.rows = N;
            mat.cols = K;
            mat.dtype = shelf::io::SType::I16;
            mat.format = MatrixStorageFormat::Exl3Int8;
            mat.exl3_ka = rate_x2 / 2u;
            mat.exl3_half = (rate_x2 & 1u) != 0u;
            mat.exl3_padded_rows = N;
            mat.exl3_padded_cols = K;
            mat.exl3_trellis.resize(static_cast<std::size_t>(nt) * kt * words);
            for (auto& w : mat.exl3_trellis) w = static_cast<std::uint16_t>(rng() & 0xFFFFu);
            mat.exl3_suh.resize(K);
            for (auto& s : mat.exl3_suh) s = f32_to_fp16_bits((rng() & 1u) ? 1.0f : -1.0f);
            mat.exl3_svh.resize(N);
            for (auto& s : mat.exl3_svh) s = f32_to_fp16_bits(((rng() & 1u) ? 1.0f : -1.0f) * 0.05f);

            std::vector<float> w_dense;
            ctx.check(cpu_ref::dequantize_exl3_matrix_cpu(mat, w_dense),
                      "dequantize_exl3_matrix_cpu rate_x2=" + std::to_string(rate_x2));
            std::vector<float> y_direct(M * N, 0.0f);
            ctx.check(cpu_ref::exl3_linear_cpu(mat, x.data(), y_direct.data(), M, false),
                      "exl3_linear_cpu rate_x2=" + std::to_string(rate_x2));

            float max_diff = 0.0f;
            for (std::uint32_t r = 0u; r < M; ++r) {
                for (std::uint32_t o = 0u; o < N; ++o) {
                    float ref = 0.0f;
                    for (std::uint32_t c = 0u; c < K; ++c) {
                        ref += x[r * K + c] * w_dense[o * K + c];
                    }
                    max_diff = std::max(max_diff, std::fabs(ref - y_direct[r * N + o]));
                }
            }
            ctx.check(max_diff < 1e-4f,
                      "EXL3 Hadamard linear vs dense dequant max_diff < 1e-4 rate_x2=" + std::to_string(rate_x2));
        }
    }

    // Stage 2c: Full synthetic mini Mistral 5 EXL3-INT8 (w1=3.0/w2=3.5/trunk=6.0/embed&head=int8_w32) TP=1/2/4 parity
    for (const std::string& head_mode : {std::string("int8_w32"), std::string("bf16"), std::string("exl3")}) {
        TempDir td("mini_exl3_" + head_mode);
        Exl3SynthOptions sopt{};
        sopt.lm_head_mode = head_mode;
        sopt.config_json_only = (head_mode == "bf16");
        sopt.heterogeneous_experts = (head_mode == "exl3");
        write_synthetic_mini_exl3_checkpoint(td.path, sopt);

        auto probed = probe_config(td.path.string());
        ctx.check(probed.ok() && probed.value(), "probe_config detects EXL3 Mistral 5 dir (" + head_mode + ")");
        auto cls = shelf::models::classify_model_dir(td.path.string());
        ctx.check(cls.ok() && cls.value().architecture == shelf::models::ModelArchitecture::Mistral5,
                  "classify_model_dir detects EXL3 Mistral 5 (" + head_mode + ")");

        auto cfg_res = read_config(td.path.string());
        ctx.check(cfg_res.ok() && cfg_res.value().exl3.detected &&
                      cfg_res.value().routed_expert_format == RoutedExpertFormat::Exl3Int8,
                  "read_config auto-detects EXL3-INT8 format (" + head_mode + ")");
        if (cfg_res.ok() && !sopt.heterogeneous_experts) {
            ctx.check(std::fabs(cfg_res.value().exl3.routed_w1_bpw - 3.0f) < 1e-4f &&
                          std::fabs(cfg_res.value().exl3.routed_w2_bpw - 3.5f) < 1e-4f &&
                          std::fabs(cfg_res.value().exl3.trunk_bpw - 6.0f) < 1e-4f,
                      "read_config parses dynamic w1=3.0 / w2=3.5 / trunk=6.0 (" + head_mode + ")");
        }

        auto load_exl3_ranks = [&](std::uint32_t tp_size) {
            std::vector<RankCheckpoint> ranks;
            for (std::uint32_t r = 0u; r < tp_size; ++r) {
                LoadCheckpointOptions opts{};
                opts.tp_size = tp_size;
                opts.tp_rank = r;
                auto ck = load_rank_checkpoint(td.path.string(), opts);
                ctx.check(ck.ok(), "load EXL3 checkpoint (" + head_mode + ") tp=" +
                                       std::to_string(tp_size) + " rank=" + std::to_string(r));
                if (ck.ok()) {
                    ctx.check(ck.value().stats.unexpected_tensors == 0u,
                              "0 unexpected tensors (" + head_mode + ") tp=" + std::to_string(tp_size));
                    ctx.check(ck.value().stats.skipped_non_stage1_tensors == 5u,
                              "skipped 5 MTP tensors cleanly (" + head_mode + ")");
                    ranks.push_back(ck.release());
                }
            }
            return ranks;
        };

        auto r1 = load_exl3_ranks(1u);
        auto r2 = load_exl3_ranks(2u);
        auto r4 = load_exl3_ranks(4u);

        if (r1.size() == 1u && r2.size() == 2u && r4.size() == 4u) {
            ctx.check(r1[0].stats.exl3_expert_planes_loaded == 2u, "loaded 2 EXL3 expert planes (1 MoE block x w1/w2)");
            ctx.check(r1[0].stats.exl3_linear_matrices_loaded >= 25u, "loaded all EXL3 trunk linear matrices");
            const std::uint64_t expected_i8 = (head_mode == "int8_w32") ? 2u : 1u;
            ctx.check(r1[0].stats.int8_w32_matrices_loaded == expected_i8,
                      "expected int8_w32 matrix count (" + head_mode + ")");

            // Verify exact TP slice weight identity on EXL3 trunk and routed experts!
            for (std::size_t bi = 0u; bi < r1[0].blocks.size(); ++bi) {
                if (r1[0].blocks[bi].spec.ffn == FfnKind::Dense) {
                    std::vector<float> full_w1, s0_w1, s1_w1;
                    ctx.check(cpu_ref::dequantize_exl3_matrix_cpu(r1[0].blocks[bi].dense_ffn.w1, full_w1),
                              "dequant full dense w1");
                    ctx.check(cpu_ref::dequantize_exl3_matrix_cpu(r2[0].blocks[bi].dense_ffn.w1, s0_w1),
                              "dequant TP2 r0 dense w1");
                    ctx.check(cpu_ref::dequantize_exl3_matrix_cpu(r2[1].blocks[bi].dense_ffn.w1, s1_w1),
                              "dequant TP2 r1 dense w1");
                    float max_d = 0.0f;
                    for (std::size_t i = 0u; i < s0_w1.size(); ++i) {
                        max_d = std::max(max_d, std::fabs(full_w1[i] - s0_w1[i]));
                        max_d = std::max(max_d, std::fabs(full_w1[s0_w1.size() + i] - s1_w1[i]));
                    }
                    ctx.check(max_d < 1e-6f, "EXL3 column-sharded dense w1 bit-exact with unsharded");
                }
                if (r1[0].blocks[bi].spec.ffn == FfnKind::LatentShortcutMoE) {
                    std::vector<float> full_w2, s0_w2, s1_w2;
                    ctx.check(cpu_ref::dequantize_exl3_expert_matrix_cpu(r1[0].blocks[bi].moe.routed.w2_exl3, 1u, full_w2),
                              "dequant full routed w2 (3.5bpw or 4.5bpw)");
                    ctx.check(cpu_ref::dequantize_exl3_expert_matrix_cpu(r2[0].blocks[bi].moe.routed.w2_exl3, 1u, s0_w2),
                              "dequant TP2 r0 routed w2");
                    ctx.check(cpu_ref::dequantize_exl3_expert_matrix_cpu(r2[1].blocks[bi].moe.routed.w2_exl3, 1u, s1_w2),
                              "dequant TP2 r1 routed w2");
                    const std::uint32_t ld = r1[0].config.moe.expert_latent_dim;
                    const std::uint32_t fe_full = r1[0].config.moe.expert_hidden_dim;
                    const std::uint32_t fe_half = fe_full / 2u;
                    float max_d = 0.0f;
                    for (std::uint32_t row = 0u; row < ld; ++row) {
                        for (std::uint32_t c = 0u; c < fe_half; ++c) {
                            max_d = std::max(max_d, std::fabs(full_w2[row * fe_full + c] - s0_w2[row * fe_half + c]));
                            max_d = std::max(max_d, std::fabs(full_w2[row * fe_full + fe_half + c] - s1_w2[row * fe_half + c]));
                        }
                    }
                    ctx.check(max_d < 1e-6f, "EXL3 row-sharded routed w2 (half-bit) bit-exact with unsharded");
                }
            }

            const std::vector<std::int32_t> tokens = {1, 17, 42, 9, 100, 3};
            auto l1 = cpu_ref::forward_sharded_cpu(r1, tokens);
            auto l2 = cpu_ref::forward_sharded_cpu(r2, tokens);
            auto l4 = cpu_ref::forward_sharded_cpu(r4, tokens);
            ctx.check(l1.ok() && l2.ok() && l4.ok(), "EXL3 TP=1/2/4 CPU forward succeeded (" + head_mode + ")");
            if (l1.ok() && l2.ok() && l4.ok()) {
                float diff12 = 0.0f;
                float diff14 = 0.0f;
                bool all_fin = true;
                for (std::size_t i = 0u; i < l1.value().size(); ++i) {
                    if (!std::isfinite(l1.value()[i])) all_fin = false;
                    diff12 = std::max(diff12, std::fabs(l1.value()[i] - l2.value()[i]));
                    diff14 = std::max(diff14, std::fabs(l1.value()[i] - l4.value()[i]));
                }
                const auto top1 = std::distance(l1.value().begin(), std::max_element(l1.value().begin(), l1.value().end()));
                const auto top2 = std::distance(l2.value().begin(), std::max_element(l2.value().begin(), l2.value().end()));
                const auto top4 = std::distance(l4.value().begin(), std::max_element(l4.value().begin(), l4.value().end()));
                ctx.check(all_fin, "all EXL3 logits finite (" + head_mode + ")");
                ctx.check(diff12 < 5e-2f, "EXL3 TP=1 vs TP=2 max_abs_diff < 5e-2 (" + head_mode + ")");
                ctx.check(diff14 < 5e-2f, "EXL3 TP=1 vs TP=4 max_abs_diff < 5e-2 (" + head_mode + ")");
                ctx.check(top1 == top2 && top1 == top4, "EXL3 TP=1/2/4 greedy argmax identical (" + head_mode + ")");
            }
        }
    }

    // Stage 2c: Error rejection checks (bad mul1 multiplier, negative int8_w32 scale)
    {
        for (const bool shifted : {false, true}) {
            TempDir td("mini_row_blocks");
            Exl3SynthOptions opt{};
            opt.lm_head_mode = "exl3";
            opt.row_blocks = true;
            opt.shifted_offsets = shifted;
            write_synthetic_mini_exl3_checkpoint(td.path, opt);
            LoadCheckpointOptions load{};
            load.tp_size = 4u;
            load.tp_rank = 3u;
            const auto ck = load_rank_checkpoint(td.path.string(), load);
            ctx.check(ck.ok() == !shifted, shifted ? "reject shifted row offsets" : "load last row block shard");
        }
    }
    {
        TempDir td_mul("mini_exl3_bad_mul1");
        Exl3SynthOptions sopt{};
        sopt.bad_mul1 = true;
        write_synthetic_mini_exl3_checkpoint(td_mul.path, sopt);
        auto ck = load_rank_checkpoint(td_mul.path.string(), {});
        ctx.check(!ck.ok(), "rejects EXL3 tensor with wrong mul1 codebook multiplier");
    }
    {
        TempDir td_i8("mini_exl3_bad_i8scale");
        Exl3SynthOptions sopt{};
        sopt.bad_int8_scale = true;
        write_synthetic_mini_exl3_checkpoint(td_i8.path, sopt);
        auto ck = load_rank_checkpoint(td_i8.path.string(), {});
        ctx.check(!ck.ok(), "rejects negative int8_w32 scale");
    }

    // ==================================================================
    // Stage 3a CPU-First Verification Suite:
    //   S3-F DCP 4x KV+DSA Page Sharding + Distributed Top-2048 + LSE Merge
    //   S3-A1 Fused WideResidual Write + Dual Read + RMSNorm
    //   S3-B GDP 3-step Expanded Chunked WY/UT Prefill vs Sequential Decode
    //   S3-F Real 95B 3.25bpw 4x R9700 256Ki/512Ki/1Mi & High-Concurrency VRAM
    // =========================================================================

    // 1. S3-F DCP mode parsing & page-ownership bijection invariants
    {
        ctx.check(dcp_local_max_seq_len(UINT32_MAX, 4u, 128u) == 1073741824u,
                  "DCP page rounding preserves large capacities");
        auto m_auto = parse_dcp_mode("auto");
        auto m_on = parse_dcp_mode("on");
        auto m_off = parse_dcp_mode("off");
        auto m_bad = parse_dcp_mode("invalid");
        ctx.check(m_auto.ok() && m_auto.value() == DcpMode::Auto &&
                      m_on.ok() && m_on.value() == DcpMode::On &&
                      m_off.ok() && m_off.value() == DcpMode::Off && !m_bad.ok(),
                  "S3-F parse_dcp_mode accepts auto/on/off and rejects invalid");
        ctx.check(!resolve_dcp_enabled(DcpMode::Auto, 1u) &&
                      resolve_dcp_enabled(DcpMode::Auto, 2u) &&
                      resolve_dcp_enabled(DcpMode::Auto, 4u) &&
                      !resolve_dcp_enabled(DcpMode::Off, 4u),
                  "S3-F resolve_dcp_enabled auto-enables on TP>=2 and respects off");

        for (const std::uint32_t world : {1u, 2u, 4u}) {
            for (const std::uint32_t psz : {4u, 16u}) {
                bool bijective = true;
                for (std::uint32_t gpos = 0u; gpos < 200u; ++gpos) {
                    const std::uint32_t owner = dcp_page_owner(gpos, world, psz);
                    const std::uint32_t lslot = dcp_local_slot(gpos, world, psz);
                    const std::uint32_t rt = dcp_global_pos(lslot, owner, world, psz);
                    if (owner >= world || rt != gpos) bijective = false;
                }
                ctx.check(bijective, "S3-F page mapping bijection world=" + std::to_string(world) +
                                         " page=" + std::to_string(psz));

                bool valid_sum_ok = true;
                for (std::uint32_t glen = 0u; glen <= 200u; ++glen) {
                    std::uint32_t sum = 0u;
                    for (std::uint32_t r = 0u; r < world; ++r) {
                        const std::uint32_t lcnt = dcp_local_valid_len(glen, r, world, psz);
                        sum += lcnt;
                        if (lcnt > 0u) {
                            const std::uint32_t last_g = dcp_global_pos(lcnt - 1u, r, world, psz);
                            const std::uint32_t next_g = dcp_global_pos(lcnt, r, world, psz);
                            if (last_g >= glen || next_g < glen) valid_sum_ok = false;
                        } else if (glen > 0u) {
                            if (dcp_global_pos(0u, r, world, psz) < glen) valid_sum_ok = false;
                        }
                    }
                    if (sum != glen) valid_sum_ok = false;
                }
                ctx.check(valid_sum_ok, "S3-F dcp_local_valid_len exact partition world=" +
                                            std::to_string(world) + " page=" + std::to_string(psz));
            }
        }
    }

    // 2. S3-A1 Fused WideResidual Write + Dual Read + RMSNorm bit-exact parity vs unfused V1
    {
        std::mt19937 rng(314159u);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        const std::uint32_t rows = 5u;
        const std::uint32_t dim = 128u;
        const std::uint32_t S = 3u;
        const float eps = 1e-5f;
        const float max_forget = 0.1f;

        std::vector<float> r_unfused(rows * S * dim);
        std::vector<float> upd(rows * dim), extra(rows * dim);
        std::vector<float> w_logit(S), ret_logit(S), r1_logit(S), r2_logit(S);
        std::vector<float> n1(dim), n2(dim);
        for (auto& v : r_unfused) v = nd(rng);
        for (auto& v : upd) v = cpu_ref::bf16_roundtrip(nd(rng));
        for (auto& v : extra) v = cpu_ref::bf16_roundtrip(nd(rng));
        for (auto& v : w_logit) v = nd(rng);
        for (auto& v : ret_logit) v = 2.0f + nd(rng);
        for (auto& v : r1_logit) v = nd(rng);
        for (auto& v : r2_logit) v = nd(rng);
        for (auto& v : n1) v = cpu_ref::bf16_roundtrip(1.0f + 0.1f * nd(rng));
        for (auto& v : n2) v = cpu_ref::bf16_roundtrip(1.0f + 0.1f * nd(rng));

        std::vector<float> r_fused = r_unfused;
        std::vector<float> out1_ref(rows * dim), out2_ref(rows * dim);
        std::vector<float> out1_fused(rows * dim), out2_fused(rows * dim);

        cpu_ref::wide_residual_write(r_unfused.data(), upd.data(), extra.data(),
                                     w_logit.data(), ret_logit.data(), max_forget, rows, dim, S);
        cpu_ref::wide_residual_read_rms(r_unfused.data(), r1_logit.data(), n1.data(),
                                        out1_ref.data(), rows, dim, S, eps);
        cpu_ref::wide_residual_read_rms(r_unfused.data(), r2_logit.data(), n2.data(),
                                        out2_ref.data(), rows, dim, S, eps);

        cpu_ref::wide_residual_write_fused_read_rms(
            r_fused.data(), upd.data(), extra.data(), w_logit.data(), ret_logit.data(), max_forget,
            r1_logit.data(), n1.data(), out1_fused.data(),
            r2_logit.data(), n2.data(), out2_fused.data(),
            rows, dim, S, eps);

        float diff_r = 0.0f, diff_o1 = 0.0f, diff_o2 = 0.0f;
        for (std::size_t i = 0u; i < r_unfused.size(); ++i) {
            diff_r = std::max(diff_r, std::fabs(r_unfused[i] - r_fused[i]));
        }
        for (std::size_t i = 0u; i < out1_ref.size(); ++i) {
            diff_o1 = std::max(diff_o1, std::fabs(out1_ref[i] - out1_fused[i]));
            diff_o2 = std::max(diff_o2, std::fabs(out2_ref[i] - out2_fused[i]));
        }
        ctx.check(diff_r == 0.0f && diff_o1 == 0.0f && diff_o2 == 0.0f,
                  "S3-A1 Fused WR+DualRead+RMSNorm matches unfused V1 bit-for-bit");
    }

    {
        std::mt19937 rng(271828u);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        std::uniform_real_distribution<float> ud_dec(-6.0f, -0.01f);
        std::uniform_real_distribution<float> ud_beta(0.05f, 0.95f);

        for (const std::uint32_t T : {1u, 15u, 16u, 33u, 64u, 97u}) {
            const std::uint32_t H = 2u;
            const std::uint32_t DK = 128u;
            const std::uint32_t DV = T == 33u ? 137u : 64u;
            const std::uint32_t NH = 3u;
            std::vector<float> q(T * H * DK), k(T * H * NH * DK), v(T * H * NH * DV);
            std::vector<float> log_dec(T * H), beta(T * H * NH);
            for (auto& x : q) x = cpu_ref::bf16_roundtrip(nd(rng));
            for (auto& x : k) x = cpu_ref::bf16_roundtrip(nd(rng));
            for (auto& x : v) x = cpu_ref::bf16_roundtrip(nd(rng));
            for (auto& x : log_dec) x = ud_dec(rng);
            if (T > 7u) log_dec[7u * H] = -25.0f;
            if (T > 33u) log_dec[33u * H + 1u] = -40.0f;
            if (T == 33u) log_dec[H] = -std::numeric_limits<float>::infinity();
            for (auto& x : beta) x = ud_beta(rng);

            std::vector<float> ssm_seq(H * DV * DK, 0.0f);
            for (auto& s : ssm_seq) s = nd(rng) * 0.2f; // Non-zero initial state!
            std::vector<float> ssm_wy = ssm_seq;
            std::vector<float> out_seq(T * H * DV, 0.0f);
            std::vector<float> out_wy(T * H * DV, 0.0f);

            cpu_ref::gdp_recurrence_step(
                q.data(), k.data(), v.data(), log_dec.data(), beta.data(),
                ssm_seq.data(), out_seq.data(), T, H, DK, DV, NH);
            cpu_ref::gdp_prefill_wy_chunked_cpu(
                q.data(), k.data(), v.data(), log_dec.data(), beta.data(),
                ssm_wy.data(), out_wy.data(), T, H, DK, DV, NH, 16u);

            float max_out_diff = 0.0f;
            float max_ssm_diff = 0.0f;
            bool all_finite = true;
            for (std::size_t i = 0u; i < out_seq.size(); ++i) {
                if (!std::isfinite(out_wy[i])) all_finite = false;
                max_out_diff = std::max(max_out_diff, std::fabs(out_seq[i] - out_wy[i]));
            }
            for (std::size_t i = 0u; i < ssm_seq.size(); ++i) {
                if (!std::isfinite(ssm_wy[i])) all_finite = false;
                max_ssm_diff = std::max(max_ssm_diff, std::fabs(ssm_seq[i] - ssm_wy[i]));
            }
            ctx.check(all_finite && max_out_diff < 1e-3f && max_ssm_diff < 1e-4f,
                      "S3-B GDP WY Prefill vs Sequential Decode parity T=" + std::to_string(T) +
                          " (out_diff=" + std::to_string(max_out_diff) +
                          " ssm_diff=" + std::to_string(max_ssm_diff) + ")");
        }
    }

    // 4. S3-F Standalone Distributed DSA Top-K (ctx > topk, with ties) + 16Q Online-Softmax LSE Merge
    {
        std::mt19937 rng(777123u);
        std::normal_distribution<float> nd(0.0f, 0.4f);
        const std::uint32_t seq_len = 160u;
        const std::uint32_t topk = 24u;
        const std::uint32_t dsa_h = 4u;
        const std::uint32_t dsa_d = 32u;
        const std::uint32_t q_heads = 16u;
        const std::uint32_t hd = 64u;
        const std::uint32_t dcp_world = 4u;
        const std::uint32_t page_size = 16u;

        std::vector<float> dq(seq_len * dsa_h * dsa_d), dw(seq_len * dsa_h), dk(seq_len * dsa_d);
        std::vector<float> q_attn(seq_len * q_heads * hd), k_attn(seq_len * hd), v_attn(seq_len * hd);
        for (auto& x : dq) x = cpu_ref::bf16_roundtrip(nd(rng));
        for (auto& x : dw) x = cpu_ref::bf16_roundtrip(0.5f + nd(rng));
        for (auto& x : dk) x = cpu_ref::bf16_roundtrip(nd(rng));
        // Duplicate exact keys across pages on different ranks to test deterministic tie-breaking!
        for (std::uint32_t d = 0u; d < dsa_d; ++d) {
            dk[17u * dsa_d + d] = dk[1u * dsa_d + d];
            dk[33u * dsa_d + d] = dk[1u * dsa_d + d];
            dk[49u * dsa_d + d] = dk[1u * dsa_d + d];
        }
        for (auto& x : q_attn) x = cpu_ref::bf16_roundtrip(nd(rng));
        for (auto& x : k_attn) x = cpu_ref::bf16_roundtrip(nd(rng));
        for (auto& x : v_attn) x = cpu_ref::bf16_roundtrip(nd(rng));

        // Replicated (dcp=0) DSA Top-K
        std::vector<float> ref_scores;
        std::vector<std::int32_t> ref_topk;
        std::vector<std::uint32_t> ref_cnt;
        cpu_ref::dsa_scores_and_topk(dq.data(), dw.data(), dk.data(), 0u, seq_len, dsa_h, dsa_d, topk,
                                     ref_scores, ref_topk, ref_cnt);

        // Page-sharded (dcp=1, 4 ranks) DSA K + KV caches
        const std::uint32_t lcap = dcp_local_max_seq_len(seq_len, dcp_world, page_size);
        std::vector<std::vector<float>> rank_dk(dcp_world, std::vector<float>(lcap * dsa_d, 0.0f));
        std::vector<std::vector<float>> rank_k(dcp_world, std::vector<float>(lcap * hd, 0.0f));
        std::vector<std::vector<float>> rank_v(dcp_world, std::vector<float>(lcap * hd, 0.0f));
        for (std::uint32_t t = 0u; t < seq_len; ++t) {
            const std::uint32_t owner = dcp_page_owner(t, dcp_world, page_size);
            const std::uint32_t lslot = dcp_local_slot(t, dcp_world, page_size);
            std::memcpy(rank_dk[owner].data() + lslot * dsa_d, dk.data() + t * dsa_d, dsa_d * sizeof(float));
            std::memcpy(rank_k[owner].data() + lslot * hd, k_attn.data() + t * hd, hd * sizeof(float));
            std::memcpy(rank_v[owner].data() + lslot * hd, v_attn.data() + t * hd, hd * sizeof(float));
        }

        std::vector<std::vector<std::int32_t>> owned_slots;
        std::vector<std::vector<std::uint32_t>> owned_cnts;
        std::vector<std::int32_t> dcp_global_topk;
        std::vector<std::uint32_t> dcp_global_cnt;
        cpu_ref::dsa_dcp_distributed_topk_cpu(
            dq.data(), dw.data(), rank_dk, 0u, seq_len, dsa_h, dsa_d, topk,
            dcp_world, page_size, owned_slots, owned_cnts, &dcp_global_topk, &dcp_global_cnt);

        bool exact_topk_match = (ref_cnt == dcp_global_cnt) && (ref_topk == dcp_global_topk);
        ctx.check(exact_topk_match, "S3-F Distributed DCP Top-K matches Replicated Global Top-K identically (with ties)");

        // Compare 16Q Attention: Replicated (dcp=0) vs Partial + Online-Softmax LSE Merge (dcp=1)
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> attn_ref_f32(seq_len * q_heads * hd, 0.0f);
        std::vector<float> attn_ref_bf16(seq_len * q_heads * hd, 0.0f);
        for (std::uint32_t t = 0u; t < seq_len; ++t) {
            const std::uint32_t cnt = ref_cnt[t];
            for (std::uint32_t qh = 0u; qh < q_heads; ++qh) {
                const float* qp = q_attn.data() + (t * q_heads + qh) * hd;
                std::vector<float> lg(cnt);
                float ml = -std::numeric_limits<float>::infinity();
                for (std::uint32_t m = 0u; m < cnt; ++m) {
                    const std::uint32_t pos = static_cast<std::uint32_t>(ref_topk[t * topk + m]);
                    float dot = 0.0f;
                    for (std::uint32_t d = 0u; d < hd; ++d) dot += qp[d] * k_attn[pos * hd + d];
                    lg[m] = dot * scale;
                    ml = std::max(ml, lg[m]);
                }
                float se = 0.0f;
                for (std::uint32_t m = 0u; m < cnt; ++m) { lg[m] = std::exp(lg[m] - ml); se += lg[m]; }
                float* op_f = attn_ref_f32.data() + (t * q_heads + qh) * hd;
                float* op_b = attn_ref_bf16.data() + (t * q_heads + qh) * hd;
                for (std::uint32_t m = 0u; m < cnt; ++m) {
                    const float p = lg[m] / se;
                    const std::uint32_t pos = static_cast<std::uint32_t>(ref_topk[t * topk + m]);
                    for (std::uint32_t d = 0u; d < hd; ++d) op_f[d] += p * v_attn[pos * hd + d];
                }
                for (std::uint32_t d = 0u; d < hd; ++d) op_b[d] = cpu_ref::bf16_roundtrip(op_f[d]);
            }
        }

        std::vector<std::vector<float>> partial_o(dcp_world, std::vector<float>(seq_len * q_heads * hd, 0.0f));
        std::vector<std::vector<float>> partial_lse(
            dcp_world, std::vector<float>(seq_len * q_heads, -std::numeric_limits<float>::infinity()));
        for (std::uint32_t r = 0u; r < dcp_world; ++r) {
            for (std::uint32_t t = 0u; t < seq_len; ++t) {
                const std::uint32_t cnt = owned_cnts[r][t];
                if (cnt == 0u) continue;
                for (std::uint32_t qh = 0u; qh < q_heads; ++qh) {
                    const float* qp = q_attn.data() + (t * q_heads + qh) * hd;
                    std::vector<float> lg(cnt);
                    float ml = -std::numeric_limits<float>::infinity();
                    for (std::uint32_t m = 0u; m < cnt; ++m) {
                        const std::uint32_t ls = static_cast<std::uint32_t>(owned_slots[r][t * topk + m]);
                        float dot = 0.0f;
                        for (std::uint32_t d = 0u; d < hd; ++d) dot += qp[d] * rank_k[r][ls * hd + d];
                        lg[m] = dot * scale;
                        ml = std::max(ml, lg[m]);
                    }
                    float se = 0.0f;
                    for (std::uint32_t m = 0u; m < cnt; ++m) { lg[m] = std::exp(lg[m] - ml); se += lg[m]; }
                    float* op = partial_o[r].data() + (t * q_heads + qh) * hd;
                    for (std::uint32_t m = 0u; m < cnt; ++m) {
                        const float p = lg[m] / se;
                        const std::uint32_t ls = static_cast<std::uint32_t>(owned_slots[r][t * topk + m]);
                        for (std::uint32_t d = 0u; d < hd; ++d) op[d] += p * rank_v[r][ls * hd + d];
                    }
                    partial_lse[r][t * q_heads + qh] = ml + std::log(se);
                }
            }
        }
        std::vector<std::vector<float>> merged_local_f32;
        std::vector<std::vector<float>> merged_local_bf16;
        cpu_ref::dcp_online_softmax_lse_merge_cpu(
            partial_o, partial_lse, seq_len, q_heads, hd, dcp_world, merged_local_f32, false);
        cpu_ref::dcp_online_softmax_lse_merge_cpu(
            partial_o, partial_lse, seq_len, q_heads, hd, dcp_world, merged_local_bf16, true);
        float max_lse_f32_diff = 0.0f;
        float max_lse_bf16_diff = 0.0f;
        const std::uint32_t lqh_cnt = q_heads / dcp_world;
        for (std::uint32_t r = 0u; r < dcp_world; ++r) {
            for (std::uint32_t t = 0u; t < seq_len; ++t) {
                for (std::uint32_t lqh = 0u; lqh < lqh_cnt; ++lqh) {
                    const std::uint32_t gqh = r * lqh_cnt + lqh;
                    for (std::uint32_t d = 0u; d < hd; ++d) {
                        max_lse_f32_diff = std::max(
                            max_lse_f32_diff,
                            std::fabs(attn_ref_f32[(t * q_heads + gqh) * hd + d] -
                                      merged_local_f32[r][(t * lqh_cnt + lqh) * hd + d]));
                        max_lse_bf16_diff = std::max(
                            max_lse_bf16_diff,
                            std::fabs(attn_ref_bf16[(t * q_heads + gqh) * hd + d] -
                                      merged_local_bf16[r][(t * lqh_cnt + lqh) * hd + d]));
                    }
                }
            }
        }
        ctx.check(max_lse_f32_diff < 1e-5f,
                  "S3-F Online-Softmax LSE Merge FP32 exact parity < 1e-5 (max_abs=" +
                      std::to_string(max_lse_f32_diff) + ")");
        ctx.check(max_lse_bf16_diff < 1e-3f,
                  "S3-F Online-Softmax LSE Merge BF16 parity <= 1 ULP (max_abs=" +
                      std::to_string(max_lse_bf16_diff) + ")");
    }

    // 5. S3-F Full End-to-End Model Parity: DCP dcp=1 (TP=2 & TP=4) vs Replicated dcp=0 (ctx > topk, multi-page)
    {
        TempDir td_dcp_nat("mini_dcp_native");
        write_synthetic_mini_checkpoint(td_dcp_nat.path, false);
        TempDir td_dcp_exl3("mini_dcp_exl3");
        write_synthetic_mini_exl3_checkpoint(td_dcp_exl3.path, Exl3SynthOptions{});

        // 36 tokens > topk=3 -> spans multiple pages across all 4 ranks for both page_size=4 and 16!
        std::vector<std::int32_t> long_tokens(36u);
        for (std::uint32_t i = 0u; i < 36u; ++i) {
            long_tokens[i] = static_cast<std::int32_t>((i * 7u + 1u) % 120u);
        }

        auto check_dcp_model = [&](const fs::path& dir, const std::string& tag) {
            for (const std::uint32_t tp : {2u, 4u}) {
                std::vector<RankCheckpoint> ranks;
                for (std::uint32_t r = 0u; r < tp; ++r) {
                    LoadCheckpointOptions opts{};
                    opts.tp_size = tp;
                    opts.tp_rank = r;
                    opts.build_native_mxfp4 = true;
                    auto ck = load_rank_checkpoint(dir.string(), opts);
                    ctx.check(ck.ok(), "S3-F load " + tag + " tp=" + std::to_string(tp));
                    if (ck.ok()) ranks.push_back(ck.release());
                }
                if (ranks.size() != tp) continue;
                auto ref = cpu_ref::forward_sharded_cpu(ranks, long_tokens, false, false);
                ctx.check(ref.ok(), "S3-F dcp=0 forward " + tag + " tp=" + std::to_string(tp));
                for (const std::uint32_t psz : {4u, 16u}) {
                    auto dcp = cpu_ref::forward_sharded_cpu(ranks, long_tokens, false, true, psz);
                    ctx.check(dcp.ok(), "S3-F dcp=1 forward " + tag + " tp=" + std::to_string(tp) +
                                            " page=" + std::to_string(psz));
                    if (ref.ok() && dcp.ok()) {
                        float max_diff = 0.0f;
                        const auto& lv0 = ref.value();
                        const auto& lv1 = dcp.value();
                        double m0 = -1e30, m1 = -1e30;
                        for (std::size_t i = 0u; i < lv0.size(); ++i) {
                            max_diff = std::max(max_diff, std::fabs(lv0[i] - lv1[i]));
                            if (lv0[i] > m0) m0 = lv0[i];
                            if (lv1[i] > m1) m1 = lv1[i];
                        }
                        double s0 = 0.0, s1 = 0.0;
                        for (std::size_t i = 0u; i < lv0.size(); ++i) {
                            s0 += std::exp(lv0[i] - m0);
                            s1 += std::exp(lv1[i] - m1);
                        }
                        double kld = 0.0;
                        for (std::size_t i = 0u; i < lv0.size(); ++i) {
                            const double p = std::exp(lv0[i] - m0) / s0;
                            const double q = std::exp(lv1[i] - m1) / s1;
                            if (p > 1e-15 && q > 1e-15) kld += p * std::log(p / q);
                        }
                        const auto top_ref = std::distance(
                            lv0.begin(), std::max_element(lv0.begin(), lv0.end()));
                        const auto top_dcp = std::distance(
                            lv1.begin(), std::max_element(lv1.begin(), lv1.end()));
                        ctx.check(max_diff < 1e-2f && kld < 1e-4,
                                  "S3-F " + tag + " TP=" + std::to_string(tp) + " page=" + std::to_string(psz) +
                                      " dcp=1 vs dcp=0 parity (max_abs=" + std::to_string(max_diff) +
                                      " kld=" + std::to_string(kld) + ")");
                        ctx.check(top_ref == top_dcp,
                                  "S3-F " + tag + " TP=" + std::to_string(tp) + " page=" + std::to_string(psz) +
                                      " dcp=1 vs dcp=0 greedy ID 100% match");
                    }
                }
            }
        };
        check_dcp_model(td_dcp_nat.path, "native_mxfp4");
        check_dcp_model(td_dcp_exl3.path, "exl3_int8");
    }

    // 6. S3-F Real 95B 3.25bpw DCP 4x VRAM Residency Checks (256Ki / 512Ki / 1Mi & Multi-Request Concurrency)
    {
        auto cfg_res = parse_config_json(build_real_72l_params_json());
        ctx.check(cfg_res.ok(), "S3-F parse 95B config for VRAM checks");
        if (cfg_res.ok()) {
            Mistral5Config exl3_325 = cfg_res.value();
            exl3_325.routed_expert_format = RoutedExpertFormat::Exl3Int8;
            exl3_325.exl3.detected = true;
            exl3_325.exl3.routed_w1_bpw = 3.0f;
            exl3_325.exl3.routed_w2_bpw = 3.5f;
            exl3_325.exl3.trunk_bpw = 6.0f;
            exl3_325.exl3.latent_bf16 = true;
            exl3_325.exl3.dsa_wq_b_bf16 = true;
            exl3_325.exl3.embed_format = MatrixStorageFormat::Int8W32;
            exl3_325.exl3.lm_head_format = MatrixStorageFormat::Int8W32;

            auto tp4 = plan_tp_sharding(exl3_325, 4u, 0u);
            ctx.check(tp4.ok(), "S3-F TP=4 shard plan");
            if (tp4.ok()) {
                constexpr std::size_t kGiB = 1024ull * 1024ull * 1024ull;
                constexpr std::size_t kR9700Usable = static_cast<std::size_t>(30.5 * 1024.0 * 1024.0 * 1024.0);

                // Exact 4x per-token KV+DSA sharding:
                // 8L FP8 main (5280 B/t -> 1.29 KiB/t/rank) + 1L MTP BF16 KV & FP8 Indexer (1156 B/t)
                // -> (5280 + 1156) / 4 = 1609 B/tok/rank = 1.571289 KiB/tok/rank
                const auto fp8_vram = [&](DcpMode dcp, bool mtp) {
                    return estimate_rank_vram_breakdown(
                        exl3_325, tp4.value(), 1048576u, 64u, false, dcp, 1u, mtp,
                        kDcpPageSize, Mxfp8Mode::Auto, KvCacheSpec{KvCachePolicy::Fp8});
                };
                const auto rep_1m = fp8_vram(DcpMode::Off, false);
                const auto dcp_1m = fp8_vram(DcpMode::On, false);
                const auto dcp_1m_mtp = fp8_vram(DcpMode::On, true);

                ctx.check(dcp_1m.dcp_enabled && dcp_1m.dcp_world == 4u && dcp_1m.local_max_seq_len == 262144u,
                          "S3-F TP=4 DCP shards 1Mi local_max_seq_len to 262,144 (exact 4x)");
                ctx.check(rep_1m.kv_cache_bytes == 4u * dcp_1m.kv_cache_bytes &&
                              rep_1m.dsa_indexer_bytes == 4u * dcp_1m.dsa_indexer_bytes,
                          "S3-F TP=4 DCP KV and DSA caches are exact 4x smaller per GPU");
                ctx.check(dcp_1m.communication_bytes > rep_1m.communication_bytes &&
                              dcp_1m_mtp.gdp_snapshot_ring_bytes == kGdpSnapshotSlots * dcp_1m_mtp.gdp_state_bytes,
                          "DCP communication rings and GDP snapshots are budgeted");
                auto wider_mtp = exl3_325;
                wider_mtp.dsa.topk = 32u;
                wider_mtp.mtp.dsa.enabled = true;
                wider_mtp.mtp.dsa.topk = 1024u;
                const auto wider = estimate_rank_vram_breakdown(
                    wider_mtp, tp4.value(), 1048576u, 64u, false, DcpMode::On, 1u, true);
                const auto narrower = estimate_rank_vram_breakdown(
                    wider_mtp, tp4.value(), 1048576u, 64u, false, DcpMode::On, 1u, false);
                ctx.check(wider.communication_bytes - narrower.communication_bytes ==
                              (1024u - 32u) * 64u * 8u * kMistral5P2pRingSlots *
                                  tp4.value().tp_size,
                          "MTP topk sizes the DCP communication ring");
                const double kib_per_tok_mtp = dcp_1m_mtp.kv_dsa_bytes_per_token_per_rank / 1024.0;
                ctx.check(std::fabs(kib_per_tok_mtp - 1.571289) < 0.01,
                          "S3-F TP=4 DCP (+MTP BF16 KV / FP8 Indexer) footprint is 1.571 KiB/tok/rank");

                // Single-request 256Ki / 512Ki / 1Mi fit cleanly with > 17 GiB headroom on 4x R9700
                const auto dcp_256k = estimate_rank_vram_breakdown(exl3_325, tp4.value(), 262144u, 64u, false, DcpMode::On, 1u);
                const auto dcp_512k = estimate_rank_vram_breakdown(exl3_325, tp4.value(), 524288u, 64u, false, DcpMode::On, 1u);
                ctx.check(dcp_256k.total_bytes < 13u * kGiB &&
                              dcp_512k.total_bytes < 13u * kGiB &&
                              dcp_1m.total_bytes < 14u * kGiB,
                          "S3-F 95B EXL3 3.25bpw 4x R9700 fits 256Ki/512Ki/1Mi single-req under 14 GiB/rank");

                // High-concurrency multi-request checks on 4x R9700 (30.5 GiB usable/GPU)
                const auto c32_256k = estimate_rank_vram_breakdown(exl3_325, tp4.value(), 262144u, 64u, false, DcpMode::On, 32u);
                const auto c16_512k = estimate_rank_vram_breakdown(exl3_325, tp4.value(), 524288u, 64u, false, DcpMode::On, 16u);
                const auto c8_1m = estimate_rank_vram_breakdown(exl3_325, tp4.value(), 1048576u, 64u, false, DcpMode::On, 8u);
                ctx.check(c32_256k.total_bytes < kR9700Usable,
                          "S3-F 95B EXL3 3.25bpw 4x R9700 fits 256Ki x c=32 within 30.5 GiB/GPU");
                ctx.check(c16_512k.total_bytes < kR9700Usable,
                          "S3-F 95B EXL3 3.25bpw 4x R9700 fits 512Ki x c=16 within 30.5 GiB/GPU");
                ctx.check(c8_1m.total_bytes < kR9700Usable,
                          "S3-F 95B EXL3 3.25bpw 4x R9700 fits 1Mi x c=8 within 30.5 GiB/GPU");

                // Large-vocab (262,144) bounded logits workspace check for high concurrency (c>=32)
                const auto ws_c64 = estimate_rank_vram_breakdown(exl3_325, tp4.value(), 1048576u, 64u, false, DcpMode::On, 1u);
                ctx.check(ws_c64.workspace_bytes < 512u * 1024u * 1024u,
                          "S3-F 262k-vocab & 1Mi DSA workspace stays memory-bounded (<512 MiB/rank at M=64)");
            }
        }
    }

    // 7. Stage 3b: S3-A2 OCP MXFP8 Native-B Parity & VRAM Diff + S3-E Graph Cache & Hierarchical 4-GPU P2P Routing
    {
        // 7a. Mode parsers & defaults
        ctx.check(parse_mxfp8_mode("auto").ok() && parse_mxfp8_mode("auto").value() == Mxfp8Mode::Auto, "parse_mxfp8_mode auto");
        ctx.check(parse_mxfp8_mode("on").ok() && parse_mxfp8_mode("on").value() == Mxfp8Mode::On, "parse_mxfp8_mode on");
        ctx.check(parse_mxfp8_mode("off").ok() && parse_mxfp8_mode("off").value() == Mxfp8Mode::Off, "parse_mxfp8_mode off");
        ctx.check(!parse_mxfp8_mode("invalid").ok(), "parse_mxfp8_mode rejects invalid");
        ctx.check(resolve_mxfp8_enabled(Mxfp8Mode::On), "Mxfp8Mode::On resolves true");
        ctx.check(!resolve_mxfp8_enabled(Mxfp8Mode::Off), "Mxfp8Mode::Off resolves false");

        ctx.check(parse_graph_mode("auto").ok() && parse_graph_mode("auto").value() == GraphMode::Auto, "parse_graph_mode auto");
        ctx.check(parse_graph_mode("on").ok() && parse_graph_mode("on").value() == GraphMode::On, "parse_graph_mode on");
        ctx.check(parse_graph_mode("off").ok() && parse_graph_mode("off").value() == GraphMode::Off, "parse_graph_mode off");
        ctx.check(!parse_graph_mode("bogus").ok(), "parse_graph_mode rejects invalid");
        ctx.check(resolve_graph_enabled(GraphMode::On, 1u, false), "graph enabled on TP=1");
        ctx.check(resolve_graph_enabled(GraphMode::On, 2u, true), "graph enabled on TP=2 with P2P");
        ctx.check(!resolve_graph_enabled(GraphMode::On, 2u, false), "graph disabled on TP=2 without P2P");
        ctx.check(!resolve_graph_enabled(GraphMode::Off, 1u, true), "graph disabled when Off");

        // 7b. Native-B (MXFP8=On) vs Native-A (MXFP8=Off) synthetic mini forward parity (TP=1 and TP=2)
        TempDir td_mxfp8("shelf_m5_s3b_mxfp8");
        write_synthetic_mini_checkpoint(td_mxfp8.path, false);
        const std::vector<std::int32_t> tokens_short = {1, 7, 13};
        const std::vector<std::int32_t> tokens_sparse = {1, 7, 13, 21, 5, 19};
        std::vector<float> nat_b_tp1_logits;
        for (const std::uint32_t tp : {1u, 2u}) {
            std::vector<RankCheckpoint> nat_a;
            std::vector<RankCheckpoint> nat_b;
            std::uint64_t bytes_a = 0u;
            std::uint64_t bytes_b = 0u;
            for (std::uint32_t r = 0u; r < tp; ++r) {
                LoadCheckpointOptions oa{};
                oa.tp_size = tp;
                oa.tp_rank = r;
                oa.build_native_mxfp4 = true;
                oa.validate_qscales = (r == 0u);
                oa.mxfp8_mode = Mxfp8Mode::Off;
                auto ca = load_rank_checkpoint(td_mxfp8.path.string(), oa);
                ctx.check(ca.ok(), "S3-A2 Native-A load tp=" + std::to_string(tp));
                if (ca.ok()) {
                    ctx.check(ca.value().stats.mxfp8_matrices_loaded == 0u, "Native-A loads 0 MXFP8 matrices");
                    for (const auto& b : ca.value().blocks) {
                        bytes_a += b.attn.wq.device_bytes() + b.attn.wk.device_bytes() +
                                   b.attn.wv.device_bytes() + b.attn.wo.device_bytes() +
                                   b.attn.indexer.wq_b.device_bytes() +
                                   b.dense_ffn.w1.device_bytes() + b.dense_ffn.w2.device_bytes() +
                                   b.moe.shared_w1.device_bytes() + b.moe.shared_w2.device_bytes();
                    }
                    nat_a.push_back(ca.release());
                }

                LoadCheckpointOptions ob = oa;
                ob.mxfp8_mode = Mxfp8Mode::On;
                auto cb = load_rank_checkpoint(td_mxfp8.path.string(), ob);
                ctx.check(cb.ok(), "S3-A2 Native-B load tp=" + std::to_string(tp));
                if (cb.ok()) {
                    ctx.check(cb.value().stats.mxfp8_matrices_loaded > 0u,
                              "Native-B converts qscale_weight matrices to MXFP8 (tp=" + std::to_string(tp) + ")");
                    for (const auto& b : cb.value().blocks) {
                        bytes_b += b.attn.wq.device_bytes() + b.attn.wk.device_bytes() +
                                   b.attn.wv.device_bytes() + b.attn.wo.device_bytes() +
                                   b.attn.indexer.wq_b.device_bytes() +
                                   b.dense_ffn.w1.device_bytes() + b.dense_ffn.w2.device_bytes() +
                                   b.moe.shared_w1.device_bytes() + b.moe.shared_w2.device_bytes();
                    }
                    nat_b.push_back(cb.release());
                }
            }
            ctx.check(bytes_b < bytes_a, "S3-A2 Native-B uses strictly less VRAM than Native-A");
            if (nat_a.size() == tp && nat_b.size() == tp) {
                auto check_pair = [&](const std::vector<std::int32_t>& toks,
                                      const char* tag,
                                      double max_kld,
                                      double min_cos,
                                      bool require_top1) {
                    auto la = cpu_ref::forward_sharded_cpu(nat_a, toks, false, false);
                    auto lb = cpu_ref::forward_sharded_cpu(nat_b, toks, false, false);
                    ctx.check(la.ok() && lb.ok(),
                              std::string("S3-A2 Native-A/B forward ") + tag + " tp=" + std::to_string(tp));
                    if (!la.ok() || !lb.ok()) return;
                    const auto& va = la.value();
                    const auto& vb = lb.value();
                    if (std::string(tag) == "sparse") {
                        if (tp == 1u) {
                            nat_b_tp1_logits = vb;
                        } else if (nat_b_tp1_logits.size() == vb.size()) {
                            float tp_diff = 0.0f;
                            for (std::size_t i = 0u; i < vb.size(); ++i) {
                                tp_diff = std::max(tp_diff, std::fabs(vb[i] - nat_b_tp1_logits[i]));
                            }
                            const auto t1 = std::distance(
                                nat_b_tp1_logits.begin(),
                                std::max_element(nat_b_tp1_logits.begin(), nat_b_tp1_logits.end()));
                            const auto t2 = std::distance(vb.begin(), std::max_element(vb.begin(), vb.end()));
                            ctx.check(tp_diff < 5e-2f && t1 == t2,
                                      "S3-A2 Native-B TP=2 matches Native-B TP=1 (max_abs=" +
                                          std::to_string(tp_diff) + ")");
                        }
                    }
                    double ma = -1e30, mb = -1e30;
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (std::size_t i = 0u; i < va.size(); ++i) {
                        if (va[i] > ma) ma = va[i];
                        if (vb[i] > mb) mb = vb[i];
                        dot += static_cast<double>(va[i]) * static_cast<double>(vb[i]);
                        na += static_cast<double>(va[i]) * static_cast<double>(va[i]);
                        nb += static_cast<double>(vb[i]) * static_cast<double>(vb[i]);
                    }
                    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                    double sa = 0.0, sb = 0.0;
                    for (std::size_t i = 0u; i < va.size(); ++i) {
                        sa += std::exp(va[i] - ma);
                        sb += std::exp(vb[i] - mb);
                    }
                    double kld = 0.0;
                    for (std::size_t i = 0u; i < va.size(); ++i) {
                        const double p = std::exp(va[i] - ma) / sa;
                        const double q = std::exp(vb[i] - mb) / sb;
                        if (p > 1e-15 && q > 1e-15) kld += p * std::log(p / q);
                    }
                    const auto top_a = std::distance(va.begin(), std::max_element(va.begin(), va.end()));
                    const auto top_b = std::distance(vb.begin(), std::max_element(vb.begin(), vb.end()));
                    ctx.check(kld < max_kld && cos_sim > min_cos,
                              std::string("S3-A2 Native-B vs Native-A ") + tag + " parity (tp=" +
                                  std::to_string(tp) + ", kld=" + std::to_string(kld) +
                                  ", cos=" + std::to_string(cos_sim) + ")");
                    if (require_top1) {
                        ctx.check(top_a == top_b,
                                  std::string("S3-A2 Native-B vs Native-A ") + tag +
                                      " Top-1 greedy match (tp=" + std::to_string(tp) + ")");
                    }
                };
                check_pair(tokens_short, "short", 5e-3, 0.995, true);
                check_pair(tokens_sparse, "sparse", 5e-3, 0.99, false);
            }
        }

        // 7c. Real 95B Native-B vs Native-A VRAM residency diff (-1.11 GiB main trunk, -1.18 GiB +MTP)
        {
            auto cfg_res = parse_config_json(build_real_72l_params_json());
            ctx.check(cfg_res.ok(), "S3-A2 parse 95B config for Native-B VRAM diff");
            if (cfg_res.ok()) {
                Mistral5Config real95b = cfg_res.value();
                real95b.quantization.quantize_attn_projections = true;
                real95b.quantization.quantize_indexer_q_projection = true;
                real95b.mtp.enabled = true;
                real95b.mtp.n_layers = 1u;
                real95b.mtp.depth = 3u;
                real95b.mtp.is_moe = true;
                real95b.mtp.shortcut_moe = true;
                real95b.mtp.dsa = real95b.dsa;
                real95b.mtp.dsa.fp8_kv_cache = false;

                constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
                auto tp1 = plan_tp_sharding(real95b, 1u, 0u);
                ctx.check(tp1.ok(), "S3-A2 95B TP=1 plan");
                if (tp1.ok()) {
                    const auto nat_a_main = estimate_rank_vram_breakdown(
                        real95b, tp1.value(), 2048u, 64u, false, DcpMode::Off, 1u, false, kDcpPageSize, Mxfp8Mode::Off);
                    const auto nat_b_main = estimate_rank_vram_breakdown(
                        real95b, tp1.value(), 2048u, 64u, false, DcpMode::Off, 1u, false, kDcpPageSize, Mxfp8Mode::On);
                    const double main_saved_gib =
                        static_cast<double>(nat_a_main.weight_bytes - nat_b_main.weight_bytes) / kGiB;
                    ctx.check(nat_b_main.mxfp8_enabled && !nat_a_main.mxfp8_enabled, "Native-B flag reflected");
                    ctx.check(std::fabs(main_saved_gib - 1.1125) < 0.02,
                              "S3-A2 95B main trunk Native-B saves ~1.11 GiB (got " + std::to_string(main_saved_gib) + ")");

                    const auto nat_a_mtp = estimate_rank_vram_breakdown(
                        real95b, tp1.value(), 2048u, 64u, false, DcpMode::Off, 1u, true, kDcpPageSize, Mxfp8Mode::Off);
                    const auto nat_b_mtp = estimate_rank_vram_breakdown(
                        real95b, tp1.value(), 2048u, 64u, false, DcpMode::Off, 1u, true, kDcpPageSize, Mxfp8Mode::On);
                    const double mtp_saved_gib =
                        static_cast<double>(nat_a_mtp.weight_bytes - nat_b_mtp.weight_bytes) / kGiB;
                    ctx.check(std::fabs(mtp_saved_gib - 1.1769) < 0.02,
                              "S3-A2 95B (+MTP) Native-B saves ~1.18 GiB (got " + std::to_string(mtp_saved_gib) + ")");
                }
            }
        }

        // 7d. S3-E Mistral5StepDescriptor, Mistral5GraphKey & Mistral5GraphCache lifecycle safety
        {
            const auto dcp_plan = plan_dcp_sharding(4u, 2u, 4096u, DcpMode::On, 16u);
            ctx.check(dcp_plan.ok(), "S3-E dcp plan for descriptor test");
            const std::array<std::int32_t, 4u> toks = {11, 22, 33, 44};
            const auto desc1 = make_step_descriptor(
                std::span<const std::int32_t>(toks.data(), 1u), 100u, dcp_plan.value(), 2048u, kGraphModeArgmaxBit);
            ctx.check(desc1.base_pos == 100u && desc1.seq_len == 101u && desc1.active_batch == 1u &&
                          desc1.dsa_need_topk == 0u && desc1.token_ids[0] == 11,
                      "S3-E T=1 short-ctx descriptor fields");
            ctx.check(desc1.dcp_owned_tokens == dcp_local_valid_len(101u, 2u, 4u, 16u),
                      "S3-E T=1 descriptor dcp_owned_tokens matches exact formula");

            const auto desc4 = make_step_descriptor(
                std::span<const std::int32_t>(toks.data(), 4u), 2048u, dcp_plan.value(), 2048u,
                kGraphModeAllLogitsBit | kGraphModeDcpSparseTopkBit);
            ctx.check(desc4.base_pos == 2048u && desc4.seq_len == 2052u && desc4.active_batch == 4u &&
                          desc4.dsa_need_topk == 1u && desc4.token_ids[3] == 44,
                      "S3-E T=4 Verify-ready long-ctx descriptor fields");

            {
                const char* name = "SHELF_MISTRAL5_DCP_TOPK_PACKED";
                const char* prev = std::getenv(name);
                const bool had = prev != nullptr;
                const std::string saved = had ? prev : "";
                unsetenv(name);
                ctx.check(use_packed_dcp_topk(true, true, 65534u) &&
                              !use_packed_dcp_topk(true, true, 65535u) &&
                              !use_packed_dcp_topk(true, true, 65536u) &&
                              !use_packed_dcp_topk(true, false, 2047u) &&
                              !use_packed_dcp_topk(false, true, 2048u),
                          "DCP の候補をパックする系列長と疎な選択の境界");
                setenv(name, "0", 1);
                ctx.check(!use_packed_dcp_topk(true, true, 2048u), "DCP のパック無効設定を反映");
                if (had) setenv(name, saved.c_str(), 1);
                else unsetenv(name);
            }
            const auto k1 = make_graph_key(1u, false, true, true, false);
            const auto k2 = make_graph_key(1u, false, true, true, true);
            const auto k3 = make_graph_key(4u, true, false, true, true);
            const auto k4 = make_graph_key(1u, true, false, true, false, false, true, true, 1u, false, false, true, false);
            const auto k5 = make_graph_key(1u, true, false, true, false, false, true, true, 1u, false, false, false, false);
            const auto k6 = make_graph_key(1u, false, true, true, true, false, false, false, 1u, false, false, false, true);
            const auto k7 = make_graph_key(1u, false, true, false, false);
            const auto k8 = make_graph_key(1u, false, true, false, true);
            ctx.check(!(k1 == k2) && !(k2 == k3) && !(k1 == k3) && !(k4 == k5) &&
                          (k4.graph_mode & kGraphModeSkipLogitsBit) != 0u &&
                          (k5.graph_mode & kGraphModeSkipLogitsBit) == 0u &&
                          !(k2 == k6) && (k6.graph_mode & kGraphModeDcpPackedTopkBit) != 0u &&
                          (k2.graph_mode & kGraphModeDcpPackedTopkBit) == 0u &&
                          !(k7 == k8) && (k8.graph_mode & kGraphModeDcpSparseTopkBit) != 0u,
                      "S3-E/A654 graph keys distinguish rows, mode bits, sparse topk (DCP+TP1), skip_logits_store, and packed DCP topk");

            ctx.check(parse_mk_mode("auto").ok() && parse_mk_mode("auto").value() == MkMode::Auto,
                      "parse_mk_mode auto");
            ctx.check(parse_mk_mode("on").ok() && parse_mk_mode("on").value() == MkMode::On,
                      "parse_mk_mode on");
            ctx.check(parse_mk_mode("off").ok() && parse_mk_mode("off").value() == MkMode::Off,
                      "parse_mk_mode off");
            ctx.check(!parse_mk_mode("bogus").ok(), "parse_mk_mode rejects invalid");
            ctx.check(resolve_mk_enabled(MkMode::On) && !resolve_mk_enabled(MkMode::Off),
                      "resolve_mk_enabled explicit on/off");
            {
                const char* prev = std::getenv("SHELF_MISTRAL5_MK");
                const std::string saved = prev != nullptr ? std::string(prev) : std::string();
                const bool had = prev != nullptr;
                unsetenv("SHELF_MISTRAL5_MK");
                ctx.check(resolve_mk_enabled(MkMode::Auto), "resolve_mk_enabled auto default on");
                setenv("SHELF_MISTRAL5_MK", "off", 1);
                ctx.check(!resolve_mk_enabled(MkMode::Auto), "resolve_mk_enabled env off");
                setenv("SHELF_MISTRAL5_MK", "on", 1);
                ctx.check(resolve_mk_enabled(MkMode::Auto), "resolve_mk_enabled env on");
                if (had) setenv("SHELF_MISTRAL5_MK", saved.c_str(), 1);
                else unsetenv("SHELF_MISTRAL5_MK");
            }

            Mistral5GraphCache cache;
            ctx.check(cache.size() == 0u && !cache.is_capture_disabled(), "graph cache starts empty");
            Mistral5GraphEntry e1{};
            e1.key = k1;
            e1.tp_size = 2u;
            cache.insert(std::move(e1));
            ctx.check(cache.size() == 1u && cache.captures() == 1u && cache.find(k1) != nullptr &&
                          cache.find(k2) == nullptr,
                      "graph cache insert/find works");
            Mistral5GraphEntry e1_dup{};
            e1_dup.key = k1;
            e1_dup.tp_size = 2u;
            auto& replacement = cache.insert(std::move(e1_dup));
            ctx.check(cache.size() == 1u && cache.captures() == 2u, "graph cache replaces existing key cleanly");
            cache.record_replay(replacement);
            cache.record_fallback();
            cache.disable_capture();
            ctx.check(cache.replays() == 1u && cache.fallbacks() == 1u && cache.is_capture_disabled(),
                      "graph cache stats and disable_capture");
            ctx.check(cache.invalidate_and_destroy().ok() && cache.size() == 0u,
                      "graph cache invalidate_and_destroy cleans up safely");
        }

        // 7e. S3-E Hierarchical 4-GPU BAR1 P2P Switch Topology Routing
        {
            const std::array<std::string, 4u> paths_01_23 = {
                "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:00.0",
                "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:08.0/0000:04:00.0",
                "/sys/devices/pci0000:80/0000:80:01.1/0000:81:00.0/0000:82:00.0/0000:83:00.0",
                "/sys/devices/pci0000:80/0000:80:01.1/0000:81:00.0/0000:82:08.0/0000:84:00.0",
            };
            const auto t0 = resolve_switch_topology_4(paths_01_23);
            ctx.check(t0.symmetric, "S3-E sw0=[0,1] sw1=[2,3] detected as symmetric");
            ctx.check(t0.intra[0] == 1u && t0.intra[1] == 0u && t0.intra[2] == 3u && t0.intra[3] == 2u,
                      "S3-E sw0=[0,1] sw1=[2,3] intra-switch pairing");
            ctx.check(t0.cross[0] == 2u && t0.cross[2] == 0u && t0.cross[1] == 3u && t0.cross[3] == 1u,
                      "S3-E sw0=[0,1] sw1=[2,3] cross-switch pairing");
            ctx.check(t0.half_owner[0] == t0.half_owner[t0.cross[0]] &&
                          t0.half_owner[0] != t0.half_owner[t0.intra[0]],
                      "S3-E half ownership aligns across cross-switch links and splits intra-switch");

            // Permuted device ordering: sw0=[0,2], sw1=[1,3]
            const std::array<std::string, 4u> paths_02_13 = {
                paths_01_23[0], paths_01_23[2], paths_01_23[1], paths_01_23[3]};
            const auto t1 = resolve_switch_topology_4(paths_02_13);
            ctx.check(t1.symmetric && t1.intra[0] == 2u && t1.intra[2] == 0u &&
                          t1.intra[1] == 3u && t1.intra[3] == 1u,
                      "S3-E permuted sw0=[0,2] sw1=[1,3] intra-switch pairing");
            for (std::uint32_t r = 0u; r < 4u; ++r) {
                ctx.check(t1.intra[t1.intra[r]] == r && t1.cross[t1.cross[r]] == r &&
                              t1.switch_id[r] == t1.switch_id[t1.intra[r]] &&
                              t1.switch_id[r] != t1.switch_id[t1.cross[r]] &&
                              t1.half_owner[r] == t1.half_owner[t1.cross[r]] &&
                              t1.half_owner[r] != t1.half_owner[t1.intra[r]],
                          "S3-E permuted topology algebraic invariants for rank " + std::to_string(r));
            }

            // Empty/asymmetric fallback still yields valid bijection pairing
            const auto t_empty = resolve_switch_topology_4({"", "", "", ""});
            ctx.check(!t_empty.symmetric && t_empty.intra[0] == 1u && t_empty.cross[0] == 2u,
                      "S3-E empty sysfs falls back safely to deterministic (0,1)/(2,3) pairing");
        }
    }

    // -------------------------------------------------------------------------
    // 8. Stage 4: Native MTP (depth=3, DSA, Shortcut MoE) + GDP Snapshot Ring
    //    Rollback + Exact Unbiased Sampling Coupling + Unified Host Dyn-K
    // -------------------------------------------------------------------------
    {
        // 8a. MTP Checkpoint Load (Native MXFP4+BF16, Native MXFP4+MXFP8, EXL3-INT8) + TP/DCP parity
        TempDir td_mtp_nat("mistral5_stage4_mtp_nat");
        write_synthetic_mini_checkpoint(td_mtp_nat.path, false, /*include_mtp=*/true);

        TempDir td_mtp_exl3("mistral5_stage4_mtp_exl3");
        {
            Exl3SynthOptions sopt{};
            sopt.lm_head_mode = "int8_w32";
            sopt.heterogeneous_experts = true;
            sopt.include_mtp = true;
            write_synthetic_mini_exl3_checkpoint(td_mtp_exl3.path, sopt);
        }

        {
            const auto path = td_mtp_exl3.path / "model.safetensors.index.json";
            const auto original = Json::parse(std::ifstream(path));
            for (const auto* key : {"mtp_linear.trellis", "mtp_layers.0.attention.indexer.wq_b.weight"}) {
                auto bad = original;
                bad["weight_map"].erase(key);
                std::ofstream(path) << bad.dump();
                ctx.check(!load_rank_checkpoint(td_mtp_exl3.path.string(), {}).ok(), std::string("reject missing ") + key);
            }
            std::ofstream(path) << original.dump();
        }
        auto load_ranks_with_mtp = [&](const fs::path& dir, std::uint32_t tp, Mxfp8Mode mx_mode) {
            std::vector<RankCheckpoint> ranks;
            for (std::uint32_t r = 0u; r < tp; ++r) {
                LoadCheckpointOptions opts{};
                opts.tp_size = tp;
                opts.tp_rank = r;
                opts.build_native_mxfp4 = true;
                opts.load_mtp = true;
                opts.validate_qscales = (r == 0u);
                opts.mxfp8_mode = mx_mode;
                auto ck = load_rank_checkpoint(dir.string(), opts);
                ctx.check(ck.ok(), "S4 load MTP checkpoint tp=" + std::to_string(tp) + " r=" + std::to_string(r));
                if (ck.ok()) {
                    ctx.check(ck.value().mtp.loaded && ck.value().stats.mtp_loaded &&
                                  ck.value().stats.unexpected_tensors == 0u &&
                                  ck.value().mtp.layers.size() == 1u,
                              "S4 MTP tensors loaded cleanly with 0 unexpected tensors");
                    ranks.push_back(ck.release());
                }
            }
            return ranks;
        };

        // Verify MXFP8 converts mtp_linear & mtp_layers.0 qscale matrices cleanly!
        {
            auto mx_ranks = load_ranks_with_mtp(td_mtp_nat.path, 2u, Mxfp8Mode::On);
            ctx.check(mx_ranks.size() == 2u &&
                          mx_ranks[0].mtp.linear.format == MatrixStorageFormat::Mxfp8G32 &&
                          mx_ranks[0].mtp.layers[0].attn.wq.format == MatrixStorageFormat::Mxfp8G32 &&
                          mx_ranks[0].mtp.layers[0].moe.shared_w1.format == MatrixStorageFormat::Mxfp8G32,
                      "S4 Native-B MXFP8 converts mtp_linear, mtp attn, and mtp shared experts");
        }

        // Verify EXL3-INT8 MTP loading (mtp_linear EXL3 + mtp_layers.0 EXL3 routed experts + INT8 LM Head)
        {
            auto exl3_ranks = load_ranks_with_mtp(td_mtp_exl3.path, 2u, Mxfp8Mode::Off);
            ctx.check(exl3_ranks.size() == 2u &&
                          exl3_ranks[0].mtp.linear.format == MatrixStorageFormat::Exl3Int8 &&
                          exl3_ranks[0].mtp.layers[0].moe.routed.format == RoutedExpertFormat::Exl3Int8,
                      "S4 EXL3-INT8 loads mtp_linear and mtp_layers.0 EXL3 routed experts");
        }

        // Verify TP=1 vs TP=2 vs TP=4 and dcp=0 vs dcp=1 MTP depth=1..3 logits parity (ctx > topk!)
        {
            const std::vector<std::int32_t> prompt = {1, 5, 11, 17, 23, 29, 35, 41}; // len=8 > topk=3!
            auto r1 = load_ranks_with_mtp(td_mtp_nat.path, 1u, Mxfp8Mode::Off);
            auto r2 = load_ranks_with_mtp(td_mtp_nat.path, 2u, Mxfp8Mode::Off);
            auto r4 = load_ranks_with_mtp(td_mtp_nat.path, 4u, Mxfp8Mode::Off);

            // Use TP=1 target wide_readout + fixed token schedule so MTP sharding parity is measured
            // cleanly on identical inputs without synthetic tiny-logit argmax flips contaminating depth inputs.
            auto st_ref = cpu_ref::make_sharded_cpu_state(r1, 64u, false, false, 4u);
            auto tr_ref = cpu_ref::step_target_sharded_cpu(r1, st_ref, prompt, false);
            ctx.check(tr_ref.ok(), "S4 run_mtp3 reference target prefill");
            const std::size_t vocab = r1[0].config.vocab_size;
            const std::size_t D = r1[0].config.dim;
            const float* tl0 = tr_ref.value().all_logits.data() + (prompt.size() - 1u) * vocab;
            const std::int32_t ref_first = static_cast<std::int32_t>(
                std::distance(tl0, std::max_element(tl0, tl0 + vocab)));
            std::vector<std::int32_t> fixed_m1_in(prompt.begin() + 1, prompt.end());
            fixed_m1_in.push_back(ref_first);
            const std::vector<float>& fixed_h1 = tr_ref.value().final_hidden;

            // Compute fixed depth-2 and depth-3 tokens from TP=1 so all TP/DCP configs evaluate identical steps.
            auto m1_ref = cpu_ref::step_mtp_sharded_cpu(r1, st_ref, fixed_m1_in, fixed_h1.data(), true);
            ctx.check(m1_ref.ok(), "S4 run_mtp3 ref depth 1");
            std::array<std::int32_t, 2u> fixed_next_toks{};
            std::vector<float> ref_cur_h(
                m1_ref.value().hidden_out.begin() + static_cast<std::ptrdiff_t>((fixed_m1_in.size() - 1u) * D),
                m1_ref.value().hidden_out.end());
            fixed_next_toks[0] = static_cast<std::int32_t>(std::distance(
                m1_ref.value().last_logits.begin(),
                std::max_element(m1_ref.value().last_logits.begin(), m1_ref.value().last_logits.end())));
            {
                const std::array<std::int32_t, 1u> d2in{fixed_next_toks[0]};
                auto m2_ref = cpu_ref::step_mtp_sharded_cpu(r1, st_ref, d2in, ref_cur_h.data(), true);
                ctx.check(m2_ref.ok(), "S4 run_mtp3 ref depth 2");
                fixed_next_toks[1] = static_cast<std::int32_t>(std::distance(
                    m2_ref.value().last_logits.begin(),
                    std::max_element(m2_ref.value().last_logits.begin(), m2_ref.value().last_logits.end())));
            }

            auto run_mtp3 = [&](const std::vector<RankCheckpoint>& ranks, bool dcp) {
                auto st = cpu_ref::make_sharded_cpu_state(ranks, 64u, false, dcp, 4u);
                auto m1 = cpu_ref::step_mtp_sharded_cpu(ranks, st, fixed_m1_in, fixed_h1.data(), true);
                ctx.check(m1.ok(), "S4 run_mtp3 depth 1");
                std::vector<std::vector<float>> out_logits;
                out_logits.push_back(m1.value().last_logits);
                std::vector<float> cur_h(
                    m1.value().hidden_out.begin() + static_cast<std::ptrdiff_t>((fixed_m1_in.size() - 1u) * D),
                    m1.value().hidden_out.end());
                for (int d = 0; d < 2; ++d) {
                    const std::array<std::int32_t, 1u> din{fixed_next_toks[static_cast<std::size_t>(d)]};
                    auto md = cpu_ref::step_mtp_sharded_cpu(ranks, st, din, cur_h.data(), true);
                    ctx.check(md.ok(), "S4 run_mtp3 depth " + std::to_string(d + 2));
                    out_logits.push_back(md.value().last_logits);
                    cur_h = md.value().hidden_out;
                }
                return out_logits;
            };

            const auto l_tp1 = run_mtp3(r1, false);
            const auto l_tp2_nodcp = run_mtp3(r2, false);
            const auto l_tp2_dcp = run_mtp3(r2, true);
            const auto l_tp4_nodcp = run_mtp3(r4, false);
            const auto l_tp4_dcp = run_mtp3(r4, true);

            for (std::size_t d = 0u; d < 3u; ++d) {
                float d_tp2 = 0.0f, d_tp4 = 0.0f, d_dcp2 = 0.0f, d_dcp4 = 0.0f;
                for (std::size_t i = 0u; i < l_tp1[d].size(); ++i) {
                    d_tp2 = std::max(d_tp2, std::fabs(l_tp1[d][i] - l_tp2_nodcp[d][i]));
                    d_tp4 = std::max(d_tp4, std::fabs(l_tp1[d][i] - l_tp4_nodcp[d][i]));
                    d_dcp2 = std::max(d_dcp2, std::fabs(l_tp2_nodcp[d][i] - l_tp2_dcp[d][i]));
                    d_dcp4 = std::max(d_dcp4, std::fabs(l_tp4_nodcp[d][i] - l_tp4_dcp[d][i]));
                }
                ctx.check(d_tp2 < 5e-2f && d_tp4 < 5e-2f && d_dcp2 < 1e-4f && d_dcp4 < 1e-4f,
                          "S4 MTP depth " + std::to_string(d + 1u) + " TP=1/2/4 & DCP=0/1 parity (d_tp2=" +
                              std::to_string(d_tp2) + ", d_tp4=" + std::to_string(d_tp4) +
                              ", d_dcp2=" + std::to_string(d_dcp2) + ", d_dcp4=" + std::to_string(d_dcp4) + ")");
            }
        }

        // 8b. End-to-End Speculative Verify + GDP Snapshot Ring Rollback + O(1) KV/DSA Rollback:
        //     Prove 100% IDENTICAL greedy sequences + bit-identical final GDP states across
        //     ALL partial accept lengths a = {0, 1, 2, 3} on both dcp=0 and dcp=1, Native & EXL3!
        {
            const std::vector<std::int32_t> prompt = {1, 4, 9, 14, 19, 24, 29}; // len=7 > topk=3!
            const std::uint32_t gen_len = 16u;
            shelf::scheduling::SamplingConfig greedy{};
            greedy.temperature = 0.0f;

            auto verify_spec_parity = [&](const std::string& tag,
                                          const std::vector<RankCheckpoint>& ranks,
                                          bool dcp) {
                cpu_ref::ShardedCpuState st_off{};
                auto res_off = cpu_ref::speculative_generate_sharded_cpu(
                    ranks, prompt, gen_len, /*max_drafts=*/0u, greedy, false, dcp, 4u, nullptr, &st_off);
                ctx.check(res_off.ok(), "S4 " + tag + " MTP OFF greedy");
                if (!res_off.ok()) return;
                const auto& gold = res_off.value().generated_tokens;

                // Natural MTP K=3
                cpu_ref::ShardedCpuState st_nat{};
                auto res_nat = cpu_ref::speculative_generate_sharded_cpu(
                    ranks, prompt, gen_len, /*max_drafts=*/3u, greedy, false, dcp, 4u, nullptr, &st_nat);
                ctx.check(res_nat.ok() && res_nat.value().generated_tokens == gold,
                          "S4 " + tag + " natural MTP K=3 vs MTP OFF 100% IDENTICAL greedy tokens");
                ctx.check(st_nat.seq_len == st_off.seq_len,
                          "S4 " + tag + " natural MTP K=3 final seq_len matches MTP OFF");

                // Adversarial forced drafts hitting EVERY partial accept length a = 0, 1, 2, 3, 0!
                const std::int32_t V = static_cast<std::int32_t>(ranks[0].config.vocab_size);
                auto wrong = [&](std::int32_t t) { return (t + 7) % V; };
                std::vector<std::vector<std::int32_t>> forced;
                forced.push_back({wrong(gold[1]), wrong(gold[2]), wrong(gold[3])});
                forced.push_back({gold[2], wrong(gold[3]), wrong(gold[4])});
                forced.push_back({gold[4], gold[5], wrong(gold[6])});
                forced.push_back({gold[7], gold[8], gold[9]});
                forced.push_back({wrong(gold[11]), wrong(gold[12]), wrong(gold[13])});

                cpu_ref::ShardedCpuState st_adv{};
                auto res_adv = cpu_ref::speculative_generate_sharded_cpu(
                    ranks, prompt, gen_len, /*max_drafts=*/3u, greedy, false, dcp, 4u, &forced, &st_adv);
                ctx.check(res_adv.ok(), "S4 " + tag + " forced partial-accept K=3");
                if (res_adv.ok()) {
                    ctx.check(res_adv.value().generated_tokens == gold,
                              "S4 " + tag + " forced a={0,1,2,3,0} vs MTP OFF 100% IDENTICAL greedy tokens");
                    ctx.check(res_adv.value().round_accepts.size() >= 5u &&
                                  res_adv.value().round_accepts[0] == 0u &&
                                  res_adv.value().round_accepts[1] == 1u &&
                                  res_adv.value().round_accepts[2] == 2u &&
                                  res_adv.value().round_accepts[3] == 3u &&
                                  res_adv.value().round_accepts[4] == 0u,
                              "S4 " + tag + " hit exact accept pattern a={0,1,2,3,0}");
                    bool gdp_exact = (st_adv.seq_len == st_off.seq_len);
                    for (std::size_t r = 0u; r < st_off.gdp_ssm.size() && gdp_exact; ++r) {
                        for (std::size_t gi = 0u; gi < st_off.gdp_ssm[r].size() && gdp_exact; ++gi) {
                            if (st_adv.gdp_ssm[r][gi] != st_off.gdp_ssm[r][gi] ||
                                st_adv.gdp_q_conv[r][gi] != st_off.gdp_q_conv[r][gi] ||
                                st_adv.gdp_k_conv[r][gi] != st_off.gdp_k_conv[r][gi] ||
                                st_adv.gdp_v_conv[r][gi] != st_off.gdp_v_conv[r][gi]) {
                                gdp_exact = false;
                            }
                        }
                    }
                    ctx.check(gdp_exact,
                              "S4 " + tag + " GDP SSM + Conv states BIT-IDENTICAL after a={0,1,2,3,0} rollbacks");
                }

                // Exact Unbiased Speculative Sampling Coupling (temperature=1.0, top_p=1.0, min_p=0.005)!
                shelf::scheduling::SamplingConfig stoch{};
                stoch.temperature = 1.0f;
                stoch.top_p = 1.0f;
                stoch.min_p = 0.005f;
                stoch.top_k = 0u;
                stoch.seed = 0x51a9e4ull;
                auto s_off = cpu_ref::speculative_generate_sharded_cpu(
                    ranks, prompt, 12u, 0u, stoch, false, dcp, 4u);
                auto s_on = cpu_ref::speculative_generate_sharded_cpu(
                    ranks, prompt, 12u, 3u, stoch, false, dcp, 4u);
                ctx.check(s_off.ok() && s_on.ok() &&
                              s_off.value().generated_tokens == s_on.value().generated_tokens,
                          "S4 " + tag + " exact unbiased Gumbel-Max sampling coupling (T=1.0,min_p=0.005) 100% match");
            };

            auto nat_tp1 = load_ranks_with_mtp(td_mtp_nat.path, 1u, Mxfp8Mode::Off);
            auto nat_tp2 = load_ranks_with_mtp(td_mtp_nat.path, 2u, Mxfp8Mode::Off);
            auto nat_tp4 = load_ranks_with_mtp(td_mtp_nat.path, 4u, Mxfp8Mode::Off);
            auto exl_tp2 = load_ranks_with_mtp(td_mtp_exl3.path, 2u, Mxfp8Mode::Off);

            verify_spec_parity("Native-TP1-dcp0", nat_tp1, false);
            verify_spec_parity("Native-TP2-dcp0", nat_tp2, false);
            verify_spec_parity("Native-TP2-dcp1", nat_tp2, true);
            verify_spec_parity("Native-TP4-dcp1", nat_tp4, true);
            verify_spec_parity("EXL3-TP2-dcp1", exl_tp2, true);
        }

        // 8c. Unified Host Dyn-K Budget Scaling (c=1..16), Margin Early-Stop, Top-2 Merge & Graph Keys
        {
            auto completes = [](bool use_tickets) {
                std::array<std::uint32_t, 2> next{};
                std::array<std::array<std::uint32_t, kMistral5P2pMaxBarriers>, 2> epochs{};
                auto flags = epochs;
                for (auto& e : epochs) e.fill(UINT32_MAX - 1u);
                flags = epochs;
                for (unsigned rows : {2u, 1u, 4u, 32u, 64u, 7u, 3u, 16u, 2u}) {
                    for (unsigned step = 0; step < rows; ++step) {
                        std::array<unsigned, 2> ids{};
                        for (unsigned rank : {0u, 1u}) {
                            const auto block = rank == 0u ? step : rows - 1u - step;
                            const auto row = use_tickets ? p2p_direct_row(block, rows, [&](unsigned limit) {
                                const auto ticket = next[rank];
                                next[rank] = ticket >= limit ? 0u : ticket + 1u;
                                return ticket;
                            }) : block;
                            const auto id = (kMistral5P2pMaxBarriers - 1u + row) % kMistral5P2pMaxBarriers;
                            ids[rank] = id;
                            flags[1u - rank][id] = ++epochs[rank][id];
                        }
                        for (unsigned rank : {0u, 1u}) {
                            const auto id = ids[rank];
                            if (!p2p_epoch_reached(flags[rank][id], epochs[rank][id])) return false;
                        }
                    }
                    if (next[0] || next[1]) return false;
                }
                return epochs[0] == epochs[1];
            };
            ctx.check(!completes(false), "各ランクで 1 CTA ずつ逆順に実行すると物理行の相互待ちになる");
            ctx.check(completes(true), "実行順に行を割り当てるとバリア番号と世代の周回後も進行する");
            ctx.check(!p2p_epoch_reached(UINT32_MAX, 0u) && p2p_epoch_reached(0u, UINT32_MAX),
                      "世代が周回しても前回の通知を受理しない");
            ctx.check(!p2p_split_rows_valid(0u) && p2p_split_rows_valid(64u) &&
                      !p2p_split_rows_valid(65u) && !p2p_split_rows_valid(kMistral5P2pMaxBarriers),
                      "潜在表現を受信する前の共有出力の送信で同期領域を再利用しない");
            ctx.check(needs_p2p_chunk_barrier(2, false, true) &&
                      needs_p2p_chunk_barrier(2, true, false) &&
                      needs_p2p_chunk_barrier(4, true, true) &&
                      !needs_p2p_chunk_barrier(2, true, true),
                      "TP=2 で全ランクの結果を同期取得するバッチだけ末尾バリアを省く");
            for (unsigned first : {0u, 1u}) {
                RankBarrier joined(2);
                std::array<unsigned, 2> inbox{};
                std::array<bool, 2> valid{true, true};
                auto rank_step = [&](unsigned rank) {
                    for (unsigned round = 1; round <= 128; ++round) {
                        inbox[1 - rank] = round;
                        if (!joined.arrive_and_wait()) return;
                        if (rank != first) std::this_thread::yield();
                        if (inbox[rank] != round) valid[rank] = false;
                        if (needs_p2p_chunk_barrier(2, true, true)) valid[rank] = false;
                        if (!joined.arrive_and_wait()) return;
                    }
                };
                std::thread peer(rank_step, 1u);
                rank_step(0);
                peer.join();
                ctx.check(valid[0] && valid[1] && inbox[0] == 128 && inbox[1] == 128,
                          "両ランクの読出し完了後に次のバッチで受信領域を再利用する");
            }

            DynKPolicyConfig pol{};
            pol.enabled = true;
            pol.max_drafts = 3u;
            pol.verify_row_budget = 12u;
            pol.margin_stop_threshold = 0.50f;

            std::vector<shelf::runtime::SpecSessionBudgetState> s1(1u);
            const auto p1 = plan_mistral5_dyn_k(s1, pol);
            ctx.check(!p1.ar_fallback && p1.per_session_k.size() == 1u && p1.per_session_k[0] == 3u,
                      "S4 Dyn-K c=1 allocates full K=3");

            std::vector<shelf::runtime::SpecSessionBudgetState> s4(4u);
            const auto p4 = plan_mistral5_dyn_k(s4, pol);
            std::uint64_t sum4 = 0u;
            for (const auto k : p4.per_session_k) sum4 += k;
            ctx.check(!p4.ar_fallback && sum4 > 0u && sum4 <= 8u,
                      "S4 Dyn-K c=4 scales cleanly within verify row budget");

            std::vector<shelf::runtime::SpecSessionBudgetState> s8(8u);
            const auto p8 = plan_mistral5_dyn_k(s8, pol);
            std::uint64_t sum8 = 0u;
            for (const auto k : p8.per_session_k) sum8 += k;
            ctx.check(sum8 <= 4u, "S4 Dyn-K c=8 caps extra verify rows strictly");

            std::vector<shelf::runtime::SpecSessionBudgetState> s16(16u);
            const auto p16 = plan_mistral5_dyn_k(s16, pol);
            std::uint64_t sum16 = 0u;
            for (const auto k : p16.per_session_k) sum16 += k;
            ctx.check(p16.ar_fallback && sum16 == 0u,
                      "S4 Dyn-K c=16 cleanly falls back to AR (K=0, zero overhead)");

            std::vector<shelf::runtime::SpecSessionBudgetState> s17(17u);
            auto wide_policy = pol;
            wide_policy.verify_row_budget = 0u;
            ctx.check(plan_mistral5_dyn_k(s17, pol).ar_fallback,
                      "17 件でも明示した 12 行の予算を無視しない");
            const auto p17 = plan_mistral5_dyn_k(s17, wide_policy);
            std::uint64_t sum17 = 0u;
            for (const auto k : p17.per_session_k) sum17 += k;
            ctx.check(!p17.ar_fallback && sum17 == 34u && p17.budget_plan.total_rows == 51u,
                      "S4 Dyn-K c=17 keeps K=2 within 64 rows");

            std::vector<shelf::runtime::SpecSessionBudgetState> s32(32u);
            const auto p32 = plan_mistral5_dyn_k(s32, wide_policy);
            std::uint64_t sum32 = 0u;
            for (const auto k : p32.per_session_k) sum32 += k;
            ctx.check(!p32.ar_fallback && sum32 == 32u && p32.budget_plan.total_rows == 64u &&
                      std::all_of(p32.per_session_k.begin(), p32.per_session_k.end(),
                                  [](std::uint32_t k) { return k == 1u; }),
                      "S4 Dyn-K c=32 uses K=1 and exactly 64 verify rows");
            auto fixed_pol = pol;
            fixed_pol.enabled = false;
            const auto fixed32 = plan_mistral5_dyn_k(s32, fixed_pol);
            ctx.check(fixed32.budget_plan.total_rows == 64u &&
                      std::all_of(fixed32.per_session_k.begin(), fixed32.per_session_k.end(),
                                  [](std::uint32_t k) { return k == 1u; }),
                      "S4 fixed K c=32 is capped at K=1 without AR fallback");
            ctx.check(mistral5_draft_k_cap(16u, 17u) == 0u &&
                      mistral5_draft_k_cap(16u, 64u) == 3u &&
                      mistral5_draft_k_cap(17u, 64u) == 2u &&
                      mistral5_draft_k_cap(32u, 64u) == 1u &&
                      mistral5_draft_k_cap(33u, 64u) == 0u,
                      "S4 row-budget cap applies to every batch size");
            const auto fixed16_limited = plan_mistral5_dyn_k(s16, fixed_pol, 17u);
            ctx.check(fixed16_limited.ar_fallback && fixed16_limited.budget_plan.total_rows == 16u &&
                      std::all_of(fixed16_limited.per_session_k.begin(), fixed16_limited.per_session_k.end(),
                                  [](std::uint32_t k) { return k == 0u; }),
                      "S4 fixed K c=16 with 17 rows falls back instead of zero-draft verify");
            const auto fixed16_full = plan_mistral5_dyn_k(s16, fixed_pol, 64u);
            ctx.check(!fixed16_full.ar_fallback && fixed16_full.budget_plan.total_rows == 64u &&
                      std::all_of(fixed16_full.per_session_k.begin(), fixed16_full.per_session_k.end(),
                                  [](std::uint32_t k) { return k == 3u; }),
                      "S4 fixed K c=16 retains K=3 with 64 rows");
            const auto dyn16_limited = plan_mistral5_dyn_k(s16, pol, 17u);
            ctx.check(dyn16_limited.ar_fallback &&
                      std::all_of(dyn16_limited.per_session_k.begin(), dyn16_limited.per_session_k.end(),
                                  [](std::uint32_t k) { return k == 0u; }),
                      "S4 Dyn-K c=16 with 17 rows is consistent AR fallback");
            std::vector<shelf::runtime::SpecSessionBudgetState> s33(33u);
            const auto fixed33 = plan_mistral5_dyn_k(s33, fixed_pol);
            ctx.check(fixed33.ar_fallback && fixed33.budget_plan.total_rows == 33u &&
                      fixed33.budget_plan.speculating_sessions == 0u &&
                      std::all_of(fixed33.per_session_k.begin(), fixed33.per_session_k.end(),
                                  [](std::uint32_t k) { return k == 0u; }),
                      "S4 fixed K cap=0 is consistent AR fallback");
            std::vector<shelf::runtime::SpecSessionBudgetState> s64(64u);
            const auto fixed64 = plan_mistral5_dyn_k(s64, fixed_pol);
            ctx.check(fixed64.ar_fallback && fixed64.budget_plan.total_rows == 64u &&
                      fixed64.budget_plan.speculating_sessions == 0u,
                      "S4 fixed K cap=0 also falls back at 64 sessions");
            auto no_draft_pol = fixed_pol;
            no_draft_pol.max_drafts = 0u;
            const auto no_draft = plan_mistral5_dyn_k(s32, no_draft_pol);
            ctx.check(no_draft.ar_fallback && no_draft.budget_plan.total_rows == 32u &&
                      no_draft.budget_plan.speculating_sessions == 0u,
                      "S4 zero-draft plan is consistent AR fallback");
            shelf::scheduling::SamplingConfig topology{};
            topology.temperature = 1.0f;
            topology.top_p = 0.95f;
            topology.min_p = 0.05f;
            ctx.check(gpu_gumbel_row_eligible_for_topology(topology, 2u, true) &&
                      !gpu_gumbel_row_eligible_for_topology(topology, 2u, false) &&
                      gpu_gumbel_row_eligible_for_topology(topology, 1u, false),
                      "S4 Top-P requires P2P only for multi-rank GPU gather");
            Mistral5BatchDescriptor wide_desc{};
            wide_desc.token_ids[kMistral5MaxBatchRows - 1u] = 7;
            wide_desc.row_slot[kMistral5MaxBatchRows - 1u] = 31u;
            wide_desc.lane_slot[kMistral5MaxConcurrentRequests - 1u] = 31u;
            P2pAbort wide_abort{};
            wide_abort.records[kMaxTpRanks * kMistral5MaxBatchRows - 1u].peer = 1u;
            ctx.check(wide_desc.token_ids[kMistral5MaxBatchRows - 1u] == 7 &&
                      wide_desc.row_slot[kMistral5MaxBatchRows - 1u] == 31u &&
                      wide_desc.lane_slot[kMistral5MaxConcurrentRequests - 1u] == 31u &&
                      wide_abort.records[kMaxTpRanks * kMistral5MaxBatchRows - 1u].peer == 1u,
                      "S4 c=32 descriptors and abort records cover the full hardware boundary");
            float dummy = 0;
            ctx.check(launch_gather_logits(nullptr, nullptr, 0, 0, 0, 0, 0, 0, 0, nullptr) == hipSuccess &&
                      launch_gather_logits(nullptr, &dummy, 1, 0, 1, 1, 514, 257, 0, nullptr) == hipErrorInvalidValue &&
                      launch_gather_logits(&dummy, &dummy, 64, 1, 64, 64, 514, 257, 0, nullptr) == hipErrorInvalidValue &&
                      launch_gather_logits(&dummy, &dummy, 64, 0, 64, 63, 514, 257, 0, nullptr) == hipErrorInvalidValue &&
                      launch_gather_logits(&dummy, &dummy, 64, 0, 64, 64, 514, 257, 258, nullptr) == hipErrorInvalidValue &&
                      launch_gather_logits(&dummy, &dummy, 65, 0, 65, 65, 514, 257, 0, nullptr) == hipErrorInvalidValue,
                      "集約先・送信元・語彙境界の超過は起動前に拒否する");
            ctx.check(mistral5_mtp_history_fits(60, 4, 1024) &&
                      !mistral5_mtp_history_fits(64, 1, 1024) &&
                      !mistral5_mtp_history_fits(61, 4, 64) &&
                      !mistral5_mtp_history_fits(31, 2, 32) &&
                      !mistral5_mtp_history_fits(0, kGdpSnapshotSlots + 1u, 64),
                      "16 件で各 4 行を受理した直後の新規レーンと履歴境界を検査する");
            bool bounded = true;
            for (unsigned n = 1; n <= 32; ++n) {
                std::vector<shelf::runtime::SpecSessionBudgetState> sessions(n);
                for (unsigned limit = n; limit <= 64; ++limit) {
                    for (auto policy : {wide_policy, fixed_pol}) {
                        const auto plan = plan_mistral5_dyn_k(sessions, policy, limit);
                        unsigned total = n;
                        for (auto k : plan.per_session_k) total += k;
                        bounded &= total <= limit && total == plan.budget_plan.total_rows &&
                                   plan.ar_fallback == (total == n);
                    }
                }
            }
            ctx.check(bounded, "1〜32 件の全行数上限で固定 K と Dyn-K が検証領域に収まる");
            const float inf = std::numeric_limits<float>::infinity();
            const float nan = std::numeric_limits<float>::quiet_NaN();
            std::vector<float> scores(514, -inf);
            std::int32_t token = -1;
            auto sample = [&] {
                return shelf::runtime::sample_gumbel_coupled_host(
                    scores.data(), scores.size(), topology, 0u, token).ok();
            };
            ctx.check(!sample(), "全語彙が負の無限大の行を拒否する");
            scores[257] = 4.0f;
            ctx.check(sample() && token == 257 && !gpu_gumbel_row_eligible_for_topology(topology, 4, true),
                      "片側だけに有効な語彙がある場合と TP=4 の経路選択");
            for (float invalid : {inf, nan}) {
                scores[256] = invalid;
                ctx.check(!sample(), "NaN と正の無限大を拒否する");
            }
            scores[256] = 4.0f;
            for (float invalid : {-0.1f, 0.0f, 1.1f, nan}) {
                topology.top_p = invalid;
                ctx.check(!sample() && !gpu_gumbel_row_eligible_for_topology(topology, 2, true),
                          "無効な Top-P を拒否する");
            }
            topology.top_p = 1.0f;
            for (float invalid : {-0.1f, 1.1f, nan}) {
                topology.min_p = invalid;
                ctx.check(!sample() && !gpu_gumbel_row_eligible_for_topology(topology, 2, true),
                          "無効な Min-P を拒否する");
            }
            topology.temperature = 0.0f;
            topology.min_p = 1.0f;
            ctx.check(sample() && token == 256 && gpu_gumbel_row_eligible_for_topology(topology, 2, false),
                      "温度 0 では語彙境界の同点を小さい ID で解決する");
            const auto p33 = plan_mistral5_dyn_k(s33, pol);
            ctx.check(p33.ar_fallback && p33.budget_plan.total_rows == 33u,
                      "S4 Dyn-K rejects rows above the 64-row hardware contract");

            std::vector<shelf::runtime::SpecSessionBudgetState> cold(1u);
            cold[0].observe_round(0u, 3u);
            cold[0].observe_round(0u, 3u);
            const auto pcold = plan_mistral5_dyn_k(cold, pol);
            ctx.check(pcold.per_session_k[0] > 0u,
                      "S4 Dyn-K does not prematurely collapse to K=0 after 2 cold-start rounds");

            std::vector<shelf::runtime::SpecSessionBudgetState> slow(1u);
            for (int r = 0; r < 8; ++r) {
                slow[0].observe_round(0u, 3u);
            }
            for (int r = 2; r < 4; ++r) cold[0].observe_round(0u, 3u);
            ctx.check(plan_mistral5_dyn_k(cold, pol).per_session_k[0] == 1u,
                      "Dyn-K は 4 回の全棄却後も 1 個を試す");
            for (int r = 0; r < 4; ++r) cold[0].observe_round(1u, 1u);
            ctx.check(plan_mistral5_dyn_k(cold, pol).per_session_k[0] == 3u,
                      "受理率が回復すると Dyn-K は 3 個に戻る");
            const auto pslow = plan_mistral5_dyn_k(slow, pol);
            ctx.check(pslow.per_session_k[0] == 0u,
                      "S4 Dyn-K drops to K=0 after sustained 8-round acceptance collapse");

            ctx.check(should_early_stop_draft_margin(1u, 3u, 0.40f, pol),
                      "S4 Dyn-K early-stops depth 2 when margin < 0.50");
            ctx.check(!should_early_stop_draft_margin(1u, 3u, 0.60f, pol),
                      "S4 Dyn-K continues to depth 2 when margin >= 0.50");
            ctx.check(should_early_stop_draft_margin(2u, 3u, 0.65f, pol),
                      "S4 Dyn-K early-stops depth 3 under tighter depth-2 threshold (0.75)");
            ctx.check(!should_early_stop_draft_margin(2u, 3u, 0.85f, pol),
                      "S4 Dyn-K continues to depth 3 when margin >= 0.75");

            const std::array<float, 4u> v0 = {3.5f, 5.0f, 5.0f, 4.0f};
            const std::array<std::int32_t, 4u> i0 = {10, 200, 100, 300};
            const std::array<float, 4u> v1 = {3.0f, 4.9f, 2.0f, 3.9f};
            const std::array<std::int32_t, 4u> i1 = {11, 201, 101, 301};
            float gv0 = 0.0f, gv1 = 0.0f;
            std::int32_t gi0 = -1, gi1 = -1;
            merge_tp_top2(v0, i0, v1, i1, gv0, gi0, gv1, gi1);
            ctx.check(gv0 == 5.0f && gi0 == 100 && gv1 == 5.0f && gi1 == 200,
                      "S4 merge_tp_top2 deterministic lowest-id tie-breaking across TP=4");

            const auto k_dec1 = make_graph_key(1u, false, true, true, false, false, false, false);
            const auto k_ver4 = make_graph_key(4u, true, true, true, false, true, false, false);
            const auto k_mtp1 = make_graph_key(1u, true, false, true, false, false, true, true);
            const auto k_mtp3 = make_graph_key(3u, true, false, true, true, false, true, true);
            ctx.check(!(k_dec1 == k_ver4) && !(k_ver4 == k_mtp1) && !(k_mtp1 == k_mtp3),
                      "S4 graph keys cleanly distinguish Decode T=1, Verify T=2..4, and MTP Draft K=1..3");

            MtpStats ms_pos{};
            ms_pos.record_round(3u, 3u, 0u, 1u, false);
            ms_pos.record_round(3u, 3u, 1u, 2u, false);
            ms_pos.record_round(3u, 3u, 2u, 3u, false);
            ms_pos.record_round(3u, 3u, 3u, 4u, false);
            ms_pos.record_round(2u, 1u, 1u, 2u, true);
            ctx.check(ms_pos.pos_drafted[0] == 5u && ms_pos.pos_drafted[1] == 4u && ms_pos.pos_drafted[2] == 4u &&
                          ms_pos.pos_accepted[0] == 4u && ms_pos.pos_accepted[1] == 2u && ms_pos.pos_accepted[2] == 1u &&
                          std::fabs(ms_pos.pos_accept_rate(0u) - 0.8) < 1e-9 &&
                          std::fabs(ms_pos.pos_accept_rate(1u) - 0.5) < 1e-9 &&
                          std::fabs(ms_pos.pos_accept_rate(2u) - 0.25) < 1e-9,
                      "S4 MtpStats per-position drafted/accepted/accept_rate accounting");

            {
                auto r_norm = load_ranks_with_mtp(td_mtp_nat.path, 1u, Mxfp8Mode::Off);
                ctx.check(r_norm.size() == 1u && r_norm[0].final_norm.dtype == shelf::io::SType::BF16,
                          "S4 final_hidden sensitivity load");
                if (r_norm.size() == 1u && r_norm[0].final_norm.dtype == shelf::io::SType::BF16) {
                    const std::size_t D = r_norm[0].config.dim;
                    auto r_scaled = load_ranks_with_mtp(td_mtp_nat.path, 1u, Mxfp8Mode::Off);
                    auto* nw = reinterpret_cast<std::uint16_t*>(r_scaled[0].final_norm.bytes.data());
                    const auto f32_to_bf16_u16 = [](float x) -> std::uint16_t {
                        std::uint32_t bits = 0u;
                        std::memcpy(&bits, &x, sizeof(bits));
                        const std::uint32_t lsb = (bits >> 16u) & 1u;
                        return static_cast<std::uint16_t>((bits + 0x7fffu + lsb) >> 16u);
                    };
                    for (std::size_t d = 0u; d < D; ++d) {
                        nw[d] = f32_to_bf16_u16(d < (D / 2u) ? 0.25f : 4.0f);
                    }
                    const std::vector<std::int32_t> p = {1, 5, 11, 17};
                    auto st0 = cpu_ref::make_sharded_cpu_state(r_norm, 32u, false, false, 4u);
                    auto st1 = cpu_ref::make_sharded_cpu_state(r_scaled, 32u, false, false, 4u);
                    auto t0 = cpu_ref::step_target_sharded_cpu(r_norm, st0, p, false);
                    auto t1 = cpu_ref::step_target_sharded_cpu(r_scaled, st1, p, false);
                    ctx.check(t0.ok() && t1.ok(), "S4 final_hidden sensitivity target forward");
                    if (t0.ok() && t1.ok()) {
                        float h_diff = 0.0f;
                        for (std::size_t i = 0u; i < t0.value().final_hidden.size(); ++i) {
                            h_diff = std::max(h_diff, std::fabs(t0.value().final_hidden[i] - t1.value().final_hidden[i]));
                        }
                        std::vector<std::int32_t> mtp_toks(p.begin() + 1, p.end());
                        mtp_toks.push_back(23);
                        auto m0 = cpu_ref::step_mtp_sharded_cpu(r_norm, st0, mtp_toks, t0.value().final_hidden.data(), true);
                        auto m1 = cpu_ref::step_mtp_sharded_cpu(r_scaled, st1, mtp_toks, t1.value().final_hidden.data(), true);
                        float l_diff = 0.0f;
                        if (m0.ok() && m1.ok()) {
                            for (std::size_t i = 0u; i < m0.value().last_logits.size(); ++i) {
                                l_diff = std::max(l_diff, std::fabs(m0.value().last_logits[i] - m1.value().last_logits[i]));
                            }
                        }
                        ctx.check(h_diff > 0.1f && l_diff > 1e-3f,
                                  "S4 MTP input propagates non-uniform norm.weight via final_hidden (h_diff=" +
                                      std::to_string(h_diff) + ", l_diff=" + std::to_string(l_diff) + ")");
                    }
                }
            }
        }

        // 8d. Real 95B 3.25 bpw + MTP + GDP 4-slot Snapshot Ring + DCP VRAM Residency Checks
        {
            auto cfg_res = parse_config_json(build_real_72l_params_json());
            ctx.check(cfg_res.ok(), "S4 parse real 95B config");
            if (cfg_res.ok()) {
                Mistral5Config exl3_325 = cfg_res.value();
                exl3_325.routed_expert_format = RoutedExpertFormat::Exl3Int8;
                exl3_325.exl3.detected = true;
                exl3_325.exl3.routed_w1_bpw = 3.0f;
                exl3_325.exl3.routed_w2_bpw = 3.5f;
                exl3_325.exl3.trunk_bpw = 6.0f;
                exl3_325.exl3.latent_bf16 = true;
                exl3_325.exl3.dsa_wq_b_bf16 = true;
                exl3_325.exl3.embed_format = MatrixStorageFormat::Int8W32;
                exl3_325.exl3.lm_head_format = MatrixStorageFormat::Int8W32;
                exl3_325.mtp.enabled = true;
                exl3_325.mtp.n_layers = 1u;
                exl3_325.mtp.depth = 3u;
                exl3_325.mtp.is_moe = true;
                exl3_325.mtp.shortcut_moe = true;
                exl3_325.mtp.dsa = exl3_325.dsa;
                exl3_325.mtp.dsa.fp8_kv_cache = false;

                constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
                constexpr double kMiB = 1024.0 * 1024.0;

                auto tp2 = plan_tp_sharding(exl3_325, 2u, 0u);
                ctx.check(tp2.ok(), "S4 95B TP=2 plan");
                if (tp2.ok()) {
                    const auto& plan = tp2.value();
                    ctx.check(use_replicated_tp2_wmma(exl3_325, plan),
                              "TP=2 replicated MQA uses two page groups");
                    const auto split = estimate_rank_vram_breakdown(
                        exl3_325, plan, 4096u, 64u, false, DcpMode::Off, 1u, true);
                    auto other = exl3_325;
                    other.head_dim = 128u;
                    const auto scalar = estimate_rank_vram_breakdown(
                        other, plan, 4096u, 64u, false, DcpMode::Off, 1u, true);
                    ctx.check(!use_replicated_tp2_wmma(other, plan) &&
                              split.workspace_bytes == scalar.workspace_bytes +
                                  64u * 16u * 257u * sizeof(float) +
                                  64u * plan.local_attn_heads * (256u - 128u) * sizeof(shelf::bf16_t),
                              "TP=2 replicated MQA reserves partial outputs, LSE, and proposal Q");
                    for (const std::uint32_t seq : {262144u, 524288u, 1048576u}) {
                        const auto br = estimate_rank_vram_breakdown(
                            exl3_325, tp2.value(), seq, 64u, false, DcpMode::On, 1u, /*include_mtp_kv=*/true);
                        const double tot_gib = static_cast<double>(br.total_bytes) / kGiB;
                        const double snap_mib = static_cast<double>(br.gdp_snapshot_ring_bytes) / kMiB;
                        ctx.check(br.mtp_weight_bytes > 0u && br.mtp_kv_dsa_bytes > 0u &&
                                      snap_mib > 12.5 * kGdpSnapshotSlots && snap_mib < 15.0 * kGdpSnapshotSlots && tot_gib < 29.0,
                                  "S4 95B EXL3 3.25bpw+MTP+Snap+DCP 2xR9700 fits @seq=" +
                                      std::to_string(seq) + " (total=" + std::to_string(tot_gib) +
                                      " GiB, snap=" + std::to_string(snap_mib) + " MiB)");
                    }

                    for (const std::uint32_t t_rows : {1u, 7u, 64u, 65u, 256u, 512u, 513u}) {
                        const std::uint32_t total_assign = t_rows * 10u;
                        const std::uint32_t cap = moe_max_group_capacity(t_rows, 10u, 512u);
                        std::uint32_t worst = 0u;
                        const std::uint32_t max_active = std::min(512u, total_assign);
                        for (std::uint32_t active = 1u; active <= max_active; ++active) {
                            const std::uint32_t rem = total_assign - active;
                            const std::uint32_t groups = active + (rem / 16u);
                            if (groups > worst) worst = groups;
                        }
                        ctx.check(cap >= worst && cap <= total_assign,
                                  "A646 moe_max_group_capacity tight bound at T=" + std::to_string(t_rows));
                        std::size_t off = 0u;
                        std::size_t covered = 0u;
                        std::uint32_t chunks = 0u;
                        while (off < t_rows) {
                            const std::size_t n = std::min<std::size_t>(kDefaultMistral5MaxBatchRows, t_rows - off);
                            covered += n;
                            off += n;
                            ++chunks;
                        }
                        ctx.check(covered == t_rows &&
                                  chunks == (t_rows + kDefaultMistral5MaxBatchRows - 1u) / kDefaultMistral5MaxBatchRows,
                                  "A646 chunk split exact coverage at T=" + std::to_string(t_rows));
                    }
                    ctx.check(moe_max_group_capacity(512u, 10u, 512u) == 800u,
                              "A646 moe_max_group_capacity(512,10,512) == 800");

                    const auto exl3_48k = estimate_rank_vram_breakdown(
                        exl3_325, tp2.value(), 49152u, kDefaultMistral5MaxBatchRows, false, DcpMode::On, 1u, true);
                    const auto exl3_128k = estimate_rank_vram_breakdown(
                        exl3_325, tp2.value(), 131072u, kDefaultMistral5MaxBatchRows, false, DcpMode::On, 1u, true);
                    ctx.check(static_cast<double>(exl3_48k.total_bytes) / kGiB < 25.0 &&
                              static_cast<double>(exl3_128k.total_bytes) / kGiB < 26.5,
                              "A646 EXL3 3.25bpw TP=2 M=512 fits 48K-128K DCP");

                    Mistral5Config native_cfg = cfg_res.value();
                    native_cfg.mtp.enabled = false;
                    const auto native_tp2 = plan_tp_sharding(native_cfg, 2u, 0u);
                    ctx.check(native_tp2.ok(), "A646 Native 95B TP=2 plan");
                    if (native_tp2.ok()) {
                        const auto nat_48k = estimate_rank_vram_breakdown(
                            native_cfg, native_tp2.value(), 49152u, kDefaultMistral5MaxBatchRows,
                            false, DcpMode::On, 1u, false);
                        ctx.check(static_cast<double>(nat_48k.total_bytes) / kGiB < 30.8,
                                  "A646 Native MXFP4 TP=2 M=512 fits 48K DCP in 32 GiB R9700");
                    }
                }

                auto tp4 = plan_tp_sharding(exl3_325, 4u, 0u);
                ctx.check(tp4.ok(), "S4 95B TP=4 plan");
                if (tp4.ok()) {
                    for (const std::uint32_t seq : {262144u, 524288u, 1048576u}) {
                        const auto br = estimate_rank_vram_breakdown(
                            exl3_325, tp4.value(), seq, 64u, false, DcpMode::On, 1u, /*include_mtp_kv=*/true);
                        const double tot_gib = static_cast<double>(br.total_bytes) / kGiB;
                        const double snap_mib = static_cast<double>(br.gdp_snapshot_ring_bytes) / kMiB;
                        ctx.check(br.mtp_weight_bytes > 0u && br.mtp_kv_dsa_bytes > 0u &&
                                      snap_mib > 6.25 * kGdpSnapshotSlots && snap_mib < 7.5 * kGdpSnapshotSlots && tot_gib < 18.0,
                                  "S4 95B EXL3 3.25bpw+MTP+Snap+DCP 4xR9700 fits @seq=" +
                                      std::to_string(seq) + " (total=" + std::to_string(tot_gib) +
                                      " GiB, snap=" + std::to_string(snap_mib) + " MiB)");
                    }
                }
            }
        }
    }

    {
        SlotPagePool pool;
        ctx.check(pool.init(3, 128, 16, 2, 6).ok(), "radix DCP pool");
        pool.configure_prefix_cache({3, 32, 4096});
        std::vector<std::int32_t> a(65, 7);
        auto b = a;
        b[41] = 9;
        auto save = [&](std::uint32_t id, const auto& tokens, std::uint32_t n) {
            ctx.check(pool.ensure_pages(id, n).ok(), "radix reserve");
            pool.slot(id).seq_len = n;
            pool.save_prefix(id, std::span(tokens).first(n), tokens[n], {std::byte(n)});
        };
        ctx.check(pool.acquire_slot(65, 1).ok(), "radix cold admission");
        save(0, a, 32);
        save(0, a, 64);
        ctx.check(pool.stats().used_pages == 4 && pool.prefix_entries() == 2, "radix nested sharing");
        ctx.check(pool.acquire_slot(65, 1).ok(), "radix branch admission");
        auto* hit = pool.attach_prefix(1, b);
        ctx.check(hit && hit->position == 32 && hit->state.front() == std::byte(32) &&
                  pool.slot(0).local_pages[1][0] == pool.slot(1).local_pages[1][0], "radix branch LPM");
        save(1, b, 64);
        ctx.check(pool.stats().used_pages == 6 && pool.stats().banker_safe, "radix suffix isolation");
        std::vector<std::byte> reuse;
        ctx.check(!pool.reserve_prefix(std::span(b).first(64), 1, &reuse) &&
                  pool.prefix_evictions() == 0 && reuse.empty(), "radix duplicate skips transfer before eviction");
        const auto prev = pool.slot(1).local_pages[1].back();
        auto copy = pool.make_tail_writable(1);
        ctx.check(copy.ok() && copy.value().rank == 1 && copy.value().src == prev &&
                  copy.value().dst != prev && pool.stats().used_pages == 7, "radix MTP tail COW");
        ctx.check(pool.release_slot(1).ok() && pool.release_slot(0).ok() && pool.stats().cached_pages == 6,
                  "radix cancel");
        ctx.check(pool.acquire_slot(65, 1).ok(), "radix reacquire");
        hit = pool.attach_prefix(0, b);
        ctx.check(hit && hit->position == 64 && pool.slot(0).local_pages[1].back() == prev,
                  "radix shared tail immutable");
        ctx.check(pool.release_slot(0).ok() && pool.acquire_slot(64, 1).ok(), "radix exact prompt");
        hit = pool.attach_prefix(0, std::span(a).first(64));
        ctx.check(hit && hit->position == 32, "radix leave logits suffix");
        auto c = a;
        c[0] = 13;
        ctx.check(pool.release_slot(0).ok() && pool.acquire_slot(65, 1).ok(), "radix unrelated prompt");
        ctx.check(!pool.attach_prefix(0, c), "radix miss");
        ctx.check(pool.reserve_prefix(std::span(c).first(32), 1, &reuse) && reuse.size() == 1 &&
                  reuse.front() == std::byte(64), "radix recycle evicted payload");
        save(0, c, 32);
        ctx.check(pool.prefix_evictions() == 1 && pool.prefix_entries() == 3, "radix LRU limit");
        ctx.check(pool.release_slot(0).ok() && pool.acquire_slot(65, 1).ok(), "radix lookup after eviction");
        hit = pool.attach_prefix(0, a);
        ctx.check(hit && hit->position == 32, "radix LRU preserves recent ancestor");
        pool.clear_prefix_cache();
        ctx.check(pool.stats().used_pages == 2 && pool.stats().cached_pages == 0 && pool.prefix_bytes() == 0, "radix active pages survive eviction");
        ctx.check(pool.release_slot(0).ok() && pool.stats().used_pages == 0, "radix no leaked pages");
        pool.configure_prefix_cache({1, 0, 16});
        ctx.check(!pool.reserve_prefix(std::span(a).first(16), 17) &&
                  !pool.reserve_prefix(std::span(a).first(15), 1), "radix byte and alignment limits");
        ctx.check(pool.init(1, 80, 16, 1, 5).ok(), "radix tight single slot");
        pool.configure_prefix_cache({4, 16, 4096});
        ctx.check(pool.acquire_slot(65, 15).ok() && pool.uses_page_table(), "radix c1 paged admission");
        save(0, a, 64);
        ctx.check(pool.release_slot(0).ok() && pool.acquire_slot(65, 15).ok() &&
                  pool.ensure_pages(0, 80).ok() && pool.prefix_entries() == 0 &&
                  pool.stats().free_pages == 0 && pool.stats().banker_safe, "radix reclaim for decode");
        save(0, b, 64);
        auto tight = pool.make_tail_writable(0);
        ctx.check(tight.ok() && tight.value().src < 0 && pool.prefix_entries() == 0,
                  "radix tight pool can recycle tail");
        pool.reset_all();
        ctx.check(pool.stats().used_pages == 0 && pool.prefix_bytes() == 0 && !pool.uses_page_table(),
                  "radix reset releases all");
    }

    {
        SlotPagePool pool;
        ctx.check(pool.init(8u, 4096u, 64u, 2u, 256u).ok(), "CB SlotPagePool init TP=2 DCP=2");
        ctx.check(pool.max_slots() == 8u && pool.max_local_pages_per_slot() == 32u &&
                      pool.total_local_pages() == 256u && pool.active_slots() == 0u,
                  "CB SlotPagePool geometry");

        std::vector<std::uint32_t> slots;
        const std::array<std::pair<std::uint32_t, std::uint32_t>, 8u> reqs{{
            {32u, 64u}, {128u, 128u}, {256u, 64u}, {16u, 256u},
            {512u, 128u}, {64u, 512u}, {192u, 192u}, {1024u, 256u}
        }};
        for (const auto& [plen, mnew] : reqs) {
            ctx.check(pool.can_admit(plen, mnew), "CB can_admit within pool");
            auto s = pool.acquire_slot(plen, mnew);
            ctx.check(s.ok(), "CB acquire_slot succeeds");
            if (s.ok()) {
                slots.push_back(s.value());
                ctx.check(pool.ensure_pages(s.value(), plen + mnew).ok(), "CB ensure_pages ragged");
            }
        }
        ctx.check(!pool.can_admit(16u, 16u), "CB rejects 9th slot when max_slots=8 full");
        ctx.check(pool.stats().active_slots == 8u && pool.stats().banker_safe, "CB 8 active slots banker_safe");

        for (std::uint32_t rank = 0u; rank < 2u; ++rank) {
            std::vector<std::int32_t> pt(pool.max_slots() * pool.max_local_pages_per_slot(), -1);
            pool.fill_host_page_table(rank, pt);
            std::vector<bool> seen(pool.total_local_pages(), false);
            bool overlap = false;
            for (const std::int32_t phys : pt) {
                if (phys < 0) continue;
                if (static_cast<std::uint32_t>(phys) >= pool.total_local_pages() || seen[phys]) {
                    overlap = true;
                } else {
                    seen[phys] = true;
                }
            }
            ctx.check(!overlap, "CB zero cross-slot physical page overlap on rank " + std::to_string(rank));
        }

        for (std::size_t idx : {1u, 3u, 5u, 7u, 0u, 2u}) {
            ctx.check(pool.release_slot(slots[idx]).ok(), "CB interleaved release/cancel");
        }
        ctx.check(pool.active_slots() == 2u, "CB c=8 -> c=2 transition");
        auto s_re = pool.acquire_slot(64u, 64u);
        ctx.check(s_re.ok(), "CB re-acquire slot after partial release");
        if (s_re.ok()) ctx.check(pool.release_slot(s_re.value()).ok(), "CB release re-acquired slot");
        ctx.check(pool.release_slot(slots[4]).ok(), "CB release slot 4");
        ctx.check(pool.release_slot(slots[6]).ok(), "CB release slot 6");
        const SlotPoolStats st_end = pool.stats();
        ctx.check(st_end.active_slots == 0u && st_end.used_pages == 0u &&
                      st_end.free_pages == st_end.total_pages && st_end.overcommit_pages == 0u &&
                      st_end.banker_safe,
                  "CB zero page leak after c=1->8->2->1->0 transitions");

        SlotPagePool bounded;
        ctx.check(!bounded.ensure_pages(0u, 1u).ok() && !bounded.release_slot(0u).ok(), "CB uninitialized pool");
        ctx.check(!bounded.init(1u, 32u, 16u, 3u, 2u).ok() &&
                  !bounded.init(1u, 32u, 16u, 1u, UINT32_MAX).ok(), "CB invalid DCP geometry");
        ctx.check(bounded.init(2u, 64u, 16u, 2u, 2u).ok() && !bounded.uses_page_table(),
                  "CB idle standalone logits use contiguous addresses");
        auto r = bounded.acquire_slot(15u, 17u);
        ctx.check(r.ok() && bounded.uses_page_table() && !bounded.valid_decode_lane(0u, 1u, 0u),
                  "CB prefill precedes decode");
        bounded.slot(0u).seq_len = 31u;
        ctx.check(bounded.valid_decode_lane(0u, 1u, 0u) && !bounded.valid_decode_lane(0u, 1u, 1u) &&
                  !bounded.valid_decode_lane(0u, 2u, 0u) && !bounded.valid_decode_lane(0u, 0u, 0u) &&
                  !bounded.valid_decode_lane(UINT32_MAX, 1u, 0u), "CB reject duplicate, empty or oversized lanes");
        ctx.check(bounded.ensure_pages(0u, 32u).ok() && !bounded.ensure_pages(0u, 33u).ok() &&
                  bounded.stats().used_pages == 2u && bounded.can_admit(15u, 17u),
                  "CB decode does not increase reservation or cross DCP boundary");
        ctx.check(bounded.acquire_slot(15u, 17u).ok() && bounded.ensure_pages(1u, 32u).ok() &&
                  bounded.stats().banker_safe && bounded.stats().free_pages == 0u, "CB exact capacity");
        bounded.reset_all();
        ctx.check(!bounded.uses_page_table() && bounded.stats().used_pages == 0u, "CB reset returns to idle");
        ctx.check(bounded.init(1u, 64u, 16u, 1u, 4u).ok() && bounded.acquire_slot(1u, 1u).ok() &&
                  !bounded.uses_page_table(), "CB single-slot MTP uses contiguous addresses");
        SlotPagePool wide;
        ctx.check(!wide.init(33u, 4096u, 64u, 2u, 2048u).ok() &&
                  wide.init(32u, 4096u, 64u, 2u, 2048u).ok() && wide.max_slots() == 32u,
                  "CB accepts exactly 32 slots and rejects 33");
        std::vector<std::uint32_t> wide_slots;
        for (std::uint32_t i = 0u; i < 32u; ++i) {
            auto slot = wide.acquire_slot(16u, 16u);
            ctx.check(slot.ok(), "CB c=32 slot allocation");
            if (slot.ok()) wide_slots.push_back(slot.value());
        }
        ctx.check(wide.active_slots() == 32u && wide_slots.size() == 32u &&
                  !wide.can_admit(16u, 16u) && wide.slot(31u).active,
                  "CB c=32 fills every lane without exceeding the slot pool");
        for (const auto slot : wide_slots) ctx.check(wide.release_slot(slot).ok(), "CB c=32 release");
        ctx.check(wide.stats().active_slots == 0u && wide.stats().used_pages == 0u,
                  "CB c=32 releases all KV pages");
        ctx.check(wide.init(32, 4096, 64, 2, 1024).ok(), "32 件分の KV 予約上限");
        wide.configure_prefix_cache({2, 128, 4096});
        std::vector<std::int32_t> shared_prompt(129, 7);
        for (unsigned i = 0; i < 32; ++i) {
            const auto id = wide.acquire_slot(129, 4096 - 129);
            ctx.check(id.ok() && id.value() == i, "32 件の共有プレフィックスを予約する");
            if (!id.ok()) continue;
            if (i == 0) {
                ctx.check(wide.ensure_pages(i, 128).ok(), "両ランクの共有ページを確保する");
                wide.slot(i).seq_len = 128;
                wide.save_prefix(i, std::span(shared_prompt).first(128), 7, {std::byte{1}});
            } else {
                ctx.check(wide.attach_prefix(i, shared_prompt) != nullptr, "両ランクのページを共有する");
            }
            ctx.check(wide.ensure_pages(i, 4096).ok() && !wide.ensure_pages(i, 4097).ok(),
                      "最終 KV ページまで許可し、超過を拒否する");
        }
        for (unsigned rank = 0; rank < 2; ++rank) {
            std::vector<std::int32_t> table(1025, -9);
            wide.fill_host_page_table(rank, table);
            ctx.check(table[0] == table[31 * 32] && table[1024] == -9 &&
                      std::all_of(table.begin(), table.end() - 1, [](int v) { return v >= 0 && v < 1024; }),
                      "スロット 31 の末尾までのページ表と番兵が正しい");
        }
        wide.clear_prefix_cache();
        for (unsigned i = 0; i < 32; ++i) ctx.check(wide.release_slot(i).ok(), "共有ページを返却する");
        ctx.check(wide.stats().used_pages == 0, "32 件分の共有参照をすべて解放する");

        ctx.check(valid_request_id(Json(0u)) && valid_request_id(Json("lane")) &&
                  !valid_request_id(Json(false)) && !valid_request_id(Json(-1)) && !valid_request_id(Json("")),
                  "CB route only valid request ids");
        ctx.check(valid_generation_fields(Json::parse(R"({"seed":18446744073709551615,"temperature":0})")) &&
                  !valid_generation_fields(Json::parse(R"({"max_new_tokens":4294967296})")) &&
                  !valid_generation_fields(Json::parse(R"({"top_k":-1})")) &&
                  !valid_generation_fields(Json::parse(R"({"min_p":true})")) &&
                  !valid_generation_fields(Json::parse(R"({"ignore_eos":1})")) &&
                  !valid_generation_fields(Json::parse(R"({"dyn_k":"on"})")), "CB validate generation field types");

        SlotPagePool tight;
        ctx.check(tight.init(4u, 2048u, 64u, 2u, 20u).ok(), "CB tight Banker pool init");
        auto t0 = tight.acquire_slot(512u, 512u);
        auto t1 = tight.acquire_slot(512u, 512u);
        ctx.check(t0.ok() && t1.ok(), "CB Banker admits 2 slots fitting in 20 local pages");
        ctx.check(!tight.can_admit(512u, 512u), "CB Banker rejects 3rd slot that would overcommit");
        ctx.check(!tight.acquire_slot(512u, 512u).ok(), "CB acquire_slot enforces Banker admission");
        if (t0.ok()) ctx.check(tight.release_slot(t0.value()).ok(), "CB tight release 0");
        ctx.check(tight.can_admit(512u, 512u), "CB Banker admits again after release");
        if (t1.ok()) ctx.check(tight.release_slot(t1.value()).ok(), "CB tight release 1");
        ctx.check(tight.stats().used_pages == 0u, "CB tight zero page leak");

        const auto kb_ar2 = make_graph_key(2u, true, true, true, false, false, false, false, 2u, true, false);
        const auto kb_ar8 = make_graph_key(8u, true, true, true, false, false, false, false, 8u, true, false);
        const auto kb_ver8 = make_graph_key(24u, true, true, true, false, true, false, false, 8u, true, false);
        const auto kb_mtp_d1 = make_graph_key(16u, true, true, true, false, false, true, false, 8u, true, true);
        const auto kb_mtp_d2 = make_graph_key(8u, true, false, true, false, false, true, false, 8u, true, true);
        const auto ks_ar1 = make_graph_key(1u, true, true, true, false, false, false, false, 1u, false, false);
        ctx.check(!(kb_ar2 == kb_ar8) && !(kb_ar8 == kb_ver8) && !(kb_mtp_d1 == kb_mtp_d2) && !(kb_ar2 == ks_ar1),
                  "CB batched graph keys uniquely distinguish lane counts, verify, MTP gather, and legacy single-slot");

        const auto same_shape_d2 = make_graph_key(16u, true, false, true, false, false, true, false, 8u, true, true);
        ctx.check(!(kb_mtp_d1 == same_shape_d2), "CB same-shape draft gathers cannot share a graph");
        Mistral5GraphCache cache;
        for (std::uint32_t i = 0u; i < 100u; ++i) {
            Mistral5GraphEntry entry{};
            entry.key.rows = i + 1u;
            cache.insert(std::move(entry));
        }
        ctx.check(cache.size() == 96u && cache.captures() == 100u &&
                  cache.find(Mistral5GraphKey{1u}) == nullptr && cache.find(Mistral5GraphKey{100u}) != nullptr,
                  "CB bounded graph eviction");
        auto* recent = cache.find(Mistral5GraphKey{5u});
        ctx.check(recent != nullptr, "最も古いグラフを再利用できる");
        if (recent != nullptr) cache.record_replay(*recent);
        for (int round = 0; round < 32; ++round) {
            for (const auto& key : {kb_mtp_d1, kb_mtp_d2, kb_ver8}) {
                if (auto* hit = cache.find(key)) {
                    cache.record_replay(*hit);
                } else {
                    Mistral5GraphEntry entry{};
                    entry.key = key;
                    cache.insert(std::move(entry));
                }
            }
        }
        ctx.check(cache.size() == 96u && cache.captures() == 103u &&
                      cache.find(Mistral5GraphKey{5u}) != nullptr &&
                      cache.find(Mistral5GraphKey{6u}) == nullptr,
                  "満杯でも下書きと検証のグラフを一度ずつ記録して再利用する");
        SlotPagePool mtp_pool;
        ctx.check(mtp_pool.init(4u, 1024u, 64u, 2u, 64u).ok(), "CB MTP slot isolation pool");
        std::array<std::uint32_t, 4u> mslots{};
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            auto r = mtp_pool.acquire_slot(32u + i * 16u, 64u);
            ctx.check(r.ok(), "CB MTP slot acquire");
            mslots[i] = r.value();
            auto& s = mtp_pool.slot(mslots[i]);
            s.seq_len = 32u + i * 16u;
            s.mtp_seq_len = s.seq_len - 1u;
            s.mtp_synced = true;
            s.pending_mtp_tokens = {static_cast<std::int32_t>(100 + i)};
        }
        const std::array<std::uint32_t, 4u> acc_per_lane{0u, 1u, 2u, 3u};
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            auto& s = mtp_pool.slot(mslots[i]);
            const std::uint32_t base_seq = s.seq_len;
            const std::uint32_t committed_mtp = s.mtp_seq_len + static_cast<std::uint32_t>(s.pending_mtp_tokens.size());
            ctx.check(committed_mtp == base_seq, "CB MTP committed len equals pre-verify seq_len");
            s.seq_len = base_seq + acc_per_lane[i] + 1u;
            s.mtp_seq_len = committed_mtp;
            s.pending_mtp_tokens.assign(acc_per_lane[i] + 1u, static_cast<std::int32_t>(200 + i));
            ctx.check(s.seq_len - s.mtp_seq_len == s.pending_mtp_tokens.size(), "CB MTP per-lane rollback invariant");
        }
        for (const auto sid : mslots) ctx.check(mtp_pool.release_slot(sid).ok(), "CB MTP slot release");
        ctx.check(mtp_pool.stats().used_pages == 0u && mtp_pool.stats().active_slots == 0u, "CB MTP zero leak");

        {
            const auto pow2_f32_host = [](std::int32_t e) -> float {
                const std::uint32_t bits = static_cast<std::uint32_t>(e + 127) << 23u;
                const std::uint32_t raw = (bits != 0u) ? bits : 0x00400000u;
                float out = 0.0f;
                std::memcpy(&out, &raw, sizeof(out));
                return out;
            };
            const std::array<float, 12u> edge_peaks = {
                0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::infinity(),
                std::ldexp(1.0f, -140), std::ldexp(1.0f, -126),
                std::ldexp(1.0f, -120), 1.75f * std::ldexp(1.0f, -120),
                std::ldexp(1.0f, -119), 1.75f * std::ldexp(1.0f, -119),
                1.76f * std::ldexp(1.0f, -119), std::numeric_limits<float>::max(),
            };
            bool all_safe = true;
            for (const float p : edge_peaks) {
                const std::int32_t e = e8m0_exponent_for_peak_safe_host(p);
                const float inv = pow2_f32_host(-e);
                const float z = 0.0f * inv;
                if (e < -127 || e > 127 || !std::isfinite(inv) || !std::isfinite(z)) {
                    all_safe = false;
                }
            }
            ctx.check(all_safe &&
                          e8m0_exponent_for_peak_safe_host(std::ldexp(1.0f, -120)) == -127 &&
                          e8m0_exponent_for_peak_safe_host(1.75f * std::ldexp(1.0f, -120)) == -127 &&
                          e8m0_exponent_for_peak_safe_host(1.75f * std::ldexp(1.0f, -119)) == -127 &&
                          e8m0_exponent_for_peak_safe_host(1.76f * std::ldexp(1.0f, -119)) == -126,
                      "A652 MXFP4 e8m0_exponent_for_peak_safe clamps >= -127 and prevents 0*+Inf NaN");
        }

        {
            std::string op;
            std::string err;
            ctx.check(extract_serve_op(nlohmann::json{{"type", "reconfigure"}, {"mtp_drafts", 2}}, op, err) &&
                          op == "reconfigure",
                      "A652 extract_serve_op accepts type=reconfigure");
            ctx.check(extract_serve_op(nlohmann::json{{"op", "reconfigure"}, {"mtp_drafts", 0}}, op, err) &&
                          op == "reconfigure",
                      "A652 extract_serve_op accepts op=reconfigure");
            ctx.check(!extract_serve_op(nlohmann::json{{"op", "stats"}, {"type", "reconfigure"}}, op, err),
                      "A652 extract_serve_op rejects conflicting op and type");
            ctx.check(!extract_serve_op(nlohmann::json{{"type", "generate"}}, op, err),
                      "A652 extract_serve_op requires op for non-reconfigure commands");

            ReconfigureRequest rr{};
            ctx.check(parse_reconfigure_request(
                          nlohmann::json{{"type", "reconfigure"}, {"id", "r1"}, {"mtp_drafts", 2}, {"dyn_k", false}},
                          true, 3u, true, rr, err) &&
                          rr.mtp_drafts == 2 && rr.dyn_k_mode == DynKMode::Off,
                      "A652 parse_reconfigure_request parses mtp_drafts + bool dyn_k");
            ctx.check(parse_reconfigure_request(
                          nlohmann::json{{"op", "reconfigure"}, {"dyn_k", "auto"}},
                          true, 2u, false, rr, err) &&
                          rr.mtp_drafts == 2 && rr.dyn_k_mode == DynKMode::Auto,
                      "A652 parse_reconfigure_request preserves omitted mtp_drafts and accepts string dyn_k");
            ctx.check(!parse_reconfigure_request(
                          nlohmann::json{{"type", "reconfigure"}, {"mtp_drafts", 2}},
                          false, 0u, false, rr, err),
                      "A652 parse_reconfigure_request rejects mtp_drafts > 0 when MTP weights not loaded");
            ctx.check(parse_reconfigure_request(
                          nlohmann::json{{"type", "reconfigure"}, {"mtp_drafts", 0}, {"dyn_k", false}},
                          false, 0u, false, rr, err) &&
                          rr.mtp_drafts == 0 && rr.dyn_k_mode == DynKMode::Off,
                      "A652 parse_reconfigure_request allows mtp_drafts=0 when MTP weights not loaded");
            ctx.check(!parse_reconfigure_request(
                          nlohmann::json{{"type", "reconfigure"}, {"mtp_drafts", 4}},
                          true, 3u, true, rr, err),
                      "A652 parse_reconfigure_request rejects mtp_drafts > 3");
            for (const auto& invalid : nlohmann::json::parse(
                     R"([{},{"mtp_drafts":-1},{"mtp_drafts":18446744073709551615},{"mtp_drafts":2.0},{"mtp_drafts":true}])")) {
                rr = {2, DynKMode::On};
                ctx.check(!parse_reconfigure_request(invalid, true, 3u, false, rr, err) &&
                              rr.mtp_drafts == 2 && rr.dyn_k_mode == DynKMode::On,
                          "reconfigure は空の変更や不正な下書き数を拒否して設定を維持する");
            }
            ctx.check(!parse_reconfigure_request(
                          nlohmann::json{{"op", "reconfigure"}, {"dyn_k", true}},
                          false, 0u, false, rr, err),
                      "MTP 重みがなければ Dyn-K の有効化を拒否する");
            ctx.check(!parse_reconfigure_request(
                          nlohmann::json{{"type", "reconfigure"}, {"dyn_k", 1}},
                          true, 3u, true, rr, err),
                      "A652 parse_reconfigure_request rejects non-bool non-string dyn_k");
            ctx.check(!parse_reconfigure_request(
                          nlohmann::json{{"type", "reconfigure"}, {"unknown_key", 1}},
                          true, 3u, true, rr, err),
                      "A652 parse_reconfigure_request rejects unknown fields");
        }

        {
            const auto p_auto = parse_kv_cache_dtype("auto");
            const auto p_fp8 = parse_kv_cache_dtype("fp8");
            const auto p_bf16 = parse_kv_cache_dtype("bf16");
            const auto p_r4 = parse_kv_cache_dtype("rotg4:k4v4");
            const auto p_r5 = parse_kv_cache_dtype("rotg4:k5v4:s16");
            const auto p_r4_s16 = parse_kv_cache_dtype("rotg4:k4v4:s16");
            const auto p_bad = parse_kv_cache_dtype("rotg4:k3v4");
            ctx.check(p_auto.ok() && p_auto.value().policy == KvCachePolicy::Auto, "parse auto");
            ctx.check(p_fp8.ok() && p_fp8.value().policy == KvCachePolicy::Fp8, "parse fp8");
            ctx.check(p_bf16.ok() && p_bf16.value().policy == KvCachePolicy::Bf16, "parse bf16");
            ctx.check(p_r4.ok() && p_r4.value().policy == KvCachePolicy::RotG4 &&
                          p_r4.value().rotg4.k_bits == 4u && p_r4.value().rotg4.v_bits == 4u &&
                          p_r4.value().rotg4.sink_tokens == 16u,
                      "parse rotg4:k4v4");
            ctx.check(p_r5.ok() && p_r5.value().rotg4.k_bits == 5u &&
                          p_r5.value().rotg4.sink_tokens == 16u,
                      "parse rotg4:k5v4:s16");
            ctx.check(p_r4_s16.ok() && p_r4_s16.value().rotg4.sink_tokens == 16u, "parse rotg4:k4v4:s16");
            ctx.check(!p_bad.ok(), "reject invalid rotg4:k3v4");

            Mistral5Config image_cfg{};
            image_cfg.dim = 2;
            const std::vector<std::int32_t> ids{1, 10, 12, 10, 13};
            std::vector<std::uint32_t> positions{1, 3};
            std::vector<shelf::bf16_t> embeddings(4);
            ImageRows images{positions, embeddings};
            ctx.check(!images.valid_for(ids, image_cfg), "画像重みがない場合は拒否する");
            image_cfg.vision_layers = 2;
            ctx.check(images.valid_for(ids, image_cfg), "画像行だけを置換する");
            positions[1] = 2;
            ctx.check(!images.valid_for(ids, image_cfg), "行区切りは置換できない");
            positions[1] = 3;
            images.positions = images.positions.first(1);
            images.embeddings = images.embeddings.first(2);
            ctx.check(!images.valid_for(ids, image_cfg), "画像行の不足を拒否する");
            embeddings[1].data = 0x7fc0;
            ctx.check(!ImageRows{positions, embeddings}.valid_for(ids, image_cfg), "非有限の埋め込みを拒否する");

            auto cfg95_r = parse_config_json(build_real_72l_params_json());
            ctx.check(cfg95_r.ok(), "parse 95B config");
            Mistral5Config cfg95 = cfg95_r.release();
            cfg95.exl3.detected = true;
            cfg95.routed_expert_format = RoutedExpertFormat::Exl3Int8;
            cfg95.exl3.routed_w1_bpw = 3.25f;
            cfg95.exl3.routed_w2_bpw = 3.25f;
            cfg95.exl3.trunk_bpw = 6.0f;
            cfg95.exl3.embed_format = MatrixStorageFormat::Int8W32;
            cfg95.exl3.lm_head_format = MatrixStorageFormat::Int8W32;
            cfg95.mtp.dsa.fp8_kv_cache = false;

            const auto tp2_r = plan_tp_sharding(cfg95, 2u, 0u);
            ctx.check(tp2_r.ok(), "TP=2 plan");
            const TpShardPlan tp2 = tp2_r.value();

            const auto check_formats = [&](const Mistral5Config& cfg, KvCacheSpec spec, bool force_bf16,
                                           const char* main_dtype, const char* mtp_dtype) {
                const auto main = resolve_main_kv_format(cfg, spec, force_bf16);
                ctx.check(main.ok() && format_kv_cache_dtype(main.value()) == main_dtype,
                          std::string("主層の KV 形式は ") + main_dtype);
                if (!main.ok()) return;
                const auto mtp = resolve_mtp_kv_format(cfg, spec, force_bf16, main.value());
                ctx.check(mtp.ok() && format_kv_cache_dtype(mtp.value()) == mtp_dtype,
                          std::string("MTP の KV 形式は ") + mtp_dtype);
            };
            check_formats(cfg95, p_auto.value(), false, "rotg4:k4v4:s16", "bf16");
            check_formats(cfg95, p_auto.value(), true, "bf16", "bf16");
            check_formats(cfg95, p_fp8.value(), false, "fp8", "bf16");
            check_formats(cfg95, p_bf16.value(), false, "bf16", "bf16");
            check_formats(cfg95, p_r5.value(), false, "rotg4:k5v4:s16", "bf16");
            Mistral5Config cfg95_mtp_fp8 = cfg95;
            cfg95_mtp_fp8.mtp.dsa.fp8_kv_cache = true;
            check_formats(cfg95_mtp_fp8, p_auto.value(), false, "rotg4:k4v4:s16", "fp8");
            check_formats(cfg95_mtp_fp8, p_r4.value(), false, "rotg4:k4v4:s16", "fp8");
            check_formats(cfg95_mtp_fp8, p_bf16.value(), false, "bf16", "fp8");
            auto override_mtp = p_auto.value();
            ctx.check(!parse_kv_cache_dtype("rotg4:s0").ok() &&
                      !parse_mtp_kv_cache_dtype("rotg4:k5v4:s0", override_mtp).ok(),
                      "RotG4 requires Sink-16 for main and MTP");
            for (const char* dtype : {"bf16", "fp8", "rotg4:k5v4:s16"}) {
                ctx.check(parse_mtp_kv_cache_dtype(dtype, override_mtp).ok(), "MTP の KV 形式を明示指定");
                check_formats(cfg95, override_mtp, false, "rotg4:k4v4:s16", dtype);
            }
            auto fallback = cfg95;
            fallback.dsa.fp8_kv_cache = false;
            check_formats(fallback, {}, false, "bf16", "bf16");
            fallback = cfg95;
            fallback.dsa.enabled = false;
            check_formats(fallback, {}, false, "bf16", "bf16");
            fallback = cfg95;
            fallback.head_dim = 128u;
            check_formats(fallback, {}, false, "bf16", "bf16");
            ctx.check(!resolve_main_kv_format(fallback, p_r4.value()).ok() &&
                          !resolve_main_kv_format(fallback, p_fp8.value()).ok(),
                      "非対応のヘッド次元では RotG4 と FP8 の明示指定を拒否する");

            const auto m_k4 = resolve_main_kv_format(cfg95, p_r4.value(), false);
            const auto mtp_k4_auto = resolve_mtp_kv_format(cfg95, p_r4.value(), false, m_k4.value());
            ctx.check(m_k4.ok() && m_k4.value().dtype == shelf::kernel::KVCacheDType::ROTG4 &&
                          mtp_k4_auto.ok() && mtp_k4_auto.value().dtype == shelf::kernel::KVCacheDType::BF16 &&
                          format_kv_cache_dtype(m_k4.value()) == "rotg4:k4v4:s16" &&
                          format_kv_cache_dtype(mtp_k4_auto.value()) == "bf16",
                      "main RotG4 alone does not auto-enable MTP FP8");
            const auto m_k4_fp8 = resolve_main_kv_format(cfg95_mtp_fp8, p_r4.value(), false);
            const auto mtp_k4_auto_fp8 = resolve_mtp_kv_format(cfg95_mtp_fp8, p_r4.value(), false, m_k4_fp8.value());
            ctx.check(m_k4_fp8.ok() && mtp_k4_auto_fp8.ok() &&
                          mtp_k4_auto_fp8.value().dtype == shelf::kernel::KVCacheDType::FP8_E4M3,
                      "MTP DSA FP8 setting independently enables MTP FP8");

            KvCacheSpec all9_spec = p_r4.value();
            ctx.check(parse_mtp_kv_cache_dtype("rotg4:k4v4", all9_spec).ok(), "parse mtp rotg4:k4v4");
            const auto mtp_all9 = resolve_mtp_kv_format(cfg95, all9_spec, false, m_k4.value());
            ctx.check(mtp_all9.ok() && mtp_all9.value().dtype == shelf::kernel::KVCacheDType::ROTG4,
                      "explicit all-9-layer rotg4:k4v4");

            constexpr std::uint32_t k4Mi = 4194304u;
            const auto v_auto = estimate_rank_vram_breakdown(
                cfg95, tp2, k4Mi, 512u, false, DcpMode::On, 1u, true);
            const auto v_fp8 = estimate_rank_vram_breakdown(
                cfg95, tp2, k4Mi, 512u, false, DcpMode::On, 1u, true, kDcpPageSize, Mxfp8Mode::Auto, p_fp8.value());
            const auto v_k4 = estimate_rank_vram_breakdown(
                cfg95, tp2, k4Mi, 512u, false, DcpMode::On, 1u, true, kDcpPageSize, Mxfp8Mode::Auto, p_r4.value());
            const auto v_k4_fp8 = estimate_rank_vram_breakdown(
                cfg95_mtp_fp8, tp2, k4Mi, 512u, false, DcpMode::On, 1u, true, kDcpPageSize, Mxfp8Mode::Auto, p_r4.value());
            const std::size_t mtp_slots_4m =
                ((static_cast<std::size_t>(dcp_local_max_seq_len(k4Mi, 2u, kDcpPageSize)) + kDcpPageSize - 1u) /
                 kDcpPageSize) * kDcpPageSize;
            const auto v_k5 = estimate_rank_vram_breakdown(
                cfg95, tp2, k4Mi, 512u, false, DcpMode::On, 1u, true, kDcpPageSize, Mxfp8Mode::Auto, p_r5.value());
            const auto v_all9 = estimate_rank_vram_breakdown(
                cfg95, tp2, k4Mi, 512u, false, DcpMode::On, 1u, true, kDcpPageSize, Mxfp8Mode::Auto, all9_spec);
            ctx.check(std::fabs(v_fp8.kv_dsa_bytes_per_token_per_rank - 3218.0) < 1e-6,
                      "FP8+MTP-BF16 = 3218 B/tok/rank");
            ctx.check(v_auto.total_bytes == v_k4.total_bytes && v_auto.kv_sink_bytes == v_k4.kv_sink_bytes &&
                          v_auto.mtp_kv_dsa_bytes == v_k4.mtp_kv_dsa_bytes,
                      "自動選択時の容量は主層 RotG4 と MTP FP8 の明示指定と一致する");
            ctx.check(std::fabs(
                          (v_k4.kv_dsa_bytes_per_token_per_rank - v_k4_fp8.kv_dsa_bytes_per_token_per_rank) -
                          496.0 * cfg95.mtp.n_layers * tp2.local_attn_kv_heads / v_k4.dcp_world) < 1e-6,
                      "MTP BF16 preserves the 496 B/token/local-KV-head VRAM difference");
            ctx.check(v_k4.kv_cache_bytes - v_k4_fp8.kv_cache_bytes ==
                          mtp_slots_4m * cfg95.mtp.n_layers * tp2.local_attn_kv_heads * 496u &&
                          v_k4.dsa_indexer_bytes == v_k4_fp8.dsa_indexer_bytes,
                      "MTP core BF16 changes only core KV bytes and leaves indexer FP8 independent");
            ctx.check(v_k5.mtp_kv_dsa_bytes == v_k4.mtp_kv_dsa_bytes &&
                          v_k5.kv_dsa_bytes_per_token_per_rank > v_k4.kv_dsa_bytes_per_token_per_rank,
                      "MTP remains BF16 for both main RotG4 variants");
            ctx.check(v_k5.kv_sink_bytes == v_k4.kv_sink_bytes &&
                          v_all9.kv_sink_bytes == v_k4.kv_sink_bytes + 16u * 256u * 4u,
                      "主層の K4/K5 と MTP の FP16 保護領域を層ごとに計上する");
            ctx.check(std::fabs(v_all9.kv_dsa_bytes_per_token_per_rank - 1818.0) < 1e-6,
                      "All-9 RotG4:k4v4 = 1818 B/tok/rank");
            ctx.check(v_k4.total_bytes < 32ull * 1024ull * 1024ull * 1024ull,
                      "4Mi EXL3 3.25bpw + RotG4:k4v4 + MTP FP8 fits in 32 GiB/rank");

            SlotPagePool pool4m{};
            const std::uint32_t local_pages_4m = dcp_local_max_seq_len(k4Mi, 2u, kDcpPageSize) / kDcpPageSize;
            ctx.check(pool4m.init(16u, k4Mi, kDcpPageSize, 2u, local_pages_4m).ok(),
                      "SlotPagePool accepts 4Mi max_seq_len");

            Mistral5Config cfg95_real = cfg95;
            cfg95_real.mtp.dsa.fp8_kv_cache = true;
            cfg95_real.exl3.routed_w1_bpw = 3.0f;
            cfg95_real.exl3.routed_w2_bpw = 3.5f;
            constexpr std::size_t kFreeR9700Bytes = 32548ull * 1024ull * 1024ull;
            const auto v_k4_c16_4m = estimate_rank_vram_breakdown(
                cfg95_real, tp2, k4Mi, 512u, false, DcpMode::On, 16u, true, kDcpPageSize, Mxfp8Mode::Auto, p_r4.value());
            ctx.check(v_k4_c16_4m.kv_sink_bytes == 16ull * 8ull * 16ull * 256ull * 4ull,
                      "tracks non-trimmable RotG4 sink bytes separately");
            const std::size_t extra_snap_bytes =
                kGdpSnapshotSlots > 4u
                    ? static_cast<std::size_t>(kGdpSnapshotSlots - 4u) *
                          (v_k4_c16_4m.gdp_state_bytes + 16ull * cfg95_real.dim * sizeof(shelf::bf16_t))
                    : 0u;
            const std::size_t kFreeR9700AdjBytes = kFreeR9700Bytes + extra_snap_bytes;
            const auto plan_c16_4m = plan_rank_kv_pages_and_arena(
                v_k4_c16_4m, 16u, local_pages_4m, kFreeR9700AdjBytes, 2u);
            ctx.check(plan_c16_4m.fits &&
                          plan_c16_4m.total_local_pages >= local_pages_4m &&
                          plan_c16_4m.total_local_pages < 16u * local_pages_4m &&
                          plan_c16_4m.arena_bytes + plan_c16_4m.communication_bytes + kMistral5AutoTrimHeadroomBytes <= kFreeR9700AdjBytes,
                      "c=16 4Mi auto-trim reserves full comm + runtime headroom for dcp_p2p_o");

            constexpr std::uint32_t k256K = 262144u;
            const std::uint32_t local_pages_256k = dcp_local_max_seq_len(k256K, 2u, kDcpPageSize) / kDcpPageSize;
            const auto v_k4_c16_256k = estimate_rank_vram_breakdown(
                cfg95_real, tp2, k256K, 512u, false, DcpMode::On, 16u, true, kDcpPageSize, Mxfp8Mode::Auto, p_r4.value());
            const auto plan_c16_256k = plan_rank_kv_pages_and_arena(
                v_k4_c16_256k, 16u, local_pages_256k, kFreeR9700AdjBytes, 2u);
            ctx.check(plan_c16_256k.fits && plan_c16_256k.total_local_pages == 16u * local_pages_256k,
                      "c=16 256K (4Mi total) keeps full page pool without over-trimming");

            const auto partial = estimate_rank_vram_breakdown(
                cfg95_real, tp2, 17u, 512u, false, DcpMode::Off, 8u, true, kDcpPageSize, Mxfp8Mode::Auto, all9_spec);
            ctx.check(partial.kv_cache_bytes - partial.kv_sink_bytes + partial.dsa_indexer_bytes ==
                          8ull * 32u * 3636u && partial.kv_sink_bytes == 8ull * 9u * 16u * 256u * 4u,
                      "RotG4 partial page and main/MTP sinks");
            auto huge = v_k4_c16_4m;
            huge.communication_bytes = SIZE_MAX;
            ctx.check(!plan_rank_kv_pages_and_arena(huge, 16u, local_pages_4m, SIZE_MAX, 2u).fits,
                      "communication reserve overflow");
            huge = v_k4_c16_4m;
            huge.workspace_bytes = SIZE_MAX;
            ctx.check(!plan_rank_kv_pages_and_arena(huge, 16u, local_pages_4m, SIZE_MAX, 2u).fits,
                      "arena overflow");
            ctx.check(!plan_rank_kv_pages_and_arena(v_k4, 16u, UINT32_MAX, SIZE_MAX, 2u).fits,
                      "page count overflow");
            const std::size_t tight_free =
                plan_c16_256k.arena_bytes + plan_c16_256k.communication_bytes + 64ull * 1024ull * 1024ull;
            const auto plan_tight = plan_rank_kv_pages_and_arena(
                v_k4_c16_4m, 16u, local_pages_4m, tight_free, 2u);
            ctx.check(!plan_tight.fits,
                      "rejects tight VRAM before GpuArena instead of mid-init dcp_p2p_o OOM");
        }
    }

    {
        // A-908: Lossless DoSA v3 dual-anchor backward wave schedule, batch planning, and max_tie_lslot certificate invariants
        for (const std::uint32_t valid_len : {4096u, 4160u, 6144u, 8192u, 16384u, 65536u, 262144u, 524288u}) {
            const auto wp = dsa_dosa_make_wave_plan(valid_len, kDsaDosaMaxWaveLenCap);
            ctx.check(wp.recent_start == valid_len - kDsaDosaAnchorB,
                      "DoSA dual-anchor recent_start valid_len=" + std::to_string(valid_len));
            std::uint32_t prev_start = wp.recent_start;
            for (std::uint32_t w = 0u; w < wp.num_waves; ++w) {
                const std::uint32_t wlen = wp.waves[w].end - wp.waves[w].start;
                ctx.check(wp.waves[w].end == prev_start &&
                              wp.waves[w].start >= kDsaDosaAnchorA &&
                              wlen > 0u &&
                              wlen <= kDsaDosaMaxWaveLenCap,
                          "DoSA backward wave continuity and zero-overflow bound valid_len=" + std::to_string(valid_len));
                prev_start = wp.waves[w].start;
            }
            ctx.check(prev_start == kDsaDosaAnchorA,
                      "DoSA dual-anchor U waves cover [0, valid_len) exactly valid_len=" + std::to_string(valid_len));
        }

        // Length gate & workspace planning
        constexpr std::size_t kWs64MiB = 16ull * 1024ull * 1024ull;
        ctx.check(!plan_dsa_dosa_batch(kWs64MiB, 1024u, 4096u, 5120u, 2048u, 4u, 128u, true, true).eligible,
                  "DoSA auto gate rejects short local_len < 6144");
        ctx.check(!plan_dsa_dosa_batch(kWs64MiB, 8u, 16384u, 16392u, 2048u, 4u, 128u, true, true).eligible,
                  "DoSA rejects decode/small rows < 16");
        ctx.check(!plan_dsa_dosa_batch(kWs64MiB, 64u, 16384u, 16448u, 2048u, 4u, 128u, true, true, 0u, 1u, 16u, 0).eligible,
                  "DoSA force=0 disables path");
        const auto p_force = plan_dsa_dosa_batch(kWs64MiB, 32u, 4096u, 4128u, 2048u, 4u, 128u, true, true, 0u, 1u, 16u, 1);
        ctx.check(p_force.eligible && p_force.batch_rows == 32u && p_force.cand_cap >= kDsaDosaSeedTotal,
                  "DoSA force=1 accepts boundary min_valid=4096");
        const auto p_32k = plan_dsa_dosa_batch(kWs64MiB, 1024u, 31744u, 32768u, 2048u, 4u, 128u, true, true, 0u, 2u, 16u);
        ctx.check(p_32k.eligible && p_32k.batch_rows >= 480u && p_32k.cand_cap == 16320u &&
                      p_32k.max_wave_len <= p_32k.cand_cap - 2048u,
                  "DoSA 32K TP=2 uses 512-row batches with zero-overflow wave cap");
        const auto p_512k = plan_dsa_dosa_batch(kWs64MiB, 1024u, 523264u, 524288u, 2048u, 4u, 128u, true, true, 0u, 2u, 16u);
        ctx.check(p_512k.eligible && p_512k.batch_rows >= 224u && p_512k.cand_cap == 32704u &&
                      p_512k.max_wave_len == kDsaDosaMaxWaveLenCap &&
                      p_512k.max_wave_len <= p_512k.cand_cap - 2048u,
                  "DoSA 512K TP=2 uses zero-overflow 32704-cap batches in 64 MiB workspace");
        const auto p_bf16 = plan_dsa_dosa_batch(kWs64MiB, 64u, 16384u, 16448u, 2048u, 4u, 128u, false, false);
        ctx.check(p_bf16.eligible && p_bf16.batch_rows == 64u,
                  "DoSA BF16 eligible without q_fp8_scratch");
        ctx.check(!plan_dsa_dosa_batch(kWs64MiB, 64u, 16384u, 16448u, 2048u, 4u, 128u, true, false).eligible,
                  "DoSA FP8 requires q_fp8_scratch");
        ctx.check(!plan_dsa_dosa_batch(kWs64MiB, 64u, 16384u, 16448u, 2049u, 4u, 128u, true, true).eligible,
                  "DoSA rejects topk > 2048");
        // Audit boundary gates: 4095/4096/4097, 6143/6144/6145, 18368/18369, 24-bit lslot cap
        ctx.check(!plan_dsa_dosa_batch(kWs64MiB, 16u, 4094u, 4110u, 2048u, 4u, 128u, true, true, 0u, 1u, 16u, 1).eligible,
                  "DoSA force=1 rejects min_valid=4095");
        ctx.check(plan_dsa_dosa_batch(kWs64MiB, 16u, 4095u, 4111u, 2048u, 4u, 128u, true, true, 0u, 1u, 16u, 1).eligible,
                  "DoSA force=1 accepts min_valid=4096");
        ctx.check(dsa_dosa_make_wave_plan(4096u, kDsaDosaMaxWaveLenCap).num_waves == 0u,
                  "DoSA local_len=4096 uses zero gap waves");
        ctx.check(dsa_dosa_make_wave_plan(4097u, kDsaDosaMaxWaveLenCap).num_waves == 1u,
                  "DoSA local_len=4097 uses one gap wave");
        ctx.check(!plan_dsa_dosa_batch(kWs64MiB, 16u, 6142u, 6158u, 2048u, 4u, 128u, true, true).eligible,
                  "DoSA auto gate rejects min_valid=6143");
        ctx.check(plan_dsa_dosa_batch(kWs64MiB, 16u, 6142u, 6158u, 2048u, 4u, 128u, true, true, 0u, 1u, 16u, 1).eligible,
                  "DoSA force=1 accepts min_valid=6143");
        ctx.check(plan_dsa_dosa_batch(kWs64MiB, 16u, 6143u, 6159u, 2048u, 4u, 128u, true, true).eligible,
                  "DoSA auto gate accepts min_valid=6144");
        ctx.check(plan_dsa_dosa_batch(kWs64MiB, 16u, 6144u, 6160u, 2048u, 4u, 128u, true, true).eligible,
                  "DoSA auto gate accepts min_valid=6145");
        ctx.check(plan_dsa_dosa_batch(kWs64MiB, 16u, 18352u, 18368u, 2048u, 4u, 128u, true, true).cand_cap == 16320u,
                  "DoSA local_total=18368 uses cand_cap=16320");
        ctx.check(plan_dsa_dosa_batch(kWs64MiB, 16u, 18353u, 18369u, 2048u, 4u, 128u, true, true).cand_cap == 32704u,
                  "DoSA local_total=18369 switches to cand_cap=32704");
        ctx.check(!plan_dsa_dosa_batch(kWs64MiB, 16u, 0x00fffff0u, 0x01000000u, 2048u, 4u, 128u, true, true).eligible,
                  "DoSA rejects local_total > 0x00ffffffu");

        // CPU simulation of dual-anchor backward waves + exact max_tie_lslot certificate
        std::mt19937 rng(908u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int mode = 0; mode < 6; ++mode) {
            constexpr std::uint32_t kN = 40000u;
            constexpr std::uint32_t kK = 2048u;
            std::vector<float> sc(kN, 0.0f);
            if (mode == 0) {
                for (std::uint32_t i = 0u; i < kN; ++i) sc[i] = nd(rng);
            } else if (mode == 1) {
                for (std::uint32_t i = 0u; i < kN; ++i) sc[i] = (i % 7u == 0u) ? 5.0f : (nd(rng) - 3.0f);
            } else if (mode == 2) {
                for (std::uint32_t i = 0u; i < kN; ++i) sc[i] = 0.0f;
            } else if (mode == 3) {
                for (std::uint32_t i = 0u; i < kN; ++i) sc[i] = (i % 3u == 0u) ? -0.0f : ((i % 3u == 1u) ? 0.0f : 1.0f);
            } else if (mode == 4) {
                // Adversarial rising step (all zeros in early, rising in late)
                for (std::uint32_t i = 0u; i < kN; ++i) sc[i] = (i < 12288u) ? 0.0f : static_cast<float>(i);
            } else {
                // Adversarial multi-document shift (middle doc higher than both anchors)
                for (std::uint32_t i = 0u; i < kN; ++i) {
                    sc[i] = (i >= 10000u && i < 20000u) ? (10.0f + nd(rng)) : nd(rng);
                }
            }
            auto cmp = [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            std::vector<std::pair<float, std::uint32_t>> full_v;
            full_v.reserve(kN);
            for (std::uint32_t i = 0u; i < kN; ++i) full_v.emplace_back(sc[i], i);
            std::sort(full_v.begin(), full_v.end(), cmp);

            const auto wp = dsa_dosa_make_wave_plan(kN, kDsaDosaMaxWaveLenCap);
            std::vector<std::pair<float, std::uint32_t>> cur;
            cur.reserve(kDsaDosaSeedTotal);
            for (std::uint32_t i = 0u; i < kDsaDosaAnchorA; ++i) cur.emplace_back(sc[i], i);
            for (std::uint32_t i = wp.recent_start; i < kN; ++i) cur.emplace_back(sc[i], i);
            std::sort(cur.begin(), cur.end(), cmp);
            cur.resize(kK);
            float tau = cur.back().first;
            std::uint32_t max_tie = cur.back().second;
            for (const auto& kv : cur) {
                if (kv.first == tau && kv.second > max_tie) max_tie = kv.second;
            }

            for (std::uint32_t w = 0u; w < wp.num_waves; ++w) {
                for (std::uint32_t i = wp.waves[w].start; i < wp.waves[w].end; ++i) {
                    if (sc[i] > tau || (sc[i] == tau && i < max_tie)) {
                        cur.emplace_back(sc[i], i);
                    }
                }
                std::sort(cur.begin(), cur.end(), cmp);
                cur.resize(kK);
                tau = cur.back().first;
                max_tie = cur.back().second;
                for (const auto& kv : cur) {
                    if (kv.first == tau && kv.second > max_tie) max_tie = kv.second;
                }
            }
            bool exact = true;
            for (std::uint32_t i = 0u; i < kK; ++i) {
                if (full_v[i].second != cur[i].second || full_v[i].first != cur[i].first) {
                    exact = false;
                    break;
                }
            }
            ctx.check(exact, "DoSA v3 dual-anchor backward max_tie_lslot exact Top-K + tie-break mode=" + std::to_string(mode));
        }
    }

    for (unsigned width : shelf_test::Mistral5GatherFixture::widths) {
        shelf_test::Mistral5GatherFixture(width).reference(ctx);
    }
    // Queue 82 D1 regression: Dyn-K k=0 fallback recovers on next token probe (no permanent latch)
    {
        DynKPolicyConfig pol{};
        pol.enabled = true;
        pol.max_drafts = 3u;
        pol.min_rounds_for_k0_fallback = 8u;
        pol.min_acc_ema_for_any_k = 0.08f;
        pol.k0_probe_interval = 1u;

        shelf::runtime::SpecSessionBudgetState bs{};
        bs.spec_rounds = 10u;
        bs.acc_ema = 0.05;
        bs.was_active = true;
        bs.idle_streak = 0u;

        // 1) Low acc_ema with idle_streak==0 triggers k=0 fallback
        const auto p0 = plan_mistral5_dyn_k(std::span<const shelf::runtime::SpecSessionBudgetState>(&bs, 1u), pol);
        ctx.check(p0.per_session_k.size() == 1u && p0.per_session_k[0] == 0u,
                  "D1: low acc_ema enters k=0 fallback");

        // 2) After 1 AR fallback round (observe_round(0,0)), idle_streak==1 probes k=1
        bs.observe_round(0u, 0u);
        ctx.check(bs.idle_streak == 1u, "D1: observe_round(0,0) increments idle_streak");
        const auto p1 = plan_mistral5_dyn_k(std::span<const shelf::runtime::SpecSessionBudgetState>(&bs, 1u), pol);
        ctx.check(p1.per_session_k.size() == 1u && p1.per_session_k[0] == 1u,
                  "D1: next token after k=0 probes k=1 to recover MTP");

        // 3) Probe accepted -> acc_ema recovers above threshold -> scales back up to k>=2
        bs.observe_round(1u, 1u);
        ctx.check(bs.idle_streak == 0u && bs.acc_ema >= 0.08,
                  "D1: accepted probe restores acc_ema and resets idle_streak");
        const auto p2 = plan_mistral5_dyn_k(std::span<const shelf::runtime::SpecSessionBudgetState>(&bs, 1u), pol);
        ctx.check(p2.per_session_k.size() == 1u && p2.per_session_k[0] >= 2u,
                  "D1: recovered acc_ema restores k>=2");

        // 4) Probe rejected -> falls back to k=0 again, then probes k=1 on next token
        bs.acc_ema = 0.05;
        bs.observe_round(0u, 1u);
        const auto p3 = plan_mistral5_dyn_k(std::span<const shelf::runtime::SpecSessionBudgetState>(&bs, 1u), pol);
        ctx.check(p3.per_session_k[0] == 0u, "D1: rejected probe returns to k=0");
        bs.observe_round(0u, 0u);
        const auto p4 = plan_mistral5_dyn_k(std::span<const shelf::runtime::SpecSessionBudgetState>(&bs, 1u), pol);
        ctx.check(p4.per_session_k[0] == 1u, "D1: subsequent k=0 still probes k=1 on next token");

        // 5) k0_probe_interval==0 disables probing (legacy behavior)
        DynKPolicyConfig pol_nopro = pol;
        pol_nopro.k0_probe_interval = 0u;
        const auto p5 = plan_mistral5_dyn_k(std::span<const shelf::runtime::SpecSessionBudgetState>(&bs, 1u), pol_nopro);
        ctx.check(p5.per_session_k[0] == 0u, "D1: k0_probe_interval=0 disables probe");
    }

    return ctx.finish("test_mistral5_cpu");
}
