#include "support/test_harness.h"

#include <shelf/io/safetensors_writer.h>
#include <shelf/models/mistral5/backend.h>
#include <shelf/models/mistral5/checkpoint.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/reference_cpu.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/quantization/mxfp4/mxfp4.h>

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
        }},
        {"converted", {{"PackMxfp4RoutedExperts", true}}},
    };
    return j.dump();
}

void write_synthetic_mini_checkpoint(const fs::path& dir, bool corrupt_qscale = false) {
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
        }},
        {"converted", {{"PackMxfp4RoutedExperts", true}}},
    };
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
                if (ck.ok()) ranks.push_back(ck.release());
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
        bad["dsa"]["topk"] = 2049;
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject invalid DSA top-k");
        bad = params;
        bad["head_dim"] = 257;
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject oversized attention head");
        bad = params;
        bad.erase("moe");
        ctx.check(!parse_config_json(bad.dump()).ok(), "reject missing experts");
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
        shelf::runtime::SamplingConfig sc{};
        sc.temperature = 0.0f;
        std::uint64_t rng = 42u;
        ctx.check(sample_logits_cpu(logits, sc, rng) == 1, "greedy sampling picks argmax");

        sc.temperature = 1.0f;
        sc.top_p = 1.0f;
        sc.min_p = 0.5f;
        bool only_top2 = true;
        for (int i = 0; i < 64; ++i) {
            const std::int32_t tok = sample_logits_cpu(logits, sc, rng);
            if (tok != 1 && tok != 2) only_top2 = false;
        }
        ctx.check(only_top2, "min_p filters out low-probability tokens");
    }

    return ctx.finish("test_mistral5_cpu");
}
