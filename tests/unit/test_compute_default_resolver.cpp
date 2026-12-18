#include "apps/compute/compute_cli.h"
#include "support/temp_dir.h"

#include <shelf/kernels/kv_types.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/qwen4/model/logical_names.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

void write_safetensors_header(const fs::path& path, const std::vector<std::string>& keys) {
    nlohmann::json header = nlohmann::json::object();
    std::size_t offset = 0;
    for (const auto& k : keys) {
        header[k] = {
            {"dtype", "BF16"},
            {"shape", nlohmann::json::array({1})},
            {"data_offsets", nlohmann::json::array({offset, offset + 2})},
        };
        offset += 2;
    }
    const std::string raw = header.dump();
    const std::uint64_t len = static_cast<std::uint64_t>(raw.size());
    std::uint8_t le[8]{};
    for (int i = 0; i < 8; ++i) {
        le[i] = static_cast<std::uint8_t>((len >> (8 * i)) & 0xffu);
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(le), 8);
    out.write(raw.data(), static_cast<std::streamsize>(raw.size()));
    const char pad[2] = {0, 0};
    for (std::size_t i = 0; i < keys.size(); ++i) out.write(pad, 2);
}

void write_index(const fs::path& dir, const std::vector<std::string>& keys) {
    nlohmann::json wm = nlohmann::json::object();
    for (const auto& k : keys) {
        wm[k] = "model-00001.safetensors";
    }
    write_safetensors_header(dir / "model-00001.safetensors", keys);
    std::ofstream(dir / "model.safetensors.index.json") << nlohmann::json{{"weight_map", wm}}.dump();
}

fs::path write_cfg(const fs::path& root, const std::string& name, const std::string& json_text) {
    const fs::path dir = root / name;
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << json_text;
    return dir;
}

std::vector<std::string> qwen4_mtp_keys() {
    auto keys = shelf::qwen4::mtp_names(0u, 256u);
    keys[0] = "mtp.fc_hidden.trellis";
    keys.insert(keys.end(), {"mtp.fc_hidden.mul1", "mtp.fc_hidden.suh", "mtp.fc_hidden.svh"});
    return keys;
}

std::vector<std::string> qwen35_dense_mtp_keys() {
    return {
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.up_proj.weight",
        "mtp.layers.0.mlp.down_proj.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
    };
}

std::string qwen4_cfg_json() {
    return R"({"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text",)"
           R"("hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,)"
           R"("num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,)"
           R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,)"
           R"("linear_conv_kernel_dim":4,"vocab_size":248320,"rms_norm_eps":1e-6,)"
           R"("max_position_embeddings":262144,"mtp_num_hidden_layers":1,)"
           R"("layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],)"
           R"("num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,)"
           R"("shared_expert_intermediate_size":512,"ple_layer_ids":[1],"hc_count":2,)"
           R"("hc_lowrank":64,"ple_embed_dim":384,"ngram_size":4,"heads_per_ngram":2,)"
           R"("ngram_vocab_size_base":1024,"split_ngram_parts":1,"eos_token_id":248044,)"
           R"("indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":64,)"
           R"("indexer_budget":512,"indexer_compress_ratio":16},)"
           R"("quantization_config":{"quant_method":"exl3"}})";
}

std::string qwen35_dense_cfg_json(std::size_t head_dim) {
    return R"({"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",)"
           R"("hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,)"
           R"("num_key_value_heads":4,"head_dim":)" + std::to_string(head_dim) +
           R"(,"linear_num_key_heads":16,"linear_num_value_heads":32,)"
           R"("linear_key_head_dim":128,"linear_value_head_dim":128,)"
           R"("linear_conv_kernel_dim":4,"vocab_size":248320,"rms_norm_eps":1e-6,)"
           R"("max_position_embeddings":262144,"intermediate_size":4096,)"
           R"("layer_types":["linear_attention","linear_attention","linear_attention","full_attention"]}})";
}

std::string qwen35_moe_cfg_json() {
    return R"({"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text",)"
           R"("hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,)"
           R"("num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,)"
           R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,)"
           R"("linear_conv_kernel_dim":4,"vocab_size":248320,"rms_norm_eps":1e-6,)"
           R"("max_position_embeddings":262144,"num_experts":256,"num_experts_per_tok":8,)"
           R"("moe_intermediate_size":512,"shared_expert_intermediate_size":512,)"
           R"("layer_types":["linear_attention","linear_attention","linear_attention","full_attention"]}})";
}

std::string plamo3_cfg_json() {
    return R"({"model_type":"plamo3","num_hidden_layers":1,"hidden_size":2,)"
           R"("num_attention_heads":1,"num_key_value_heads":1,"head_dim":2,)"
           R"("intermediate_size":2,"vocab_size":2,"sliding_window_pattern":2,)"
           R"("rms_norm_eps":0.00001,"rope_local_theta":10000,"rope_theta":10000,)"
           R"("rope_scaling_factor":1,"window_size":2048,"max_position_embeddings":2048})";
}

std::string hunyuan_dense_cfg_json() {
    return R"({"model_type":"hunyuan_v1_dense","num_hidden_layers":1,"hidden_size":256,)"
           R"("num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,)"
           R"("intermediate_size":512,"vocab_size":1024,"rms_norm_eps":1e-6,)"
           R"("rope_theta":10000,"max_position_embeddings":4096})";
}

struct RunResult {
    int parse_rc = 0;
    int parallel_rc = 0;
    int validate_rc = 0;
    int default_rc = 0;
    std::string error;
    shelf::app::ComputeOptions opt{};
    shelf::models::ModelRuntimeRequest req{};
    shelf::models::ResolvedModelOptions resolved{};
};

RunResult run_pipeline(const std::vector<std::string>& args) {
    RunResult r{};
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    r.parse_rc = shelf::app::parse_compute_options(static_cast<int>(argv.size()), argv.data(), r.opt);
    if (r.parse_rc != shelf::app::kComputeParseOk) return r;
    r.parallel_rc = shelf::app::resolve_compute_parallel_options(r.opt);
    if (r.parallel_rc != shelf::app::kComputeParseOk) return r;
    r.validate_rc = shelf::app::validate_compute_options(r.opt);
    if (r.validate_rc != shelf::app::kComputeParseOk) return r;
    r.default_rc = shelf::app::resolve_compute_default_options(r.opt, r.req, r.resolved, &r.error);
    return r;
}

void test_format_kv_dtype() {
    using shelf::app::format_kv_cache_dtype;
    using shelf::kernel::KVCacheDType;
    using shelf::kernel::RotG4KVCacheFormat;
    check(format_kv_cache_dtype(KVCacheDType::BF16, {}) == "bf16", "format bf16");
    check(format_kv_cache_dtype(KVCacheDType::FP8_E4M3, {}) == "fp8", "format fp8");
    check(format_kv_cache_dtype(KVCacheDType::ROTG4, RotG4KVCacheFormat{4, 4, 16}) == "rotg4:k4v4",
          "format rotg4:k4v4");
    check(format_kv_cache_dtype(KVCacheDType::ROTG4, RotG4KVCacheFormat{4, 4, 0}) == "rotg4:k4v4:s0",
          "format rotg4:k4v4:s0");
    check(format_kv_cache_dtype(KVCacheDType::ROTG4, RotG4KVCacheFormat{5, 4, 16}) == "rotg4:k5v4",
          "format rotg4:k5v4");
    check(format_kv_cache_dtype(KVCacheDType::ROTG4, RotG4KVCacheFormat{5, 4, 0}) == "rotg4:k5v4:s0",
          "format rotg4:k5v4:s0");
}

void test_qwen4_defaults_and_overrides(const fs::path& root) {
    const fs::path q4_with_mtp = write_cfg(root, "q4_with_mtp", qwen4_cfg_json());
    write_index(q4_with_mtp, qwen4_mtp_keys());

    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string()});
        check(r.default_rc == 0, "q4 default rc");
        check(r.opt.kv_cache_dtype == "rotg4:k4v4" && r.opt.kv_cache_dtype_auto, "q4 auto kv rotg4:k4v4");
        check(r.opt.mtp && r.opt.mtp_auto && r.req.mtp, "q4 auto mtp enabled");
        check(r.resolved.mtp_drafts == 2u, "q4 default mtp_drafts=2");
        check(shelf::app::compute_ngram_enabled(r.opt), "q4 single-gpu auto mtp enables ngram");
        check(r.opt.max_seq_len_auto && r.opt.max_seq_len == 131072ul, "q4 auto max_seq_len 131072");
    }

    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                               "--kv-tier-dir", (root / "tier").string()});
        check(r.default_rc == 0 && r.opt.kv_cache_dtype == "rotg4:k4v4:s0" && r.opt.kv_cache_dtype_auto,
              "q4 kv-tier auto kv -> rotg4:k4v4:s0");
    }

    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                               "--kv-cache-dtype", "bf16", "--no-mtp", "--max-seq-len", "32768"});
        check(r.default_rc == 0, "q4 opt-out rc");
        check(r.opt.kv_cache_dtype == "bf16" && !r.opt.kv_cache_dtype_auto, "q4 explicit bf16");
        check(!r.opt.mtp && !r.opt.mtp_auto && !r.req.mtp, "q4 --no-mtp disables mtp");
        check(!shelf::app::compute_ngram_enabled(r.opt), "q4 --no-mtp disables implicit ngram");
        check(!r.opt.max_seq_len_auto && r.opt.max_seq_len == 32768ul, "q4 explicit max_seq_len");
    }

    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                               "--mtp-drafts", "0"});
        check(r.default_rc == 0 && !r.opt.mtp && !r.opt.mtp_auto &&
              r.opt.mtp_mode == shelf::models::MtpMode::ForceOff,
              "q4 --mtp-drafts 0 disables mtp");
    }

    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                               "--mtp-drafts", "3"});
        check(r.default_rc == 0 && r.opt.mtp && !r.opt.mtp_auto &&
              r.opt.mtp_mode == shelf::models::MtpMode::ForceOn && r.resolved.mtp_drafts == 3u,
              "q4 --mtp-drafts 3 forces mtp with depth 3");
    }

    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                               "--mtp", "--no-mtp"});
        check(r.default_rc == 0 && !r.opt.mtp && r.opt.mtp_mode == shelf::models::MtpMode::ForceOff,
              "switch order --mtp --no-mtp -> ForceOff");
        auto r2 = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                "--no-mtp", "--mtp"});
        check(r2.default_rc == 0 && r2.opt.mtp && r2.opt.mtp_mode == shelf::models::MtpMode::ForceOn,
              "switch order --no-mtp --mtp -> ForceOn");
    }

    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                               "--mtp", "--mtp-drafts", "0"});
        check(r.parse_rc == shelf::app::kComputeParseError, "reject --mtp --mtp-drafts 0");
        auto r2 = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                "--no-mtp", "--mtp-drafts", "2"});
        check(r2.parse_rc == shelf::app::kComputeParseError, "reject --no-mtp --mtp-drafts 2");
    }

    {
        auto r_df = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                  "--dflash2-model-dir", root.string()});
        check(r_df.default_rc == 0 && !r_df.opt.mtp && r_df.opt.mtp_auto,
              "auto mtp disabled by --dflash2-model-dir");
        auto r_ng = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                  "--ngram"});
        check(r_ng.default_rc == 0 && !r_ng.opt.mtp && r_ng.opt.mtp_auto,
              "auto mtp disabled by standalone --ngram");
        auto r_cache = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                     "--ngram-cache"});
        check(r_cache.default_rc == 0 && r_cache.opt.ngram && !r_cache.opt.mtp && r_cache.opt.mtp_auto,
              "standalone ngram cache suppresses auto mtp");
        auto r_conflict = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                        "--mtp", "--ngram-cache"});
        check(r_conflict.validate_rc == shelf::app::kComputeParseError, "reject mtp with ngram cache");
        auto r_df_conflict = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                           "--dflash2-model-dir", root.string(), "--mtp"});
        check(r_df_conflict.validate_rc == shelf::app::kComputeParseError, "reject mtp with dflash2");
        auto r_dl = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                  "--dump-logits", (root / "logits.bin").string()});
        check(r_dl.default_rc == 0 && !r_dl.opt.mtp && r_dl.opt.mtp_auto,
              "auto mtp disabled by --dump-logits");
        auto r_pp = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                  "--pipeline-parallel", "2", "--device", "0,1", "--prefix-cache", "0"});
        check(r_pp.default_rc == 0 && !r_pp.opt.mtp && r_pp.opt.mtp_auto,
              "auto mtp disabled by --pipeline-parallel 2");
        auto r_tp = run_pipeline({"shelf-compute", "--model-dir", q4_with_mtp.string(),
                                  "--tensor-parallel", "2", "--device", "0,1"});
        check(r_tp.default_rc == 0 && r_tp.opt.mtp && r_tp.opt.mtp_auto &&
              !shelf::app::compute_ngram_enabled(r_tp.opt),
              "q4 TP=2 enables auto mtp without implicit ngram");
    }

    const fs::path q4_no_mtp = write_cfg(root, "q4_no_mtp", qwen4_cfg_json());
    write_index(q4_no_mtp, {"model.language_model.embed_tokens.weight"});
    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q4_no_mtp.string()});
        check(r.default_rc == 0 && !r.opt.mtp && r.opt.mtp_auto,
              "q4 without mtp weights silently falls back to AR in auto mode");
        auto r_force = run_pipeline({"shelf-compute", "--model-dir", q4_no_mtp.string(), "--mtp"});
        check(r_force.default_rc == shelf::app::kComputeParseError &&
              r_force.error.find("no embedded MTP weights") != std::string::npos,
              "q4 --mtp without weights fails cleanly");
    }
}

void test_incomplete_checkpoints(const fs::path& root) {
    const auto dir = write_cfg(root, "incomplete", qwen4_cfg_json());
    const auto keys = qwen4_mtp_keys();
    const auto shard = dir / "model-00001.safetensors";
    const auto index = dir / "model.safetensors.index.json";
    auto rejected = [&](const std::string& reason) {
        const auto r = run_pipeline({"shelf-compute", "--model-dir", dir.string()});
        check(r.parse_rc == 0 && r.parallel_rc == 0 && r.validate_rc == 0 && r.default_rc == 0 &&
              r.opt.mtp_auto && !r.opt.mtp, reason);
    };
    auto partial = keys;
    partial.pop_back();
    write_index(dir, partial);
    rejected("missing EXL3 vector");
    partial = keys;
    partial.erase(partial.begin() + 40);
    write_index(dir, partial);
    rejected("missing routed expert");
    write_index(dir, keys);
    auto data = nlohmann::json::parse(std::ifstream(index));
    for (const auto& bad : {shard.string(), std::string("../incomplete/model-00001.safetensors"),
                            std::string("model-00001.safetensors\0extra", 29), std::string("missing")}) {
        data["weight_map"][keys.front()] = bad;
        std::ofstream(index) << data;
        rejected("invalid shard path");
    }
    std::ofstream(index) << "{";
    rejected("malformed index");
    write_index(dir, keys);
    fs::resize_file(shard, fs::file_size(shard) - 1);
    rejected("truncated payload");
    std::ofstream(shard, std::ios::binary) << std::string(8, '\xff');
    rejected("oversized header");
    std::ofstream(shard, std::ios::binary) << "bad";
    rejected("truncated header");
    fs::remove(shard);
    rejected("missing shard");
}

void test_qwen35_manifest_and_other_families(const fs::path& root) {
    const fs::path q35_single = write_cfg(root, "q35_single", qwen35_dense_cfg_json(256u));
    write_safetensors_header(q35_single / "model.safetensors", qwen35_dense_mtp_keys());
    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q35_single.string()});
        check(r.default_rc == 0 && r.opt.kv_cache_dtype == "rotg4:k4v4" &&
              r.opt.mtp && r.opt.mtp_auto && r.resolved.mtp_drafts == 7u,
              "q35 dense single-shard auto resolves rotg4:k4v4 + mtp(7)");
        auto r_tp2 = run_pipeline({"shelf-compute", "--model-dir", q35_single.string(),
                                   "--tensor-parallel", "2", "--device", "0,1"});
        check(r_tp2.default_rc == 0 && !r_tp2.opt.mtp && r_tp2.opt.mtp_auto,
              "q35 dense TP=2 disables auto mtp");
        auto r_loop2 = run_pipeline({"shelf-compute", "--model-dir", q35_single.string(),
                                     "--loop-adapter", q35_single.string()});
        check(r_loop2.default_rc == 0 && !r_loop2.opt.mtp && r_loop2.opt.mtp_auto,
              "q35 dense loop-adapter default T=2 disables auto mtp");
        auto r_loop1 = run_pipeline({"shelf-compute", "--model-dir", q35_single.string(),
                                     "--loop-adapter", q35_single.string(), "--loop-depth", "1"});
        check(r_loop1.default_rc == 0 && r_loop1.opt.mtp && r_loop1.opt.mtp_auto,
              "q35 dense loop-adapter T=1 allows auto mtp");
    }

    auto bad_extra_layer = qwen35_dense_mtp_keys();
    bad_extra_layer.push_back("mtp.layers.1.self_attn.q_proj.weight");
    const fs::path q35_2l = write_cfg(root, "q35_2l", qwen35_dense_cfg_json(256u));
    write_safetensors_header(q35_2l / "model.safetensors", bad_extra_layer);
    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q35_2l.string()});
        check(r.default_rc == 0 && !r.opt.mtp, "q35 dense rejects multi-layer mtp in auto");
    }

    const fs::path q35_manifest = write_cfg(root, "q35_manifest", qwen35_dense_cfg_json(256u));
    {
        const auto keys = qwen35_dense_mtp_keys();
        nlohmann::json tensors = nlohmann::json::object();
        std::vector<std::string> phys;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const std::string p = "data" + std::to_string(i);
            tensors[keys[i]] = {{"payloads", nlohmann::json::array({{{"tensor", p}}})}};
            phys.push_back(p);
        }
        std::ofstream(q35_manifest / "shelf_quantization.json")
            << nlohmann::json{{"tensors", tensors}}.dump();
        write_safetensors_header(q35_manifest / "model.safetensors", phys);
        auto r = run_pipeline({"shelf-compute", "--model-dir", q35_manifest.string()});
        check(r.default_rc == 0 && r.opt.mtp, "manifest-mapped mtp payloads detected");

        tensors[keys[0]]["payloads"].push_back({{"tensor", 42}});
        std::ofstream(q35_manifest / "shelf_quantization.json")
            << nlohmann::json{{"tensors", tensors}}.dump();
        auto malformed = run_pipeline({"shelf-compute", "--model-dir", q35_manifest.string()});
        check(malformed.default_rc == 0 && !malformed.opt.mtp, "malformed payload reference rejected");
        tensors[keys[0]]["payloads"].erase(1);
        std::ofstream(q35_manifest / "shelf_quantization.json")
            << nlohmann::json{{"tensors", tensors}}.dump();
        write_safetensors_header(q35_manifest / "model.safetensors", {"data0"});
        auto r_stale = run_pipeline({"shelf-compute", "--model-dir", q35_manifest.string()});
        check(r_stale.default_rc == 0 && !r_stale.opt.mtp, "stale manifest-mapped mtp rejected");
    }

    const fs::path q35_moe = write_cfg(root, "q35_moe", qwen35_moe_cfg_json());
    write_index(q35_moe, {"model.language_model.embed_tokens.weight"});
    const fs::path ext_mtp_dir = root / "ext_mtp";
    fs::create_directories(ext_mtp_dir);
    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q35_moe.string(),
                               "--mtp-dir", ext_mtp_dir.string()});
        check(r.default_rc == 0 && r.opt.mtp && !r.opt.mtp_auto &&
              r.opt.mtp_mode == shelf::models::MtpMode::ForceOn,
              "--mtp-dir implies ForceOn without explicit --mtp");
        auto r_no = run_pipeline({"shelf-compute", "--model-dir", q35_moe.string(),
                                  "--no-mtp", "--mtp-dir", ext_mtp_dir.string()});
        check(r_no.validate_rc == shelf::app::kComputeParseError,
              "--no-mtp --mtp-dir rejected");
    }

    const fs::path q35_hd128 = write_cfg(root, "q35_hd128", qwen35_dense_cfg_json(128u));
    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", q35_hd128.string()});
        check(r.default_rc == 0 && r.opt.kv_cache_dtype == "bf16" && !r.opt.mtp,
              "head_dim=128 resolves to bf16 and AR");
    }

    const fs::path plamo = write_cfg(root, "plamo3", plamo3_cfg_json());
    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", plamo.string()});
        check(r.default_rc == 0 && r.opt.kv_cache_dtype == "bf16" && !r.opt.mtp &&
              r.opt.max_seq_len == 2048ul && r.resolved.fixed_auto_context,
              "plamo3 auto resolves to bf16, AR, max_seq_len=2048");
        auto r_force = run_pipeline({"shelf-compute", "--model-dir", plamo.string(), "--mtp"});
        check(r_force.default_rc == shelf::app::kComputeParseError,
              "plamo3 --mtp fails cleanly");
    }

    const fs::path hy_mt = write_cfg(root, "hy_mt", hunyuan_dense_cfg_json());
    {
        auto r = run_pipeline({"shelf-compute", "--model-dir", hy_mt.string()});
        check(r.default_rc == 0 && r.opt.kv_cache_dtype == "bf16" && !r.opt.mtp &&
              r.opt.max_seq_len == 4096ul,
              "hunyuan_dense auto resolves to bf16, AR, max_seq_len=4096");
        auto r_force = run_pipeline({"shelf-compute", "--model-dir", hy_mt.string(), "--mtp"});
        check(r_force.default_rc == shelf::app::kComputeParseError,
              "hunyuan_dense --mtp fails cleanly");
    }
}

}

int main() {
    shelf_test::ScopedTempDir temp_dir("shelf-compute-defaults-");
    if (!temp_dir.ok()) return 1;
    test_format_kv_dtype();
    test_qwen4_defaults_and_overrides(temp_dir.path());
    test_incomplete_checkpoints(temp_dir.path());
    test_qwen35_manifest_and_other_families(temp_dir.path());
    if (g_fail != 0) {
        std::fprintf(stderr, "test_compute_default_resolver: %d failures\n", g_fail);
        return 1;
    }
    return 0;
}
