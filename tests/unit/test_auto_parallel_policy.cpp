#include "apps/compute/compute_cli.h"
#include "support/temp_dir.h"

#include <shelf/models/hy4_flash/residency.h>
#include <shelf/models/model_policy.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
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

fs::path write_model_dir(const fs::path& root, const std::string& name, const std::string& cfg_json,
                         const std::string& quant_json = "") {
    const fs::path dir = root / name;
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << cfg_json;
    if (!quant_json.empty()) {
        std::ofstream(dir / "shelf_quantization.json") << quant_json;
    }
    return dir;
}

std::string qwen4_config_json(const std::string& model_type, const std::string& text_type,
                              std::size_t experts, std::size_t moe_inter) {
    return R"({"model_type":")" + model_type + R"(","text_config":{"model_type":")" + text_type +
           R"(","hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,)" +
           R"("num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,)" +
           R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,)" +
           R"("linear_conv_kernel_dim":4,"vocab_size":248320,"rms_norm_eps":1e-6,)" +
           R"("max_position_embeddings":262144,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],)" +
           R"("num_experts":)" + std::to_string(experts) +
           R"(,"num_experts_per_tok":8,"moe_intermediate_size":)" + std::to_string(moe_inter) +
           R"(,"shared_expert_intermediate_size":)" + std::to_string(moe_inter) +
           R"(,"ple_layer_ids":[1],"hc_count":2,"hc_lowrank":64,"ple_embed_dim":384,"ngram_size":4,"heads_per_ngram":2,"ngram_vocab_size_base":1024,"split_ngram_parts":1,"eos_token_id":248044,)" +
           R"("indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":64,"indexer_budget":512,"indexer_compress_ratio":16}})";
}

std::string qwen4_config_with_quant(const std::string& model_type, const std::string& text_type,
                                    std::size_t experts, std::size_t moe_inter,
                                    const std::string& quant_method) {
    std::string base = qwen4_config_json(model_type, text_type, experts, moe_inter);
    if (!quant_method.empty()) {
        base.pop_back();
        if (quant_method == "fp8") {
            base += R"(,"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}})";
        } else {
            base += R"(,"quantization_config":{"quant_method":")" + quant_method + R"("}})";
        }
    }
    return base;
}

std::string qwen35_dense_config_json(std::size_t inter, const std::string& quant_method) {
    std::string qblock;
    if (!quant_method.empty()) {
        qblock = R"(,"quantization_config":{"quant_method":")" + quant_method + R"("})";
    }
    return R"({"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",)"
           R"("hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":24,)"
           R"("num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,)"
           R"("linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,)"
           R"("linear_conv_kernel_dim":4,"vocab_size":248320,"rms_norm_eps":1e-6,)"
           R"("max_position_embeddings":262144,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],)"
           R"("intermediate_size":)" + std::to_string(inter) + "}" + qblock + "}";
}

std::string qwen35_moe_config_json(std::size_t moe_inter, const std::string& quant_method) {
    std::string qblock;
    if (!quant_method.empty()) {
        qblock = R"(,"quantization_config":{"quant_method":")" + quant_method + R"("})";
    }
    return R"({"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text",)"
           R"("hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,)"
           R"("num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,)"
           R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,)"
           R"("linear_conv_kernel_dim":4,"vocab_size":248320,"rms_norm_eps":1e-6,)"
           R"("max_position_embeddings":262144,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],)"
           R"("num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":)" +
           std::to_string(moe_inter) + R"(,"shared_expert_intermediate_size":512})" + qblock + "}";
}

std::string plamo3_config_json() {
    return R"({"model_type":"plamo3","num_hidden_layers":1,"hidden_size":2,)"
           R"("num_attention_heads":1,"num_key_value_heads":1,"head_dim":2,)"
           R"("intermediate_size":2,"vocab_size":2,"sliding_window_pattern":2,)"
           R"("rms_norm_eps":0.00001,"rope_local_theta":10000,"rope_theta":10000,)"
           R"("rope_scaling_factor":1,"window_size":2048,"max_position_embeddings":2048})";
}

std::string hunyuan_dense_config_json() {
    return R"({"model_type":"hunyuan_v1_dense","num_hidden_layers":1,"hidden_size":256,)"
           R"("num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,)"
           R"("intermediate_size":512,"vocab_size":1024,"rms_norm_eps":1e-6,)"
           R"("rope_theta":10000,"max_position_embeddings":4096})";
}

void run_cli(const std::vector<std::string>& args, shelf::app::ComputeOptions& opt,
             int& parse_rc, int& resolve_rc, int& validate_rc) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (const auto& s : args) {
        argv.push_back(const_cast<char*>(s.c_str()));
    }
    opt = shelf::app::ComputeOptions{};
    parse_rc = shelf::app::parse_compute_options(static_cast<int>(argv.size()), argv.data(), opt);
    resolve_rc = parse_rc == shelf::app::kComputeParseOk
        ? shelf::app::resolve_compute_parallel_options(opt)
        : parse_rc;
    validate_rc = resolve_rc == shelf::app::kComputeParseOk
        ? shelf::app::validate_compute_options(opt)
        : resolve_rc;
}

void test_model_layer(const fs::path& root) {
    const fs::path q4_exl3 = write_model_dir(
        root, "q4_exl3",
        qwen4_config_with_quant("qwen4_moe", "qwen4_moe_text", 256, 512, "exl3"));
    const fs::path q4_fp8 = write_model_dir(
        root, "q4_fp8",
        qwen4_config_with_quant("qwen4_moe", "qwen4_moe_text", 256, 512, "fp8"));
    const fs::path fn_exl3 = write_model_dir(
        root, "fn_exl3",
        qwen4_config_with_quant("qwen4_exp", "qwen4_exp_text", 512, 640, "exl3"));
    const fs::path fn_bf16 = write_model_dir(
        root, "fn_bf16",
        qwen4_config_with_quant("qwen4_exp", "qwen4_exp_text", 512, 640, ""));
    const fs::path q38_dense = write_model_dir(
        root, "q38_dense", qwen35_dense_config_json(17408, "exl3"));
    const fs::path q36_moe = write_model_dir(
        root, "q36_moe", qwen35_moe_config_json(512, "exl3"));
    const fs::path q36_moe_640 = write_model_dir(
        root, "q36_moe_640", qwen35_moe_config_json(640, "exl3"));
    const fs::path plamo = write_model_dir(root, "plamo3", plamo3_config_json());
    const fs::path hy_mt = write_model_dir(root, "hy_mt", hunyuan_dense_config_json());

    {
        auto r1 = shelf::models::resolve_auto_parallel_config(q4_exl3.string(), 1u);
        check(r1.ok() && r1.value().tensor_parallel == 1u && r1.value().expert_parallel == 1u &&
              r1.value().backbone_tp == 0u, "q4_exl3 1G");
        auto r2 = shelf::models::resolve_auto_parallel_config(q4_exl3.string(), 2u);
        check(r2.ok() && r2.value().tensor_parallel == 2u && r2.value().expert_parallel == 1u &&
              r2.value().backbone_tp == 0u, "q4_exl3 2G -> TP=2");
        auto r4 = shelf::models::resolve_auto_parallel_config(q4_exl3.string(), 4u);
        check(r4.ok() && r4.value().tensor_parallel == 4u && r4.value().expert_parallel == 1u &&
              r4.value().backbone_tp == 0u, "q4_exl3 4G -> TP=4");
        auto r3 = shelf::models::resolve_auto_parallel_config(q4_exl3.string(), 3u);
        check(!r3.ok(), "q4_exl3 3G rejected");
    }
    {
        auto r2 = shelf::models::resolve_auto_parallel_config(q4_fp8.string(), 2u);
        check(r2.ok() && r2.value().tensor_parallel == 2u && r2.value().expert_parallel == 1u,
              "q4_fp8 2G -> TP=2");
        auto r4 = shelf::models::resolve_auto_parallel_config(q4_fp8.string(), 4u);
        check(r4.ok() && r4.value().tensor_parallel == 1u && r4.value().expert_parallel == 4u &&
              r4.value().backbone_tp == 0u, "q4_fp8 4G -> EP=4");
    }
    {
        auto r2 = shelf::models::resolve_auto_parallel_config(fn_exl3.string(), 2u);
        check(r2.ok() && r2.value().tensor_parallel == 1u && r2.value().expert_parallel == 2u &&
              r2.value().backbone_tp == 2u, "fn_exl3 2G -> EP=2 + BB-TP=2");
        auto r4 = shelf::models::resolve_auto_parallel_config(fn_exl3.string(), 4u);
        check(r4.ok() && r4.value().tensor_parallel == 4u && r4.value().expert_parallel == 1u &&
              r4.value().backbone_tp == 0u, "fn_exl3 4G -> TP=4");
        auto r3 = shelf::models::resolve_auto_parallel_config(fn_exl3.string(), 3u);
        check(!r3.ok(), "fn_exl3 3G rejected");
    }
    {
        auto r2 = shelf::models::resolve_auto_parallel_config(fn_bf16.string(), 2u);
        check(!r2.ok(), "fn_bf16 2G rejected by expert loader");
        auto r4 = shelf::models::resolve_auto_parallel_config(fn_bf16.string(), 4u);
        check(!r4.ok(), "fn_bf16 4G rejected by expert loader");
    }
    {
        auto r2 = shelf::models::resolve_auto_parallel_config(q38_dense.string(), 2u);
        check(r2.ok() && r2.value().tensor_parallel == 2u && r2.value().expert_parallel == 1u,
              "q38_dense 2G -> TP=2");
        auto r4 = shelf::models::resolve_auto_parallel_config(q38_dense.string(), 4u);
        check(r4.ok() && r4.value().tensor_parallel == 4u && r4.value().expert_parallel == 1u,
              "q38_dense 4G -> TP=4");
        auto r3 = shelf::models::resolve_auto_parallel_config(q38_dense.string(), 3u);
        check(!r3.ok(), "q38_dense 3G rejected");
    }
    {
        auto r2 = shelf::models::resolve_auto_parallel_config(q36_moe.string(), 2u);
        check(r2.ok() && r2.value().tensor_parallel == 1u && r2.value().expert_parallel == 2u,
              "q36_moe EXL3 2G -> EP=2");
        auto r4 = shelf::models::resolve_auto_parallel_config(q36_moe.string(), 4u);
        check(r4.ok() && r4.value().tensor_parallel == 1u && r4.value().expert_parallel == 4u,
              "q36_moe EXL3 4G -> EP=4");
        auto r640 = shelf::models::resolve_auto_parallel_config(q36_moe_640.string(), 2u);
        check(r640.ok() && r640.value().tensor_parallel == 1u && r640.value().expert_parallel == 2u &&
              r640.value().backbone_tp == 0u, "q36_moe_640 2G -> EP=2");
    }
    check(!shelf::models::resolve_auto_parallel_config(plamo.string(), 2u).ok(), "plamo3 2G rejected");
    check(!shelf::models::resolve_auto_parallel_config(hy_mt.string(), 2u).ok(), "hunyuan_dense 2G rejected");
}

void test_compute_cli(const fs::path& root) {
    const fs::path q4 = root / "q4_exl3";
    const fs::path fn = root / "fn_exl3";

    shelf::app::ComputeOptions opt;
    int p = 0, r = 0, v = 0;

    run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", "0,1"}, opt, p, r, v);
    check(p == 0 && r == 0 && v == 0 && opt.tp == 2 && opt.expert_parallel == 1 &&
          opt.backbone_tp == 0 && opt.parallel_auto, "cli q4 2G auto TP=2");

    run_cli({"shelf-compute", "--model-dir", fn.string(), "--device", "0,1"}, opt, p, r, v);
    check(p == 0 && r == 0 && v == 0 && opt.tp == 1 && opt.expert_parallel == 2 &&
          opt.backbone_tp == 2 && opt.parallel_auto, "cli fn 2G auto EP=2+BB-TP=2");

    run_cli({"shelf-compute", "--model-dir", fn.string(), "--device", "0,1,2,3"}, opt, p, r, v);
    check(p == 0 && r == 0 && v == 0 && opt.tp == 4 && opt.expert_parallel == 1 &&
          opt.backbone_tp == 0 && opt.parallel_auto, "cli fn 4G auto TP=4");

    run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", "0,1",
             "--tensor-parallel", "1"}, opt, p, r, v);
    check(p == 0 && r == 0 && v == shelf::app::kComputeParseError && !opt.parallel_auto,
          "cli explicit --tensor-parallel 1 not overridden");

    run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", "0,1",
             "--expert-parallel", "2"}, opt, p, r, v);
    check(p == 0 && r == 0 && v == 0 && opt.tp == 1 && opt.expert_parallel == 2 &&
          !opt.parallel_auto, "cli explicit --expert-parallel 2 preserved");

    for (const char* flag : {"--ep", "--pipeline-parallel", "--backbone-tp"}) {
        run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", "0,1", flag,
                 std::string(flag) == "--backbone-tp" ? "0" : "1"}, opt, p, r, v);
        check(p == 0 && r == 0 && v != 0 && !opt.parallel_auto, std::string(flag) + " explicit default");
    }
    run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", " 02 , 0 "}, opt, p, r, v);
    check(v == 0 && opt.devices == std::vector<int>{2, 0} && opt.tp == 2, "device order and spaces");
    for (const char* invalid : {"-0", "-1", "0,", ",1", "0,,1", "0,  ", "0,+1", "65536", "0,00"}) {
        run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", invalid}, opt, p, r, v);
        check(v != 0, std::string("invalid devices: ") + invalid);
    }
    run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", "0"}, opt, p, r, v);
    check(v == 0 && !opt.parallel_auto && opt.tp == 1, "single explicit device");
    run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", "0,1",
             "--pipeline-parallel", "2"}, opt, p, r, v);
    check(v == 0 && !opt.parallel_auto && opt.pipeline_parallel == 2, "explicit PP=2");
    run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", "0,0"}, opt, p, r, v);
    check(r == shelf::app::kComputeParseError, "cli duplicate devices rejected");

    run_cli({"shelf-compute", "--model-dir", q4.string(), "--device", "0,1,2"}, opt, p, r, v);
    check(r == shelf::app::kComputeParseError, "cli 3 GPUs rejected");
}

void test_hy4_topology() {
    int ep = 0, tp = 0;
    bool is_auto = false;

    check(shelf::hy4::Residency::resolve_parallel_topology(1, false, 0, false, 1, ep, tp, is_auto).ok() &&
          ep == 1 && tp == 1 && !is_auto, "hy4 1G");
    check(shelf::hy4::Residency::resolve_parallel_topology(2, false, 0, false, 1, ep, tp, is_auto).ok() &&
          ep == 1 && tp == 2 && is_auto, "hy4 2G -> TP=2");
    check(shelf::hy4::Residency::resolve_parallel_topology(3, false, 0, false, 1, ep, tp, is_auto).ok() &&
          ep == 3 && tp == 1 && is_auto, "hy4 3G -> EP=3");
    check(shelf::hy4::Residency::resolve_parallel_topology(4, false, 0, false, 1, ep, tp, is_auto).ok() &&
          ep == 1 && tp == 4 && is_auto, "hy4 4G -> TP=4, EP=1");
    check(!shelf::hy4::Residency::resolve_parallel_topology(5, false, 0, false, 1, ep, tp, is_auto).ok(),
          "hy4 5G rejected");

    check(shelf::hy4::Residency::resolve_parallel_topology(4, true, 4, false, 1, ep, tp, is_auto).ok() &&
          ep == 4 && tp == 1 && !is_auto, "hy4 4G explicit EP=4");
    check(shelf::hy4::Residency::resolve_parallel_topology(4, true, 2, true, 2, ep, tp, is_auto).ok() &&
          ep == 2 && tp == 2 && !is_auto, "hy4 4G explicit EP=2 TP=2");
    check(shelf::hy4::Residency::resolve_parallel_topology(4, false, 0, true, 1, ep, tp, is_auto).ok() &&
          ep == 4 && tp == 1 && !is_auto, "hy4 4G explicit TP=1 -> EP=4");
    check(!shelf::hy4::Residency::resolve_parallel_topology(3, false, 0, true, 2, ep, tp, is_auto).ok(),
          "hy4 3G explicit TP=2 mismatch rejected");
}

}

int main() {
    shelf_test::ScopedTempDir temp_dir("shelf-auto-parallel-");
    if (!temp_dir.ok()) return 1;
    test_model_layer(temp_dir.path());
    test_compute_cli(temp_dir.path());
    test_hy4_topology();
    return g_fail == 0 ? 0 : 1;
}
