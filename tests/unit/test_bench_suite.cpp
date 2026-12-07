#include "bench_executor_config.h"
#include "suite_spec.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using nlohmann::json;
using namespace shelf::bench;

int g_failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::printf("FAIL %s\n", name);
        ++g_failures;
    }
}

bool parse_cli_vec(const std::vector<std::string>& args, SuiteOptions& opts,
                   bool& help, std::string& error) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    std::vector<std::string> owned = args;
    for (auto& s : owned) argv.push_back(s.data());
    return parse_suite_cli(static_cast<int>(argv.size()), argv.data(), opts, help, error);
}

void test_json_manifest_all_kinds_and_aliases() {
    const std::string spec = R"({
        "model_dir": "/models/example",
        "device": 0,
        "page_tokens": 16,
        "kv_cache_dtype": "bf16",
        "rope_factor": "auto",
        "token_file": "/data/corpus.psktok",
        "tokens_offset": 4,
        "cases": [
            {
                "name": "pp_16k",
                "kind": "pp",
                "prompt_len": 16384,
                "prefill_chunk": 4096,
                "ple_prefetch": true,
                "repeats": 5,
                "warmup": 1,
                "kv_cache_dtype": "fp8"
            },
            {
                "name": "tg_rotg4",
                "type": "tg",
                "ctx": 1024,
                "gen": 64,
                "warmup": 2,
                "mode": "greedy",
                "compute_logits": true,
                "kv_cache_dtype": "rotg4:k5v4"
            },
            {
                "name": "batch_mix",
                "kind": "batch",
                "ctx": 512,
                "suffix_tokens": 16,
                "gen": 32,
                "concurrency": 6,
                "warmup": 1,
                "prefill_chunk": 256,
                "same_suffix": true,
                "kv_cache_dtype": "rotg4:k4v4"
            },
            {
                "name": "qual_bf16",
                "kind": "quality",
                "ctx": 128,
                "score_start": 129,
                "gen": 256,
                "prefill_chunk": 1024,
                "concurrency": 2,
                "dump_logits": "/tmp/out.psq",
                "reference_logits": "/tmp/ref.psq",
                "kv_cache_dtype": "bf16"
            }
        ]
    })";

    SuiteOptions opts;
    std::string err;
    check(load_suite_spec_json(spec, opts, err), "load full json spec");
    check(finalize_suite_options(opts, err), "finalize full json spec");
    check(opts.model_dir == "/models/example", "top model_dir");
    check(opts.cases.size() == 4u, "four cases parsed");
    if (opts.cases.size() != 4u) return;

    const auto& c0 = opts.cases[0];
    check(c0.kind == SuiteCaseKind::Pp && c0.name == "pp_16k", "case 0 pp");
    check(c0.pp.prompt_tokens == 16384, "pp prompt_len alias");
    check(c0.pp.prefill_chunk == 4096, "pp prefill_chunk");
    check(c0.pp.ple_prefetch.has_value() && *c0.pp.ple_prefetch, "pp ple_prefetch");
    check(c0.pp.runs == 5 && c0.pp.warmup == 1, "pp repeats and warmup");
    check(c0.pp.kv_cache_dtype == "fp8", "pp kv_cache_dtype override");
    check(c0.pp.tokens_file == "/data/corpus.psktok", "pp inherited token_file");
    check(c0.pp.tokens_offset == 4, "pp inherited tokens_offset");

    const auto& c1 = opts.cases[1];
    check(c1.kind == SuiteCaseKind::Tg && c1.name == "tg_rotg4", "case 1 tg");
    check(c1.tg.context == 1024 && c1.tg.tokens == 64 && c1.tg.warmup == 2, "tg ctx/gen/warmup");
    check(c1.tg.mode == "greedy" && c1.tg.compute_logits, "tg mode greedy");
    check(c1.tg.kv_cache_dtype == "rotg4:k5v4", "tg kv_cache_dtype rotg4:k5v4");
    check(c1.tg.rotg4_format.k_bits == 5u && c1.tg.rotg4_format.v_bits == 4u,
          "tg rotg4:k5v4 format parsed");

    const auto& c2 = opts.cases[2];
    check(c2.kind == SuiteCaseKind::Batch && c2.name == "batch_mix", "case 2 batch");
    check(c2.batch.prefix_tokens == 512 && c2.batch.suffix_tokens == 16, "batch prefix/suffix");
    check(c2.batch.max_new_tokens == 32 && c2.batch.requests == 6, "batch gen/concurrency");
    check(c2.batch.warmup == 1 && c2.batch.max_sched_tokens == 256, "batch warmup/sched");
    check(c2.batch.same_suffix && c2.batch.kv_cache_dtype == "rotg4:k4v4", "batch same_suffix/kv");

    const auto& c3 = opts.cases[3];
    check(c3.kind == SuiteCaseKind::Quality && c3.name == "qual_bf16", "case 3 quality");
    check(c3.quality.context == 128 && c3.quality.score_start == 129, "quality ctx/score_start");
    check(c3.quality.positions == 256 && c3.quality.batch_size == 2, "quality gen/concurrency");
    check(c3.quality.dump_path == "/tmp/out.psq", "quality dump_logits alias");
    check(c3.quality.compare_path == "/tmp/ref.psq", "quality reference_logits alias");
    check(c3.quality.kv_dtype == shelf::kernel::KVCacheDType::BF16, "quality bf16 dtype");

    const auto pp_exec = make_pp_executor_config(
        static_cast<uint32_t>(c0.pp.prefill_chunk),
        static_cast<uint32_t>(c0.pp.prompt_tokens + 16),
        c0.pp.decode_backend, std::nullopt);
    check(pp_exec.max_batch_rows == 4096u && pp_exec.max_context_tokens == 16400u,
          "suite pp maps identically to make_pp_executor_config");
    const auto tg_exec = make_tg_executor_config(
        c1.tg.prefill_chunk, c1.tg.tokens, c1.tg.warmup, c1.tg.context,
        c1.tg.decode_backend, std::nullopt);
    check(tg_exec.ok() && tg_exec.value().max_context_tokens == 1091u,
          "suite tg maps identically to make_tg_executor_config");
}

void test_cli_override_and_shorthand_cases() {
    SuiteOptions opts;
    bool help = false;
    std::string err;
    const std::vector<std::string> args = {
        "suite",
        "--model-dir", "/cli/model",
        "--kv-cache-dtype", "rotg4:k4v4",
        "--tokens-file", "/cli/corpus.psktok",
        "--arena-gib", "24.5",
        "--case", "pp:prompt_len=2048,prefill_chunk=4096,runs=3,warmup=1",
        "--case", R"({"kind":"quality","name":"q_cli","ctx":64,"positions":32,"dump":"/tmp/q.psq"})"
    };
    check(parse_cli_vec(args, opts, help, err) && !help, "parse cli args");

    const std::string spec = R"({
        "model_dir": "/json/model",
        "kv_cache_dtype": "bf16",
        "arena_gib": "auto",
        "cases": [
            {"kind": "tg", "ctx": 256, "gen": 16}
        ]
    })";
    check(load_suite_spec_json(spec, opts, err), "load json with cli precedence");
    check(parse_suite_cli_cases(opts, err), "parse cli cases");
    check(finalize_suite_options(opts, err), "finalize combined cases");

    check(opts.model_dir == "/cli/model", "cli model_dir overrides json");
    check(opts.kv_cache_dtype == "rotg4:k4v4", "cli kv_cache_dtype overrides json");
    check(!opts.arena_auto && std::fabs(opts.arena_gib - 24.5) < 1e-9, "cli arena_gib overrides json");
    check(opts.cases.size() == 3u, "1 json case + 2 cli cases");
    if (opts.cases.size() != 3u) return;

    check(opts.cases[0].kind == SuiteCaseKind::Tg &&
          opts.cases[0].tg.kv_cache_dtype == "rotg4:k4v4" &&
          opts.cases[0].tg.tokens_file == "/cli/corpus.psktok",
          "json case inherits cli defaults");
    check(opts.cases[1].kind == SuiteCaseKind::Pp &&
          opts.cases[1].pp.prompt_tokens == 2048 &&
          opts.cases[1].pp.prefill_chunk == 4096 &&
          opts.cases[1].pp.runs == 3 &&
          opts.cases[1].pp.warmup == 1,
          "shorthand pp case parsed");
    check(opts.cases[2].kind == SuiteCaseKind::Quality &&
          opts.cases[2].name == "q_cli" &&
          opts.cases[2].quality.context == 64 &&
          opts.cases[2].quality.positions == 32 &&
          opts.cases[2].quality.kv_dtype == shelf::kernel::KVCacheDType::ROTG4,
          "inline json quality case parsed");
}

void test_validation_errors() {
    auto expect_json_fail = [](const std::string& raw, const char* label) {
        SuiteOptions opts;
        opts.model_dir = "/m";
        std::string err;
        const bool ok = load_suite_spec_json(raw, opts, err) && finalize_suite_options(opts, err);
        check(!ok && !err.empty(), label);
    };

    expect_json_fail("{bad json", "reject invalid json");
    expect_json_fail(R"({"cases":[{"kind":"pp","runs":0,"runs":1}]})", "reject duplicate nested key");
    expect_json_fail(R"({"cases":[],"cases":[{"kind":"pp"}]})", "reject duplicate root key");
    expect_json_fail(R"({"cases":[{"kind":"pp","gap_keepalive_flags":18446744073709551615}]})",
                     "reject unsigned integer before narrowing");
    expect_json_fail(R"({"arena_gib":17179869184,"cases":[{"kind":"pp"}]})", "reject byte overflow");
    expect_json_fail(R"({"arena_gib":1e-20,"cases":[{"kind":"pp"}]})", "reject fractional byte");
    expect_json_fail(R"({"backbone_tp":2,"cases":[{"kind":"tg"}]})", "reject single-GPU backbone TP2");
    expect_json_fail(R"({"model_dir":"path\u0000ignored","cases":[{"kind":"pp"}]})", "reject embedded NUL");
    for (const char* raw : {"pp:runs=1,", "pp:,runs=1", "pp:runs=1,,warmup=0",
                            R"({"kind":"pp","warmup":2,"warmup":0})"}) {
        SuiteOptions opts;
        opts.cli_cases.emplace_back(raw);
        std::string err;
        check(!parse_suite_cli_cases(opts, err) && !err.empty(), "reject malformed inline case");
    }
    expect_json_fail("[]", "reject non-object root");
    expect_json_fail(R"({"cases": []})", "reject empty cases");
    expect_json_fail(R"({"unknown_top": 1, "cases": [{"kind":"pp"}]})", "reject unknown top key");
    expect_json_fail(R"({"cases": [{"kind": "unknown_kind"}]})", "reject unknown case kind");
    expect_json_fail(R"({"cases": [{"kind": "pp", "bogus_opt": 1}]})", "reject unknown pp option");
    expect_json_fail(R"({"cases": [{"kind": "tg", "bogus_opt": 1}]})", "reject unknown tg option");
    expect_json_fail(R"({"cases": [{"kind": "batch", "bogus_opt": 1}]})", "reject unknown batch option");
    expect_json_fail(R"({"cases": [{"kind": "quality", "bogus_opt": 1}]})", "reject unknown quality option");
    expect_json_fail(R"({"cases": [{"kind": "pp", "prompt_len": 128, "prompt_tokens": 128}]})",
                     "reject duplicate alias prompt_len + prompt_tokens");
    expect_json_fail(R"({"cases": [{"kind": "pp", "kv_cache_dtype": "int2"}]})",
                     "reject invalid kv_cache_dtype");
    expect_json_fail(R"({"cases": [{"kind": "pp", "prompt_len": 0}]})",
                     "reject zero prompt_len");
    expect_json_fail(R"({"cases": [{"kind": "tg", "mode": "greedy", "compute_logits": false}]})",
                     "reject tg greedy without compute_logits");
    expect_json_fail(R"({"cases": [{"kind": "quality", "tokens_file": "/t.psktok"}]})",
                     "reject quality without dump or compare");
    expect_json_fail(R"({"cases": [{"kind": "quality", "tokens_file": "/t.psktok", "context": 128, "score_start": 128, "dump": "/d.psq"}]})",
                     "reject quality score_start <= context");
    expect_json_fail(R"({"cases": [{"kind": "quality", "tokens_file": "/t.psktok", "batch_size": 65, "dump": "/d.psq"}]})",
                     "reject quality batch_size > 64");
    expect_json_fail(R"({"tp": 2, "devices": [0, 1], "cases": [{"kind": "pp"}]})",
                     "reject tp > 1");

    {
        SuiteOptions opts;
        bool help = false;
        std::string err;
        check(!parse_cli_vec({"suite", "--not-a-flag"}, opts, help, err), "reject unknown cli flag");
    }
    {
        SuiteOptions opts;
        bool help = false;
        std::string err;
        check(parse_cli_vec({"suite", "--help"}, opts, help, err) && help, "help flag sets help_requested");
    }
}

void test_report_serialization() {
    SuiteReport report;
    report.model_dir = "/models/qwen4";
    report.devices = {0};
    report.tp = 1;
    report.ep = 1;
    report.model_load_ms = 4200.5;
    report.total_wall_ms = 12345.6;
    report.weight_arena_used_bytes = 20000000000ull;
    report.weight_arena_committed_bytes = 20132659200ull;

    SuiteCaseOutcome pp_out;
    pp_out.index = 0;
    pp_out.name = "pp_2k";
    pp_out.kind = SuiteCaseKind::Pp;
    pp_out.ok = true;
    pp_out.case_wall_ms = 1200.0;
    pp_out.case_arena_capacity_bytes = 10000000000ull;
    pp_out.pp.prompt_tokens = 2048;
    pp_out.pp.prefill_chunk = 2048;
    pp_out.pp.mode = "forward";
    pp_out.pp.kv_cache_dtype = "bf16";
    pp_out.pp.page_tokens = 16;
    pp_out.pp.runs = 3;
    pp_out.pp.gpu_ms_median = 100.0;
    pp_out.pp.gpu_tokens_per_sec = 20480.0;
    pp_out.pp.run_gpu_ms = {101.0, 100.0, 99.5};
    report.cases.push_back(std::move(pp_out));

    SuiteCaseOutcome q_out;
    q_out.index = 1;
    q_out.name = "qual_rotg4";
    q_out.kind = SuiteCaseKind::Quality;
    q_out.ok = true;
    q_out.case_wall_ms = 3100.0;
    q_out.quality.positions = 128;
    q_out.quality.context = 128;
    q_out.quality.batch_size = 1;
    q_out.quality.score_start = 129;
    q_out.quality.vocab = 248320;
    q_out.quality.kv_cache_dtype = "rotg4:k4v4";
    q_out.quality.has_compare = true;
    q_out.quality.compare_path = "/tmp/base.psq";
    q_out.quality.kl_mean = 0.0012;
    q_out.quality.top1_agreement = 0.992;
    q_out.quality.logit_max_abs_delta = 0.05;
    report.cases.push_back(std::move(q_out));

    const std::string text = serialize_suite_report_json(report);
    const json parsed = json::parse(text);
    check(parsed["schema_version"] == 1, "report schema_version");
    check(std::fabs(parsed["model_load_ms"].get<double>() - 4200.5) < 1e-6, "report model_load_ms");
    check(std::fabs(parsed["total_wall_ms"].get<double>() - 12345.6) < 1e-6, "report total_wall_ms");
    check(parsed["cases"].size() == 2u, "report cases count");
    check(parsed["cases"][0]["kind"] == "pp" &&
          parsed["cases"][0]["metrics"]["prompt_tokens"] == 2048,
          "report pp metrics");
    check(parsed["cases"][1]["kind"] == "quality" &&
          parsed["cases"][1]["metrics"]["kv_cache_dtype"] == "rotg4:k4v4" &&
          std::fabs(parsed["cases"][1]["metrics"]["top1_agreement"].get<double>() - 0.992) < 1e-9,
          "report quality metrics");
}

}

int main() {
    test_json_manifest_all_kinds_and_aliases();
    test_cli_override_and_shorthand_cases();
    test_validation_errors();
    test_report_serialization();
    if (g_failures != 0) {
        std::printf("bench suite unit test failures: %d\n", g_failures);
        return 1;
    }
    std::printf("bench suite unit tests ok\n");
    return 0;
}
