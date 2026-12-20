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

void test_serve_spec_and_multigpu() {
    const std::string spec = R"({
        "model_dir": "/models/qwen4",
        "devices": [0, 1],
        "tensor_parallel": 2,
        "kv_cache_dtype": "rotg4:k4v4",
        "max_seq_len": 16384,
        "max_num_batched_tokens": 4096,
        "max_concurrent_requests": 16,
        "prefix_cache": false,
        "dflash2_model_dir": "/models/qwen4-dflash2",
        "cases": [
            {
                "name": "ar_sweep",
                "type": "serve",
                "mode": "ar",
                "concurrencies": [1, 4, 8],
                "prompt_tokens": 2048,
                "max_new_tokens": 256,
                "min_tok_s_per_user": 10.0,
                "min_p": 0.05,
                "ignore_eos": true
            },
            {
                "name": "mtp_k3",
                "kind": "spec",
                "mode": "mtp",
                "concurrencies": [1, 4],
                "prompt_tokens": 2048,
                "max_new_tokens": 256,
                "mtp_drafts": 3,
                "ngram": false
            },
            {
                "name": "dflash_adapt",
                "kind": "concurrency",
                "mode": "dflash2",
                "concurrency": 4,
                "prompt_file": "/prompts/p.txt",
                "max_new_tokens": 128,
                "dflash2_drafts": 7,
                "dflash2_adaptive": true
            }
        ]
    })";

    SuiteOptions opts;
    std::string err;
    check(load_suite_spec_json(spec, opts, err), "load multi-gpu serve spec");
    check(finalize_suite_options(opts, err), "finalize multi-gpu serve spec");
    check(opts.tp == 2 && opts.devices.size() == 2u, "tp2 devices");
    check(opts.cases.size() == 3u, "three serve cases parsed");
    if (opts.cases.size() != 3u) return;

    check(opts.cases[0].kind == SuiteCaseKind::Serve &&
          opts.cases[0].serve.mode == ServeMode::Ar &&
          opts.cases[0].serve.concurrencies.size() == 3u &&
          opts.cases[0].serve.concurrencies[2] == 8 &&
          std::fabs(opts.cases[0].serve.min_tok_s_per_user - 10.0) < 1e-9 &&
          opts.cases[0].serve.ignore_eos &&
          std::fabs(opts.cases[0].serve.min_p - 0.05f) < 1e-9 &&
          !opts.cases[0].serve.prefix_cache,
          "serve ar sweep parsed");
    check(opts.cases[1].kind == SuiteCaseKind::Serve &&
          opts.cases[1].serve.mode == ServeMode::Mtp &&
          opts.cases[1].serve.mtp_drafts == 3 &&
          opts.cases[1].serve.ngram.has_value() && !*opts.cases[1].serve.ngram,
          "serve mtp case parsed");
    check(opts.cases[2].kind == SuiteCaseKind::Serve &&
          opts.cases[2].serve.mode == ServeMode::DFlash2 &&
          opts.cases[2].serve.dflash2_model_dir == "/models/qwen4-dflash2" &&
          opts.cases[2].serve.dflash2_drafts == 7 &&
          opts.cases[2].serve.dflash2_adaptive &&
          opts.cases[2].serve.prompt_tokens == 0 &&
          opts.cases[2].serve.prompt_file == "/prompts/p.txt",
          "serve dflash2 case parsed");

    SuiteOptions tp4;
    bool help = false;
    check(parse_cli_vec({
        "suite",
        "--model-dir", "/models/flashnext",
        "--device", "0,1,2,3",
        "--tensor-parallel", "4",
        "--kv-cache-dtype", "rotg4:k4v4",
        "--mtp", "--mtp-drafts", "2", "--no-ngram",
        "--ple-dir", "/models/flashnext-ple",
        "--case", "serve:mode=ar,concurrencies=1+4,prompt_tokens=512,gen=64",
        "--case", "serve:mode=mtp,concurrencies=1+4,prompt_tokens=512,gen=64,min_tok_s_per_user=10.0,min_p=0.05"
    }, tp4, help, err) && !help, "parse tp4 cli");
    check(parse_suite_cli_cases(tp4, err), "parse tp4 cli cases");
    check(finalize_suite_options(tp4, err), "finalize tp4");
    check(tp4.tp == 4 && tp4.devices.size() == 4u, "tp4 values");
    check(tp4.cases.size() == 2u && tp4.cases[1].serve.concurrencies.size() == 2u &&
          tp4.cases[1].serve.concurrencies[1] == 4 &&
          std::fabs(tp4.cases[1].serve.min_p - 0.05f) < 1e-9,
          "shorthand concurrencies and min_p parsed");

    SuiteOptions hy4;
    check(parse_cli_vec({
        "suite",
        "--model-dir", "/models/hy4",
        "--engram-dir", "/models/hy4-engram",
        "--dfly-dir", "/models/hy4-dfly",
        "--placement", "/models/hy4_tp4.json",
        "--device", "0,1,2,3",
        "--tensor-parallel", "4",
        "--dfly-drafts", "4",
        "--dfly-adaptive",
        "--case", "serve:mode=ar,concurrencies=1+4,prompt_tokens=512,gen=64",
        "--case", "serve:mode=dfly2,concurrencies=1+4,prompt_tokens=512,gen=64"
    }, hy4, help, err) && !help, "parse hy4 tp4 cli");
    check(parse_suite_cli_cases(hy4, err), "parse hy4 cli cases");
    check(finalize_suite_options(hy4, err), "finalize hy4 tp4");
    check(hy4.cases.size() == 2u &&
          hy4.cases[1].serve.mode == ServeMode::DFly2 &&
          hy4.cases[1].serve.dfly_drafts == 4 &&
          hy4.cases[1].serve.dfly_adaptive, "hy4 dfly2 case finalized");

    for (const auto& args : std::vector<std::vector<std::string>>{
             {"suite", "--dflash2-adaptive", "--no-dflash2-adaptive"},
             {"suite", "--no-dflash2-adaptive", "--dflash2-adaptive"},
             {"suite", "--no-dflash2-adaptive=false"}}) {
        SuiteOptions bad;
        check(!parse_cli_vec(args, bad, help, err), "適応制御の指定が矛盾したら拒否する");
        err.clear();
    }
    SuiteOptions df2_def;
    check(parse_cli_vec({
        "suite",
        "--model-dir", "/models/qwen4",
        "--dflash2-model-dir", "/models/qwen4-dflash2",
        "--case", "serve:mode=dflash2,concurrencies=1+8,prompt_tokens=256,gen=64",
        "--case", "serve:mode=dflash2,concurrencies=1+8,prompt_tokens=256,gen=64,dflash2_adaptive=false"
    }, df2_def, help, err) && !help, "parse dflash2 default adaptive cli");
    check(parse_suite_cli_cases(df2_def, err), "parse dflash2 cli cases");
    check(finalize_suite_options(df2_def, err), "finalize dflash2 default adaptive");
    check(df2_def.dflash2_adaptive && df2_def.cases.size() == 2u &&
          df2_def.cases[0].serve.dflash2_adaptive &&
          !df2_def.cases[1].serve.dflash2_adaptive,
          "dflash2 adaptive defaults ON and allows per-case false override");

    SuiteOptions df2_off;
    check(parse_cli_vec({
        "suite",
        "--model-dir", "/models/qwen4",
        "--dflash2-model-dir", "/models/qwen4-dflash2",
        "--no-dflash2-adaptive",
        "--case", "serve:mode=dflash2,concurrencies=1+8,prompt_tokens=256,gen=64"
    }, df2_off, help, err) && !help, "parse --no-dflash2-adaptive cli");
    check(parse_suite_cli_cases(df2_off, err), "parse --no-dflash2-adaptive cases");
    check(finalize_suite_options(df2_off, err), "finalize --no-dflash2-adaptive");
    check(!df2_off.dflash2_adaptive && df2_off.cases.size() == 1u &&
          !df2_off.cases[0].serve.dflash2_adaptive,
          "--no-dflash2-adaptive disables adaptive by default");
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
    expect_json_fail(R"({"cases": [{"kind": "serve", "bogus_opt": 1}]})", "reject unknown serve option");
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
    expect_json_fail(R"({"cases": [{"kind": "quality", "tokens_file": "/t.psktok", "batch_size": 129, "dump": "/d.psq"}]})",
                     "reject quality batch_size > 128");
    expect_json_fail(R"({"tp": 2, "devices": [0], "cases": [{"kind": "pp"}]})",
                     "reject tp2 with single device");
    expect_json_fail(R"({"tp": 2, "devices": [0, 0], "cases": [{"kind": "pp"}]})",
                     "reject duplicate devices");
    expect_json_fail(R"({"tp": 2, "devices": [0, 1], "cases": [{"kind": "pp", "kv_cache_dtype": "bf16"}, {"kind": "tg", "kv_cache_dtype": "fp8"}]})",
                     "reject mixed kv dtype on multi-GPU");
    expect_json_fail(R"({"cases": [{"kind": "serve", "mode": "dflash2"}]})",
                     "reject dflash2 without model dir");
    expect_json_fail(R"({"cases": [{"kind": "serve", "mode": "dfly2"}]})",
                     "reject dfly2 without dfly_dir");
    expect_json_fail(R"({"cases": [{"kind": "serve", "mode": "dfly2", "dfly_dir": "/d", "dfly_drafts": 1}]})",
                     "reject dfly_drafts=1");
    expect_json_fail(R"({"cases": [{"kind": "serve", "mode": "dfly2", "dfly_dir": "/d"}, {"kind": "serve", "mode": "mtp"}]})",
                     "reject mixing dfly2 and mtp");
    expect_json_fail(R"({"cases": [{"kind": "serve", "mode": "badmode"}]})",
                     "reject invalid serve mode");
    {
        SuiteOptions opts;
        std::string error;
        check(load_suite_spec_json(R"({"cases":[{"kind":"serve","min_tok_s_per_user":-1}]})",
                                   opts, error) &&
              !should_skip_concurrency(0.0, opts.cases.front().serve.min_tok_s_per_user),
              "negative threshold disables early stop");
    }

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

void test_high_ar_concurrencies() {
    SuiteOptions opts;
    std::string err;
    check(load_suite_spec_json(
              R"({"model_dir":"/m","cases":[{"kind":"serve","mode":"ar","concurrencies":[128,256,512,2048,4096,8192]}]})",
              opts, err),
          "accept high AR concurrencies");
    check(opts.cases.size() == 1u && opts.cases[0].serve.concurrencies.size() == 6u &&
              opts.cases[0].serve.concurrencies[0] == 128 &&
              opts.cases[0].serve.concurrencies[1] == 256 &&
              opts.cases[0].serve.concurrencies[2] == 512 &&
              opts.cases[0].serve.concurrencies[3] == 2048 &&
              opts.cases[0].serve.concurrencies[4] == 4096 &&
              opts.cases[0].serve.concurrencies[5] == 8192,
          "high AR concurrencies values");

    SuiteOptions quality;
    check(load_suite_spec_json(
              R"({"model_dir":"/m","cases":[{"kind":"quality","tokens_file":"/t.psktok","batch_size":128,"dump":"/d.psq"}]})",
              quality, err) && quality.cases[0].quality.batch_size == 128,
          "accept 128 teacher-forced sequences");
    SuiteOptions bad;
    check(!load_suite_spec_json(
              R"({"model_dir":"/m","cases":[{"kind":"serve","mode":"ar","concurrencies":[8193]}]})",
              bad, err) && !err.empty(),
          "reject concurrency above high AR limit");
}

void test_sha256_and_early_stop() {
    check(sha256_hex("", 0) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "sha256 empty string");
    check(sha256_hex("abc", 3) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "sha256 abc vector");
    check(format_token_ids_for_hash({{10, 20, 30}}) == "10,20,30",
          "format single lane ids");
    check(format_token_ids_for_hash({{1, 2}, {3, 4}}) == "1,2\n3,4",
          "format multi lane ids");
    const std::string h1 = hash_token_ids_sha256({{10, 20, 30}});
    const std::string h2 = hash_token_ids_sha256({{10, 20, 31}});
    check(h1.size() == 64u && h1 != h2, "token id hash distinguishes mismatch");

    check(!should_skip_concurrency(5.0, 0.0), "early stop disabled when threshold 0");
    check(should_skip_concurrency(9.99, 10.0), "early stop triggers below threshold");
    check(!should_skip_concurrency(10.0, 10.0), "early stop does not trigger at threshold");
    check(!should_skip_concurrency(15.2, 10.0), "early stop does not trigger above threshold");
}

void test_report_serialization() {
    SuiteReport report;
    report.model_dir = "/models/qwen4";
    report.devices = {0, 1};
    report.tp = 2;
    report.model_loads = 1;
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

    SuiteCaseOutcome sv_out;
    sv_out.index = 2;
    sv_out.name = "serve_mtp";
    sv_out.kind = SuiteCaseKind::Serve;
    sv_out.ok = true;
    sv_out.case_wall_ms = 2500.0;
    sv_out.serve.mode = ServeMode::Mtp;
    sv_out.serve.kv_cache_dtype = "rotg4:k4v4";
    sv_out.serve.prompt_tokens = 2048;
    sv_out.serve.max_new_tokens = 128;
    sv_out.serve.mtp_drafts = 3;
    sv_out.serve.min_tok_s_per_user = 10.0;
    ServeConcurrencyResult r1;
    r1.concurrency = 1;
    r1.requests = 1;
    r1.decode_tok_s_total = 150.0;
    r1.decode_tok_s_per_user = 150.0;
    r1.prefill_tok_s = 3800.0;
    r1.ttft_p50_ms = 539.0;
    r1.ttft_max_ms = 539.0;
    r1.vram_peak_gib = 18.5;
    r1.has_spec_stats = true;
    r1.spec_rounds = 40;
    r1.spec_lane_rounds = 40;
    r1.proposed_drafts = 120;
    r1.accepted_drafts = 90;
    r1.accept_rate = 0.75;
    r1.mean_accepted = 2.25;
    r1.output_token_ids_sha256 = hash_token_ids_sha256({{1, 2, 3}});
    r1.lane0_output_token_ids_sha256 = r1.output_token_ids_sha256;
    r1.generated_token_counts = {128};
    ServeConcurrencyResult r2;
    r2.concurrency = 8;
    r2.skipped = true;
    r2.skip_reason = "below_min_tok_s_per_user";
    sv_out.serve.runs.push_back(std::move(r1));
    sv_out.serve.runs.push_back(std::move(r2));
    report.cases.push_back(std::move(sv_out));

    const std::string text = serialize_suite_report_json(report);
    const json parsed = json::parse(text);
    check(parsed["schema_version"] == 1, "report schema_version");
    check(parsed["model_loads"] == 1 && parsed["tp"] == 2, "report multi-gpu single load");
    check(std::fabs(parsed["model_load_ms"].get<double>() - 4200.5) < 1e-6, "report model_load_ms");
    check(std::fabs(parsed["total_wall_ms"].get<double>() - 12345.6) < 1e-6, "report total_wall_ms");
    check(parsed["cases"].size() == 3u, "report cases count");
    check(parsed["cases"][0]["kind"] == "pp" &&
          parsed["cases"][0]["metrics"]["prompt_tokens"] == 2048,
          "report pp metrics");
    check(parsed["cases"][1]["kind"] == "quality" &&
          parsed["cases"][1]["metrics"]["kv_cache_dtype"] == "rotg4:k4v4" &&
          std::fabs(parsed["cases"][1]["metrics"]["top1_agreement"].get<double>() - 0.992) < 1e-9,
          "report quality metrics");
    check(parsed["cases"][2]["kind"] == "serve" &&
          parsed["cases"][2]["metrics"]["mode"] == "mtp" &&
          parsed["cases"][2]["metrics"]["runs"].size() == 2u &&
          std::fabs(parsed["cases"][2]["metrics"]["runs"][0]["accept_rate"].get<double>() - 0.75) < 1e-9 &&
          parsed["cases"][2]["metrics"]["runs"][1]["skipped"] == true,
          "report serve metrics");
}

}

int main() {
    test_json_manifest_all_kinds_and_aliases();
    test_serve_spec_and_multigpu();
    test_cli_override_and_shorthand_cases();
    test_validation_errors();
    test_high_ar_concurrencies();
    test_sha256_and_early_stop();
    test_report_serialization();
    if (g_failures != 0) {
        std::printf("bench suite unit test failures: %d\n", g_failures);
        return 1;
    }
    std::printf("bench suite unit tests ok\n");
    return 0;
}
