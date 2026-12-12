#include "kv_tier_common.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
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

bool parse_kv_tier_vec(const std::vector<std::string>& args,
                       KvTierBenchOptions& opts,
                       bool& help,
                       std::string& error) {
    std::vector<std::string> owned = args;
    std::vector<char*> argv;
    argv.reserve(owned.size());
    for (auto& s : owned) argv.push_back(s.data());
    return parse_kv_tier_cli(static_cast<int>(argv.size()), argv.data(), opts, help, error);
}

bool parse_multi_turn_vec(const std::vector<std::string>& args,
                          MultiTurnBenchOptions& opts,
                          bool& help,
                          std::string& error) {
    std::vector<std::string> owned = args;
    std::vector<char*> argv;
    argv.reserve(owned.size());
    for (auto& s : owned) argv.push_back(s.data());
    return parse_multi_turn_cli(static_cast<int>(argv.size()), argv.data(), opts, help, error);
}

void test_labels_percentiles_and_probe() {
    check(format_context_label(16384u) == "16Ki", "label 16Ki");
    check(format_context_label(131072u) == "128Ki", "label 128Ki");
    check(format_context_label(4096u) == "4Ki", "label 4Ki");
    check(format_context_label(1024u) == "1Ki", "label 1Ki");
    check(format_context_label(1536u) == "1536", "label non-1024 multiple");
    check(format_context_label(512u) == "512", "label below 1024");

    const std::string backend = probe_io_uring_backend();
    check(backend == "io_uring" || backend == "o_direct_sync", "io_backend valid");

    check(compute_percentile({}, 50.0) == 0.0, "percentile empty");
    check(std::fabs(compute_percentile({42.0}, 90.0) - 42.0) < 1e-9, "percentile single");
    check(std::fabs(compute_percentile({10.0, 20.0, 30.0, 40.0}, 50.0) - 25.0) < 1e-9,
          "percentile median");
    check(std::fabs(compute_percentile({10.0, 20.0, 30.0, 40.0}, 10.0) - 13.0) < 1e-9,
          "percentile p10");
    check(std::fabs(compute_percentile({10.0, 20.0, 30.0, 40.0}, 90.0) - 37.0) < 1e-9,
          "percentile p90");
}

void test_token_file_and_atomic_write() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() /
                          ("shelf_bench_kvt_unit_" + std::to_string(static_cast<long long>(::getpid())));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    const fs::path good_path = root / "corpus.txt";
    std::string err;
    check(write_text_file_atomic(good_path.string(), "10 20\n30\t40\n", err),
          "atomic write corpus");

    std::vector<int32_t> ids;
    check(load_token_ids_file(good_path.string(), ids, err) &&
              ids.size() == 4u && ids[0] == 10 && ids[3] == 40,
          "load valid corpus");

    const fs::path bad_path = root / "bad.txt";
    check(write_text_file_atomic(bad_path.string(), "10 abc 20\n", err),
          "atomic write bad corpus");
    check(!load_token_ids_file(bad_path.string(), ids, err) && !err.empty(),
          "reject non-integer token");

    const fs::path neg_path = root / "neg.txt";
    check(write_text_file_atomic(neg_path.string(), "10 -5 20\n", err),
          "atomic write negative corpus");
    check(!load_token_ids_file(neg_path.string(), ids, err) && !err.empty(),
          "reject negative token");

    const fs::path empty_path = root / "empty.txt";
    check(write_text_file_atomic(empty_path.string(), "   \n", err),
          "atomic write empty corpus");
    check(!load_token_ids_file(empty_path.string(), ids, err) && !err.empty(),
          "reject empty corpus");

    fs::remove_all(root, ec);
}

void test_kv_tier_cli_parsing() {
    KvTierBenchOptions opts;
    bool help = false;
    std::string err;

    check(parse_kv_tier_vec({"kv-tier", "--help"}, opts, help, err) && help,
          "kv-tier --help");
    check(parse_kv_tier_vec({"kv-tier", "-h"}, opts, help, err) && help,
          "kv-tier -h");

    check(parse_kv_tier_vec({
              "kv-tier",
              "--model-dir", "/models/qwen4",
              "--prompt-corpus", "/data/prompt.txt",
              "--out", "/tmp/out.json",
          }, opts, help, err) && !help,
          "kv-tier minimal required args");
    check(opts.contexts.size() == 2u && opts.contexts[0] == 16384u &&
              opts.contexts[1] == 131072u,
          "kv-tier default contexts");
    check(opts.suffix_tokens == 128u && opts.max_new == 16u &&
              opts.l1_checkpoints == 4u && opts.l2_mib == 2048u &&
              opts.l3_mib == 8192u && opts.device == 0,
          "kv-tier default numeric options");
    check(opts.kv_cache_dtype == "rotg4:k4v4:s0" &&
              opts.kv_dtype == shelf::kernel::KVCacheDType::ROTG4 &&
              opts.rotg4_format.k_bits == 4u && opts.rotg4_format.v_bits == 4u &&
              opts.rotg4_format.sink_tokens == 0u,
          "kv-tier default rotg4:k4v4:s0");

    check(parse_kv_tier_vec({
              "kv-tier",
              "--model-dir", "/m",
              "--prompt-corpus", "/p.txt",
              "--suffix-corpus", "/s.txt",
              "--out", "/o.json",
              "--contexts", "4096,16384",
              "--suffix-tokens", "64",
              "--max-new", "8",
              "--kv-cache-dtype", "bf16",
              "--l1-checkpoints", "2",
              "--l2-mib", "512",
              "--l3-mib", "4096",
              "--l3-dir", "/tmp/custom_l3",
              "--device", "1",
          }, opts, help, err) && !help,
          "kv-tier custom args with bf16");
    check(opts.contexts.size() == 2u && opts.contexts[0] == 4096u &&
              opts.contexts[1] == 16384u && opts.suffix_tokens == 64u &&
              opts.max_new == 8u && opts.kv_dtype == shelf::kernel::KVCacheDType::BF16 &&
              opts.l1_checkpoints == 2u && opts.l2_mib == 512u &&
              opts.l3_mib == 4096u && opts.l3_dir == "/tmp/custom_l3" &&
              opts.device == 1,
          "kv-tier custom values applied");

    check(parse_kv_tier_vec({
              "kv-tier",
              "--model-dir", "/m",
              "--prompt-corpus", "/p.txt",
              "--out", "/o.json",
              "--kv-cache-dtype", "fp8",
          }, opts, help, err) && opts.kv_dtype == shelf::kernel::KVCacheDType::FP8_E4M3,
          "kv-tier fp8 dtype");

    check(parse_kv_tier_vec({
              "kv-tier",
              "--model-dir", "/m",
              "--prompt-corpus", "/p.txt",
              "--out", "/o.json",
              "--kv-cache-dtype", "rotg4:k5v4:s0",
          }, opts, help, err) && opts.rotg4_format.k_bits == 5u &&
              opts.rotg4_format.sink_tokens == 0u,
          "kv-tier rotg4:k5v4:s0 dtype");

    // Validation failures
    check(!parse_kv_tier_vec({"kv-tier", "--prompt-corpus", "/p", "--out", "/o"}, opts, help, err),
          "kv-tier reject missing --model-dir");
    check(!parse_kv_tier_vec({"kv-tier", "--model-dir", "/m", "--out", "/o"}, opts, help, err),
          "kv-tier reject missing --prompt-corpus");
    check(!parse_kv_tier_vec({"kv-tier", "--model-dir", "/m", "--prompt-corpus", "/p"}, opts, help, err),
          "kv-tier reject missing --out");
    check(!parse_kv_tier_vec({
              "kv-tier", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--kv-cache-dtype", "rotg4:k4v4",
          }, opts, help, err),
          "kv-tier reject rotg4 with sink_tokens != 0");
    check(!parse_kv_tier_vec({
              "kv-tier", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--contexts", "100",
          }, opts, help, err),
          "kv-tier reject non-16 context");
    check(!parse_kv_tier_vec({
              "kv-tier", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--unknown-flag",
          }, opts, help, err),
          "kv-tier reject unknown flag");
}

void test_multi_turn_cli_and_schedule() {
    MultiTurnBenchOptions opts;
    bool help = false;
    std::string err;

    check(parse_multi_turn_vec({"multi-turn", "--help"}, opts, help, err) && help,
          "multi-turn --help");

    check(parse_multi_turn_vec({
              "multi-turn",
              "--model-dir", "/models/qwen4",
              "--prompt-corpus", "/data/code.txt",
              "--out", "/tmp/mt.json",
          }, opts, help, err) && !help,
          "multi-turn minimal required args");
    check(opts.mode == "all" && opts.sessions == 12 && opts.turns == 8 &&
              opts.prefix_tokens == 16384 && opts.turn_prompt_tokens == 128 &&
              opts.turn_gen_tokens == 128 && opts.max_conc == 4 &&
              opts.l1_checkpoints == 4 && opts.l2_mib == 2048u &&
              opts.l3_mib == 8192u && opts.kv_cache_dtype == "rotg4:k4v4:s0" &&
              opts.prefix_cache_policy_name == "geometric" &&
              opts.prefix_cache_policy == shelf::inference::prefix::PrefixCachePolicy::Geometric &&
              !opts.mtp && opts.mtp_drafts == 0u,
          "multi-turn defaults");

    check(parse_multi_turn_vec({
              "multi-turn", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--mtp",
          }, opts, help, err) && opts.mtp && opts.mtp_drafts == 0u,
          "multi-turn --mtp enables MTP with model default drafts");

    check(parse_multi_turn_vec({
              "multi-turn", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--mtp", "--mtp-drafts", "2",
          }, opts, help, err) && opts.mtp && opts.mtp_drafts == 2u,
          "multi-turn --mtp --mtp-drafts 2");

    check(parse_multi_turn_vec({
              "multi-turn", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--mtp-drafts", "3",
          }, opts, help, err) && opts.mtp && opts.mtp_drafts == 3u,
          "multi-turn --mtp-drafts implies --mtp");

    check(!parse_multi_turn_vec({
              "multi-turn", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--mtp-drafts", "0",
          }, opts, help, err),
          "multi-turn rejects --mtp-drafts 0");

    check(!parse_multi_turn_vec({
              "multi-turn", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--mtp-drafts", "17",
          }, opts, help, err),
          "multi-turn rejects --mtp-drafts > 16");

    // Non-tier modes allow sink_tokens=16 rotg4:k4v4
    check(parse_multi_turn_vec({
              "multi-turn", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--mode", "l1_only", "--kv-cache-dtype", "rotg4:k4v4",
              "--prefix-cache-policy", "tip-only",
          }, opts, help, err) &&
              opts.prefix_cache_policy == shelf::inference::prefix::PrefixCachePolicy::TipOnly,
          "multi-turn l1_only accepts rotg4:k4v4 and tip-only");

    // Tier modes reject sink_tokens != 0
    check(!parse_multi_turn_vec({
              "multi-turn", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--mode", "l1_l2_l3_ssd", "--kv-cache-dtype", "rotg4:k4v4",
          }, opts, help, err),
          "multi-turn tier mode rejects rotg4:k4v4");
    check(!parse_multi_turn_vec({
              "multi-turn", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--mode", "bogus",
          }, opts, help, err),
          "multi-turn rejects invalid mode");
    check(!parse_multi_turn_vec({
              "multi-turn", "--model-dir", "/m", "--prompt-corpus", "/p", "--out", "/o",
              "--prefix-cache-policy", "lru-bad",
          }, opts, help, err),
          "multi-turn rejects invalid policy");

    const auto all_modes = expand_multi_turn_modes("all");
    check(all_modes.size() == 4u && all_modes[0] == "cache_off" &&
              all_modes[1] == "l1_only" && all_modes[2] == "l1_l2_ram" &&
              all_modes[3] == "l1_l2_l3_ssd",
          "expand all modes");
    const auto one_mode = expand_multi_turn_modes("l1_only");
    check(one_mode.size() == 1u && one_mode[0] == "l1_only", "expand single mode");

    // Verify canonical 12x8 c=4 schedule
    const auto canon = build_multi_turn_wave_schedule(12, 8, 4);
    check(canon.size() == 24u, "canonical schedule has 24 waves");
    if (canon.size() == 24u) {
        check(canon[0] == std::vector<int>({0, 1, 2, 3}), "canon wave 0 = G0");
        check(canon[2] == std::vector<int>({4, 5, 6, 7}), "canon wave 2 = G1");
        check(canon[6] == std::vector<int>({8, 9, 10, 11}), "canon wave 6 = G2");
        check(canon[23] == std::vector<int>({8, 9, 10, 11}), "canon wave 23 = G2");
    }

    // Verify invariants across multiple parameter combinations
    struct Case { int sessions; int turns; int max_conc; };
    const std::vector<Case> cases = {
        {12, 8, 4},
        {6, 4, 2},
        {5, 3, 2},
        {1, 5, 4},
        {10, 3, 3},
        {4, 1, 2},
    };
    for (const auto& c : cases) {
        const auto waves = build_multi_turn_wave_schedule(c.sessions, c.turns, c.max_conc);
        std::vector<int> counts(static_cast<std::size_t>(c.sessions), 0);
        bool width_ok = true;
        for (const auto& w : waves) {
            if (w.empty() || static_cast<int>(w.size()) > c.max_conc) width_ok = false;
            for (int sid : w) {
                if (sid < 0 || sid >= c.sessions) {
                    width_ok = false;
                } else {
                    ++counts[static_cast<std::size_t>(sid)];
                }
            }
        }
        bool exact_turns = true;
        for (int cnt : counts) {
            if (cnt != c.turns) exact_turns = false;
        }
        check(width_ok && exact_turns, "schedule invariants hold");
    }
}

void test_json_serialization() {
    KvTierBenchReport krep;
    krep.model_dir = "/models/qwen4";
    krep.kv_dtype = "rotg4:k4v4:s0";
    krep.suffix_tokens = 128u;
    krep.max_new = 16u;
    krep.l2_mib = 2048u;
    krep.l3_mib = 8192u;
    krep.io_backend = "o_direct_sync";
    krep.geometry.kv_page_bytes = 87040u;
    krep.geometry.page_tokens = 16u;
    krep.geometry.attention_layers = 10u;
    krep.geometry.num_kv_heads = 2u;
    krep.geometry.head_dim = 256u;
    krep.geometry.kv_total_pages = 148440u;
    krep.geometry.kv_reserved_bytes = 12920217600ull;
    krep.geometry.gdn_state_bytes = 64389120ull;

    KvTierContextResult ctx;
    ctx.ctx = "16Ki";
    ctx.prefix_tokens = 16384u;
    ctx.suffix_tokens = 128u;
    ctx.transfer_bytes = 240877568ull;
    ctx.logical_kv_bytes = 89128960ull;
    ctx.l2_bytes_used_after_seed = 687407104ull;
    ctx.decode_step_ms = 9.284;

    KvTierTierResult cold;
    cold.id = "cold";
    cold.label = "Cold (再計算)";
    cold.ttft_ms = 2593.04;
    cold.prefill_ms = 2592.61;
    cold.effective_prefill_tps = 6368;
    cold.speedup_vs_cold = 1.0;
    cold.parity_exact = true;

    KvTierTierResult l3;
    l3.id = "l3_ssd";
    l3.label = "L3 NVMe SSD";
    l3.ttft_ms = 546.6;
    l3.prefill_ms = 80.1;
    l3.restore_ms = 457.23;
    l3.restored_tokens = 16384u;
    l3.effective_prefill_tps = 30207;
    l3.speedup_vs_cold = 4.7;
    l3.restore_gb_s = 0.5;
    l3.parity_exact = true;
    l3.parity_vs_l1 = true;
    l3.l3_hits = 1025u;
    l3.l3_bytes_read = 240877568ull;

    ctx.tiers = {cold, l3};
    krep.contexts.push_back(ctx);

    const json kj = json::parse(serialize_kv_tier_report_json(krep));
    check(kj["schema_version"] == 1 && kj["benchmark"] == "kv-tier", "kv-tier header");
    check(kj["io_backend"] == "o_direct_sync" &&
              kj["geometry"]["kv_page_bytes"] == 87040,
          "kv-tier geometry");
    check(kj["contexts"].size() == 1u && kj["contexts"][0]["ctx"] == "16Ki",
          "kv-tier context entry");
    check(kj["contexts"][0]["tiers"][0]["restore_ms"].is_null() &&
              kj["contexts"][0]["tiers"][0]["restore_gb_s"].is_null() &&
              !kj["contexts"][0]["tiers"][0].contains("parity_vs_l1"),
          "kv-tier cold nulls");
    check(kj["contexts"][0]["tiers"][1]["parity_vs_l1"] == true &&
              kj["contexts"][0]["tiers"][1]["l3_hits"] == 1025 &&
              kj["contexts"][0]["tiers"][1]["crc_failures"] == 0,
          "kv-tier l3 fields");

    MultiTurnBenchReport mrep;
    mrep.model_dir = "/models/qwen4";
    mrep.kv_dtype = "rotg4:k4v4:s0";
    mrep.prefix_cache_policy = "geometric";
    mrep.io_backend = "o_direct_sync";
    mrep.workload.sessions = 12;
    mrep.workload.turns_per_session = 8;
    mrep.workload.prefix_tokens = 16384;
    mrep.workload.turn_prompt_tokens = 128;
    mrep.workload.turn_gen_tokens = 128;
    mrep.workload.max_conc = 4;
    mrep.workload.l1_checkpoints = 4;
    mrep.workload.l2_mib = 2048u;
    mrep.workload.l3_mib = 8192u;
    mrep.workload.kv_page_bytes = 87040u;
    mrep.workload.gdn_state_bytes = 151748608u;
    mrep.workload.working_set_gib = 2.69;
    mrep.workload.vram_kv_budget_gib = 0.90;
    mrep.workload.overflow_ratio = 3.0;

    MultiTurnModeResult m;
    m.id = "l1_l2_l3_ssd";
    m.label = "L1 + L2 RAM + L3 SSD";
    m.short_label = "L1+L2+L3";
    m.total_wall_s = 110.98;
    m.total_turns = 96u;
    m.total_gen_tokens = 12288u;
    m.total_prompt_tokens = 1658880u;
    m.total_restored_tokens = 1450176u;
    m.total_throughput_tps = 110.7;
    m.p90_interactivity_tps = 9.5;
    m.p50_ttft_ms = 962.6;
    m.p90_ttft_ms = 2866.3;
    m.hit_rate_total_pct = 87.5;
    m.hit_rate_l1_pct = 29.2;
    m.hit_rate_l2_pct = 25.0;
    m.hit_rate_l3_pct = 33.3;
    m.recompute_avoided_pct = 87.4;
    m.count_l1 = 28;
    m.count_l2 = 24;
    m.count_l3 = 32;
    m.count_miss = 12;
    m.prefix_stats.restores = 28u;
    m.prefix_stats.tier_restores = 56u;
    m.kv_tier_stats.l2_hits = 60060u;
    m.kv_tier_stats.l3_hits = 452u;
    mrep.modes.push_back(m);

    const json mj = json::parse(serialize_multi_turn_report_json(mrep));
    check(mj["schema_version"] == 1 && mj["benchmark"] == "multi-turn" &&
              mj["mtp_enabled"] == false && mj["mtp_drafts"] == 0,
          "multi-turn header");
    check(mj["prefix_cache_policy"] == "geometric" &&
              mj["workload"]["kv_page_bytes"] == 87040 &&
              std::fabs(mj["workload"]["overflow_ratio"].get<double>() - 3.0) < 1e-6,
          "multi-turn workload");
    check(mj["modes"].size() == 1u &&
              mj["modes"][0]["id"] == "l1_l2_l3_ssd" &&
              mj["modes"][0]["counts"]["l1"] == 28 &&
              mj["modes"][0]["counts"]["l3"] == 32 &&
              mj["modes"][0]["prefix_stats"]["tier_restores"] == 56 &&
              mj["modes"][0]["kv_tier_stats"]["l3_hits"] == 452 &&
              std::fabs(mj["modes"][0]["mtp_mean_accept"].get<double>()) < 1e-9,
          "multi-turn mode fields");

    mrep.mtp_enabled = true;
    mrep.mtp_drafts = 2u;
    mrep.modes[0].mtp_rounds = 1500u;
    mrep.modes[0].mtp_lane_rounds = 5600u;
    mrep.modes[0].mtp_proposed_drafts = 11200u;
    mrep.modes[0].mtp_accepted_drafts = 6608u;
    mrep.modes[0].mtp_accept_rate = 0.59;
    mrep.modes[0].mtp_mean_accept = 1.18;
    const json mj_mtp = json::parse(serialize_multi_turn_report_json(mrep));
    check(mj_mtp["schema_version"] == 1 && mj_mtp["mtp_enabled"] == true &&
              mj_mtp["mtp_drafts"] == 2 &&
              std::fabs(mj_mtp["modes"][0]["mtp_mean_accept"].get<double>() - 1.18) < 1e-6 &&
              std::fabs(mj_mtp["modes"][0]["mtp_accept_rate"].get<double>() - 0.59) < 1e-6 &&
              mj_mtp["modes"][0]["mtp_stats"]["rounds"] == 1500 &&
              mj_mtp["modes"][0]["mtp_stats"]["lane_rounds"] == 5600 &&
              mj_mtp["modes"][0]["mtp_stats"]["proposed_drafts"] == 11200 &&
              mj_mtp["modes"][0]["mtp_stats"]["accepted_drafts"] == 6608,
          "multi-turn mtp json fields");
}

}  // namespace

int main() {
    test_labels_percentiles_and_probe();
    test_token_file_and_atomic_write();
    {
        BenchScratchDir parent, first, second;
        std::string err;
        check(parent.create(std::filesystem::temp_directory_path().string(), err), "scratch parent");
        if (!parent.path.empty()) {
            const auto marker = std::filesystem::path(parent.path) / "preserve";
            std::ofstream(marker) << "original";
            check(first.create(parent.path, err) && second.create(parent.path, err), "concurrent scratch");
            check(first.path != second.path && first.clean(err) && std::filesystem::exists(second.path) &&
                  std::filesystem::exists(marker), "cleanup removes only owned directory");
        }
    }
    test_kv_tier_cli_parsing();
    test_multi_turn_cli_and_schedule();
    test_json_serialization();
    if (g_failures != 0) {
        std::printf("bench kv-tier / multi-turn unit test failures: %d\n", g_failures);
        return 1;
    }
    std::printf("bench kv-tier / multi-turn unit tests ok\n");
    return 0;
}
