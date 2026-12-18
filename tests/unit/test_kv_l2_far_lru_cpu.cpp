#include <shelf/inference/state/rotg4_far_lru.h>

#include "apps/compute/compute_cli.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace shelf;
using namespace shelf::state;
using namespace shelf::app;

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

void test_parse_kv_l2_cache_mb() {
    FarLruConfig cfg{};
    check(parse_kv_l2_cache_mb("auto", cfg) && cfg.mode == FarLruMode::Auto && cfg.max_mb == 0u,
          "parse auto");
    check(parse_kv_l2_cache_mb("0", cfg) && cfg.mode == FarLruMode::Disabled && cfg.max_mb == 0u,
          "parse 0");
    check(parse_kv_l2_cache_mb("64", cfg) && cfg.mode == FarLruMode::FixedMb && cfg.max_mb == 64u,
          "parse 64");
    check(parse_kv_l2_cache_mb("256", cfg) && cfg.mode == FarLruMode::FixedMb && cfg.max_mb == 256u,
          "parse 256");
    check(!parse_kv_l2_cache_mb("", cfg), "reject empty");
    check(!parse_kv_l2_cache_mb("-1", cfg), "reject negative");
    check(!parse_kv_l2_cache_mb("abc", cfg), "reject alpha");
    check(!parse_kv_l2_cache_mb("12mb", cfg), "reject trailing text");
    check(!parse_kv_l2_cache_mb("AUTO", cfg), "reject uppercase AUTO");
}

void test_auto_sizing() {
    constexpr uint32_t kLayers = 10u;
    constexpr uint32_t kKvHeads = 2u;
    const kernel::RotG4KVCacheFormat fmt{4u, 4u, 16u};
    constexpr size_t kMiB = 1024ull * 1024ull;

    {
        FarLruPlanInputs in{};
        in.config = default_kv_l2_cache_config();
        in.host_num_pages = 0u;
        in.num_layers = kLayers;
        in.kv_heads = kKvHeads;
        in.compress_ratio = 4u;
        in.rotg4_format = fmt;
        in.active_seqs = 1u;
        in.free_vram_bytes = 16384ull * kMiB;
        const FarLruPlan p = plan_rotg4_far_lru(in);
        check(!p.enabled && p.slots_per_layer == 0u && p.total_bytes == 0u,
              "host_num_pages==0 -> OFF");
    }

    {
        FarLruPlanInputs in{};
        in.config = default_kv_l2_cache_config();
        in.host_num_pages = 100000u;
        in.num_layers = kLayers;
        in.kv_heads = kKvHeads;
        in.compress_ratio = 4u;
        in.rotg4_format = fmt;
        in.active_seqs = 1u;
        in.free_vram_bytes = 8192ull * kMiB;
        const FarLruPlan p = plan_rotg4_far_lru(in);
        check(p.enabled && p.slots_per_layer == 2048u && p.num_sets == 256u,
              "c=1 ample VRAM -> 2048 slots/layer");
    }

    {
        FarLruPlanInputs in{};
        in.config = default_kv_l2_cache_config();
        in.host_num_pages = 100000u;
        in.num_layers = kLayers;
        in.kv_heads = kKvHeads;
        in.compress_ratio = 4u;
        in.rotg4_format = fmt;
        in.active_seqs = 4u;
        in.free_vram_bytes = 8192ull * kMiB;
        const FarLruPlan p = plan_rotg4_far_lru(in);
        check(p.enabled && p.slots_per_layer == 4096u && p.num_sets == 512u,
              "c=4 ample VRAM -> 4096 slots/layer");
    }

    {
        FarLruPlanInputs in{};
        in.config = default_kv_l2_cache_config();
        in.host_num_pages = 100000u;
        in.num_layers = kLayers;
        in.kv_heads = kKvHeads;
        in.compress_ratio = 4u;
        in.rotg4_format = fmt;
        in.active_seqs = 1u;
        in.free_vram_bytes = 1500ull * kMiB;
        const FarLruPlan p = plan_rotg4_far_lru(in);
        check(p.enabled && p.slots_per_layer == 1024u && p.num_sets == 128u,
              "tight VRAM (2% = 30 MiB) shrinks 2048 -> 1024");
    }

    {
        FarLruPlanInputs in{};
        in.config = default_kv_l2_cache_config();
        in.host_num_pages = 100000u;
        in.num_layers = kLayers;
        in.kv_heads = kKvHeads;
        in.compress_ratio = 4u;
        in.rotg4_format = fmt;
        in.active_seqs = 1u;
        in.free_vram_bytes = 800ull * kMiB;
        const FarLruPlan p = plan_rotg4_far_lru(in);
        check(!p.enabled && p.slots_per_layer == 0u && p.total_bytes == 0u,
              "very tight VRAM (2% = 16 MiB < 1024 blks/layer) -> auto OFF");
    }

    {
        FarLruPlanInputs in{};
        in.config = FarLruConfig{FarLruMode::Disabled, 0u};
        in.host_num_pages = 100000u;
        in.num_layers = kLayers;
        in.kv_heads = kKvHeads;
        in.compress_ratio = 4u;
        in.rotg4_format = fmt;
        in.active_seqs = 1u;
        in.free_vram_bytes = 8192ull * kMiB;
        const FarLruPlan p = plan_rotg4_far_lru(in);
        check(!p.enabled && p.slots_per_layer == 0u,
              "explicit 0 -> OFF");
    }

    {
        FarLruPlanInputs in{};
        in.config = FarLruConfig{FarLruMode::FixedMb, 32u};
        in.host_num_pages = 100000u;
        in.num_layers = kLayers;
        in.kv_heads = kKvHeads;
        in.compress_ratio = 4u;
        in.rotg4_format = fmt;
        in.active_seqs = 4u;
        in.free_vram_bytes = 8192ull * kMiB;
        const FarLruPlan p = plan_rotg4_far_lru(in);
        check(p.enabled && p.slots_per_layer == 1024u,
              "explicit 32 MiB cap -> 1024 slots/layer");
    }

    {
        FarLruPlanInputs in{};
        in.config = FarLruConfig{FarLruMode::FixedMb, 128u};
        in.host_num_pages = 100000u;
        in.num_layers = kLayers;
        in.kv_heads = kKvHeads;
        in.compress_ratio = 4u;
        in.rotg4_format = fmt;
        in.active_seqs = 1u;
        in.free_vram_bytes = 8192ull * kMiB;
        const FarLruPlan p = plan_rotg4_far_lru(in);
        check(p.enabled && p.slots_per_layer == 2048u,
              "c=1 explicit 128 MiB cap respects c=1 target 2048");
    }

    {
        FarLruPlanInputs in{};
        in.config = FarLruConfig{FarLruMode::FixedMb, 128u};
        in.host_num_pages = 100000u;
        in.num_layers = kLayers;
        in.kv_heads = kKvHeads;
        in.compress_ratio = 4u;
        in.rotg4_format = fmt;
        in.active_seqs = 4u;
        in.free_vram_bytes = 8192ull * kMiB;
        const FarLruPlan p = plan_rotg4_far_lru(in);
        check(p.enabled && p.slots_per_layer == 4096u,
              "c=4 explicit 128 MiB cap -> 4096 slots/layer");
    }
}

void test_compute_cli_parse() {
    auto parse_vec = [](const std::vector<std::string>& args, ComputeOptions& opts) {
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        return parse_compute_options(static_cast<int>(argv.size()), argv.data(), opts);
    };

    {
        ComputeOptions opts{};
        const int rc = parse_vec({"shelf-compute", "--model-dir", "m",
                                  "--kv-vram-tokens", "262144",
                                  "--kv-vram-sink-tokens", "1024",
                                  "--kv-l2-cache-mb", "64"},
                                 opts);
        check(rc == kComputeParseOk, "cli valid options");
        check(opts.mtp_mode == shelf::models::MtpMode::Auto && !opts.mtp &&
              opts.kv_cache_dtype == "auto" && opts.kv_cache_dtype_auto &&
              opts.max_seq_len_auto && opts.max_seq_len == 0ul,
              "compute defaults use unified auto KV, auto MTP, and auto max_seq_len");
        check(opts.kv_vram_tokens == 262144ul, "cli kv_vram_tokens");
        check(opts.kv_vram_sink_tokens == 1024ul, "cli kv_vram_sink_tokens");
        check(opts.kv_l2_cache.mode == FarLruMode::FixedMb && opts.kv_l2_cache.max_mb == 64u,
              "cli kv_l2_cache fixed 64");
    }

    {
        ComputeOptions opts{};
        const int rc = parse_vec({"shelf-compute", "--model-dir", "m",
                                  "--kv-l2-cache-mb", "0"},
                                 opts);
        check(rc == kComputeParseOk && opts.kv_l2_cache.mode == FarLruMode::Disabled,
              "cli kv_l2_cache 0");
    }

    {
        ComputeOptions opts{};
        const int rc = parse_vec({"shelf-compute", "--model-dir", "m",
                                  "--kv-l2-cache-mb", "bogus"},
                                 opts);
        check(rc == kComputeParseError, "cli reject invalid kv_l2_cache_mb");
    }

    {
        ComputeOptions opts{};
        const int rc = parse_vec({"shelf-compute", "--model-dir", "m",
                                  "--max-seq-len", "auto",
                                  "--kv-cache-dtype", "auto"},
                                 opts);
        check(rc == kComputeParseOk && opts.max_seq_len_auto && opts.max_seq_len == 0ul &&
                  opts.kv_cache_dtype == "auto",
              "cli accepts --max-seq-len auto and --kv-cache-dtype auto");
    }

    for (const char* flag : {"--max-seq-len", "--page-tokens"}) {
        for (const char* value : {"0", "-1", "4294967296", "18446744073709551616"}) {
            ComputeOptions opts{};
            const int rc = parse_vec({"shelf-compute", "--model-dir", "m", flag, value}, opts);
            check(rc == kComputeParseError, "cli rejects invalid context and page sizes");
        }
    }
}

}

int main() {
    unsetenv("SHELF_KV_SINK_TOKENS");
    check(kv_sink_tokens_override() == 512u, "default VRAM sink");
    test_parse_kv_l2_cache_mb();
    test_auto_sizing();
    test_compute_cli_parse();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_kv_l2_far_lru_cpu: %d failures\n", g_failed);
        return 1;
    }
    std::printf("test_kv_l2_far_lru_cpu: PASS\n");
    return 0;
}
