#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/runtime/memory_plan.h>

#include "kv_tier_common.h"
#include "suite_spec.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rt = shelf::runtime;
namespace st = shelf::state;
namespace kn = shelf::kernel;

namespace {

int g_failed = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failed;
    }
}

void test_rotg4_sink_tiered_memory_plan() {
    rt::MemoryPlanInputs in;
    in.arena_capacity = 8ull * 1024ull * 1024ull * 1024ull;
    in.arena_used = 4ull * 1024ull * 1024ull * 1024ull;
    in.required_executor_bytes = 128ull * 1024ull * 1024ull;
    in.page_tokens = 16u;
    in.num_attention_layers = 12u;
    in.kv_heads = 2u;
    in.head_dim = 256u;
    in.dtype = kn::KVCacheDType::ROTG4;
    in.rotg4_format = kn::RotG4KVCacheFormat{4u, 4u, 16u};
    in.requested_context_tokens = 131072u;
    in.kv_vram_tokens = 16384u;

    auto res = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
    check(res.ok(), "rotg4 sink tiered plan succeeds");
    if (!res.ok()) return;
    const auto& d = res.value();
    check(d.physical_pages > 0u, "physical_pages (VRAM) > 0");
    check(d.host_pages > 0u, "host_pages > 0");
    check(d.usable_pages == d.physical_pages + d.host_pages - 1u,
          "usable_pages == vram + host - 1");
    check(d.usable_tokens >= in.requested_context_tokens, "usable_tokens covers requested context");
}

void test_qwen38_flash_next_2gpu_ep2_2mi_plan() {
    constexpr std::size_t kGiB = 1024ull * 1024ull * 1024ull;
    struct Scenario {
        uint32_t ctx_tokens;
        uint32_t max_conc;
        uint32_t vram_cap;
    };
    const Scenario scenarios[] = {
        {262144u, 8u, 65536u},
        {524288u, 4u, 262144u},
    };
    for (const auto& sc : scenarios) {
        rt::MemoryPlanInputs in;
        in.arena_capacity = 30ull * kGiB;
        in.arena_used = 24ull * kGiB;
        in.required_executor_bytes = 2ull * kGiB;
        in.page_tokens = 16u;
        in.num_attention_layers = 12u;
        in.kv_heads = 1u;
        in.head_dim = 256u;
        in.dtype = kn::KVCacheDType::ROTG4;
        in.rotg4_format = kn::RotG4KVCacheFormat{4u, 4u, 0u};
        in.requested_context_tokens = sc.ctx_tokens;
        in.max_concurrent_requests = sc.max_conc;
        in.kv_vram_tokens = sc.vram_cap;

        auto rank0 = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
        auto rank1 = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
        check(rank0.ok() && rank1.ok(), "Flash-Next EP2 2Mi plan succeeds on both ranks");
        if (!rank0.ok() || !rank1.ok()) continue;

        const auto& d0 = rank0.value();
        const auto& d1 = rank1.value();
        const std::size_t expected_page_bytes =
            static_cast<std::size_t>(in.page_tokens) * in.num_attention_layers * in.kv_heads *
            (kn::rotg4_k_slot_bytes(in.rotg4_format) + kn::rotg4_v_slot_bytes(in.rotg4_format));
        check(d0.page_bytes == expected_page_bytes,
              "Flash-Next per-rank page_bytes matches rotg4 geometry");
        check(d0.physical_pages == (sc.vram_cap / 16u) + 1u,
              "physical_pages (VRAM) matches cap + 1 sink page");
        const uint32_t expected_host_pages =
            ((sc.ctx_tokens + 15u) / 16u) * sc.max_conc + 256u;
        check(d0.host_pages == expected_host_pages,
              "host_pages holds full concurrent capacity + 256 spare pages");
        check(d0.usable_tokens >= 2097152u, "usable_tokens covers 256Ki*8 / 512Ki*4");
        check(d0.physical_pages == d1.physical_pages && d0.host_pages == d1.host_pages,
              "ranks produce identical tiered page split");

        const std::size_t total_host_bytes =
            static_cast<std::size_t>(d0.host_pages) * d0.page_bytes +
            static_cast<std::size_t>(d1.host_pages) * d1.page_bytes;
        check(total_host_bytes > 10ull * kGiB && total_host_bytes < 16ull * kGiB,
              "2-rank total host KV fits ~12-13 GiB for 2Mi tokens");

        auto ok_96g = rt::check_host_kv_memory_budget(total_host_bytes, 96ull * kGiB, false);
        check(ok_96g.ok(), "96 GiB available host RAM accepts 2Mi host KV");

        auto fail_14g = rt::check_host_kv_memory_budget(total_host_bytes, 14ull * kGiB, false);
        check(!fail_14g.ok(), "14 GiB available host RAM rejects 2Mi host KV due to headroom");

        auto overcommit_14g = rt::check_host_kv_memory_budget(total_host_bytes, 14ull * kGiB, true);
        check(overcommit_14g.ok(), "allow_overcommit bypasses host RAM headroom guard");
    }
}

void test_topology_capacity_tiered_alignment() {
    auto make_member = [](uint32_t vram, uint32_t host, uint32_t far_lru) {
        rt::TopologyCapacityMember m;
        m.physical_pages = vram + host;
        m.usable_tokens = (m.physical_pages > 1u) ? (m.physical_pages - 1u) * 16u : 0u;
        m.vram_pages = vram;
        m.host_pages = host;
        m.far_lru_slots_per_layer = far_lru;
        return m;
    };

    {
        const rt::TopologyCapacityMember members[2] = {
            make_member(4097u, 126976u, 2048u),
            make_member(4097u, 126976u, 2048u),
        };
        auto cap = rt::topology_capacity(members, 2u, 16u);
        check(cap.ok(), "TP2/EP2 uniform tiered topology succeeds");
        if (cap.ok()) {
            check(cap.value().vram_pages == 4097u &&
                  cap.value().host_pages == 126976u &&
                  cap.value().far_lru_slots_per_layer == 2048u &&
                  cap.value().physical_pages == 131073u,
                  "TP2/EP2 tiered fields preserved");
        }
    }

    {
        const rt::TopologyCapacityMember members[4] = {
            make_member(4097u, 126976u, 4096u),
            make_member(4097u, 126976u, 4096u),
            make_member(4097u, 126976u, 4096u),
            make_member(4097u, 126976u, 4096u),
        };
        auto cap = rt::topology_capacity(members, 4u, 16u);
        check(cap.ok(), "TP4/EP4 uniform tiered topology succeeds");
    }

    {
        const rt::TopologyCapacityMember members[2] = {
            make_member(4097u, 126976u, 2048u),
            make_member(4096u, 126977u, 2048u),
        };
        check(!rt::topology_capacity(members, 2u, 16u).ok(), "mismatched vram_pages rejected");
    }

    {
        const rt::TopologyCapacityMember members[2] = {
            make_member(4097u, 126976u, 2048u),
            make_member(4097u, 126975u, 2048u),
        };
        check(!rt::topology_capacity(members, 2u, 16u).ok(), "mismatched host_pages rejected");
    }

    {
        const rt::TopologyCapacityMember members[2] = {
            make_member(4097u, 126976u, 2048u),
            make_member(4097u, 126976u, 1024u),
        };
        check(!rt::topology_capacity(members, 2u, 16u).ok(), "mismatched far_lru_slots rejected");
    }

    {
        const rt::TopologyCapacityMember members[2] = {
            make_member(4097u, 126976u, 2048u),
            make_member(131073u, 0u, 0u),
        };
        check(!rt::topology_capacity(members, 2u, 16u).ok(), "mixed tiered and full-VRAM ranks rejected");
    }
}

void test_capacity_limits() {
    const char* name = "SHELF_KV_HOST_ALLOW_OVERCOMMIT";
    const char* original = std::getenv(name);
    const bool present = original != nullptr;
    const std::string saved = present ? original : "";
    for (const char* value : {"", "0", "false", "01", "2", "yes"}) {
        setenv(name, value, 1);
        check(!rt::host_kv_overcommit_allowed(), "only an explicit 1 bypasses the guard");
    }
    constexpr std::size_t gib = 1ull << 30;
    rt::HostKVMemoryBudget host;
    check(!host.reserve(1u, 0u).ok(), "unknown available RAM fails closed");
    check(host.reserve(50u * gib, 100u * gib).ok(), "first pipeline stage fits");
    check(!host.reserve(41u * gib, 50u * gib).ok(), "cumulative PP budget preserves 10 percent");
    check(host.reserve(40u * gib, 50u * gib).ok(), "exact threshold remains usable");
    check(!host.reserve(SIZE_MAX, 50u * gib).ok(), "aggregate byte overflow rejected");
    setenv(name, "1", 1);
    check(rt::host_kv_overcommit_allowed(), "explicit overcommit enabled");
    if (present) setenv(name, saved.c_str(), 1);
    else unsetenv(name);
    rt::TopologyCapacityMember bad{};
    bad.physical_pages = (1u << 28) + 1u;
    check(!rt::topology_capacity(&bad, 1, 16).ok(), "wraparound capacity rejected");
    rt::MemoryPlanInputs in;
    in.arena_capacity = gib;
    in.page_tokens = 16;
    in.num_attention_layers = 2;
    in.kv_heads = 1;
    in.head_dim = 256;
    in.dtype = kn::KVCacheDType::ROTG4;
    in.rotg4_format = {4u, 4u, 0u};
    in.requested_context_tokens = 512;
    in.kv_vram_tokens = 1;
    auto tiny = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
    check(tiny.ok() && tiny.value().physical_pages == 2u, "one token rounds up to one usable page");
    in.kv_vram_tokens = UINT32_MAX;
    check(!rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel).ok(), "oversized cap rejected");
    in.dtype = kn::KVCacheDType::BF16;
    auto bf16 = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
    check(bf16.ok() && !bf16.value().host_pages, "BF16 ignores cap");
    in.kv_vram_tokens = 0;
    in.dtype = kn::KVCacheDType::ROTG4;
    auto full = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
    check(full.ok() && !full.value().host_pages && !full.value().far_lru.enabled, "zero keeps full VRAM");
}

void test_bench_cli_and_suite_spec_parsing() {
    auto to_argv = [](const std::vector<std::string>& args) {
        std::vector<char*> out;
        out.reserve(args.size());
        for (const auto& s : args) out.push_back(const_cast<char*>(s.c_str()));
        return out;
    };

    {
        shelf::bench::KvTierBenchOptions opts{};
        bool help = false;
        std::string err;
        auto args = std::vector<std::string>{
            "kv-tier", "--model-dir", "m", "--prompt-corpus", "p.txt", "--out", "o.json",
            "--kv-cache-dtype", "rotg4:k4v4:s0",
            "--kv-vram-tokens", "65536", "--kv-vram-sink-tokens", "1024",
            "--kv-l2-cache-mb", "64"};
        auto argv = to_argv(args);
        const bool ok = shelf::bench::parse_kv_tier_cli(
            static_cast<int>(argv.size()), argv.data(), opts, help, err);
        check(ok && !help, "kv-tier CLI accepts tiered flags including sink >= 512");
        check(opts.kv_vram_tokens == 65536u && opts.kv_vram_sink_tokens == 1024u &&
              opts.kv_l2_cache.mode == st::FarLruMode::FixedMb && opts.kv_l2_cache.max_mb == 64u,
              "kv-tier CLI parsed exact tiered values");
    }

    {
        shelf::bench::MultiTurnBenchOptions opts{};
        bool help = false;
        std::string err;
        auto args = std::vector<std::string>{
            "multi-turn", "--model-dir", "m", "--prompt-corpus", "p.txt", "--out", "o.json",
            "--kv-cache-dtype", "rotg4:k4v4:s0",
            "--kv-vram-tokens", "32768", "--kv-vram-sink-tokens", "512",
            "--kv-l2-cache-mb", "0"};
        auto argv = to_argv(args);
        const bool ok = shelf::bench::parse_multi_turn_cli(
            static_cast<int>(argv.size()), argv.data(), opts, help, err);
        check(ok && !help, "multi-turn CLI accepts tiered flags");
        check(opts.kv_vram_tokens == 32768u && opts.kv_vram_sink_tokens == 512u &&
              opts.kv_l2_cache.mode == st::FarLruMode::Disabled,
              "multi-turn CLI parsed exact tiered values");
    }

    {
        shelf::bench::SuiteOptions opts{};
        bool help = false;
        std::string err;
        auto args = std::vector<std::string>{
            "suite", "--model-dir", "m", "--kv-vram-tokens", "65536",
            "--kv-vram-sink-tokens", "1024", "--kv-l2-cache-mb", "128"};
        auto argv = to_argv(args);
        const bool ok = shelf::bench::parse_suite_cli(
            static_cast<int>(argv.size()), argv.data(), opts, help, err);
        check(ok && !help, "suite CLI accepts tiered flags");
        check(opts.kv_vram_tokens == 65536u && opts.kv_vram_sink_tokens == 1024u &&
              opts.kv_l2_cache.mode == st::FarLruMode::FixedMb && opts.kv_l2_cache.max_mb == 128u,
              "suite CLI parsed exact tiered values");
    }

    {
        shelf::bench::SuiteOptions opts{};
        std::string err;
        const std::string json =
            R"({"model_dir":"m","kv_cache_dtype":"rotg4:k4v4:s0","kv_vram_tokens":65536,"kv_vram_sink_tokens":1024,"kv_l2_cache_mb":"64"})";
        const bool ok = shelf::bench::load_suite_spec_json(json, opts, err);
        check(ok, "suite spec JSON accepts tiered KV fields");
        check(opts.kv_vram_tokens == 65536u && opts.kv_vram_sink_tokens == 1024u &&
              opts.kv_l2_cache.mode == st::FarLruMode::FixedMb && opts.kv_l2_cache.max_mb == 64u,
              "suite spec JSON parsed exact tiered values");
        opts.cases.resize(4);
        opts.cases[0].kind = shelf::bench::SuiteCaseKind::Pp;
        opts.cases[1].kind = shelf::bench::SuiteCaseKind::Tg;
        opts.cases[2].kind = shelf::bench::SuiteCaseKind::Batch;
        opts.cases[3].kind = shelf::bench::SuiteCaseKind::Quality;
        check(shelf::bench::finalize_suite_options(opts, err), "finalize tiered suite");
        const auto propagated = [](const auto& c) {
            return c.kv_vram_tokens == 65536u && c.kv_vram_sink_tokens == 1024u &&
                   c.kv_l2_cache.mode == st::FarLruMode::FixedMb && c.kv_l2_cache.max_mb == 64u;
        };
        check(propagated(opts.cases[0].pp) && propagated(opts.cases[1].tg) &&
              propagated(opts.cases[2].batch) && propagated(opts.cases[3].quality),
              "suite propagates tiered settings to all non-serve cases");
    }
}

}

int main() {
    test_rotg4_sink_tiered_memory_plan();
    test_qwen38_flash_next_2gpu_ep2_2mi_plan();
    test_topology_capacity_tiered_alignment();
    test_capacity_limits();
    test_bench_cli_and_suite_spec_parsing();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_a302_tp_l2_prefix_cpu: %d failures\n", g_failed);
        return 1;
    }
    std::printf("test_a302_tp_l2_prefix_cpu: PASS\n");
    return 0;
}
