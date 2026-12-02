#include <shelf/runtime/kv_tier_adapter.h>
#include <shelf/runtime/prefix_cache.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using shelf::Status;
using shelf::runtime::KvTierAdapter;
using shelf::runtime::KvTierAdapterConfig;
using shelf::runtime::KvTierPrefixHit;
using shelf::runtime::KvTierStats;
using shelf::runtime::KvTierTenantScope;
using shelf::runtime::PrefixCacheConfig;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("PASS: %s\n", name);
    } else {
        ++g_fail;
        std::printf("FAIL: %s\n", name);
    }
}

void fill_pattern(uint8_t* dst, std::size_t len, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    for (std::size_t i = 0; i < len; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        dst[i] = static_cast<uint8_t>(x & 0xffu);
    }
}

}

int main() {
    PrefixCacheConfig default_pfx;
    check(default_pfx.kv_tier_dir.empty(), "prefix_cache_default_kv_tier_disabled");

#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    check(!KvTierAdapter::is_compiled_in(), "kv_tier_compiled_off");
    KvTierAdapterConfig cfg;
    cfg.l3_dir = "/tmp/unused_kv_tier_off";
    auto res = KvTierAdapter::create(cfg, 16u);
    check(!res.ok() && res.status().code() == Status::Code::unsupported,
          "kv_tier_off_returns_unsupported");
#else
    check(KvTierAdapter::is_compiled_in(), "kv_tier_compiled_on");

    const char* env_dir = std::getenv("KV_TIER_TEST_DIR");
    const std::string base_dir = (env_dir != nullptr && env_dir[0] != '\0')
        ? std::string(env_dir)
        : std::string("/tmp");
    const std::string test_dir =
        base_dir + "/shelf_kv_tier_cpu_" + std::to_string(static_cast<long long>(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(test_dir, ec);

    constexpr uint32_t kPageTokens = 16u;
    constexpr std::size_t kPageBytes = 64u * 1024u;
    constexpr std::size_t kNumPages = 8u;
    constexpr std::size_t kStateBytes = 128u * 1024u + 137u;
    constexpr uint64_t kStateTag = 0x123456789abcdef0ull;

    KvTierAdapterConfig cfg;
    cfg.l3_dir = test_dir;
    cfg.page_size_bytes = kPageBytes;
    cfg.l1_capacity_bytes = 2u * 1024u * 1024u;
    cfg.l2_capacity_bytes = 4u * 1024u * 1024u;
    cfg.staging_pool_bytes = 8u * 1024u * 1024u;
    cfg.l3_capacity_bytes = 64ull * 1024ull * 1024ull;
    cfg.l3_slab_size_bytes = 32ull * 1024ull * 1024ull;
    cfg.two_hit_admission = false;
    cfg.enable_crc32 = true;
    cfg.cleanup_l3_on_drop = true;

    auto adapter_res = KvTierAdapter::create(cfg, kPageTokens);
    check(adapter_res.ok(), "kv_tier_adapter_create");
    if (!adapter_res.ok()) {
        std::filesystem::remove_all(test_dir, ec);
        return 1;
    }
    std::unique_ptr<KvTierAdapter> adapter = adapter_res.release();

    const KvTierTenantScope scope_a{101u, 1u};
    const KvTierTenantScope scope_b{202u, 1u};

    std::vector<uint32_t> tokens(kNumPages * kPageTokens);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<uint32_t>(1000u + i);
    }

    std::vector<uint8_t> packed_in(kNumPages * kPageBytes);
    fill_pattern(packed_in.data(), packed_in.size(), 42u);
    std::vector<std::byte> state_in(kStateBytes);
    fill_pattern(reinterpret_cast<uint8_t*>(state_in.data()), state_in.size(), 999u);

    check(adapter->put_pages_raw(scope_a, tokens, packed_in.data(), kPageBytes, kNumPages).ok(),
          "put_pages_raw");
    check(adapter->put_state_raw(scope_a, tokens, kStateTag, state_in, 12u, 128u).ok(),
          "put_state_raw");

    auto drained = adapter->drain_l2_to_l3();
    check(drained.ok() && drained.value() == kNumPages + 1u, "drain_l2_to_l3");

    auto hit_a = adapter->lookup_prefix(scope_a, tokens, kStateTag);
    check(hit_a.ok() && hit_a.value().matched_chunks == kNumPages &&
              hit_a.value().has_state_hit && hit_a.value().l3_chunks == kNumPages,
          "lookup_prefix_l3_hit");

    auto hit_b = adapter->lookup_prefix(scope_b, tokens, kStateTag);
    check(hit_b.ok() && hit_b.value().matched_chunks == 0u && !hit_b.value().has_state_hit,
          "tenant_isolation_denied");

    std::vector<uint32_t> extended_tokens = tokens;
    for (uint32_t i = 0; i < kPageTokens * 2u; ++i) {
        extended_tokens.push_back(50000u + i);
    }
    auto hit_ext = adapter->lookup_prefix(scope_a, extended_tokens, kStateTag);
    check(hit_ext.ok() && hit_ext.value().matched_chunks == kNumPages &&
              hit_ext.value().has_state_hit,
          "lookup_prefix_extended_prompt");

    std::vector<uint8_t> packed_out(kNumPages * kPageBytes, 0u);
    check(adapter->get_pages_raw(scope_a, tokens, kNumPages, packed_out.data(), kPageBytes).ok(),
          "get_pages_raw_l3");
    check(std::memcmp(packed_in.data(), packed_out.data(), packed_in.size()) == 0,
          "pages_byte_exact");

    std::vector<std::byte> state_out(kStateBytes, std::byte{0});
    uint32_t ring_len = 0u;
    uint32_t ring_next = 0u;
    check(adapter->get_state_raw(scope_a, tokens, kStateTag, state_out, ring_len, ring_next).ok(),
          "get_state_raw_l3");
    check(ring_len == 12u && ring_next == 128u, "state_ring_metadata_exact");
    check(std::memcmp(state_in.data(), state_out.data(), state_in.size()) == 0,
          "state_byte_exact");

    auto st = adapter->stats();
    check(st.ok() && st.value().active_leases == 0u && st.value().crc_failures == 0u &&
              st.value().l3_hits >= kNumPages + 1u && st.value().l3_bytes_written > 0u &&
              st.value().l3_bytes_read > 0u,
          "stats_and_zero_leases");

    check(adapter->shutdown().ok(), "adapter_shutdown");
    adapter.reset();
    std::filesystem::remove_all(test_dir, ec);
#endif

    std::printf("test_kv_tier_adapter: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
