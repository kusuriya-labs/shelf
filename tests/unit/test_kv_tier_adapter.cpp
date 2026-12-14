#include <shelf/runtime/kv_tier_adapter.h>
#include <shelf/runtime/prefix_cache.h>
#include "support/temp_dir.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
    namespace rt = shelf::runtime;
    check(rt::kv_tier_payload_crc32("123456789", 9u) == 0xcbf43926u &&
          rt::kv_tier_payload_crc32(nullptr, 0) == 0u &&
          !rt::verify_kv_tier_payload_crc32(nullptr, 1u, 0u).ok(), "CRC-32/ISO-HDLC check values");
    for (auto format : {rt::KvTierStateFormat::Fp32, rt::KvTierStateFormat::GdnInt8}) {
        std::array<uint8_t, 26> legacy{
            0x54, 0x56, 0x4b, 0x53, static_cast<uint8_t>(format == rt::KvTierStateFormat::Fp32 ? 1 : 2), 0, 0, 0,
            3, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0xab, 0xcd};
        std::array<std::byte, 2> payload{std::byte{0xab}, std::byte{0xcd}}, decoded{};
        std::array<uint8_t, 26> encoded{};
        std::size_t written = 0;
        uint32_t len = 0, next = 0;
        check(rt::encode_kv_tier_state_blob(payload, 3, 4, format, encoded, written).ok() &&
              written == legacy.size() && encoded == legacy, "legacy L3 state bytes");
        check(rt::decode_kv_tier_state_blob(legacy, format, decoded, len, next).ok() &&
              decoded == payload && len == 3 && next == 4, "read legacy L3 state");
        legacy[4] = 3;
        decoded = {};
        len = next = 0;
        check(!rt::decode_kv_tier_state_blob(legacy, static_cast<rt::KvTierStateFormat>(3),
                                             decoded, len, next).ok() &&
              decoded[0] == std::byte{} && !len && !next, "unknown version leaves outputs unchanged");
    }
    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_tier_identity_");
    check(temp_dir.ok(), "tier_identity_temp_dir");
    if (!temp_dir.ok()) return 1;
    const auto& root = temp_dir.path();
    for (const auto* model : {"a", "b"}) {
        fs::create_directories(root / model);
        std::ofstream(root / model / "model.safetensors") << model;
    }
    auto key = [&](const char* model, uint64_t execution = 0) {
        return shelf::runtime::kv_tier_model_namespace(0, 7, execution, (root / model).string(), "", "");
    };
    auto a = key("a"), b = key("b"), again = key("a"), mode = key("a", 1);
    fs::rename(root / "b/model.safetensors", root / "a/model.safetensors");
    auto replaced = key("a");
    check(a.ok() && b.ok() && again.ok() && mode.ok() && replaced.ok() &&
          a.value() == again.value() && a.value() != b.value() && a.value() != mode.value() &&
          a.value() != replaced.value(), "model, weights and execution isolate tier namespace");
    if (g_fail != 0) return 1;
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
    cfg.l2_capacity_bytes = 8u * (512u * 1024u + 4096u);
    cfg.staging_pool_bytes = 256u * 1024u;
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

    const KvTierTenantScope scope_a{101u, a.value()};
    const KvTierTenantScope scope_b{202u, a.value()};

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

    auto other_model = adapter->lookup_prefix({scope_a.tenant_id, b.value()}, tokens, kStateTag);
    check(other_model.ok() && other_model.value().matched_chunks == 0 && !other_model.value().has_state_hit,
          "shared adapter isolates equal tokens from different models");

    auto hit_b = adapter->lookup_prefix(scope_b, tokens, kStateTag);
    check(hit_b.ok() && hit_b.value().matched_chunks == 0u && !hit_b.value().has_state_hit,
          "tenant_isolation_denied");

    std::vector<uint32_t> extended_tokens = tokens;
    for (uint32_t i = 0; i < kPageTokens * 2u; ++i) {
        extended_tokens.push_back(50000u + i);
    }
    std::vector<std::array<uint8_t, 32>> ext_keys;
    std::vector<std::array<uint8_t, 32>> expected_keys;
    check(adapter->compute_chunk_keys(scope_a, tokens, expected_keys).ok(),
          "compute_expected_keys");
    const uint64_t lookups_before = adapter->lookup_prefix_calls();
    auto hit_ext = adapter->lookup_prefix(scope_a, extended_tokens, kStateTag, 0xFFFFFFFFu, &ext_keys);
    check(hit_ext.ok() && hit_ext.value().matched_chunks == kNumPages &&
              hit_ext.value().has_state_hit && ext_keys == expected_keys &&
              adapter->lookup_prefix_calls() == lookups_before + 1u,
          "lookup_prefix_extended_prompt_and_keys");

    std::vector<uint8_t> extra_page(kPageBytes, 0x5au);
    std::vector<uint32_t> extra_tokens = tokens;
    for (uint32_t i = 0; i < kPageTokens; ++i) extra_tokens.push_back(60000u + i);
    std::vector<uint8_t> nine_pages(packed_in.size() + kPageBytes);
    std::memcpy(nine_pages.data(), packed_in.data(), packed_in.size());
    std::memcpy(nine_pages.data() + packed_in.size(), extra_page.data(), kPageBytes);
    check(adapter->put_pages_raw(scope_a, extra_tokens, nine_pages.data(), kPageBytes, kNumPages + 1u).ok(),
          "put_trailing_page_without_state");
    check(adapter->drain_l2_to_l3().ok(), "drain_after_trailing_page");
    std::vector<std::array<uint8_t, 32>> back_keys;
    auto hit_back = adapter->lookup_prefix(scope_a, extra_tokens, kStateTag, 0xFFFFFFFFu, &back_keys);
    check(hit_back.ok() && hit_back.value().matched_chunks == kNumPages &&
              hit_back.value().has_state_hit && back_keys == expected_keys,
          "lookup_prefix_backtracks_to_state_boundary");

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

    const std::size_t batch = cfg.staging_pool_bytes / kPageBytes;
    for (const std::size_t pages : {batch - 1, batch, batch + 1}) {
        check(adapter->drain_l2_to_l3().ok(), "drain before chunked read");
        const std::size_t bytes = pages * kPageBytes;
        std::vector<uint8_t> guarded(bytes + 2, 0xa5);
        const auto read = adapter->get_pages_raw(scope_a, tokens, pages, guarded.data() + 1, kPageBytes);
        check(read.ok() && guarded.front() == 0xa5 && guarded.back() == 0xa5 &&
              std::memcmp(guarded.data() + 1, packed_in.data(), bytes) == 0,
              "L3 partial batch preserves page order and output bounds");
    }

    auto missing_tail = tokens;
    ++missing_tail[batch * kPageTokens];
    const auto incomplete = adapter->get_pages_raw(scope_a, missing_tail, batch + 1,
                                                   packed_out.data(), kPageBytes);
    const auto after_miss = adapter->stats();
    check(!incomplete.ok() && after_miss.ok() && after_miss.value().active_leases == 0,
          "missing last chunk releases leases from the batch");

    using shelf::runtime::KvTierStateFormat;
    constexpr std::size_t rows = 1024;
    constexpr std::size_t width = 128;
    for (const auto format : {KvTierStateFormat::Fp32, KvTierStateFormat::GdnInt8}) {
        const bool packed = format == KvTierStateFormat::GdnInt8;
        const std::size_t bytes = rows * (packed ? width + sizeof(float) : width * sizeof(float));
        const auto charged = (bytes + 24u + 4095u) & ~std::size_t(4095u);
        const auto count = cfg.l2_capacity_bytes / charged;
        std::vector<std::byte> payload(bytes, std::byte{42}), restored(bytes);
        check(adapter->drain_l2_to_l3().ok(), "reset L2 capacity");
        for (std::size_t i = 0; i < count; ++i) {
            tokens.front() = static_cast<uint32_t>(i + (packed ? 1000 : 2000));
            check(adapter->put_state_raw(scope_a, tokens, kStateTag, payload, 3, 4, format).ok(),
                  "admit state in budget");
        }
        const auto usage = adapter->stats();
        check(usage.ok() && usage.value().l2_entries == count &&
              usage.value().l2_bytes_used == count * charged, "L2 charges serialized bytes");
        check(count == (packed ? 30u : 8u), "GDN checkpoint capacity");
        tokens.front() += 1u;
        check(adapter->put_state_raw(scope_a, tokens, kStateTag, payload, 3, 4, format).ok(),
              "insert beyond capacity");
        const auto full = adapter->stats();
        check(full.ok() && usage.ok() && full.value().l2_entries == count &&
              full.value().l2_evictions == usage.value().l2_evictions + 1u, "evict at capacity");
        check(adapter->get_state_raw(scope_a, tokens, kStateTag, restored, ring_len, ring_next, format).ok()
              && restored == payload && ring_len == 3 && ring_next == 4, "state format round trip");
        const auto wrong = packed ? KvTierStateFormat::Fp32 : KvTierStateFormat::GdnInt8;
        check(!adapter->get_state_raw(scope_a, tokens, kStateTag, restored, ring_len, ring_next, wrong).ok(),
              "reject wrong state format of equal size");
    }

    check(adapter->shutdown().ok(), "adapter_shutdown");
    adapter.reset();
    std::filesystem::remove_all(test_dir, ec);
#endif

    std::printf("test_kv_tier_adapter: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
