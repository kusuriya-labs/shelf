#include "fixture.h"
#include "../../support/temp_dir.h"

#include <filesystem>
#include <fstream>

namespace prefix_cache_test {

void test_tier_formats(Env& env) {
    using shelf::runtime::KvTierAdapter;
    if (!KvTierAdapter::is_compiled_in()) return;
    shelf_test::ScopedTempDir temp;
    if (!result.check(temp.ok() && shelf_test::write_text_file(temp.child("config.json"), "{}"),
                      "create tier identity")) return;

    shelf::runtime::KvTierAdapterConfig tier;
    tier.l3_dir = temp.child("tier").string();
    tier.page_size_bytes = env.kv_bf16->bytes_per_page();
    tier.l1_capacity_bytes = tier.l2_capacity_bytes = 2u << 20;
    tier.staging_pool_bytes = 256u << 10;
    tier.l3_capacity_bytes = 16u << 20;
    tier.l3_slab_size_bytes = 8u << 20;
    auto created = KvTierAdapter::create(tier, kPageTokens);
    if (!created.ok()) {
        result.check(false, created.status().message());
        return;
    }
    PrefixCacheConfig config;
    config.model_dir = temp.string();
    config.shared_kv_tier = created.release();
    config.checkpoints = 2;
    config.min_prefix_tokens = kPageTokens;

    const char* value = std::getenv("SHELF_GDN_PREFIX_STATE_DTYPE");
    const std::optional<std::string> saved = value ? std::optional<std::string>(value) : std::nullopt;
    auto open = [&](const char* dtype) {
        setenv("SHELF_GDN_PREFIX_STATE_DTYPE", dtype, 1);
        auto cache = make_cache(env, *env.kv_bf16, config);
        if (saved) setenv("SHELF_GDN_PREFIX_STATE_DTYPE", saved->c_str(), 1);
        else unsetenv("SHELF_GDN_PREFIX_STATE_DTYPE");
        return cache;
    };
    const auto legacy = make_tokens(8, 110);
    const auto packed = make_tokens(8, 220);
    auto seq = make_seq(env, *env.kv_bf16);
    if (!result.check(seq.has_value(), "allocate migration source")) return;
    if (!result.check(append_tokens(*seq, 8, env.stream), "append migration tokens")) {
        free_seq(seq, env.stream);
        return;
    }
    auto exact_cache = open("");
    auto packed_cache = open("int8");
    if (result.check(exact_cache && packed_cache, "open both checkpoint formats")) {
        check(seed_kv(*env.kv_bf16, *seq, 31, env.stream) &&
              seed_state(*env.gdn, seq->slot, 31, env.stream) &&
              exact_cache->save_input_boundary(*seq, legacy, 8, env.stream).ok() &&
              exact_cache->stats().tier_offloads == 1, "offload exact checkpoint");
        check(packed_cache->save_input_boundary(*seq, packed, 8, env.stream).ok() &&
              packed_cache->stats().tier_offloads == 1, "offload packed checkpoint");
        auto drained = config.shared_kv_tier->drain_l2_to_l3();
        check(drained.ok() && drained.value() > 0, "move checkpoints to L3");
        check(!exact_cache->lookup(packed).hit(), "exact reader cannot consume a packed checkpoint");
        const auto hit = packed_cache->lookup(legacy);
        auto restored = make_seq(env, *env.kv_bf16);
        check(hit.state_position == 8 && restored &&
              packed_cache->restore(hit.entry_id, *restored, env.stream).ok() &&
              packed_cache->stats().tier_restores == 1 &&
              verify_kv(*env.kv_bf16, *restored, 31, env.stream) &&
              verify_state(*env.gdn, restored->slot, 31, env.stream),
              "packed reader restores legacy KV and GDN state byte-for-byte");
        free_seq(restored, env.stream);

        const uint64_t l1_lookups_before = config.shared_kv_tier->lookup_prefix_calls();
        const auto hot_hit = packed_cache->lookup(packed);
        check(hot_hit.hit() && hot_hit.state_position == 8 &&
              config.shared_kv_tier->lookup_prefix_calls() == l1_lookups_before,
              "full L1 hit skips redundant kv-tier lookup_prefix");

        check(packed_cache->evict_all_hot(env.stream).ok(), "evict hot packed entry");
        std::vector<uint32_t> packed_ext = packed;
        packed_ext.insert(packed_ext.end(), 8u, 999u);
        const uint64_t tier_lookups_before = config.shared_kv_tier->lookup_prefix_calls();
        const auto tier_hit = packed_cache->lookup(packed_ext, static_cast<uint32_t>(packed_ext.size() - 1u));
        check(tier_hit.hit() && tier_hit.state_position == 8 &&
              config.shared_kv_tier->lookup_prefix_calls() == tier_lookups_before + 1u,
              "packed tier hit performs single lookup_prefix without legacy rescan");

        const uint64_t allocs_before = config.shared_kv_tier->pinned_buffer_allocations();
        for (int r = 0; r < 2; ++r) {
            const auto repeat_hit = (r == 0)
                ? tier_hit
                : packed_cache->lookup(packed_ext, static_cast<uint32_t>(packed_ext.size() - 1u));
            auto dst = make_seq(env, *env.kv_bf16);
            check(repeat_hit.hit() && dst &&
                  packed_cache->restore(repeat_hit.entry_id, *dst, env.stream).ok() &&
                  verify_kv(*env.kv_bf16, *dst, 31, env.stream),
                  "repeated tier restore succeeds with pinned staging reuse");
            free_seq(dst, env.stream);
        }
        check(config.shared_kv_tier->pinned_buffer_allocations() == allocs_before &&
              allocs_before >= 1u,
              "pinned transfer buffer is reused across restores without reallocation");

        auto drained_again = config.shared_kv_tier->drain_l2_to_l3();
        check(drained_again.ok() && drained_again.value() > 0u, "drain before CRC fault");
        const auto corrupt_hit = packed_cache->lookup(packed_ext);
        for (const auto& file : std::filesystem::recursive_directory_iterator(tier.l3_dir)) {
            if (!file.is_regular_file() || file.path().extension() != ".dat") continue;
            std::fstream slab(file.path(), std::ios::binary | std::ios::in | std::ios::out);
            const auto length = file.file_size();
            for (std::uintmax_t offset = 0u; offset < length; offset += 4096u) {
                char value = 0;
                slab.seekg(static_cast<std::streamoff>(offset));
                slab.get(value);
                slab.seekp(static_cast<std::streamoff>(offset));
                slab.put(static_cast<char>(value ^ 1));
            }
            check(slab.good(), "inject CRC fault in temporary L3");
        }
        auto cold = make_seq(env, *env.kv_bf16);
        if (result.check(corrupt_hit.hit() && cold, "allocate CRC fallback destination")) {
            uint8_t source = 1u;
            const auto attempt = packed_cache->try_restore(
                corrupt_hit.entry_id, *cold, env.stream, nullptr, &source);
            const auto stats = config.shared_kv_tier->stats();
            check(attempt.ok() && !attempt.value() && source == 0u &&
                  cold->position == 0u && cold->block_table.empty() &&
                  stats.ok() && stats.value().crc_failures > 0u &&
                  stats.value().active_leases == 0u,
                  "CRC miss leaves an empty sequence and no lease");
            check(append_tokens(*cold, 8u, env.stream), "cold prefill after CRC miss");
        }
        free_seq(cold, env.stream);
    }
    free_seq(seq, env.stream);
}

}
