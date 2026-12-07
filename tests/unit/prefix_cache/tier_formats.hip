#include "fixture.h"
#include "../../support/temp_dir.h"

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
    }
    free_seq(seq, env.stream);
}

}
