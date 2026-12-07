#include "fixture.h"

namespace prefix_cache_test {

void test_rotg4_mirror_rollback(Env& env) {
    auto pool = PagedKVPool::create(*env.arena, env.kv_rotg4->num_pages(), kPageTokens,
                                    kAttnLayers, kKvHeads, 256, KVCacheDType::ROTG4);
    check(pool.ok(), "create independent mirror pool");
    if (!pool.ok()) return;
    for (uint32_t length : {1u, 5u, 15u, 16u, 17u, 32u}) {
        auto seq = make_seq(env, *env.kv_rotg4);
        auto mirror = make_seq(env, pool.value());
        if (!seq || !mirror || !append_tokens(*seq, length, env.stream)) {
            check(false, "append mirror prompt");
            return;
        }
        check(import_sequence_block_table(*mirror, *seq, env.stream).ok(), "import prompt pages");
        const auto committed_pages = seq->block_table.size();
        const auto first = pool.value().page_sink_slot(seq->block_table.front());
        check(first != shelf::state::kInvalidSinkSlot, "mirror owns first sink");
        check(reserve_sequence_append(*seq, 16, env.stream).ok() &&
              import_sequence_block_table(*mirror, *seq, env.stream).ok(), "import verify reservation");
        check(rollback_sequence_append(*seq, committed_pages, env.stream).ok() &&
              import_sequence_block_table(*mirror, *seq, env.stream).ok(), "mirror verify rollback");
        check(mirror->block_table == seq->block_table &&
              pool.value().page_sink_slot(seq->block_table.front()) == first, "rollback retains committed sink");
        free_seq(mirror, env.stream);
        free_seq(seq, env.stream);
        check(pool.value().num_truly_free_pages() == pool.value().num_pages(), "release mirror pages");
    }
}

void test_roundtrip(Env& env, PagedKVPool& kv, uint32_t tag) {
    PrefixCacheConfig config;
    config.checkpoints = 2;
    config.min_prefix_tokens = 4;
    if (kv.sink_slots() != 0u) {
        PrefixStateBindings bindings{};
        bindings.kv = &kv;
        bindings.gdn = env.gdn;
        auto tier_config = config;
        tier_config.kv_tier_dir = "unused";
        auto tier = PrefixCache::create(*env.arena, bindings, tier_config);
        check(!tier.ok() && tier.status().code() == shelf::Status::Code::unsupported,
              "sink16 tier rejected at startup");
    }
    auto cache_opt = make_cache(env, kv, config);
    check(cache_opt.has_value(), "roundtrip cache create");
    if (!cache_opt.has_value()) return;
    PrefixCache& cache = *cache_opt;

    auto seq = make_seq(env, kv);
    check(seq.has_value(), "roundtrip seq");
    if (!seq.has_value()) return;
    check(append_tokens(*seq, 16, env.stream), "roundtrip append");
    const std::vector<uint32_t> tokens = make_tokens(16, 7000);
    check(seed_kv(kv, *seq, tag, env.stream), "roundtrip seed kv");
    check(seed_state(*env.gdn, seq->slot, tag, env.stream), "roundtrip seed state");
    check(cache.save_input_boundary(*seq, tokens, 16, env.stream).ok(),
          "roundtrip save");

    const PrefixHit hit = cache.lookup(tokens);
    check(hit.hit() && hit.state_position == 16, "roundtrip lookup");

    auto dst = make_seq(env, kv);
    check(dst.has_value(), "roundtrip dst");
    if (!dst.has_value()) return;
    check(cache.restore(hit.entry_id, *dst, env.stream).ok(), "roundtrip restore");
    if (kv.sink_slots() != 0u) {
        const auto first = seq->block_table.front();
        check(dst->block_table.front() == first && kv.page_sink_slot(first) != shelf::state::kInvalidSinkSlot,
              "prefix restore shares the resident FP16 sink");
    }
    if (hipStreamSynchronize(env.stream) != hipSuccess) {
        check(false, "roundtrip sync");
        return;
    }
    if (kv.sink_slots() != 0u) {
        std::vector<shelf::state::PageId> held;
        for (uint32_t n = seq->block_table.size(); n < kv.sink_slots(); ++n) {
            auto page = kv.allocate();
            if (!page.ok()) break;
            held.push_back(page.value());
            check(kv.ensure_sink_page(page.value(), env.stream).ok(), "occupy remaining sink slot");
        }
        auto fallback = make_seq(env, kv);
        check(fallback && append_tokens(*fallback, 16u, env.stream), "append with all sink slots occupied");
        if (fallback && fallback->position == 16u) {
            const auto saves = cache.stats().saves;
            check(kv.page_sink_slot(fallback->block_table.front()) == shelf::state::kInvalidSinkSlot &&
                  cache.save_input_boundary(*fallback, tokens, 16u, env.stream).ok() &&
                  cache.stats().saves == saves && cache.lookup(tokens).entry_id == hit.entry_id,
                  "packed-only state cannot replace a protected prefix checkpoint");
        }
        free_seq(fallback, env.stream);
        check(kv.release_many(held).ok(), "release occupied slots");
    }
    check(dst->position == 16, "roundtrip position page aligned");
    check(verify_kv(kv, *dst, tag, env.stream), "roundtrip kv bytes");
    check(verify_state(*env.gdn, dst->slot, tag, env.stream), "roundtrip state bytes");

    const bool reserved = reserve_sequence_append(*dst, 8, env.stream).ok();
    check(reserved, "post restore reserve append");
    const bool committed = reserved
        && commit_sequence_append(*dst, dst->request_handle(), 8).ok();
    check(committed, "post restore commit append");
    check(committed && dst->position == 24, "post restore position link");
    check(committed && dst->block_table.size() == 6, "post restore block table");

    free_seq(dst, env.stream);
    free_seq(seq, env.stream);
}

}
