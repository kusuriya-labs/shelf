#include "fixture.h"

namespace prefix_cache_test {

void test_radix(Env& env) {
    PrefixCacheConfig config;
    config.checkpoints = 3;
    config.min_prefix_tokens = 4;
    auto cache_opt = make_cache(env, *env.kv_bf16, config);
    check(cache_opt.has_value(), "radix cache create");
    if (!cache_opt.has_value()) return;
    PrefixCache& cache = *cache_opt;

    auto seq_a = make_seq(env, *env.kv_bf16);
    check(seq_a.has_value(), "radix seq a");
    if (!seq_a.has_value()) return;
    check(append_tokens(*seq_a, 8, env.stream), "radix append a");
    const std::vector<uint32_t> tokens_a = make_tokens(8, 1000);
    check(seed_kv(*env.kv_bf16, *seq_a, 1, env.stream), "radix seed kv a");
    check(seed_state(*env.gdn, seq_a->slot, 1, env.stream), "radix seed state a");
    check(cache.save_input_boundary(*seq_a, tokens_a, 8, env.stream).ok(),
          "radix save a");

    const PrefixHit hit_a = cache.lookup(tokens_a);
    check(hit_a.hit() && hit_a.state_position == 8 && hit_a.match_tokens == 8,
          "radix page aligned longest match");

    auto seq_e = make_seq(env, *env.kv_bf16);
    check(seq_e.has_value(), "radix seq e");
    if (!seq_e.has_value()) return;
    check(append_tokens(*seq_e, 4, env.stream), "radix append e");
    const std::vector<uint32_t> tokens_e = {
        tokens_a[0], tokens_a[1], tokens_a[2], tokens_a[3], 5000, 5001};
    check(seed_kv(*env.kv_bf16, *seq_e, 2, env.stream), "radix seed kv e");
    check(seed_state(*env.gdn, seq_e->slot, 2, env.stream), "radix seed state e");
    check(cache.save_input_boundary(*seq_e, tokens_e, 6, env.stream).ok(),
          "radix save unaligned tail");

    const PrefixHit hit_e = cache.lookup(tokens_e);
    check(hit_e.hit() && hit_e.match_tokens == 4,
          "radix tail page stays out of tree");
    check(cache.stats().used_pages == 2,
          "radix unaligned save allocates no tail page");

    auto seq_g = make_seq(env, *env.kv_bf16);
    check(seq_g.has_value(), "radix seq g");
    if (!seq_g.has_value()) return;
    check(append_tokens(*seq_g, 8, env.stream), "radix append g");
    const std::vector<uint32_t> tokens_g = {
        tokens_a[0], tokens_a[1], tokens_a[2], tokens_a[3],
        6000, 6001, 6002, 6003};
    check(seed_kv(*env.kv_bf16, *seq_g, 3, env.stream), "radix seed kv g");
    check(seed_state(*env.gdn, seq_g->slot, 3, env.stream), "radix seed state g");
    check(cache.save_input_boundary(*seq_g, tokens_g, 8, env.stream).ok(),
          "radix save divergent sibling");

    const PrefixHit hit_g = cache.lookup(tokens_g);
    check(hit_g.hit() && hit_g.match_tokens == 8 && hit_g.state_position == 8,
          "radix divergent sibling match");
    const PrefixHit hit_a2 = cache.lookup(tokens_a);
    check(hit_a2.hit() && hit_a2.match_tokens == 8 && hit_a2.state_position == 8,
          "radix entry survives node split");
    const PrefixCacheStats stats = cache.stats();
    check(stats.radix_nodes == 3, "radix node count after split");
    check(stats.entries == 3, "radix entry count");
    check(stats.used_pages == 3, "radix used page count");

    const PrefixHit hit_miss = cache.lookup(make_tokens(8, 9999));
    check(!hit_miss.hit() && hit_miss.match_tokens == 0, "radix miss on new prefix");

    free_seq(seq_g, env.stream);
    free_seq(seq_e, env.stream);
    free_seq(seq_a, env.stream);
}

void test_refcount_share(Env& env) {
    PrefixCacheConfig config;
    config.checkpoints = 3;
    config.min_prefix_tokens = 4;
    auto cache_opt = make_cache(env, *env.kv_bf16, config);
    check(cache_opt.has_value(), "share cache create");
    if (!cache_opt.has_value()) return;
    PrefixCache& cache = *cache_opt;

    auto seq_a = make_seq(env, *env.kv_bf16);
    auto seq_b = make_seq(env, *env.kv_bf16);
    auto seq_c = make_seq(env, *env.kv_bf16);
    check(seq_a.has_value() && seq_b.has_value() && seq_c.has_value(),
          "share seqs");
    if (!seq_a.has_value() || !seq_b.has_value() || !seq_c.has_value()) return;

    check(append_tokens(*seq_a, 8, env.stream), "share append a");
    const std::vector<uint32_t> tokens_a = make_tokens(8, 1000);
    check(seed_kv(*env.kv_bf16, *seq_a, 10, env.stream), "share seed kv a");
    check(seed_state(*env.gdn, seq_a->slot, 10, env.stream), "share seed state a");
    check(cache.save_input_boundary(*seq_a, tokens_a, 8, env.stream).ok(),
          "share save a");

    check(append_tokens(*seq_b, 16, env.stream), "share append b");
    std::vector<uint32_t> tokens_b = tokens_a;
    for (uint32_t i = 0; i < 8; ++i) {
        tokens_b.push_back(2000 + i);
    }
    check(seed_kv(*env.kv_bf16, *seq_b, 10, env.stream), "share seed kv b");
    check(seed_state(*env.gdn, seq_b->slot, 11, env.stream), "share seed state b");
    check(cache.save_input_boundary(*seq_b, tokens_b, 16, env.stream).ok(),
          "share save b");

    const PrefixHit hit_b = cache.lookup(tokens_b);
    check(hit_b.hit() && hit_b.state_position == 16, "share lookup b");
    const uint64_t entry_b = hit_b.entry_id;
    check(cache.stats().used_pages == 4, "share pages after child save");
    check(cache.stats().entries == 2, "share entries after child save");

    check(append_tokens(*seq_c, 8, env.stream), "share append c");
    const std::vector<uint32_t> tokens_c = {
        tokens_a[0], tokens_a[1], tokens_a[2], tokens_a[3],
        3000, 3001, 3002, 3003};
    check(seed_kv(*env.kv_bf16, *seq_c, 12, env.stream), "share seed kv c");
    check(seed_state(*env.gdn, seq_c->slot, 12, env.stream), "share seed state c");
    check(cache.save_input_boundary(*seq_c, tokens_c, 8, env.stream).ok(),
          "share save c");

    const PrefixCacheStats stats_after = cache.stats();
    check(stats_after.entries == 3, "share keeps all entries");
    check(stats_after.entries_evicted == 0, "share does not evict");
    check(stats_after.used_pages == 5, "share pages after third save");

    const PrefixHit hit_a = cache.lookup(tokens_a);
    check(hit_a.hit() && hit_a.state_position == 8, "share parent still hits");

    auto dst = make_seq(env, *env.kv_bf16);
    check(dst.has_value(), "share restore dst");
    if (!dst.has_value()) return;
    check(cache.restore(entry_b, *dst, env.stream).ok(), "share restore child");
    if (hipStreamSynchronize(env.stream) != hipSuccess) {
        check(false, "share restore sync");
        return;
    }
    check(dst->position == 16, "share restore position");
    check(verify_kv(*env.kv_bf16, *dst, 10, env.stream),
          "share restore kv bytes");
    check(verify_state(*env.gdn, dst->slot, 11, env.stream),
          "share restore state bytes");

    free_seq(dst, env.stream);
    free_seq(seq_c, env.stream);
    free_seq(seq_b, env.stream);
    free_seq(seq_a, env.stream);
}

void test_hit_rule(Env& env) {
    PrefixCacheConfig config;
    config.checkpoints = 2;
    config.min_prefix_tokens = 4;
    auto cache_opt = make_cache(env, *env.kv_bf16, config);
    check(cache_opt.has_value(), "rule cache create");
    if (!cache_opt.has_value()) return;
    PrefixCache& cache = *cache_opt;

    auto seq_a = make_seq(env, *env.kv_bf16);
    auto seq_b = make_seq(env, *env.kv_bf16);
    check(seq_a.has_value() && seq_b.has_value(), "rule seqs");
    if (!seq_a.has_value() || !seq_b.has_value()) return;

    check(append_tokens(*seq_a, 8, env.stream), "rule append a");
    const std::vector<uint32_t> tokens_a = make_tokens(8, 1000);
    check(seed_kv(*env.kv_bf16, *seq_a, 21, env.stream), "rule seed kv a");
    check(seed_state(*env.gdn, seq_a->slot, 21, env.stream), "rule seed state a");
    check(cache.save_input_boundary(*seq_a, tokens_a, 8, env.stream).ok(),
          "rule save a");

    check(append_tokens(*seq_b, 16, env.stream), "rule append b");
    std::vector<uint32_t> tokens_b = tokens_a;
    for (uint32_t i = 0; i < 8; ++i) {
        tokens_b.push_back(2000 + i);
    }
    check(seed_kv(*env.kv_bf16, *seq_b, 21, env.stream), "rule seed kv b");
    check(seed_state(*env.gdn, seq_b->slot, 22, env.stream), "rule seed state b");
    check(cache.save_input_boundary(*seq_b, tokens_b, 16, env.stream).ok(),
          "rule save b");

    const PrefixHit hit_b = cache.lookup(tokens_b);
    check(hit_b.hit() && hit_b.state_position == 16,
          "rule deepest state position wins");
    const PrefixHit hit_a = cache.lookup(tokens_a);
    check(hit_a.hit() && hit_a.state_position == 8,
          "rule shorter query selects shorter entry");

    std::vector<uint32_t> diverge_page2 = tokens_a;
    for (uint32_t i = 0; i < 8; ++i) {
        diverge_page2.push_back(5000 + i);
    }
    const PrefixHit hit_diverge = cache.lookup(diverge_page2);
    check(hit_diverge.hit() && hit_diverge.match_tokens == 8
              && hit_diverge.state_position == 8,
          "rule entry beyond match is not selected");

    std::vector<uint32_t> diverge_page1 = {
        tokens_a[0], tokens_a[1], tokens_a[2], tokens_a[3],
        6000, 6001, 6002, 6003};
    const PrefixHit hit_early = cache.lookup(diverge_page1);
    check(!hit_early.hit() && hit_early.match_tokens == 4,
          "rule state position beyond match misses");

    PrefixCacheConfig small_config;
    small_config.checkpoints = 1;
    small_config.min_prefix_tokens = 4;
    auto small_cache_opt = make_cache(env, *env.kv_bf16, small_config);
    check(small_cache_opt.has_value(), "rule small cache create");
    if (!small_cache_opt.has_value()) return;
    PrefixCache& small_cache = *small_cache_opt;

    auto seq_x = make_seq(env, *env.kv_bf16);
    auto seq_y = make_seq(env, *env.kv_bf16);
    auto seq_z = make_seq(env, *env.kv_bf16);
    check(seq_x.has_value() && seq_y.has_value() && seq_z.has_value(),
          "rule small seqs");
    if (!seq_x.has_value() || !seq_y.has_value() || !seq_z.has_value()) return;

    check(append_tokens(*seq_x, 8, env.stream), "rule append x");
    const std::vector<uint32_t> tokens_x = make_tokens(8, 11000);
    check(seed_kv(*env.kv_bf16, *seq_x, 23, env.stream), "rule seed kv x");
    check(seed_state(*env.gdn, seq_x->slot, 23, env.stream), "rule seed state x");
    check(small_cache.save_input_boundary(*seq_x, tokens_x, 8, env.stream).ok(),
          "rule small save x");

    check(append_tokens(*seq_y, 8, env.stream), "rule append y");
    const std::vector<uint32_t> tokens_y = make_tokens(8, 12000);
    check(seed_kv(*env.kv_bf16, *seq_y, 24, env.stream), "rule seed kv y");
    check(seed_state(*env.gdn, seq_y->slot, 24, env.stream), "rule seed state y");
    check(small_cache.save_input_boundary(*seq_y, tokens_y, 8, env.stream).ok(),
          "rule small save y");
    check(small_cache.stats().entries == 1, "rule small keeps one entry");

    check(append_tokens(*seq_z, 8, env.stream), "rule append z");
    const std::vector<uint32_t> tokens_z = make_tokens(8, 13000);
    check(seed_kv(*env.kv_bf16, *seq_z, 25, env.stream), "rule seed kv z");
    check(seed_state(*env.gdn, seq_z->slot, 25, env.stream), "rule seed state z");
    check(small_cache.save_input_boundary(*seq_z, tokens_z, 8, env.stream).ok(),
          "rule small save z");
    check(small_cache.stats().entries == 1, "rule small entry evicted");
    check(small_cache.stats().entries_evicted == 2, "rule small eviction count");

    const PrefixHit hit_stateless = small_cache.lookup(tokens_x);
    check(!hit_stateless.hit() && hit_stateless.match_tokens == 8,
          "rule stateless path misses");

    free_seq(seq_z, env.stream);
    free_seq(seq_y, env.stream);
    free_seq(seq_x, env.stream);
    free_seq(seq_b, env.stream);
    free_seq(seq_a, env.stream);
}

}
