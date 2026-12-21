#include <shelf/components/prefix/paged_radix_pool.h>

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

using shelf::inference::prefix::PageDistributionMode;
using shelf::inference::prefix::PagedRadixCacheConfig;
using shelf::inference::prefix::PagedRadixPool;
using shelf::inference::prefix::PagedRadixPoolConfig;
using shelf::inference::prefix::PrefixCachePolicy;

void test_replicated_and_rr_distribution() {
    PagedRadixPool rr;
    PagedRadixPoolConfig cfg{};
    cfg.max_slots = 4u;
    cfg.max_seq_len = 256u;
    cfg.page_size = 16u;
    cfg.world_size = 2u;
    cfg.total_local_pages_per_rank = 32u;
    cfg.distribution = PageDistributionMode::RoundRobinModulo;
    check(rr.init(cfg).ok(), "rr init ok");
    check(rr.needed_local_pages(0u, 0u) == 0u && rr.needed_local_pages(0u, 1u) == 0u, "rr len 0");
    check(rr.needed_local_pages(1u, 0u) == 1u && rr.needed_local_pages(1u, 1u) == 0u, "rr len 1");
    check(rr.needed_local_pages(16u, 0u) == 1u && rr.needed_local_pages(16u, 1u) == 0u, "rr len 16");
    check(rr.needed_local_pages(17u, 0u) == 1u && rr.needed_local_pages(17u, 1u) == 1u, "rr len 17");
    check(rr.needed_local_pages(33u, 0u) == 2u && rr.needed_local_pages(33u, 1u) == 1u, "rr len 33");
    check(rr.verify_invariants(), "rr initial invariants");

    PagedRadixPool rep;
    cfg.distribution = PageDistributionMode::Replicated;
    check(rep.init(cfg).ok(), "replicated init ok");
    check(rep.needed_local_pages(17u, 0u) == 2u && rep.needed_local_pages(17u, 1u) == 2u,
          "replicated allocates equal pages on every rank");
    check(rep.verify_invariants(), "replicated initial invariants");
}

void test_radix_branch_cow_and_geometric_pruning() {
    PagedRadixPool pool;
    PagedRadixPoolConfig cfg{};
    cfg.max_slots = 4u;
    cfg.max_seq_len = 256u;
    cfg.page_size = 16u;
    cfg.world_size = 2u;
    cfg.total_local_pages_per_rank = 16u;
    cfg.distribution = PageDistributionMode::RoundRobinModulo;
    check(pool.init(cfg).ok(), "init ok");

    PagedRadixCacheConfig ccfg{};
    ccfg.max_entries = 16u;
    ccfg.save_interval = 16u;
    ccfg.host_bytes = 1ull << 20;
    ccfg.policy = PrefixCachePolicy::KeepAll;
    pool.configure_prefix_cache(ccfg);

    auto s0 = pool.acquire_slot(64u, 16u);
    check(s0.ok(), "acquire slot 0");
    check(pool.ensure_pages(s0.value(), 64u).ok(), "ensure pages 64");
    pool.set_slot_seq_len(s0.value(), 64u);
    std::vector<int32_t> base(64u);
    for (uint32_t i = 0; i < 64u; ++i) base[i] = static_cast<int32_t>(i + 1u);
    pool.save_prefix(s0.value(), base, 99, std::vector<std::byte>(64u));
    check(pool.prefix_entries() == 1u && pool.verify_invariants(), "saved root entry");

    auto s1 = pool.acquire_slot(65u, 16u);
    check(s1.ok(), "acquire slot 1");
    std::vector<int32_t> q1 = base;
    q1.push_back(777);
    const auto* hit = pool.attach_prefix(s1.value(), q1);
    check(hit != nullptr && hit->position == 64u, "attach matched 64 tokens");
    const auto orig_tail = pool.slot(s1.value()).local_pages[1].back();
    auto copy = pool.make_tail_writable(s1.value());
    check(copy.ok() && copy.value().src == orig_tail && copy.value().dst != orig_tail &&
              copy.value().rank == 1u,
          "tail CoW allocated fresh page on owner rank");
    check(pool.slot(s0.value()).local_pages[1].back() == orig_tail,
          "original slot and cache page untouched by CoW");
    check(pool.verify_invariants(), "invariants hold after CoW");

    check(pool.release_slot(s0.value()).ok() && pool.release_slot(s1.value()).ok(), "release slots");
    pool.clear_prefix_cache();
    check(pool.prefix_entries() == 0u && pool.stats().free_pages == pool.stats().total_pages,
          "all pages returned after clear");
    check(pool.verify_invariants(), "invariants hold after full clear");

    ccfg.policy = PrefixCachePolicy::Geometric;
    pool.configure_prefix_cache(ccfg);
    auto sg = pool.acquire_slot(16u, 128u);
    check(sg.ok(), "acquire slot for geometric pruning");
    check(pool.ensure_pages(sg.value(), 128u).ok(), "ensure pages 128");
    std::vector<int32_t> chain(128u);
    for (uint32_t i = 0; i < 128u; ++i) chain[i] = static_cast<int32_t>(1000u + i);
    for (uint32_t len = 16u; len <= 128u; len += 16u) {
        pool.set_slot_seq_len(sg.value(), len);
        pool.save_prefix(sg.value(), std::span(chain).first(len), 1, std::vector<std::byte>(32u));
        check(pool.verify_invariants(), "geometric invariants hold during chain growth");
    }
    check(pool.prefix_entries() < 8u, "geometric policy pruned intermediate chain checkpoints");
    check(pool.release_slot(sg.value()).ok(), "release geometric slot");
    pool.clear_prefix_cache();
    check(pool.verify_invariants() && pool.stats().free_pages == pool.stats().total_pages,
          "geometric cleanup complete");
}

void test_randomized_invariants() {
    PagedRadixPool pool;
    PagedRadixPoolConfig cfg{};
    cfg.max_slots = 6u;
    cfg.max_seq_len = 128u;
    cfg.page_size = 16u;
    cfg.world_size = 2u;
    cfg.total_local_pages_per_rank = 16u;
    cfg.distribution = PageDistributionMode::RoundRobinModulo;
    check(pool.init(cfg).ok(), "rand init ok");
    PagedRadixCacheConfig ccfg{};
    ccfg.max_entries = 8u;
    ccfg.save_interval = 16u;
    ccfg.host_bytes = 64u * 1024u;
    pool.configure_prefix_cache(ccfg);

    std::mt19937 rng(42u);
    std::vector<std::vector<int32_t>> slot_tokens(cfg.max_slots);
    for (int step = 0; step < 1500; ++step) {
        const uint32_t op = rng() % 5u;
        if (op == 0u) {
            const uint32_t plen = 16u + (rng() % 3u) * 16u + 1u;
            const uint32_t max_new = 16u;
            if (pool.can_admit(plen, max_new)) {
                auto res = pool.acquire_slot(plen, max_new);
                if (res.ok()) {
                    const uint32_t id = res.value();
                    slot_tokens[id].resize(plen);
                    for (uint32_t i = 0; i < plen; ++i) {
                        slot_tokens[id][i] = (i < 16u) ? static_cast<int32_t>(i)
                                                       : static_cast<int32_t>(rng() % 3u);
                    }
                    (void)pool.attach_prefix(id, slot_tokens[id]);
                    if (pool.ensure_pages(id, plen).ok()) {
                        pool.set_slot_seq_len(id, plen);
                    }
                }
            }
        } else if (op == 1u) {
            const uint32_t id = rng() % cfg.max_slots;
            if (pool.slot(id).active && pool.slot(id).seq_len >= 16u) {
                const uint32_t aligned = (pool.slot(id).seq_len / 16u) * 16u;
                pool.set_slot_seq_len(id, aligned);
                pool.save_prefix(id, std::span(slot_tokens[id]).first(aligned), 7,
                                 std::vector<std::byte>(32u));
            }
        } else if (op == 2u) {
            const uint32_t id = rng() % cfg.max_slots;
            if (pool.slot(id).active && pool.slot(id).seq_len > 0u) {
                (void)pool.make_tail_writable(id);
            }
        } else if (op == 3u) {
            const uint32_t id = rng() % cfg.max_slots;
            if (pool.slot(id).active) {
                (void)pool.release_slot(id);
                slot_tokens[id].clear();
            }
        } else {
            if ((rng() % 10u) == 0u) pool.clear_prefix_cache();
        }
        if (!pool.verify_invariants()) {
            check(false, "randomized invariant violated at step " + std::to_string(step));
            break;
        }
    }
    pool.reset_all();
    check(pool.verify_invariants() && pool.stats().free_pages == pool.stats().total_pages,
          "post-random reset invariants");
}

}

int main() {
    test_replicated_and_rr_distribution();
    test_radix_branch_cow_and_geometric_pruning();
    test_randomized_invariants();
    if (g_fail != 0) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS test_paged_radix_pool_cpu\n");
    return 0;
}
