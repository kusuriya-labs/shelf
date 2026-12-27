#include <shelf/inference/prefix/prefix_kv_cache.h>
#include <shelf/components/prefix/prefix_retention.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using shelf::Status;
using shelf::inference::prefix::CheckpointAutoBound;
using shelf::inference::prefix::CheckpointAutoPlan;
using shelf::inference::prefix::CheckpointAutoRequest;
using shelf::inference::prefix::PrefixCachePolicy;
using shelf::inference::prefix::PrefixKVConfig;
using shelf::inference::prefix::PrefixKVHit;
using shelf::inference::prefix::PrefixKVStore;
using shelf::inference::prefix::PrefixSequence;
using shelf::inference::prefix::PrefixSequenceSet;
using shelf::inference::prefix::kAutoCheckpointsFloor;
using shelf::inference::prefix::kAutoCheckpointsMinTarget;
using shelf::inference::prefix::kAutoHostRamCapBytes;
using shelf::inference::prefix::kDefaultPrefixSaveInterval;
using shelf::inference::prefix::parse_prefix_cache_policy;
using shelf::inference::prefix::parse_proc_meminfo_available_bytes;
using shelf::inference::prefix::policy_held_checkpoints;
using shelf::inference::prefix::prefix_cache_policy_name;
using shelf::inference::prefix::resolve_prefix_cache_checkpoints;
using shelf::inference::prefix::select_geometric_backoff;
using shelf::inference::prefix::select_retained_positions;
using shelf::state::PageId;
using shelf::state::PagedKVPool;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::printf("FAIL: %s\n", name);
    }
}

class DetachedSequence final : public PrefixSequence {
 public:
    explicit DetachedSequence(uint32_t page_tokens) : page_tokens_(page_tokens) {}

    void set_length(uint32_t tokens) {
        position_ = tokens;
        const uint32_t pages = tokens / page_tokens_;
        blocks_.resize(pages);
        for (uint32_t i = 0; i < pages; ++i) blocks_[i] = i;
    }

    PagedKVPool& kv_pool() override {
        std::abort();
    }
    uint32_t position() const override { return position_; }
    std::span<const PageId> block_table() const override { return blocks_; }
    Status append_pages(std::span<const PageId>, std::span<const uint8_t>, hipStream_t) override {
        return Status::make_ok();
    }
    Status commit_prefix(uint32_t) override { return Status::make_ok(); }
    Status rollback_pages(uint32_t, hipStream_t) override { return Status::make_ok(); }

 private:
    uint32_t page_tokens_ = 16;
    uint32_t position_ = 0;
    std::vector<PageId> blocks_;
};

class DetachedSequenceSet final : public PrefixSequenceSet {
 public:
    explicit DetachedSequenceSet(uint32_t page_tokens) : seq_(page_tokens) {}
    void set_length(uint32_t tokens) { seq_.set_length(tokens); }
    uint32_t rank_count() const override { return 1u; }
    PrefixSequence& rank(uint32_t) override { return seq_; }

 private:
    DetachedSequence seq_;
};

struct SimCache {
    uint32_t capacity = 0;
    uint32_t used_slots = 0;
    uint64_t next_payload = 1;
    std::unordered_map<uint64_t, uint32_t> live_payloads;
    PrefixKVStore store;

    SimCache(uint32_t cap, PrefixKVStore&& kv) noexcept
        : capacity(cap), store(std::move(kv)) {}
    ~SimCache() {
        store.set_evict_callback({});
    }
    SimCache(SimCache&&) noexcept = default;
    SimCache& operator=(SimCache&&) noexcept = default;
    SimCache(const SimCache&) = delete;
    SimCache& operator=(const SimCache&) = delete;

    static SimCache create(uint32_t page_tokens,
                           uint32_t capacity_slots,
                           PrefixCachePolicy policy,
                           uint32_t save_interval,
                           uint32_t min_prefix_tokens = 64u) {
        PrefixKVConfig cfg;
        cfg.min_prefix_tokens = min_prefix_tokens;
        cfg.entry_capacity = capacity_slots;
        cfg.policy = policy;
        cfg.save_interval = save_interval;
        auto res = PrefixKVStore::create_detached(page_tokens, cfg);
        return SimCache(capacity_slots, res.release());
    }

    void bind_callback() {
        store.set_evict_callback([this](uint64_t payload) {
            auto it = live_payloads.find(payload);
            if (it != live_payloads.end()) {
                live_payloads.erase(it);
                if (used_slots > 0u) --used_slots;
            }
        });
    }

    bool save(DetachedSequenceSet& seqs, const std::vector<uint32_t>& tokens, uint32_t pos,
              bool prompt_end = false) {
        seqs.set_length(pos);
        if (used_slots >= capacity) {
            auto ev = store.evict_for_save(std::span<const uint32_t>(tokens.data(), pos), pos,
                                           prompt_end);
            if (!ev.ok()) return false;
        }
        const uint64_t payload = next_payload++;
        live_payloads.emplace(payload, pos);
        ++used_slots;
        auto saved = store.save(seqs, std::span<const uint32_t>(tokens.data(), pos), pos, payload,
                                nullptr, prompt_end);
        if (!saved.ok()) {
            live_payloads.erase(payload);
            --used_slots;
            return false;
        }
        return true;
    }

    PrefixKVHit lookup(const std::vector<uint32_t>& tokens, uint32_t len, uint32_t max_pos = 0xFFFFFFFFu) {
        return store.lookup(std::span<const uint32_t>(tokens.data(), len), max_pos);
    }
};

void test_policy_parsing() {
    PrefixCachePolicy p = PrefixCachePolicy::KeepAll;
    check(parse_prefix_cache_policy("geometric", p) && p == PrefixCachePolicy::Geometric,
          "parse geometric");
    check(parse_prefix_cache_policy("keep-all", p) && p == PrefixCachePolicy::KeepAll,
          "parse keep-all");
    check(parse_prefix_cache_policy("tip-only", p) && p == PrefixCachePolicy::TipOnly,
          "parse tip-only");
    check(!parse_prefix_cache_policy("lru", p), "reject unknown policy");
    check(std::string(prefix_cache_policy_name(PrefixCachePolicy::Geometric)) == "geometric",
          "name geometric");
    check(std::string(prefix_cache_policy_name(PrefixCachePolicy::KeepAll)) == "keep-all",
          "name keep-all");
    check(std::string(prefix_cache_policy_name(PrefixCachePolicy::TipOnly)) == "tip-only",
          "name tip-only");
}

void test_geometric_backoff_math() {
    constexpr uint32_t kInterval = 16384u;
    const uint32_t held_512k = policy_held_checkpoints(PrefixCachePolicy::Geometric, 524288u, kInterval);
    const uint32_t held_1m = policy_held_checkpoints(PrefixCachePolicy::Geometric, 1048576u, kInterval);
    const uint32_t held_2m = policy_held_checkpoints(PrefixCachePolicy::Geometric, 2097152u, kInterval);
    check(held_512k == 7u, "geometric held 512Ki == 7");
    check(held_1m == 8u, "geometric held 1Mi == 8");
    check(held_2m == 9u, "geometric held 2Mi == 9");
    check(held_512k < held_1m && held_1m < held_2m, "geometric held grows logarithmically");

    std::vector<uint32_t> full_history;
    std::vector<uint32_t> incremental;
    std::vector<uint32_t> tmp;
    bool monotonic_exact = true;
    bool bound_ok = true;
    for (uint32_t pos = kInterval; pos <= 2097152u; pos += kInterval) {
        full_history.push_back(pos);
        incremental.push_back(pos);
        select_geometric_backoff(incremental, kInterval, tmp);
        incremental.swap(tmp);
        std::vector<uint32_t> oneshot;
        select_geometric_backoff(full_history, kInterval, oneshot);
        if (incremental != oneshot) {
            monotonic_exact = false;
            break;
        }
        if (pos == 524288u || pos == 1048576u || pos == 2097152u) {
            for (uint32_t x = 0; x <= pos; x += 4096u) {
                const uint32_t d = pos - x;
                const auto it = std::upper_bound(incremental.begin(), incremental.end(), x);
                const uint32_t best = (it == incremental.begin()) ? 0u : *(it - 1);
                const uint32_t reprefill = x - best;
                const uint32_t limit = std::max(2u * d, 2u * kInterval);
                if (reprefill >= limit) {
                    bound_ok = false;
                    break;
                }
            }
        }
    }
    check(monotonic_exact, "geometric backoff incremental == oneshot (monotonicity)");
    check(bound_ok, "geometric backoff arbitrary d-token divergence reprefill < max(2d, 2*interval)");

    std::vector<uint32_t> keep_tip;
    select_retained_positions(PrefixCachePolicy::TipOnly, {16384u, 32768u, 49152u}, kInterval, keep_tip);
    check(keep_tip.size() == 1u && keep_tip[0] == 49152u, "tip-only selects tip only");
    check(policy_held_checkpoints(PrefixCachePolicy::TipOnly, 2097152u, kInterval) == 1u,
          "tip-only held == 1");

    std::vector<uint32_t> keep_all;
    select_retained_positions(PrefixCachePolicy::KeepAll, {16384u, 32768u, 49152u}, kInterval, keep_all);
    check(keep_all.size() == 3u, "keep-all selects all positions");
    check(policy_held_checkpoints(PrefixCachePolicy::KeepAll, 1048576u, kInterval) == 64u,
          "keep-all held 1Mi == 64");
}

void test_branch_and_tip_protection() {
    constexpr uint32_t kPage = 16u;
    constexpr uint32_t kInterval = 64u;
    SimCache sim = SimCache::create(kPage, 16u, PrefixCachePolicy::Geometric, kInterval, 32u);
    sim.bind_callback();
    DetachedSequenceSet seqs(kPage);

    std::vector<uint32_t> sys(128u);
    for (uint32_t i = 0; i < sys.size(); ++i) sys[i] = 1000u + i;
    check(sim.save(seqs, sys, 64u), "save root prefix 64");
    check(sim.save(seqs, sys, 128u), "save shared branch prefix 128");

    std::vector<uint32_t> branch_a = sys;
    branch_a.resize(2048u);
    for (uint32_t i = 128u; i < branch_a.size(); ++i) branch_a[i] = 100000u + i;

    std::vector<uint32_t> branch_b = sys;
    branch_b.resize(256u);
    for (uint32_t i = 128u; i < branch_b.size(); ++i) branch_b[i] = 200000u + i;

    check(sim.save(seqs, branch_a, 192u), "save branch_a 192");
    check(sim.save(seqs, branch_b, 256u), "save branch_b 256");

    for (uint32_t pos = 256u; pos <= 2048u; pos += kInterval) {
        check(sim.save(seqs, branch_a, pos), "grow branch_a");
    }

    const PrefixKVHit hit_sys128 = sim.lookup(sys, 128u);
    check(hit_sys128.hit() && hit_sys128.position == 128u,
          "shared branch point at 128 protected from geometric pruning");
    const PrefixKVHit hit_b = sim.lookup(branch_b, 256u);
    check(hit_b.hit() && hit_b.position == 256u,
          "sibling branch tip survives while branch_a grows");
    const PrefixKVHit hit_a = sim.lookup(branch_a, 2048u);
    check(hit_a.hit() && hit_a.position == 2048u,
          "branch_a latest tip survives");
    check(sim.store.stats().entries_pruned > 0u,
          "geometric pruning reclaimed intermediate checkpoints");

    SimCache fork = SimCache::create(kPage, 3u, PrefixCachePolicy::Geometric, kInterval, 32u);
    fork.bind_callback();
    std::vector<uint32_t> independent(192u, 900000u);
    check(fork.save(seqs, sys, 128u) && fork.save(seqs, branch_a, 192u) &&
          fork.save(seqs, independent, 192u) && fork.save(seqs, branch_b, 256u),
          "fork with full state slots");
    check(fork.lookup(sys, 128u).position == 128u, "protect newly formed common branch");

    SimCache tight = SimCache::create(kPage, 6u, PrefixCachePolicy::Geometric, kInterval, 32u);
    tight.bind_callback();
    std::vector<uint32_t> s0 = sys;
    std::vector<uint32_t> s1 = sys;
    std::vector<uint32_t> s2 = sys;
    s0.resize(1024u);
    s1.resize(256u);
    s2.resize(256u);
    for (uint32_t i = 128u; i < 1024u; ++i) s0[i] = 300000u + i;
    for (uint32_t i = 128u; i < 256u; ++i) {
        s1[i] = 400000u + i;
        s2[i] = 500000u + i;
    }
    check(tight.save(seqs, sys, 128u), "tight save shared 128");
    check(tight.save(seqs, s1, 256u), "tight save s1 tip");
    check(tight.save(seqs, s2, 256u), "tight save s2 tip");
    for (uint32_t pos = 192u; pos <= 1024u; pos += kInterval) {
        check(tight.save(seqs, s0, pos), "tight grow s0");
    }
    check(tight.lookup(sys, 128u).position == 128u,
          "tight global eviction protects shared branch");
    check(tight.lookup(s1, 256u).position == 256u,
          "tight global eviction protects s1 tip");
    check(tight.lookup(s2, 256u).position == 256u,
          "tight global eviction protects s2 tip");
    check(tight.lookup(s0, 1024u).position == 1024u,
          "tight global eviction protects s0 tip");
}

void test_prompt_end_survives_the_answer() {
    constexpr uint32_t kPage = 16u;
    constexpr uint32_t kInterval = 4096u;
    constexpr uint32_t kChunk = 8192u;
    constexpr uint32_t kAnswer = 304u;
    for (const uint32_t others : {0u, 20u}) {
        SimCache sim = SimCache::create(kPage, 16u, PrefixCachePolicy::Geometric, kInterval, 64u);
        sim.bind_callback();
        DetachedSequenceSet seqs(kPage);
        const auto turn = [&](const std::vector<uint32_t>& prompt, uint32_t from, uint32_t seed) {
            const uint32_t n = static_cast<uint32_t>(prompt.size());
            const uint32_t end = (n - 1u) / kPage * kPage;
            for (uint32_t p = from + kChunk; p < end; p += kChunk) (void)sim.save(seqs, prompt, p);
            (void)sim.save(seqs, prompt, end, true);
            std::vector<uint32_t> all = prompt;
            for (uint32_t i = 0; i < kAnswer; ++i) all.push_back(seed + i);
            (void)sim.save(seqs, all, (n + kAnswer - 1u) / kPage * kPage);
            return end;
        };
        for (uint32_t c = 0; c < others; ++c) {
            (void)turn(std::vector<uint32_t>(20000u + kPage * c, 7000000u + c), 0u, 1u);
        }
        std::vector<uint32_t> prompt(107908u);
        for (uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = 100u + i;
        uint32_t from = 0u;
        bool found = true;
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint32_t end = turn(prompt, from, 5000000u + 1000u * t);
            for (uint32_t i = 0; i < 160u; ++i) prompt.push_back(6000000u + 1000u * t + i);
            const uint32_t n = static_cast<uint32_t>(prompt.size());
            from = sim.lookup(prompt, n, n - 1u).position;
            found = found && from == end;
        }
        check(found, others == 0u ? "next turn without the reasoning resumes at the prompt end"
                                  : "prompt end survives with every checkpoint in use");
        check(sim.store.stats().entries <= 16u, "prompt ends stay within the capacity");
    }

    SimCache full = SimCache::create(kPage, 4u, PrefixCachePolicy::Geometric, kInterval, 64u);
    full.bind_callback();
    DetachedSequenceSet seqs(kPage);
    std::vector<uint32_t> target(16384u);
    for (uint32_t i = 0; i < target.size(); ++i) target[i] = 1000u + i;
    check(full.save(seqs, target, 16384u, true), "save prompt_end on full cache");
    for (uint32_t c = 0; c < 3u; ++c) {
        std::vector<uint32_t> other(1024u, 900000u + c);
        check(full.save(seqs, other, 1024u, false), "fill remaining capacity");
    }
    check(full.used_slots == 4u, "cache is at full capacity");
    check(full.save(seqs, target, 16384u, false),
          "same-position overwrite at full capacity preserves prompt_end");
    std::vector<uint32_t> with_answer = target;
    for (uint32_t i = 0; i < kAnswer; ++i) with_answer.push_back(800000u + i);
    check(full.save(seqs, with_answer, 16384u + 288u, false),
          "save longer answer after same-position overwrite");
    std::vector<uint32_t> next_turn = target;
    for (uint32_t i = 0; i < 64u; ++i) next_turn.push_back(700000u + i);
    const PrefixKVHit hit = full.lookup(next_turn, static_cast<uint32_t>(next_turn.size()),
                                        static_cast<uint32_t>(next_turn.size()) - 1u);
    check(hit.hit() && hit.position == 16384u,
          "prompt_end survives same-position full-capacity overwrite and subsequent answer");

    SimCache replace = SimCache::create(kPage, 4u, PrefixCachePolicy::Geometric, kInterval, 64u);
    replace.bind_callback();
    std::vector<uint32_t> chain(24576u);
    for (uint32_t i = 0; i < chain.size(); ++i) chain[i] = 2000u + i;
    check(replace.save(seqs, chain, 16384u, true), "save first prompt_end");
    check(replace.save(seqs, chain, 16384u + 160u, false), "save first answer");
    check(replace.save(seqs, chain, 16384u + 320u, true), "save newer prompt_end on same chain");
    check(replace.save(seqs, chain, 16384u + 480u, false), "save newer answer on same chain");
    const PrefixKVHit newer = replace.lookup(chain, 16384u + 336u, 16384u + 335u);
    check(newer.hit() && newer.position == 16384u + 320u,
          "newer prompt_end replaces older prompt_end protection on same chain");
}

struct SimSummary {
    uint64_t total_turns = 0;
    uint64_t tip_exact_hits = 0;
    uint64_t tip_evictions = 0;
    uint64_t sys_evictions = 0;
    uint64_t expected_reusable_tokens = 0;
    uint64_t restored_tokens = 0;
    uint64_t entries_evicted = 0;
    uint64_t entries_pruned = 0;
    uint32_t peak_entries = 0;
};

SimSummary run_4x1mi_simulation(PrefixCachePolicy policy, uint32_t capacity) {
    constexpr uint32_t kPage = 16u;
    constexpr uint32_t kSysLen = 4096u;
    constexpr uint32_t kInterval = 16384u;
    constexpr uint32_t kMaxSeq = 1048576u;
    constexpr uint32_t kTurnDelta = 65536u;
    constexpr uint32_t kSessions = 4u;

    SimCache sim = SimCache::create(kPage, capacity, policy, kInterval, 64u);
    sim.bind_callback();
    DetachedSequenceSet seqs(kPage);

    std::vector<std::vector<uint32_t>> transcripts(kSessions);
    for (uint32_t s = 0; s < kSessions; ++s) {
        transcripts[s].resize(kMaxSeq);
        for (uint32_t i = 0; i < kSysLen; ++i) {
            transcripts[s][i] = 10000u + i;
        }
        for (uint32_t i = kSysLen; i < kMaxSeq; ++i) {
            transcripts[s][i] = (s + 1u) * 2000000u + i;
        }
    }

    check(sim.save(seqs, transcripts[0], kSysLen), "4x1Mi save shared system prompt");
    std::vector<uint32_t> last_tip(kSessions, 0u);
    SimSummary out;

    const uint32_t rounds = kMaxSeq / kTurnDelta;
    for (uint32_t r = 0; r < rounds; ++r) {
        const uint32_t target_len = (r + 1u) * kTurnDelta;
        for (uint32_t s = 0; s < kSessions; ++s) {
            const uint32_t expected_pos = last_tip[s] > 0u ? last_tip[s] : kSysLen;
            const PrefixKVHit hit = sim.lookup(transcripts[s], target_len, target_len - 1u);
            ++out.total_turns;
            out.expected_reusable_tokens += expected_pos;
            out.restored_tokens += hit.hit() ? hit.position : 0u;
            if (last_tip[s] > 0u) {
                if (hit.hit() && hit.position == last_tip[s]) {
                    ++out.tip_exact_hits;
                } else {
                    ++out.tip_evictions;
                }
            }

            uint32_t start = hit.hit() ? hit.position : 0u;
            uint32_t next_save = ((start / kInterval) + 1u) * kInterval;
            for (uint32_t pos = next_save; pos <= target_len; pos += kInterval) {
                (void)sim.save(seqs, transcripts[s], pos);
                out.peak_entries = std::max(out.peak_entries, sim.store.stats().entries);
            }
            if (target_len % kInterval != 0u) {
                (void)sim.save(seqs, transcripts[s], target_len);
                out.peak_entries = std::max(out.peak_entries, sim.store.stats().entries);
            }
            last_tip[s] = target_len;

            const PrefixKVHit sys_hit = sim.lookup(transcripts[0], kSysLen);
            if (!sys_hit.hit() || sys_hit.position != kSysLen) {
                ++out.sys_evictions;
            }
        }
    }

    const auto st = sim.store.stats();
    out.entries_evicted = st.entries_evicted;
    out.entries_pruned = st.entries_pruned;
    return out;
}

void test_4x1mi_simulation() {
    CheckpointAutoRequest auto_req;
    auto_req.policy = PrefixCachePolicy::Geometric;
    auto_req.requested_checkpoints = 0u;
    auto_req.max_concurrent_requests = 4u;
    auto_req.max_seq_len = 1048576u;
    auto_req.save_interval = 16384u;
    auto_req.slot_bytes = 75ull * 1024ull * 1024ull;
    auto_req.available_host_ram_bytes = 112ull * 1024ull * 1024ull * 1024ull;
    const CheckpointAutoPlan plan = resolve_prefix_cache_checkpoints(auto_req);
    check(plan.checkpoints == 36u, "4x1Mi auto checkpoints == 36");

    const SimSummary legacy = run_4x1mi_simulation(PrefixCachePolicy::KeepAll, 16u);
    const SimSummary geom = run_4x1mi_simulation(PrefixCachePolicy::Geometric, plan.checkpoints);

    const double legacy_ratio =
        static_cast<double>(legacy.restored_tokens) / static_cast<double>(legacy.expected_reusable_tokens);
    const double geom_ratio =
        static_cast<double>(geom.restored_tokens) / static_cast<double>(geom.expected_reusable_tokens);
    std::printf(
        "SIM 4x1Mi legacy(keep-all,16): restored_ratio=%.4f tip_evictions=%llu sys_evictions=%llu "
        "evicted=%llu pruned=%llu peak=%u\n",
        legacy_ratio,
        static_cast<unsigned long long>(legacy.tip_evictions),
        static_cast<unsigned long long>(legacy.sys_evictions),
        static_cast<unsigned long long>(legacy.entries_evicted),
        static_cast<unsigned long long>(legacy.entries_pruned),
        legacy.peak_entries);
    std::printf(
        "SIM 4x1Mi new(geometric,auto=%u): restored_ratio=%.4f tip_evictions=%llu sys_evictions=%llu "
        "evicted=%llu pruned=%llu peak=%u\n",
        plan.checkpoints,
        geom_ratio,
        static_cast<unsigned long long>(geom.tip_evictions),
        static_cast<unsigned long long>(geom.sys_evictions),
        static_cast<unsigned long long>(geom.entries_evicted),
        static_cast<unsigned long long>(geom.entries_pruned),
        geom.peak_entries);

    check(legacy.tip_evictions > 0u && legacy_ratio < 0.50,
          "4x1Mi legacy keep-all(16) thrashes session tips");
    check(geom.tip_evictions == 0u,
          "4x1Mi geometric+auto never evicts any active session tip");
    check(geom.sys_evictions == 0u,
          "4x1Mi geometric+auto never evicts shared system prompt");
    check(geom.entries_evicted == 0u,
          "4x1Mi geometric+auto has zero capacity evictions");
    check(geom.entries_pruned > 0u,
          "4x1Mi geometric+auto prunes obsolete intermediate checkpoints");
    check(geom_ratio > 0.95,
          "4x1Mi geometric+auto keeps restored ratio > 95%");
}

void test_auto_sizing() {
    constexpr uint64_t kMiB = 1024ull * 1024ull;
    constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

    {
        CheckpointAutoRequest req;
        req.max_concurrent_requests = 1u;
        req.max_seq_len = 32768u;
        req.slot_bytes = 75ull * kMiB;
        req.available_host_ram_bytes = 112ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.checkpoints == kAutoCheckpointsMinTarget &&
                  p.bound == CheckpointAutoBound::MinTarget,
              "auto c=1 32Ki uses min target 16");
    }

    {
        check(kDefaultPrefixSaveInterval == 4096u, "default prefix save interval is 4096");
        CheckpointAutoRequest req;
        req.max_concurrent_requests = 4u;
        req.max_seq_len = 524288u;
        req.slot_bytes = 75ull * kMiB;
        req.available_host_ram_bytes = 112ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.held_per_seq == 9u && p.want == 40u &&
                  p.checkpoints == 40u && p.bound == CheckpointAutoBound::Want,
              "auto c=4 512Ki at default 4096 interval resolves to 40");
    }

    {
        CheckpointAutoRequest req;
        req.save_interval = 16384u;
        req.max_concurrent_requests = 4u;
        req.max_seq_len = 524288u;
        req.slot_bytes = 75ull * kMiB;
        req.available_host_ram_bytes = 112ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.held_per_seq == 7u && p.want == 32u &&
                  p.checkpoints == 32u && p.bound == CheckpointAutoBound::Want,
              "auto c=4 512Ki resolves to 32");
    }

    {
        CheckpointAutoRequest req;
        req.save_interval = 16384u;
        req.max_concurrent_requests = 4u;
        req.max_seq_len = 1048576u;
        req.slot_bytes = 75ull * kMiB;
        req.available_host_ram_bytes = 112ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.held_per_seq == 8u && p.want == 36u &&
                  p.checkpoints == 36u && p.bound == CheckpointAutoBound::Want,
              "auto c=4 1Mi resolves to 36");
    }

    {
        CheckpointAutoRequest req;
        req.save_interval = 16384u;
        req.max_concurrent_requests = 16u;
        req.max_seq_len = 1048576u;
        req.slot_bytes = 75ull * kMiB;
        req.available_host_ram_bytes = 112ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.want == 144u && p.checkpoints == 144u &&
                  p.bound == CheckpointAutoBound::Want,
              "auto c=16 1Mi resolves to 144 on 112GiB host");
    }

    {
        CheckpointAutoRequest req;
        req.max_concurrent_requests = 16u;
        req.max_seq_len = 2097152u;
        req.slot_bytes = 150ull * kMiB;
        req.available_host_ram_bytes = 256ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.bound == CheckpointAutoBound::HostCap &&
                  p.host_bytes <= kAutoHostRamCapBytes && p.checkpoints == 109u,
              "auto caps at 16 GiB absolute limit on 256 GiB host");
    }

    {
        CheckpointAutoRequest req;
        req.max_concurrent_requests = 16u;
        req.max_seq_len = 1048576u;
        req.slot_bytes = 128ull * kMiB;
        req.available_host_ram_bytes = 32ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.bound == CheckpointAutoBound::HostShare &&
                  p.checkpoints == 32u && p.host_bytes == 4ull * kGiB,
              "auto low RAM 32 GiB caps at 12.5% (4 GiB / 32 slots)");
    }

    {
        CheckpointAutoRequest req;
        req.max_concurrent_requests = 4u;
        req.max_seq_len = 1048576u;
        req.slot_bytes = 200ull * kMiB;
        req.available_host_ram_bytes = 16ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.bound == CheckpointAutoBound::HostShare &&
                  p.checkpoints == 10u && p.host_bytes <= 2ull * kGiB,
              "auto low RAM 16 GiB shrinks safely below 16 to 10");
    }

    {
        CheckpointAutoRequest req;
        req.max_concurrent_requests = 4u;
        req.max_seq_len = 1048576u;
        req.slot_bytes = 300ull * kMiB;
        req.available_host_ram_bytes = 16ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.bound == CheckpointAutoBound::Floor &&
                  p.checkpoints == kAutoCheckpointsFloor,
              "auto low RAM 16 GiB respects floor 8 when room permits");
    }

    {
        CheckpointAutoRequest req;
        req.max_concurrent_requests = 4u;
        req.max_seq_len = 1048576u;
        req.slot_bytes = 512ull * kMiB;
        req.available_host_ram_bytes = 4ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(p.is_auto && p.bound == CheckpointAutoBound::HostRoom &&
                  p.checkpoints == 2u && p.host_bytes == 1ull * kGiB,
              "auto extreme low RAM 4 GiB shrinks below floor to prevent OOM");
    }

    {
        CheckpointAutoRequest req;
        req.requested_checkpoints = 24u;
        req.max_concurrent_requests = 4u;
        req.max_seq_len = 1048576u;
        req.slot_bytes = 128ull * kMiB;
        req.available_host_ram_bytes = 16ull * kGiB;
        const CheckpointAutoPlan p = resolve_prefix_cache_checkpoints(req);
        check(!p.is_auto && p.checkpoints == 24u && p.bound == CheckpointAutoBound::Explicit,
              "explicit checkpoints count stays exact");
    }

    const auto avail = parse_proc_meminfo_available_bytes(
        "MemTotal:       32768000 kB\nMemFree:         1000000 kB\nMemAvailable:   24576000 kB\n");
    check(avail.has_value() && *avail == 24576000ull * 1024ull, "meminfo MemAvailable parse");
    const auto fallback = parse_proc_meminfo_available_bytes("MemTotal:       16384000 kB\n");
    check(fallback.has_value() && *fallback == (16384000ull * 1024ull / 4ull) * 3ull,
          "meminfo MemTotal fallback parse");
    check(!parse_proc_meminfo_available_bytes("Other: 123 kB\n").has_value(),
          "meminfo missing returns nullopt");
}

}

int main() {
    test_policy_parsing();
    test_geometric_backoff_math();
    test_branch_and_tip_protection();
    test_prompt_end_survives_the_answer();
    test_4x1mi_simulation();
    test_auto_sizing();
    CheckpointAutoRequest boundary;
    boundary.max_seq_len = UINT32_MAX;
    boundary.save_interval = 1u;
    boundary.max_concurrent_requests = UINT32_MAX;
    const auto full = resolve_prefix_cache_checkpoints(boundary);
    check(full.held_per_seq == 33u && full.checkpoints == 65535u && full.host_bytes == 0u,
          "full token range and stateless checkpoints");
    boundary.save_interval = 0u;
    boundary.max_seq_len = 0u;
    check(resolve_prefix_cache_checkpoints(boundary).held_per_seq == 1u, "empty context");
    std::vector<uint32_t> keep;
    select_geometric_backoff({UINT32_MAX}, UINT32_MAX, keep);
    check(keep == std::vector<uint32_t>{UINT32_MAX}, "single checkpoint at maximum position");
    boundary.slot_bytes = 3ull << 30;
    boundary.available_host_ram_bytes = 256ull << 30;
    check(resolve_prefix_cache_checkpoints(boundary).checkpoints == 5u, "absolute cap before floor");
    boundary.slot_bytes = 17ull << 30;
    check(resolve_prefix_cache_checkpoints(boundary).checkpoints == 0u, "oversized slot");
    boundary.slot_bytes = 1ull << 30;
    boundary.available_host_ram_bytes = 1024u;
    check(resolve_prefix_cache_checkpoints(boundary).checkpoints == 0u, "no room for first slot");
    check(parse_proc_meminfo_available_bytes("MemAvailable: 0 kB\nMemTotal: 100 kB") == 0u,
          "zero available memory takes precedence over total");
    std::printf("passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
