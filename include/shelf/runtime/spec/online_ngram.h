#pragma once

#include <shelf/runtime/dflash2/dflash2_tree.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::runtime {

struct OnlineNgramConfig {
    bool enabled = false;
    uint32_t num_drafts = 0u;
    uint32_t min_match = 0u;
    uint32_t max_match = 32u;
    uint32_t cooldown_threshold = 2u;
    uint32_t cooldown_rounds = 16u;
    bool stats = false;
};

struct OnlineNgramStats {
    uint64_t rounds = 0u;
    uint64_t hits = 0u;
    uint64_t accepted_drafts = 0u;
    uint64_t proposed_drafts = 0u;
    uint64_t dflash_skipped = 0u;
    uint64_t shared_hits = 0u;
    uint64_t first_shared_hits = 0u;
    uint64_t tree_rounds = 0u;
    uint64_t cooldown_skips = 0u;
    uint64_t hybrid_tails = 0u;
    uint64_t resumed = 0u;
    double cpu_us_total = 0.0;

    double mean_accepted() const noexcept {
        return hits == 0u ? 0.0
                          : static_cast<double>(accepted_drafts) / static_cast<double>(hits);
    }

    double cpu_us_per_round() const noexcept {
        return rounds == 0u ? 0.0 : cpu_us_total / static_cast<double>(rounds);
    }

    OnlineNgramStats& operator+=(const OnlineNgramStats& other) noexcept {
        rounds += other.rounds;
        hits += other.hits;
        accepted_drafts += other.accepted_drafts;
        proposed_drafts += other.proposed_drafts;
        dflash_skipped += other.dflash_skipped;
        shared_hits += other.shared_hits;
        first_shared_hits += other.first_shared_hits;
        tree_rounds += other.tree_rounds;
        cooldown_skips += other.cooldown_skips;
        hybrid_tails += other.hybrid_tails;
        resumed += other.resumed;
        cpu_us_total += other.cpu_us_total;
        return *this;
    }
};

struct OnlineNgramProposal {
    static constexpr uint32_t kMaxDraftTokens = 64u;

    bool hit = false;
    uint32_t match_len = 0u;
    uint32_t way_matches = 0u;
    uint32_t valid_drafts = 0u;
    uint32_t count = 0u;
    std::array<int32_t, kMaxDraftTokens> tokens{};
    uint64_t source = UINT64_MAX;
};

struct OnlineNgramHybridPrep {
    OnlineNgramProposal direct{};
    bool skip_drafter = false;
    bool cooling = false;
    bool bucket_single = false;
    uint32_t page_tail = 0u;

    uint32_t copy_width(uint32_t count, uint32_t base) const noexcept {
        if (!bucket_single || count <= base || count == page_tail) return count;
        if (count >= 31u) return std::max(base, 31u);
        if (count >= 15u) return std::max(base, 15u);
        if (count >= 7u) return std::max(base, 7u);
        if (count >= 3u) return std::max(base, 3u);
        return base;
    }
};

inline constexpr uint32_t kNgramDecodeOnlyBatchSize = 8u;

uint32_t standalone_ngram_max_rows(uint32_t requests, uint32_t drafts) noexcept;

class SharedNgramCache {
public:
    static constexpr uint32_t kPrefix = 8u;
    static constexpr uint32_t kSuffix = 15u;
    using Prefix = std::array<int32_t, kPrefix>;
    using Suffix = std::array<int32_t, kSuffix>;

    SharedNgramCache();
    void insert(uint64_t owner, const Prefix& prefix, const Suffix& suffix) noexcept;
    const Suffix* find(uint64_t owner, const Prefix& prefix) const noexcept;

private:
    struct Entry {
        uint64_t owner = UINT64_MAX;
        Prefix prefix{};
        Suffix suffix{};
    };
    static uint32_t index(const Prefix& prefix) noexcept;
    std::vector<Entry> entries_;
};

class OnlineNgramMatcher {
public:
    static constexpr uint32_t kWindowCapacity = 131072u;
    static constexpr uint32_t kWindowMask = kWindowCapacity - 1u;
    static constexpr uint32_t kBucketCount = 16384u;
    static constexpr uint32_t kBucketMask = kBucketCount - 1u;
    static constexpr uint32_t kBucketWays = 4u;

    OnlineNgramMatcher() = default;
    explicit OnlineNgramMatcher(const OnlineNgramConfig& config);

    void bind_shared_cache(SharedNgramCache* cache, uint64_t owner) noexcept {
        shared_ = cache;
        owner_ = owner;
    }
    DFlash2Tree build_tree(int32_t anchor, uint32_t position, uint32_t budget,
                           const OnlineNgramProposal& chain);
    void configure(const OnlineNgramConfig& config);
    void reset() noexcept;

    void ingest(int32_t token_id);
    void ingest_span(std::span<const int32_t> tokens);
    void ingest_prompt_prefix(std::span<const int32_t> prefix, std::size_t budget = SIZE_MAX) {
        if (total_tokens_ >= prefix.size()) return;
        const auto remaining = prefix.subspan(static_cast<std::size_t>(total_tokens_));
        ingest_span(remaining.first(std::min(remaining.size(), budget)));
    }
    void ingest_timed(int32_t token_id);
    void ingest_span_timed(std::span<const int32_t> tokens);

    OnlineNgramProposal propose(uint32_t num_drafts, bool stochastic = false);

    OnlineNgramProposal propose_standalone(uint32_t limit, bool stochastic = false);
    OnlineNgramProposal propose_hybrid(uint32_t limit, uint32_t dflash_k, double dflash_rate,
                                       uint32_t batch_size, bool stochastic);
    OnlineNgramHybridPrep prepare_hybrid_copy(uint32_t width, uint32_t neural_k, bool stochastic);
    OnlineNgramHybridPrep prepare_single_mtp_copy(uint32_t width, uint32_t neural_k, bool stochastic,
                                               uint32_t page_tail = 0u);
    uint32_t extend_draft_from(const OnlineNgramHybridPrep& prep, std::span<int32_t> window,
                               uint32_t drafts, bool stochastic);
    uint32_t extend_draft(std::span<int32_t> window, uint32_t drafts, bool stochastic);
    void record_outcome(uint32_t accepted_drafts) noexcept;
    void trim_hybrid_copy(OnlineNgramHybridPrep& prep, uint32_t count) noexcept {
        stats_.proposed_drafts -= prep.direct.count - count;
        prep.direct.count = count;
    }
    void note_drafter_skipped() noexcept { ++stats_.dflash_skipped; }

    const OnlineNgramConfig& config() const noexcept { return config_; }
    const OnlineNgramStats& stats() const noexcept { return stats_; }
    uint64_t total_tokens() const noexcept { return total_tokens_; }
    uint64_t history_generation() const noexcept { return history_generation_; }
    int32_t token_at(uint64_t pos) const noexcept {
        if (!initialized_ || pos >= total_tokens_ || (total_tokens_ - pos) > kWindowCapacity) {
            return -1;
        }
        return ring_[pos & kWindowMask];
    }
    uint32_t cooldown_remaining() const noexcept { return cooldown_remaining_; }
    void advance_cooldown(uint32_t rounds) noexcept {
        const uint32_t elapsed = std::min(rounds, cooldown_remaining_);
        cooldown_remaining_ -= elapsed;
        stats_.cooldown_skips += elapsed;
    }
    bool peek_batch_copy_ready(uint32_t drafts) const noexcept;
    bool peek_long_copy_ready(uint32_t min_match, uint32_t min_avail) const noexcept;

    static uint32_t bucket_index_2(int32_t a, int32_t b) noexcept;
    static uint32_t bucket_index_4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept;

private:
    void ensure_storage();
    void push_token_unlocked(int32_t token_id) noexcept;
    uint32_t effective_min_match(bool stochastic) const noexcept;
    uint32_t match_backward_len(uint64_t end_pos, uint64_t cand_pos, uint64_t oldest_valid,
                                uint32_t max_len) const noexcept;

    OnlineNgramConfig config_{};
    OnlineNgramStats stats_{};
    std::vector<int32_t> ring_{};
    std::vector<uint32_t> buckets2_{};
    std::vector<uint32_t> buckets4_{};
    uint64_t cursor_source_ = 0u;
    uint64_t cursor_limit_ = 0u;
    uint64_t cursor_context_ = 0u;
    static uint64_t next_history_generation() noexcept;
    uint64_t history_generation_ = next_history_generation();
    uint64_t total_tokens_ = 0u;
    uint32_t consecutive_zero_accepts_ = 0u;
    uint32_t cooldown_remaining_ = 0u;
    uint32_t last_accepted_ = UINT32_MAX;
    void hold(const OnlineNgramProposal& proposal) noexcept;
    OnlineNgramProposal held_{};
    uint32_t held_matched_ = 0u;
    std::array<double, 2> shadow_rates_{-1.0, -1.0};
    SharedNgramCache* shared_ = nullptr;
    uint64_t owner_ = 0u;
    std::array<uint64_t, 2u * kBucketWays> positions_{};
    std::array<uint32_t, 2u * kBucketWays> lengths_{};
    uint32_t matches_ = 0u;
    bool initialized_ = false;
};

}
