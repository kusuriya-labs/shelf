#include <shelf/runtime/spec/online_ngram.h>

#include <shelf/runtime/dflash2/dflash2_tree_budget.h>
#include <shelf/kernels/optimized/linear/config.h>

#include <algorithm>
#include <atomic>
#include <chrono>

namespace shelf::runtime {
namespace {

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31u);
}

void push_bucket_entry(uint32_t* bucket, uint32_t pos_plus_one) noexcept {
    bucket[3] = bucket[2];
    bucket[2] = bucket[1];
    bucket[1] = bucket[0];
    bucket[0] = pos_plus_one;
}

}

SharedNgramCache::SharedNgramCache() : entries_(1u << 18u) {}

uint32_t SharedNgramCache::index(const Prefix& prefix) noexcept {
    uint64_t hash = 0u;
    for (int32_t token : prefix) hash = hash * 1099511628211ull + static_cast<uint32_t>(token);
    return static_cast<uint32_t>(splitmix64(hash)) & ((1u << 18u) - 1u);
}

void SharedNgramCache::insert(uint64_t owner, const Prefix& prefix, const Suffix& suffix) noexcept {
    entries_[index(prefix)] = {owner, prefix, suffix};
}

const SharedNgramCache::Suffix* SharedNgramCache::find(uint64_t owner, const Prefix& prefix) const noexcept {
    const auto& entry = entries_[index(prefix)];
    return entry.owner != UINT64_MAX && entry.owner != owner && entry.prefix == prefix
        ? &entry.suffix : nullptr;
}

uint32_t standalone_ngram_max_rows(uint32_t requests, uint32_t drafts) noexcept {
    const uint64_t width = static_cast<uint64_t>(drafts) + 1u;
    const uint64_t rows = requests >= kNgramDecodeOnlyBatchSize
        ? std::max<uint64_t>(requests, width) : requests * width;
    return static_cast<uint32_t>(std::min<uint64_t>(kernel::kBf16GemmExactRowsKernelMax, rows));
}

OnlineNgramMatcher::OnlineNgramMatcher(const OnlineNgramConfig& config) : config_(config) {
    ensure_storage();
}

void OnlineNgramMatcher::configure(const OnlineNgramConfig& config) {
    config_ = config;
    ensure_storage();
}

void OnlineNgramMatcher::ensure_storage() {
    if (initialized_) return;
    ring_.assign(kWindowCapacity, 0);
    buckets2_.assign(static_cast<std::size_t>(kBucketCount) * kBucketWays, 0u);
    buckets4_.assign(static_cast<std::size_t>(kBucketCount) * kBucketWays, 0u);
    initialized_ = true;
}

uint64_t OnlineNgramMatcher::next_history_generation() noexcept {
    static std::atomic<uint64_t> generation{0u};
    return generation.fetch_add(1u, std::memory_order_relaxed);
}

void OnlineNgramMatcher::reset() noexcept {
    history_generation_ = next_history_generation();
    if (initialized_) {
        std::fill(buckets2_.begin(), buckets2_.end(), 0u);
        std::fill(buckets4_.begin(), buckets4_.end(), 0u);
    }
    matches_ = 0u;
    cursor_source_ = 0u;
    cursor_limit_ = 0u;
    cursor_context_ = 0u;
    total_tokens_ = 0u;
    consecutive_zero_accepts_ = 0u;
    cooldown_remaining_ = 0u;
    last_accepted_ = UINT32_MAX;
    held_ = {};
    held_matched_ = 0u;
    shadow_rates_.fill(-1.0);
    stats_ = {};
}

uint32_t OnlineNgramMatcher::bucket_index_2(int32_t a, int32_t b) noexcept {
    const uint64_t packed =
        (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32u) |
        static_cast<uint64_t>(static_cast<uint32_t>(b));
    return static_cast<uint32_t>(splitmix64(packed) & kBucketMask);
}

uint32_t OnlineNgramMatcher::bucket_index_4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    const uint64_t h0 = splitmix64(
        (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32u) |
        static_cast<uint64_t>(static_cast<uint32_t>(b)));
    const uint64_t h1 = splitmix64(
        (static_cast<uint64_t>(static_cast<uint32_t>(c)) << 32u) |
        static_cast<uint64_t>(static_cast<uint32_t>(d)));
    return static_cast<uint32_t>(splitmix64(h0 ^ (h1 + 0x9e3779b97f4a7c15ULL)) & kBucketMask);
}

void OnlineNgramMatcher::push_token_unlocked(int32_t token_id) noexcept {
    if (held_.hit) {
        const bool correct = held_.tokens[held_matched_] == token_id;
        if (correct && ++held_matched_ >= std::min(2u, held_.count)) cooldown_remaining_ = 0u;
        if (!correct || held_matched_ == held_.count) {
            auto& rate = shadow_rates_[held_.match_len >= 8u];
            const double observed = static_cast<double>(held_matched_) / held_.count;
            rate = rate < 0.0 ? observed : rate + 0.25 * (observed - rate);
            held_.hit = false;
        }
    }
    const uint64_t pos = total_tokens_;
    if (cursor_source_ < cursor_limit_ && pos == cursor_context_ &&
        pos - cursor_source_ < kWindowCapacity && ring_[cursor_source_ & kWindowMask] == token_id) {
        ++cursor_source_;
        ++cursor_context_;
    }
    ring_[pos & kWindowMask] = token_id;
    total_tokens_ = pos + 1u;
    constexpr auto span = SharedNgramCache::kPrefix + SharedNgramCache::kSuffix;
    if (shared_ && total_tokens_ >= span) {
        SharedNgramCache::Prefix prefix;
        SharedNgramCache::Suffix suffix;
        const uint64_t begin = total_tokens_ - span;
        for (uint32_t i = 0; i < prefix.size(); ++i) prefix[i] = ring_[(begin + i) & kWindowMask];
        for (uint32_t i = 0; i < suffix.size(); ++i)
            suffix[i] = ring_[(begin + prefix.size() + i) & kWindowMask];
        shared_->insert(owner_, prefix, suffix);
    }

    const uint32_t encoded_pos = static_cast<uint32_t>(pos + 1u);
    if (pos >= 1u) {
        const int32_t t0 = ring_[(pos - 1u) & kWindowMask];
        const uint32_t idx2 = bucket_index_2(t0, token_id);
        push_bucket_entry(&buckets2_[static_cast<std::size_t>(idx2) * kBucketWays], encoded_pos);
    }
    if (pos >= 3u) {
        const int32_t t0 = ring_[(pos - 3u) & kWindowMask];
        const int32_t t1 = ring_[(pos - 2u) & kWindowMask];
        const int32_t t2 = ring_[(pos - 1u) & kWindowMask];
        const uint32_t idx4 = bucket_index_4(t0, t1, t2, token_id);
        push_bucket_entry(&buckets4_[static_cast<std::size_t>(idx4) * kBucketWays], encoded_pos);
    }
}

void OnlineNgramMatcher::ingest(int32_t token_id) {
    ensure_storage();
    push_token_unlocked(token_id);
}

void OnlineNgramMatcher::ingest_span(std::span<const int32_t> tokens) {
    if (tokens.empty()) return;
    ensure_storage();
    for (const int32_t tok : tokens) {
        push_token_unlocked(tok);
    }
}

void OnlineNgramMatcher::ingest_timed(int32_t token_id) {
    const auto t0 = std::chrono::steady_clock::now();
    ingest(token_id);
    const auto t1 = std::chrono::steady_clock::now();
    stats_.cpu_us_total += std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void OnlineNgramMatcher::ingest_span_timed(std::span<const int32_t> tokens) {
    if (tokens.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    ingest_span(tokens);
    const auto t1 = std::chrono::steady_clock::now();
    stats_.cpu_us_total += std::chrono::duration<double, std::micro>(t1 - t0).count();
}

uint32_t OnlineNgramMatcher::effective_min_match(bool stochastic) const noexcept {
    if (config_.min_match != 0u) return std::max(2u, config_.min_match);
    return stochastic ? 6u : 4u;
}

uint32_t OnlineNgramMatcher::match_backward_len(uint64_t end_pos, uint64_t cand_pos,
                                                uint64_t oldest_valid,
                                                uint32_t max_len) const noexcept {
    const uint64_t avail_back = cand_pos - oldest_valid + 1u;
    const uint32_t limit = static_cast<uint32_t>(std::min<uint64_t>(max_len, avail_back));
    uint32_t len = 0u;
    while (len < limit) {
        if (ring_[(end_pos - len) & kWindowMask] != ring_[(cand_pos - len) & kWindowMask]) {
            break;
        }
        ++len;
    }
    return len;
}

bool OnlineNgramMatcher::peek_batch_copy_ready(uint32_t drafts) const noexcept {
    const uint32_t required = std::max(8u, effective_min_match(false));
    if (drafts == 0u || drafts > (config_.num_drafts ? std::min(15u, config_.num_drafts) : 15u) ||
        std::max(config_.max_match, effective_min_match(false)) < required) return false;
    return peek_long_copy_ready(required, drafts);
}

bool OnlineNgramMatcher::peek_long_copy_ready(uint32_t min_match,
                                              uint32_t min_avail) const noexcept {
    if (!config_.enabled || !initialized_ || cooldown_remaining_ != 0u || min_avail == 0u) {
        return false;
    }
    const uint32_t req_match = std::max<uint32_t>(4u, min_match);
    if (ring_.size() < kWindowCapacity ||
        buckets4_.size() < static_cast<std::size_t>(kBucketCount) * kBucketWays) {
        return false;
    }
    if (shared_ && req_match <= SharedNgramCache::kPrefix &&
        min_avail <= SharedNgramCache::kSuffix && total_tokens_ >= SharedNgramCache::kPrefix &&
        total_tokens_ > effective_min_match(false) && config_.max_match >= SharedNgramCache::kPrefix) {
        SharedNgramCache::Prefix prefix;
        for (uint32_t i = 0u; i < prefix.size(); ++i) {
            prefix[i] = ring_[(total_tokens_ - prefix.size() + i) & kWindowMask];
        }
        if (shared_->find(owner_, prefix)) return true;
    }
    if (total_tokens_ < static_cast<uint64_t>(req_match) + 1u) return false;
    const uint64_t end_pos = total_tokens_ - 1u;
    const uint64_t oldest_valid =
        total_tokens_ > kWindowCapacity ? (total_tokens_ - kWindowCapacity) : 0u;
    const uint32_t max_match = std::max(req_match, config_.max_match);
    if (cursor_limit_ != 0u && cursor_context_ == total_tokens_ &&
        cursor_source_ > oldest_valid && cursor_source_ < cursor_limit_ &&
        cursor_limit_ - cursor_source_ >= min_avail &&
        match_backward_len(end_pos, cursor_source_ - 1u, oldest_valid, max_match) >= req_match) {
        return true;
    }
    if (end_pos < 3u) return false;
    const uint32_t idx4 = bucket_index_4(
        ring_[(end_pos - 3u) & kWindowMask], ring_[(end_pos - 2u) & kWindowMask],
        ring_[(end_pos - 1u) & kWindowMask], ring_[end_pos & kWindowMask]);
    const uint32_t* bucket = &buckets4_[static_cast<std::size_t>(idx4) * kBucketWays];
    for (uint32_t w = 0u; w < kBucketWays; ++w) {
        const uint32_t encoded = bucket[w];
        if (encoded == 0u) break;
        const uint64_t cand_pos = static_cast<uint64_t>(encoded) - 1u;
        if (cand_pos >= end_pos || cand_pos < oldest_valid) continue;
        if (end_pos - cand_pos < min_avail) continue;
        if (match_backward_len(end_pos, cand_pos, oldest_valid, max_match) >= req_match) {
            return true;
        }
    }
    return false;
}

OnlineNgramProposal OnlineNgramMatcher::propose(uint32_t num_drafts, bool stochastic) {
    matches_ = 0u;
    OnlineNgramProposal out{};
    if (!config_.enabled || num_drafts == 0u ||
        num_drafts > OnlineNgramProposal::kMaxDraftTokens) {
        return out;
    }

    const auto start_tp = std::chrono::steady_clock::now();
    ++stats_.rounds;

    const bool cooling = cooldown_remaining_ != 0u;
    advance_cooldown(1u);

    ensure_storage();
    const uint32_t min_match = effective_min_match(stochastic);
    const uint32_t max_match = std::max(min_match, config_.max_match);
    if (total_tokens_ < static_cast<uint64_t>(min_match) + 1u) {
        const auto end_tp = std::chrono::steady_clock::now();
        stats_.cpu_us_total += std::chrono::duration<double, std::micro>(end_tp - start_tp).count();
        return out;
    }

    const uint64_t end_pos = total_tokens_ - 1u;
    const uint64_t oldest_valid =
        total_tokens_ > kWindowCapacity ? (total_tokens_ - kWindowCapacity) : 0u;

    uint32_t best_len = 0u;
    uint64_t best_cand = 0u;
    auto& positions = positions_;
    auto& matches = matches_;

    auto eval_bucket = [&](const uint32_t* bucket) {
        for (uint32_t w = 0u; w < kBucketWays; ++w) {
            const uint32_t encoded = bucket[w];
            if (encoded == 0u) break;
            const uint64_t cand_pos = static_cast<uint64_t>(encoded) - 1u;
            if (cand_pos >= end_pos || cand_pos < oldest_valid) continue;
            if (std::find(positions.begin(), positions.begin() + matches, cand_pos) !=
                positions.begin() + matches) continue;
            const uint32_t mlen = match_backward_len(end_pos, cand_pos, oldest_valid, max_match);
            if (mlen >= min_match) {
                lengths_[matches] = mlen;
                positions[matches++] = cand_pos;
                if (mlen > best_len || (mlen == best_len && cand_pos > best_cand)) {
                    best_len = mlen;
                    best_cand = cand_pos;
                }
            }
        }
    };

    if (end_pos >= 3u) {
        const uint32_t idx4 = bucket_index_4(
            ring_[(end_pos - 3u) & kWindowMask], ring_[(end_pos - 2u) & kWindowMask],
            ring_[(end_pos - 1u) & kWindowMask], ring_[end_pos & kWindowMask]);
        eval_bucket(&buckets4_[static_cast<std::size_t>(idx4) * kBucketWays]);
    }
    if (end_pos >= 1u) {
        const uint32_t idx2 = bucket_index_2(
            ring_[(end_pos - 1u) & kWindowMask], ring_[end_pos & kWindowMask]);
        eval_bucket(&buckets2_[static_cast<std::size_t>(idx2) * kBucketWays]);
    }

    if (best_len >= min_match) {
        const uint64_t avail = end_pos - best_cand;
        const uint32_t valid = static_cast<uint32_t>(std::min<uint64_t>(num_drafts, avail));
        if (valid > 0u) {
            out.hit = true;
            out.source = best_cand + 1u;
            out.match_len = best_len;
            for (uint32_t i = 0u; i < matches; ++i) {
                if (ring_[(positions[i] + 1u) & kWindowMask] ==
                    ring_[(best_cand + 1u) & kWindowMask]) ++out.way_matches;
            }
            out.valid_drafts = valid;
            out.count = num_drafts;
            for (uint32_t j = 0u; j < valid; ++j) {
                out.tokens[j] = ring_[(best_cand + 1u + j) & kWindowMask];
            }
            for (uint32_t j = valid; j < num_drafts; ++j) {
                out.tokens[j] = out.tokens[j - valid];
            }
        }
    } else if (shared_ && total_tokens_ >= SharedNgramCache::kPrefix &&
               min_match <= SharedNgramCache::kPrefix && max_match >= SharedNgramCache::kPrefix) {
        SharedNgramCache::Prefix prefix;
        for (uint32_t i = 0; i < prefix.size(); ++i)
            prefix[i] = ring_[(total_tokens_ - prefix.size() + i) & kWindowMask];
        if (const auto* suffix = shared_->find(owner_, prefix)) {
            out.hit = true;
            out.match_len = prefix.size();
            out.way_matches = 1u;
            out.count = std::min(num_drafts, SharedNgramCache::kSuffix);
            out.valid_drafts = out.count;
            std::copy_n(suffix->begin(), out.count, out.tokens.begin());
            if (!cooling) {
                ++stats_.shared_hits;
                if (stats_.rounds == 1u) ++stats_.first_shared_hits;
            }
        }
    }
    if (out.hit) {
        if (cooling) {
            hold(out);
            out.hit = false;
        } else {
            ++stats_.hits;
            stats_.proposed_drafts += out.count;
        }
    }

    const auto end_tp = std::chrono::steady_clock::now();
    stats_.cpu_us_total += std::chrono::duration<double, std::micro>(end_tp - start_tp).count();
    return out;
}

void OnlineNgramMatcher::hold(const OnlineNgramProposal& proposal) noexcept {
    if (!held_.hit) {
        held_ = proposal;
        held_matched_ = 0u;
    }
}

OnlineNgramProposal OnlineNgramMatcher::propose_standalone(uint32_t limit, bool stochastic) {
    auto proposal = propose(limit, stochastic);
    if (!proposal.hit) return proposal;
    limit = proposal.count;
    if (config_.min_match == 0u && proposal.match_len == 4u && proposal.way_matches == 1u &&
        stats_.accepted_drafts == 0u && shadow_rates_[0] <= 0.0) {
        hold(proposal);
        --stats_.hits;
        stats_.proposed_drafts -= limit;
        return {};
    }
    const bool medium = proposal.match_len >= 6u || proposal.way_matches > 1u;
    // 直前ラウンドが短一致の上限 3 を超えて受理した（または履歴がない）なら、反復区間とみて短一致も伸ばす。
    const bool repeating = last_accepted_ > 3u;
    const uint32_t available = std::min(limit, medium || repeating ? 15u : 3u);
    proposal.count = available >= 15u ? 15u : (available >= 7u ? 7u : std::min(available, 3u));
    proposal.valid_drafts = std::min(proposal.valid_drafts, proposal.count);
    stats_.proposed_drafts -= limit - proposal.count;
    return proposal;
}

OnlineNgramProposal OnlineNgramMatcher::propose_hybrid(uint32_t limit, uint32_t dflash_k,
                                                       double dflash_rate, uint32_t batch_size,
                                                       bool stochastic) {
    auto proposal = propose(limit, stochastic);
    if (!proposal.hit || dflash_k == 0u) return proposal;
    limit = proposal.count;
    const bool strong = proposal.match_len >= 12u;
    const uint32_t count = strong ? limit : std::min(limit, dflash_k);
    const double prior = std::min(0.98, 0.32 + 0.04 * proposal.match_len +
                                        0.07 * (proposal.way_matches - 1u));
    const double shadow = shadow_rates_[proposal.match_len >= 8u];
    const double rate = shadow < 0.0 ? prior : 0.75 * prior + 0.25 * shadow;
    const double expected = rate * count;
    const double verify_share = batch_size >= 4u ? 0.66 : (stochastic ? 0.73 : 44.0 / 54.0);
    if (1.0 + expected < verify_share * (1.0 + std::min(dflash_k, limit) * dflash_rate)) {
        hold(proposal);
        --stats_.hits;
        stats_.proposed_drafts -= limit;
        return {};
    }
    stats_.proposed_drafts -= limit - count;
    proposal.count = count;
    proposal.valid_drafts = std::min(proposal.valid_drafts, count);
    return proposal;
}

OnlineNgramHybridPrep OnlineNgramMatcher::prepare_hybrid_copy(uint32_t width, uint32_t neural_k,
                                                              bool stochastic) {
    OnlineNgramHybridPrep prep{};
    const uint32_t cap = config_.num_drafts ? std::min(31u, config_.num_drafts) : 31u;
    width = std::min(width, cap);
    if (!config_.enabled || width == 0u || neural_k == 0u || neural_k > width) return prep;
    prep.cooling = cooldown_remaining_ != 0u;
    prep.direct = propose(width, stochastic);
    if (prep.cooling || !prep.direct.hit) return prep;
    --stats_.hits;
    stats_.proposed_drafts -= prep.direct.count;
    const uint32_t strong_min = std::max(effective_min_match(stochastic), stochastic ? 10u : 8u);
    const uint32_t real_drafts = std::min(prep.direct.valid_drafts, width);
    if (prep.direct.match_len >= strong_min && real_drafts >= neural_k) {
        prep.direct.count = real_drafts;
        prep.direct.valid_drafts = real_drafts;
        prep.skip_drafter = true;
        ++stats_.hits;
        stats_.proposed_drafts += real_drafts;
        if (prep.direct.source != UINT64_MAX) {
            cursor_source_ = prep.direct.source;
            cursor_limit_ = total_tokens_;
            cursor_context_ = total_tokens_;
        } else {
            cursor_limit_ = 0u;
        }
    }
    return prep;
}

OnlineNgramHybridPrep OnlineNgramMatcher::prepare_single_mtp_copy(
    uint32_t width, uint32_t neural_k, bool stochastic, uint32_t page_tail) {
    auto prep = prepare_hybrid_copy(width, neural_k, stochastic);
    prep.bucket_single = true;
    prep.page_tail = page_tail;
    if (prep.skip_drafter) {
        trim_hybrid_copy(prep, prep.copy_width(prep.direct.count, neural_k));
        prep.direct.valid_drafts = prep.direct.count;
    }
    return prep;
}

uint32_t OnlineNgramMatcher::extend_draft_from(const OnlineNgramHybridPrep& prep,
                                               std::span<int32_t> window, uint32_t drafts,
                                               bool stochastic) {
    const uint32_t cap = config_.num_drafts ? std::min(31u, config_.num_drafts) : 31u;
    const auto width = static_cast<uint32_t>(std::min<std::size_t>(window.size(), cap));
    if (!config_.enabled || prep.cooling || drafts == 0u || drafts > width) return drafts;
    if (prep.direct.hit && prep.direct.tokens[0] == window[0] &&
        prep.direct.valid_drafts >= drafts) {
        const uint32_t limit_cap =
            prep.direct.match_len >= 6u ? width : std::max(drafts, std::min(width, 7u));
        const uint32_t count = prep.copy_width(std::min(prep.direct.valid_drafts, limit_cap), drafts);
        std::copy_n(prep.direct.tokens.begin(), count, window.begin());
        ++stats_.hits;
        stats_.proposed_drafts += count;
        if (prep.direct.source != UINT64_MAX) {
            cursor_source_ = prep.direct.source;
            cursor_limit_ = total_tokens_;
            cursor_context_ = total_tokens_;
        } else {
            cursor_limit_ = 0u;
        }
        return count;
    }
    if (width == drafts) return drafts;
    const uint64_t oldest = total_tokens_ > kWindowCapacity ? total_tokens_ - kWindowCapacity : 0u;
    const uint64_t joined = total_tokens_ + drafts;
    const auto from_end = [&](uint32_t distance) {
        return distance <= drafts ? window[drafts - distance]
                                  : ring_[(joined - distance) & kWindowMask];
    };
    uint64_t source = total_tokens_;
    uint64_t limit = total_tokens_;
    uint32_t tail_cap = width;
    const uint32_t required = std::max({4u, effective_min_match(stochastic), drafts + 2u});
    if (joined - oldest >= required) {
        const auto bucket = bucket_index_4(from_end(4), from_end(3), from_end(2), from_end(1));
        uint32_t longest = required - 1u;
        for (uint32_t i = 0u; i < kBucketWays; ++i) {
            const uint64_t end = buckets4_[bucket * kBucketWays + i];
            if (end <= oldest || end >= total_tokens_) continue;
            uint32_t matched = 0u;
            while (matched < std::max(required, config_.max_match) && matched < end - oldest &&
                   ring_[(end - matched - 1u) & kWindowMask] == from_end(matched + 1u))
                ++matched;
            if (matched > longest) {
                longest = matched;
                source = end;
            }
        }
        if (source != total_tokens_ && longest < 6u) {
            tail_cap = std::max(drafts, std::min(width, 7u));
        }
    }
    if (source == total_tokens_ && joined - oldest >= 3u &&
        cursor_source_ >= oldest && cursor_source_ < cursor_limit_ &&
        cursor_context_ <= total_tokens_ && total_tokens_ - cursor_context_ <= 48u) {
        for (uint64_t start = cursor_source_; start <= cursor_source_ + 48u &&
             start + 3u < cursor_limit_; ++start) {
            if (ring_[start & kWindowMask] == from_end(3) &&
                ring_[(start + 1u) & kWindowMask] == from_end(2) &&
                ring_[(start + 2u) & kWindowMask] == from_end(1)) {
                source = start + 3u;
                limit = cursor_limit_;
                ++stats_.resumed;
                break;
            }
        }
    }
    if (source == total_tokens_ || tail_cap <= drafts) return drafts;
    const auto available = static_cast<uint32_t>(std::min<uint64_t>(tail_cap - drafts, limit - source));
    const uint32_t tail = prep.copy_width(drafts + available, drafts) - drafts;
    if (prep.bucket_single && tail == 0u) return drafts;
    for (uint32_t i = 0u; i < tail; ++i) window[drafts + i] = ring_[(source + i) & kWindowMask];
    cursor_source_ = source;
    cursor_limit_ = limit;
    cursor_context_ = joined;
    ++stats_.hits;
    ++stats_.hybrid_tails;
    stats_.proposed_drafts += drafts + tail;
    return drafts + tail;
}

uint32_t OnlineNgramMatcher::extend_draft(std::span<int32_t> window, uint32_t drafts,
                                         bool stochastic) {
    const uint32_t cap = config_.num_drafts ? std::min(31u, config_.num_drafts) : 31u;
    const auto width = static_cast<uint32_t>(std::min<std::size_t>(window.size(), cap));
    if (!config_.enabled || drafts == 0u || drafts > width) return drafts;
    OnlineNgramHybridPrep prep{};
    prep.cooling = cooldown_remaining_ != 0u;
    prep.direct = propose(width, stochastic);
    if (!prep.cooling && prep.direct.hit) {
        --stats_.hits;
        stats_.proposed_drafts -= prep.direct.count;
    }
    return extend_draft_from(prep, window, drafts, stochastic);
}

DFlash2Tree OnlineNgramMatcher::build_tree(int32_t anchor, uint32_t position, uint32_t budget,
                                           const OnlineNgramProposal& chain) {
    DFlash2Tree tree;
    if (!chain.hit || matches_ < 2u || budget != 10u) return tree;
    const uint32_t depth = 7u;
    const auto longest = *std::max_element(lengths_.begin(), lengths_.begin() + matches_);
    const auto competitive = [this, longest](uint32_t way) {
        return lengths_[way] + 2u >= longest;
    };
    const auto continuation = [&](uint32_t way, uint32_t offset) {
        const auto period = total_tokens_ - 1u - positions_[way];
        return ring_[(positions_[way] + 1u + offset % period) & kWindowMask];
    };
    bool diverges = false;
    uint32_t best = 0u;
    while (lengths_[best] != longest) ++best;
    for (uint32_t way = 0u; way < matches_ && !diverges; ++way) {
        if (way == best || !competitive(way)) continue;
        for (uint32_t i = 0u; i < depth; ++i)
            if (continuation(way, i) != continuation(best, i)) { diverges = true; break; }
    }
    if (!diverges) return tree;
    const auto candidates = [&](uint32_t level, int32_t) {
        std::vector<DFlash2TreeCandidate> options;
        double sum = 0.0;
        for (uint32_t w = 0; w < matches_; ++w) {
            if (!competitive(w)) continue;
            auto row = tree.tokens.size() - 1u;
            bool prefix = true;
            for (uint32_t j = level; j > 0u; --j) {
                if (tree.tokens[row] != continuation(w, j - 1u)) { prefix = false; break; }
                row = static_cast<size_t>(tree.parent[row]);
            }
            if (!prefix) continue;
            const int32_t token = continuation(w, level);
            const double weight = static_cast<double>(lengths_[w]) * lengths_[w];
            auto it = std::find_if(options.begin(), options.end(),
                [token](const auto& edge) { return edge.token == token; });
            if (it == options.end()) options.push_back({token, weight});
            else it->probability += weight;
            sum += weight;
        }
        for (auto& edge : options) edge.probability /= sum;
        return options;
    };
    if (!make_budgeted_dflash2_tree(anchor, budget, depth, position, candidates, tree) ||
        tree.tokens.size() != budget || tree.tokens.size() <= depth + 1u) return {};
    stats_.proposed_drafts -= chain.count;
    stats_.proposed_drafts += tree.tokens.size() - 1u;
    ++stats_.tree_rounds;
    return tree;
}

void OnlineNgramMatcher::record_outcome(uint32_t accepted_drafts) noexcept {
    stats_.accepted_drafts += accepted_drafts;
    last_accepted_ = accepted_drafts;
    if (accepted_drafts == 0u) {
        ++consecutive_zero_accepts_;
        if (config_.cooldown_threshold > 0u &&
            consecutive_zero_accepts_ >= config_.cooldown_threshold) {
            cooldown_remaining_ = config_.cooldown_rounds;
            consecutive_zero_accepts_ = 0u;
            cursor_limit_ = 0u;
        }
    } else {
        consecutive_zero_accepts_ = 0u;
    }
}

}
