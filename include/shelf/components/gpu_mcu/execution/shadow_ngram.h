#pragma once

#include <shelf/components/gpu_mcu/workers/moe_worker_abi.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::runtime::gpu_mcu {

__host__ __device__ inline uint64_t shadow_ngram_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31u);
}

__host__ __device__ inline uint32_t shadow_ngram_bucket3(
    int32_t a, int32_t b, int32_t c) noexcept {
    const uint64_t h0 = shadow_ngram_splitmix64(
        (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32u) |
        static_cast<uint64_t>(static_cast<uint32_t>(b)));
    return static_cast<uint32_t>(
        shadow_ngram_splitmix64(
            h0 ^ (static_cast<uint64_t>(static_cast<uint32_t>(c)) + 0x9e3779b97f4a7c15ULL)) &
        kMcuShadowNgramBucketMask);
}

__host__ __device__ inline uint32_t shadow_ngram_bucket4(
    int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    const uint64_t h0 = shadow_ngram_splitmix64(
        (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32u) |
        static_cast<uint64_t>(static_cast<uint32_t>(b)));
    const uint64_t h1 = shadow_ngram_splitmix64(
        (static_cast<uint64_t>(static_cast<uint32_t>(c)) << 32u) |
        static_cast<uint64_t>(static_cast<uint32_t>(d)));
    return static_cast<uint32_t>(
        shadow_ngram_splitmix64(h0 ^ (h1 + 0x9e3779b97f4a7c15ULL)) &
        kMcuShadowNgramBucketMask);
}

__host__ __device__ inline void shadow_ngram_push_way(
    uint32_t* bucket, uint32_t enc) noexcept {
    bucket[3] = bucket[2];
    bucket[2] = bucket[1];
    bucket[1] = bucket[0];
    bucket[0] = enc;
}

__host__ __device__ inline void shadow_ngram_ingest_token(
    int32_t* ring,
    uint32_t* buckets3,
    uint32_t* buckets4,
    uint32_t& total_tokens,
    int32_t tok) noexcept {
    if (total_tokens >= 0xFFFFFFF0u) return;
    const uint32_t pos = total_tokens;
    ring[pos & kMcuShadowNgramRingMask] = tok;
    const uint32_t enc = pos + 1u;
    if (pos >= 2u) {
        const int32_t t0 = ring[(pos - 2u) & kMcuShadowNgramRingMask];
        const int32_t t1 = ring[(pos - 1u) & kMcuShadowNgramRingMask];
        const uint32_t b3 = shadow_ngram_bucket3(t0, t1, tok);
        shadow_ngram_push_way(buckets3 + static_cast<std::size_t>(b3) * kMcuShadowNgramWays, enc);
    }
    if (pos >= 3u) {
        const int32_t t0 = ring[(pos - 3u) & kMcuShadowNgramRingMask];
        const int32_t t1 = ring[(pos - 2u) & kMcuShadowNgramRingMask];
        const int32_t t2 = ring[(pos - 1u) & kMcuShadowNgramRingMask];
        const uint32_t b4 = shadow_ngram_bucket4(t0, t1, t2, tok);
        shadow_ngram_push_way(buckets4 + static_cast<std::size_t>(b4) * kMcuShadowNgramWays, enc);
    }
    total_tokens = pos + 1u;
}

__host__ __device__ inline void shadow_ngram_ingest_pending(
    McuShadowNgramState* ng) noexcept {
    if (ng == nullptr || ng->enabled == 0u || ng->pending_count == 0u ||
        ng->ring == nullptr || ng->buckets3 == nullptr || ng->buckets4 == nullptr) {
        return;
    }
    constexpr uint32_t kPendingCap =
        static_cast<uint32_t>(sizeof(ng->pending_tokens) / sizeof(ng->pending_tokens[0]));
    const uint32_t cnt = ng->pending_count < kPendingCap ? ng->pending_count : kPendingCap;
    for (uint32_t i = 0u; i < cnt; ++i) {
        shadow_ngram_ingest_token(
            ng->ring, ng->buckets3, ng->buckets4, ng->total_tokens, ng->pending_tokens[i]);
    }
    ng->pending_count = 0u;
}

__host__ __device__ inline uint32_t shadow_ngram_match(
    const McuShadowNgramState* ng,
    const int32_t* vtoks,
    uint32_t vlen,
    uint32_t& out_cand_pos,
    uint32_t& out_avail_fwd) noexcept {
    out_cand_pos = 0u;
    out_avail_fwd = 0u;
    if (ng == nullptr || ng->enabled == 0u || ng->ring == nullptr ||
        ng->buckets3 == nullptr || ng->buckets4 == nullptr ||
        ng->total_tokens < 4u || vlen == 0u) {
        return 0u;
    }
    const uint32_t total = ng->total_tokens;
    const uint32_t oldest = total > kMcuShadowNgramRingCap ? (total - kMcuShadowNgramRingCap) : 0u;
    const uint32_t ctx_len = (total - oldest) + vlen;
    if (ctx_len < 4u) return 0u;

    auto ctx_at = [&](uint32_t back) -> int32_t {
        if (back < vlen) return vtoks[vlen - 1u - back];
        const uint32_t ridx = total - 1u - (back - vlen);
        return ng->ring[ridx & kMcuShadowNgramRingMask];
    };

    const int32_t c0 = ctx_at(0u);
    const int32_t c1 = ctx_at(1u);
    const int32_t c2 = ctx_at(2u);
    const int32_t c3 = ctx_at(3u);

    uint32_t best_len = 0u;
    uint32_t best_cand = 0u;

    auto eval_bucket = [&](const uint32_t* bucket) {
        for (uint32_t w = 0u; w < kMcuShadowNgramWays; ++w) {
            const uint32_t enc = bucket[w];
            if (enc == 0u) break;
            const uint32_t cand = enc - 1u;
            if (cand < oldest || cand + 1u >= total) continue;
            uint32_t limit = cand - oldest + 1u;
            if (ctx_len < limit) limit = ctx_len;
            if (limit > 16u) limit = 16u;
            uint32_t mlen = 0u;
            while (mlen < limit &&
                   ctx_at(mlen) == ng->ring[(cand - mlen) & kMcuShadowNgramRingMask]) {
                ++mlen;
            }
            if (mlen > best_len || (mlen == best_len && mlen > 0u && cand > best_cand)) {
                best_len = mlen;
                best_cand = cand;
            }
        }
    };

    const uint32_t b4 = shadow_ngram_bucket4(c3, c2, c1, c0);
    eval_bucket(ng->buckets4 + static_cast<std::size_t>(b4) * kMcuShadowNgramWays);
    const uint32_t b3 = shadow_ngram_bucket3(c2, c1, c0);
    eval_bucket(ng->buckets3 + static_cast<std::size_t>(b3) * kMcuShadowNgramWays);

    if (best_len > 0u) {
        out_cand_pos = best_cand;
        out_avail_fwd = total - 1u - best_cand;
    }
    return best_len;
}

__host__ __device__ inline void shadow_ngram_update_outcome(
    McuShadowNgramState* ng, uint32_t accepted, uint32_t drafts) noexcept {
    if (ng == nullptr || ng->enabled == 0u) return;
    if (ng->last_used_ngram != 0u) {
        if (accepted == drafts && drafts > 0u) {
            if (ng->copy_streak < 8u) ng->copy_streak += 1u;
            if (ng->copy_streak >= 2u) {
                ng->copy_mode = 1u;
                ng->fail_streak = 0u;
            }
        } else {
            ng->copy_mode = 0u;
            ng->copy_streak = 0u;
            if (ng->fail_streak < 8u) ng->fail_streak += 1u;
        }
        ng->last_used_ngram = 0u;
    } else {
        ng->copy_mode = 0u;
        ng->copy_streak = 0u;
    }
}

template <typename TokenAtFn>
inline uint64_t shadow_ngram_fingerprint(uint64_t len, TokenAtFn&& token_at) noexcept {
    uint64_t h = shadow_ngram_splitmix64(len ^ 0x9e3779b97f4a7c15ULL);
    if (len == 0u) return h;
    auto mix = [&](uint64_t idx) {
        const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(token_at(idx)));
        h = shadow_ngram_splitmix64(h ^ (tok + idx * 0x517cc1b727220a95ULL));
    };
    const uint64_t head = len < 8u ? len : 8u;
    for (uint64_t i = 0u; i < head; ++i) mix(i);
    if (len > 16u) mix(len / 2u);
    const uint64_t tail_start = len > 8u ? (len - 8u) : head;
    for (uint64_t i = tail_start; i < len; ++i) mix(i);
    return h;
}

}  // namespace shelf::runtime::gpu_mcu
