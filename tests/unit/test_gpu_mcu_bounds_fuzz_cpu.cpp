#include "support/test_harness.h"

#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mtp_draft_megakernel.h>
#include <shelf/models/qwen4/kernels/qwen4_flashnext/megakernel.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_abi.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;
namespace k = shelf::kernel;
namespace rt = shelf::runtime;

struct Rng64 {
    uint64_t state = 0x5348454C4646555Aull;

    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }

    uint32_t range_u32(uint32_t lo, uint32_t hi) noexcept {
        return lo + static_cast<uint32_t>(next() % (static_cast<uint64_t>(hi - lo) + 1ull));
    }
};

bool checked_add_u32(uint32_t a, uint32_t b, uint32_t& out) noexcept {
    if (a > std::numeric_limits<uint32_t>::max() - b) return false;
    out = a + b;
    return true;
}

bool checked_mul_u32(uint32_t a, uint32_t b, uint32_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint32_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool checked_add_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) return false;
    out = a + b;
    return true;
}

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool checked_align_up_sz(std::size_t v, std::size_t align, std::size_t& out) noexcept {
    if (align == 0u || (align & (align - 1u)) != 0u) return false;
    std::size_t tmp = 0u;
    if (!checked_add_sz(v, align - 1u, tmp)) return false;
    out = tmp & ~(align - 1u);
    return true;
}

struct LiveInterval {
    std::size_t begin = 0u;
    std::size_t end = 0u;
    uint32_t tag = 0u;
};

struct SlabBoundsChecker {
    std::size_t capacity = 0u;
    std::vector<LiveInterval> intervals;

    explicit SlabBoundsChecker(std::size_t cap) : capacity(cap) {
        intervals.reserve(32u);
    }

    bool add(std::size_t offset, std::size_t bytes, uint32_t tag = 0u) {
        std::size_t end = 0u;
        if (!checked_add_sz(offset, bytes, end)) return false;
        if (end > capacity) return false;
        if (bytes > 0u) {
            intervals.push_back(LiveInterval{offset, end, tag});
        }
        return true;
    }

    bool verify_disjoint() {
        std::sort(intervals.begin(), intervals.end(),
                  [](const LiveInterval& a, const LiveInterval& b) {
                      return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
                  });
        for (std::size_t i = 1u; i < intervals.size(); ++i) {
            if (intervals[i - 1u].end > intervals[i].begin) {
                return false;
            }
        }
        return true;
    }
};

struct FuzzCase {
    uint32_t c = 1u;
    uint32_t m_rows = 1u;
    uint32_t pp = 1u;
    uint32_t k_drafts = 1u;
    uint32_t mtp_draft_rows = 0u;
    uint32_t burst = 1u;
    uint32_t page_tokens = 16u;
    uint32_t mtp_window = 0u;
    uint32_t max_tokens = 1u;
    uint32_t splits = 1u;
    uint32_t grid_blocks = 124u;
    uint32_t slot_mask = 1u;
    uint32_t ring_cap = mcu::kMultiReqDefaultOutputRingCap;
    bool shared_wgp = false;
    bool chain_enabled = false;
    bool inject_oob_1b = false;
    bool inject_yprime_overlap_1b = false;
    bool inject_ring_meta_overlap_1b = false;
    bool inject_chain_overlap = false;
    bool inject_batch_mtp_emitted_overflow = false;
    bool inject_sampling_trace_oob = false;
    bool inject_sampling_work_budget_overflow = false;
    bool inject_mtp_p1_sparse_overflow = false;
};

bool verify_qwen4_decode_scratch(const FuzzCase& fc) {
    const std::size_t yprime_bytes =
        static_cast<std::size_t>(fc.grid_blocks) * 128u * sizeof(float) +
        (fc.inject_yprime_overlap_1b ? 1u : 0u);
    const std::size_t cap = k::kQwen4_35bTotalFixedScratchBytes - (fc.inject_oob_1b ? 1u : 0u);

    auto add_common = [&](SlabBoundsChecker& sc) -> bool {
        return sc.add(k::kQwen4_35bScratchOffHyperA, 16u * 1024u, 1u) &&
               sc.add(k::kQwen4_35bScratchOffHyperB, 16u * 1024u, 2u) &&
               sc.add(k::kQwen4_35bScratchOffNormed, 16u * 1024u, 3u) &&
               sc.add(k::kQwen4_35bScratchOffHcLow, 512u, 4u) &&
               sc.add(k::kQwen4_35bScratchOffHcUp, 16u * 1024u, 5u) &&
               sc.add(k::kQwen4_35bScratchOffInject, 512u, 6u) &&
               sc.add(k::kQwen4_35bScratchOffMixed, 4u * 1024u, 7u) &&
               sc.add(k::kQwen4_35bScratchOffSublayer, 4u * 1024u, 8u) &&
               sc.add(k::kQwen4_35bScratchOffYprime, yprime_bytes, 9u) &&
               sc.add(k::kQwen4_35bScratchOffQCodes, 40u * 1024u, 10u) &&
               sc.add(k::kQwen4_35bScratchOffQScales, 4u * 1024u, 11u) &&
               sc.add(k::kQwen4_35bOffAttnPartials,
                      16u * k::kQwen4_35bAttnSplits * 258u * sizeof(float), 12u);
    };

    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bOffGdnQkv, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffGdnZ, 8u * 1024u) ||
            !sc.add(k::kQwen4_35bOffGdnAB, 256u) ||
            !sc.add(k::kQwen4_35bOffGdnAct, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffGdnNq, 8u * 1024u) ||
            !sc.add(k::kQwen4_35bOffGdnNk, 8u * 1024u) ||
            !sc.add(k::kQwen4_35bOffGdnRec, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffGdnGated, 8u * 1024u)) {
            return false;
        }
        if (!sc.verify_disjoint()) return false;
    }

    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bOffQsaQproj, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffQsaKRaw, 1024u) ||
            !sc.add(k::kQwen4_35bOffQsaVRaw, 1024u) ||
            !sc.add(k::kQwen4_35bOffQsaIdxQk, 2048u) ||
            !sc.add(k::kQwen4_35bOffQsaIdxQ, 1024u) ||
            !sc.add(k::kQwen4_35bOffQsaQRot, 8u * 1024u) ||
            !sc.add(k::kQwen4_35bOffQsaKRot, 1024u) ||
            !sc.add(k::kQwen4_35bOffQsaQNormF32, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffQsaKNormF32, 2048u) ||
            !sc.add(k::kQwen4_35bOffQsaAttnOut, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffQsaAttnGated, 8u * 1024u)) {
            return false;
        }
        if (!sc.verify_disjoint()) return false;
    }

    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bOffPleKey, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffPleVal, 4u * 1024u) ||
            !sc.add(k::kQwen4_35bOffPleKeyNorm, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffPleQueryNorm, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffPleDotGate, 256u) ||
            !sc.add(k::kQwen4_35bOffPleBcast, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffPleConvNorm, 16u * 1024u) ||
            !sc.add(k::kQwen4_35bOffPleShortConv, 16u * 1024u)) {
            return false;
        }
        if (!sc.verify_disjoint()) return false;
    }

    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bOffMoeSharedGate, 1024u) ||
            !sc.add(k::kQwen4_35bOffMoeSharedUp, 1024u) ||
            !sc.add(k::kQwen4_35bOffMoeSharedOut, 4u * 1024u) ||
            !sc.add(k::kQwen4_35bOffMoeRoutedGate, 8u * 1024u) ||
            !sc.add(k::kQwen4_35bOffMoeRoutedUp, 8u * 1024u) ||
            !sc.add(k::kQwen4_35bOffMoeRoutedOut, 32u * 1024u)) {
            return false;
        }
        if (!sc.verify_disjoint()) return false;
    }
    return true;
}

bool verify_qwen4_verify_scratch(const FuzzCase& fc) {
    const std::size_t m = fc.m_rows;
    if (m == 0u || m > k::kQwen4_35bVerifyMaxM) return false;
    const std::size_t cap = k::kQwen4_35bVerifyTotalFixedScratchBytes - (fc.inject_oob_1b ? 1u : 0u);

    std::size_t yprime_split_bytes = 0u;
    if (!checked_mul_sz(m, static_cast<std::size_t>(fc.splits) * 4096u * sizeof(float), yprime_split_bytes)) {
        return false;
    }
    if (fc.inject_yprime_overlap_1b) {
        yprime_split_bytes = static_cast<std::size_t>(k::kQwen4_35bVerifyMaxM) * 16384u * sizeof(float) + 1u;
    }

    auto add_common = [&](SlabBoundsChecker& sc) -> bool {
        return sc.add(k::kQwen4_35bVerifyOffHyperA, m * 16384u) &&
               sc.add(k::kQwen4_35bVerifyOffHyperB, m * 16384u) &&
               sc.add(k::kQwen4_35bVerifyOffNormed, m * 16384u) &&
               sc.add(k::kQwen4_35bVerifyOffHcLow, m * 512u) &&
               sc.add(k::kQwen4_35bVerifyOffHcUp, m * 16384u) &&
               sc.add(k::kQwen4_35bVerifyOffInject, m * 512u) &&
               sc.add(k::kQwen4_35bVerifyOffMixed, m * 4096u) &&
               sc.add(k::kQwen4_35bVerifyOffSublayer, m * 4096u) &&
               sc.add(k::kQwen4_35bVerifyOffYprime, yprime_split_bytes) &&
               sc.add(k::kQwen4_35bVerifyOffQCodes, m * 260u * 128u) &&
               sc.add(k::kQwen4_35bVerifyOffQScales,
                      (static_cast<std::size_t>(k::kQwen4_35bVerifyInjectScaleOff) + m * 64u) *
                          sizeof(float)) &&
               sc.add(k::kQwen4_35bVerifyOffAttnPartials,
                      k::kQwen4_35bVerifyAttnPartialSlots * 8u * 258u * sizeof(float));
    };

    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bVerifyOffUnion, m * k::kQwen4_35bVerifyGdnTokStride)) return false;
        if (!sc.verify_disjoint()) return false;
    }
    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bVerifyOffUnion, m * k::kQwen4_35bVerifyPleTokStride)) return false;
        if (!sc.verify_disjoint()) return false;
    }
    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bVerifyOffUnion, m * k::kQwen4_35bVerifyQsaTokStride) ||
            !sc.add(k::kQwen4_35bVerifyQsaSharedOffIdxQ, m * 1024u) ||
            !sc.add(k::kQwen4_35bVerifyQsaSharedOffQRot, m * 8192u) ||
            !sc.add(k::kQwen4_35bVerifyQsaSharedOffKRot, m * 1024u) ||
            !sc.add(k::kQwen4_35bVerifyQsaSharedOffQNormF32, 16384u) ||
            !sc.add(k::kQwen4_35bVerifyQsaSharedOffKNormF32, 2048u) ||
            !sc.add(k::kQwen4_35bVerifyQsaSharedOffAttnOut, m * 16384u)) {
            return false;
        }
        if (!sc.verify_disjoint()) return false;
    }
    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bVerifyOffMoeSharedGate, m * 1024u) ||
            !sc.add(k::kQwen4_35bVerifyOffMoeSharedUp, m * 1024u) ||
            !sc.add(k::kQwen4_35bVerifyOffMoeSharedOut, m * 4096u) ||
            !sc.add(k::kQwen4_35bVerifyOffMoeRoutedGate, m * 8192u) ||
            !sc.add(k::kQwen4_35bVerifyOffMoeRoutedUp, m * 8192u) ||
            !sc.add(k::kQwen4_35bVerifyOffMoeRoutedOut, m * 32768u)) {
            return false;
        }
        if (!sc.verify_disjoint()) return false;
    }
    {
        SlabBoundsChecker fg(k::kQwen4_35bFgInboxBytes);
        for (std::size_t slot = 0u; slot < 2u; ++slot) {
            const std::size_t base = slot * k::kQwen4_35bFgSlotBytes;
            if (!fg.add(base, k::kQwen4_35bFgSlotPayloadBytes) ||
                !fg.add(base + k::kQwen4_35bFgSlotPayloadBytes, k::kQwen4_35bFgSlotMaskBytes)) {
                return false;
            }
        }
        if (!fg.verify_disjoint()) return false;
    }
    return true;
}

bool verify_mtp_draft_and_kv(const FuzzCase& fc) {
    const std::size_t rows = fc.mtp_draft_rows != 0u
        ? static_cast<std::size_t>(fc.mtp_draft_rows)
        : (static_cast<std::size_t>(fc.k_drafts) + 1u);
    if (rows == 0u || rows > k::kQwen4_35bMtpMaxM) return false;
    const std::size_t cap = k::kQwen4_35bMtpScratchBytes - (fc.inject_oob_1b ? 1u : 0u);
    const std::size_t yprime_bytes =
        rows * static_cast<std::size_t>(fc.splits) * 4096u * sizeof(float) +
        (fc.inject_yprime_overlap_1b ? (256u * 1024u + 1u) : 0u);
    const std::size_t embed_proj_bytes = fc.inject_yprime_overlap_1b
        ? (static_cast<std::size_t>(k::kQwen4_35bMtpMaxM) * 4u * 1024u + 1u)
        : (rows * 4u * 1024u);
    const std::size_t worst_ucnt =
        std::min<std::size_t>(k::kQwen4_35bExperts, rows * k::kQwen4_35bTopK);
    const std::size_t p1_chunks = fc.inject_mtp_p1_sparse_overflow
        ? (worst_ucnt * 32u * rows + rows * 4u)
        : (rows * (k::kQwen4_35bTopK * 32u + 4u));
    const std::size_t q_codes_bytes = p1_chunks * 128u;
    const std::size_t q_scales_elems = std::max<std::size_t>(
        p1_chunks, static_cast<std::size_t>(k::kQwen4_35bMtpInjectScaleOff) + rows * 16u);
    const std::size_t q_scales_bytes = q_scales_elems * sizeof(float);

    auto add_common = [&](SlabBoundsChecker& sc) -> bool {
        return sc.add(k::kQwen4_35bMtpOffHyperA, rows * 16u * 1024u) &&
               sc.add(k::kQwen4_35bMtpOffHyperB, rows * 16u * 1024u) &&
               sc.add(k::kQwen4_35bMtpOffNormed, rows * 16u * 1024u) &&
               sc.add(k::kQwen4_35bMtpOffHcLow, rows * 1024u) &&
               sc.add(k::kQwen4_35bMtpOffHcUp, rows * 16u * 1024u) &&
               sc.add(k::kQwen4_35bMtpOffMixed, rows * 4u * 1024u) &&
               sc.add(k::kQwen4_35bMtpOffSublayer, rows * 4u * 1024u) &&
               sc.add(k::kQwen4_35bMtpOffInject, rows * 1024u) &&
               sc.add(k::kQwen4_35bMtpOffEmbedNorm, rows * 4u * 1024u) &&
               sc.add(k::kQwen4_35bMtpOffEmbedProj, embed_proj_bytes) &&
               sc.add(k::kQwen4_35bMtpOffYprime, yprime_bytes) &&
               sc.add(k::kQwen4_35bMtpOffQCodes, q_codes_bytes) &&
               sc.add(k::kQwen4_35bMtpOffQScales, q_scales_bytes);
    };

    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bMtpAttnOffQproj, rows * 16u * 1024u) ||
            !sc.add(k::kQwen4_35bMtpAttnOffKraw, rows * 1024u) ||
            !sc.add(k::kQwen4_35bMtpAttnOffVraw, rows * 1024u) ||
            !sc.add(k::kQwen4_35bMtpAttnOffQrot, rows * 8u * 1024u) ||
            !sc.add(k::kQwen4_35bMtpAttnOffKrot, rows * 1024u) ||
            !sc.add(k::kQwen4_35bMtpAttnOffGated, rows * 8u * 1024u) ||
            !sc.add(k::kQwen4_35bMtpAttnOffPartials,
                    rows * 16u * k::kQwen4_35bMtpAttnSplits * 258u * sizeof(float))) {
            return false;
        }
        if (!sc.verify_disjoint()) return false;
    }

    {
        SlabBoundsChecker sc(cap);
        if (!add_common(sc)) return false;
        if (!sc.add(k::kQwen4_35bMtpMoeOffSharedGate, rows * 1024u) ||
            !sc.add(k::kQwen4_35bMtpMoeOffSharedUp, rows * 1024u) ||
            !sc.add(k::kQwen4_35bMtpMoeOffSharedOut, rows * 4u * 1024u) ||
            !sc.add(k::kQwen4_35bMtpMoeOffRoutedGate, rows * 8u * 1024u) ||
            !sc.add(k::kQwen4_35bMtpMoeOffRoutedUp, rows * 8u * 1024u) ||
            !sc.add(k::kQwen4_35bMtpMoeOffRoutedOut, rows * 32u * 1024u)) {
            return false;
        }
        if (!sc.verify_disjoint()) return false;
    }

    uint32_t total_tokens = 0u;
    if (!checked_add_u32(fc.pp, fc.burst + fc.k_drafts, total_tokens)) return false;
    const uint32_t eff_tokens =
        (fc.mtp_window > 0u) ? std::min(total_tokens, fc.mtp_window + fc.page_tokens) : total_tokens;
    const uint32_t pages_needed = (eff_tokens + fc.page_tokens - 1u) / fc.page_tokens;
    std::size_t kv_page_bytes = 0u;
    std::size_t kv_pool_bytes = 0u;
    std::size_t scale_pool_bytes = 0u;
    std::size_t bt_bytes = 0u;
    if (!checked_mul_sz(fc.page_tokens, static_cast<std::size_t>(k::kQwen4_35bKvHeads) * k::kQwen4_35bHeadDim, kv_page_bytes) ||
        !checked_mul_sz(pages_needed, kv_page_bytes, kv_pool_bytes) ||
        !checked_mul_sz(pages_needed, static_cast<std::size_t>(fc.page_tokens) * k::kQwen4_35bKvHeads * sizeof(float), scale_pool_bytes) ||
        !checked_mul_sz(pages_needed, sizeof(uint32_t), bt_bytes)) {
        return false;
    }
    std::size_t off = 0u;
    std::size_t off_k = 0u, off_v = 0u, off_ks = 0u, off_vs = 0u, off_bt = 0u, total_slab = 0u;
    if (!checked_align_up_sz(off, 256u, off_k) || !checked_add_sz(off_k, kv_pool_bytes, off) ||
        !checked_align_up_sz(off, 256u, off_v) || !checked_add_sz(off_v, kv_pool_bytes, off) ||
        !checked_align_up_sz(off, 256u, off_ks) || !checked_add_sz(off_ks, scale_pool_bytes, off) ||
        !checked_align_up_sz(off, 256u, off_vs) || !checked_add_sz(off_vs, scale_pool_bytes, off) ||
        !checked_align_up_sz(off, 64u, off_bt) || !checked_add_sz(off_bt, bt_bytes, total_slab)) {
        return false;
    }
    SlabBoundsChecker dkv(total_slab - (fc.inject_oob_1b ? 1u : 0u));
    if (!dkv.add(off_k, kv_pool_bytes) || !dkv.add(off_v, kv_pool_bytes) ||
        !dkv.add(off_ks, scale_pool_bytes) || !dkv.add(off_vs, scale_pool_bytes) ||
        !dkv.add(off_bt, bt_bytes)) {
        return false;
    }
    return dkv.verify_disjoint();
}

bool verify_flashnext_scratch(const FuzzCase& fc) {
    const std::size_t m = std::min<std::size_t>(fc.m_rows, k::kQwen4FlashNextVerifyMaxM);
    const std::size_t cap = k::kQwen4FlashNextVerifyTotalFixedScratchBytes - (fc.inject_oob_1b ? 1u : 0u);
    SlabBoundsChecker sc(cap);
    if (!sc.add(k::kQwen4FlashNextVerifyOffHyperA, m * 20480u) ||
        !sc.add(k::kQwen4FlashNextVerifyOffHyperB, m * 20480u) ||
        !sc.add(k::kQwen4FlashNextVerifyOffNormed, m * 20480u) ||
        !sc.add(k::kQwen4FlashNextVerifyOffHcLow, m * 1024u) ||
        !sc.add(k::kQwen4FlashNextVerifyOffHcUp, m * 20480u) ||
        !sc.add(k::kQwen4FlashNextVerifyOffInject, m * 256u) ||
        !sc.add(k::kQwen4FlashNextVerifyOffMixed, m * 5120u) ||
        !sc.add(k::kQwen4FlashNextVerifyOffSublayer, m * 5120u) ||
        !sc.add(k::kQwen4FlashNextVerifyOffYprime, m * 16384u * sizeof(float)) ||
        !sc.add(k::kQwen4FlashNextVerifyOffQCodes, m * 400u * 128u) ||
        !sc.add(k::kQwen4FlashNextVerifyOffQScales,
                (static_cast<std::size_t>(k::kQwen4FlashNextVerifyInjectScaleOff) + m * 64u) * sizeof(float)) ||
        !sc.add(k::kQwen4FlashNextVerifyOffUnion, m * k::kQwen4FlashNextVerifyPleTokStride) ||
        !sc.add(k::kQwen4FlashNextVerifyOffAttnPartials,
                static_cast<std::size_t>(k::kQwen4FlashNextGrid) * 6u * 258u * sizeof(float))) {
        return false;
    }
    return sc.verify_disjoint();
}

bool verify_multireq_and_state_pools(const FuzzCase& fc) {
    const uint32_t cap_slots = mcu::kMultiReqPrimaryMaxConcurrency;
    uint32_t total_tokens = 0u;
    if (!checked_add_u32(fc.pp, fc.burst + fc.max_tokens, total_tokens)) return false;
    const uint32_t pages_per_req =
        std::max<uint32_t>(1u, std::min<uint32_t>(4u, (total_tokens + fc.page_tokens - 1u) / fc.page_tokens));
    const uint32_t full_pages_per_req = (total_tokens + fc.page_tokens - 1u) / fc.page_tokens;

    uint32_t active_slots = 0u;
    for (uint32_t i = 0u; i < cap_slots; ++i) {
        if ((fc.slot_mask & (1u << i)) != 0u) ++active_slots;
    }
    if (active_slots == 0u || active_slots > cap_slots) return false;

    uint32_t max_kv_pages = 0u;
    if (!checked_mul_u32(cap_slots, full_pages_per_req + 1u, max_kv_pages)) return false;

    mcu::McuMultiReqPlanSpec spec{};
    spec.table.capacity = cap_slots;
    spec.table.output_ring_cap = fc.ring_cap;
    spec.table.max_gdn_slots = cap_slots;
    spec.table.max_kv_pages = max_kv_pages;
    spec.table.max_output_slots = cap_slots;
    spec.table.slots.resize(cap_slots);

    const uint32_t rows_per_slot = std::max<uint32_t>(1u, std::min<uint32_t>(fc.max_tokens, mcu::kMultiReqMaxBatchRows / active_slots));
    uint32_t total_rows = 0u;
    for (uint32_t i = 0u; i < cap_slots; ++i) {
        if ((fc.slot_mask & (1u << i)) == 0u) {
            spec.table.slots[i] = mcu::McuMultiReqHostSlot::empty_free();
            continue;
        }
        auto& s = spec.table.slots[i];
        s.active = true;
        s.seq_id = 1000ull + i;
        s.gdn_state_slot = i;
        s.output_ring_slot = i;
        s.output_ring_pos = (i * 7u) % (fc.ring_cap - fc.burst);
        s.active_rows = rows_per_slot;
        total_rows += rows_per_slot;
        const uint32_t base_p = i * (full_pages_per_req + 1u);
        s.kv_pages.reserve(pages_per_req);
        for (uint32_t p = 0u; p < pages_per_req; ++p) {
            s.kv_pages.push_back(base_p + p);
        }
        s.kv_write_page = base_p + (pages_per_req - 1u);
    }
    spec.table.active_mask = spec.table.compute_active_mask();
    spec.max_batch_rows = mcu::kMultiReqMaxBatchRows;
    spec.total_wgps = mcu::kMultiReqR9700TotalWgps;
    spec.mcu_wgps = mcu::kMultiReqR9700McuWgps;
    spec.max_coop_per_wgp = mcu::kMultiReqR9700MaxCoopPerWgp;
    spec.worker_wgps_used = mcu::kMultiReqR9700WorkerWgps;
    spec.worker_cus_used = mcu::kMultiReqR9700WorkerCus;
    spec.worker_grid_blocks = mcu::kMultiReqR9700MaxCoopGrid;
    spec.coop_launch = true;

    if (mcu::validate_multireq_plan(spec) != mcu::MultiReqCheckError::Ok) {
        return false;
    }

    const std::size_t ring_bytes =
        static_cast<std::size_t>(cap_slots) * fc.ring_cap * sizeof(int32_t);
    std::size_t meta_off = 0u;
    if (!checked_align_up_sz(ring_bytes, 64u, meta_off)) return false;
    if (fc.inject_ring_meta_overlap_1b && meta_off > 0u) {
        meta_off = ring_bytes - 1u;
    }
    std::size_t loop_off = 0u;
    std::size_t total_ring_slab = 0u;
    if (!checked_align_up_sz(meta_off + sizeof(mcu::McuMultiReqStepOutput), 64u, loop_off) ||
        !checked_add_sz(loop_off, sizeof(mcu::McuMultiReqLoopState), total_ring_slab)) {
        return false;
    }
    SlabBoundsChecker burst_slab(ring_bytes);
    for (uint32_t i = 0u; i < cap_slots; ++i) {
        const auto& s = spec.table.slots[i];
        if (!s.active) continue;
        const std::size_t flat = static_cast<std::size_t>(s.output_flat_pos(fc.ring_cap));
        std::size_t byte_off = 0u, burst_bytes = 0u;
        if (!checked_mul_sz(flat, sizeof(int32_t), byte_off) ||
            !checked_mul_sz(fc.burst, sizeof(int32_t), burst_bytes)) {
            return false;
        }
        if (!burst_slab.add(byte_off, burst_bytes, i + 1u)) return false;
    }
    if (!burst_slab.verify_disjoint()) return false;

    SlabBoundsChecker ring_slab(total_ring_slab - (fc.inject_oob_1b ? 1u : 0u));
    if (!ring_slab.add(0u, ring_bytes, 1u) ||
        !ring_slab.add(meta_off, sizeof(mcu::McuMultiReqStepOutput), 100u) ||
        !ring_slab.add(loop_off, sizeof(mcu::McuMultiReqLoopState), 101u)) {
        return false;
    }
    if (!ring_slab.verify_disjoint()) return false;

    const std::size_t gdn_slot_bytes =
        static_cast<std::size_t>(k::kQwen4_35bGdnValHeads) * k::kQwen4_35bGdnHeadDim *
        k::kQwen4_35bGdnHeadDim * sizeof(float);
    const std::size_t qsa_slot_bytes = 4u * 128u * sizeof(uint16_t) + 64u;
    const std::size_t ple_slot_bytes =
        static_cast<std::size_t>(k::kQwen4_35bPleConvHist) * k::kQwen4_35bPleEmbedDim * sizeof(uint16_t);
    const std::size_t bt_stride = full_pages_per_req + 1u;
    const std::size_t bt_row_bytes = bt_stride * sizeof(uint32_t);
    std::size_t off = 0u;
    std::size_t gdn_base = 0u, qsa_base = 0u, ple_base = 0u, bt_base = 0u, state_cap = 0u;
    if (!checked_align_up_sz(off, 256u, gdn_base) ||
        !checked_add_sz(gdn_base, static_cast<std::size_t>(cap_slots) * gdn_slot_bytes, off) ||
        !checked_align_up_sz(off, 256u, qsa_base) ||
        !checked_add_sz(qsa_base, static_cast<std::size_t>(cap_slots) * qsa_slot_bytes, off) ||
        !checked_align_up_sz(off, 256u, ple_base) ||
        !checked_add_sz(ple_base, static_cast<std::size_t>(cap_slots) * ple_slot_bytes, off) ||
        !checked_align_up_sz(off, 64u, bt_base) ||
        !checked_add_sz(bt_base, static_cast<std::size_t>(cap_slots) * bt_row_bytes, state_cap)) {
        return false;
    }
    SlabBoundsChecker state_slab(state_cap - (fc.inject_oob_1b ? 1u : 0u));
    for (uint32_t i = 0u; i < cap_slots; ++i) {
        if (!spec.table.slots[i].active) continue;
        if (!state_slab.add(gdn_base + i * gdn_slot_bytes, gdn_slot_bytes) ||
            !state_slab.add(qsa_base + i * qsa_slot_bytes, qsa_slot_bytes) ||
            !state_slab.add(ple_base + i * ple_slot_bytes, ple_slot_bytes) ||
            !state_slab.add(bt_base + i * bt_row_bytes, bt_row_bytes)) {
            return false;
        }
    }
    if (!state_slab.verify_disjoint()) return false;

    std::size_t bc_off = 0u;
    std::size_t tok_off = 0u, req_off = 0u, c1_off = 0u, rslot_off = 0u, rpos_off = 0u;
    std::size_t rope_off = 0u, outr_off = 0u, samp_off = 0u, ctx_off = 0u, bc_cap = 0u;
    const std::size_t n_tok = total_rows;
    const std::size_t n_req = active_slots;
    if (!checked_align_up_sz(bc_off, 64u, tok_off) || !checked_add_sz(tok_off, n_tok * sizeof(int32_t), bc_off) ||
        !checked_align_up_sz(bc_off, 64u, req_off) || !checked_add_sz(req_off, n_req * sizeof(rt::DeviceRequestDescriptor), bc_off) ||
        !checked_align_up_sz(bc_off, 64u, c1_off) || !checked_add_sz(c1_off, sizeof(rt::DeviceRequestDescriptor), bc_off) ||
        !checked_align_up_sz(bc_off, 64u, rslot_off) || !checked_add_sz(rslot_off, n_tok * sizeof(uint32_t), bc_off) ||
        !checked_align_up_sz(bc_off, 64u, rpos_off) || !checked_add_sz(rpos_off, n_tok * sizeof(uint32_t), bc_off) ||
        !checked_align_up_sz(bc_off, 64u, rope_off) || !checked_add_sz(rope_off, n_tok * sizeof(uint32_t), bc_off) ||
        !checked_align_up_sz(bc_off, 64u, outr_off) || !checked_add_sz(outr_off, n_tok * sizeof(uint32_t), bc_off) ||
        !checked_align_up_sz(bc_off, 64u, samp_off) || !checked_add_sz(samp_off, n_tok * sizeof(rt::DeviceSamplingParams), bc_off) ||
        !checked_align_up_sz(bc_off, 64u, ctx_off) || !checked_add_sz(ctx_off, sizeof(rt::DeviceBatchContext), bc_cap)) {
        return false;
    }
    SlabBoundsChecker bc_slab(bc_cap - (fc.inject_oob_1b ? 1u : 0u));
    if (!bc_slab.add(tok_off, n_tok * sizeof(int32_t)) ||
        !bc_slab.add(req_off, n_req * sizeof(rt::DeviceRequestDescriptor)) ||
        !bc_slab.add(c1_off, sizeof(rt::DeviceRequestDescriptor)) ||
        !bc_slab.add(rslot_off, n_tok * sizeof(uint32_t)) ||
        !bc_slab.add(rpos_off, n_tok * sizeof(uint32_t)) ||
        !bc_slab.add(rope_off, n_tok * sizeof(uint32_t)) ||
        !bc_slab.add(outr_off, n_tok * sizeof(uint32_t)) ||
        !bc_slab.add(samp_off, n_tok * sizeof(rt::DeviceSamplingParams)) ||
        !bc_slab.add(ctx_off, sizeof(rt::DeviceBatchContext))) {
        return false;
    }
    return bc_slab.verify_disjoint();
}

bool verify_aql_and_kernarg_slab(const FuzzCase& fc) {
    const uint32_t ring_size = 1024u;
    const uint32_t slot_count = 256u;
    const std::size_t explicit_bytes = fc.inject_chain_overlap ? 360u : 256u;
    const std::size_t kernarg_seg_size = explicit_bytes + mcu::kAqlHiddenArgsBytes;
    const std::size_t meta_off = mcu::aql_launch_metadata_offset(kernarg_seg_size);
    const std::size_t min_stride = mcu::aql_kernarg_slot_stride(kernarg_seg_size);
    const std::size_t stride =
        fc.chain_enabled ? (static_cast<std::size_t>(mcu::kMcuChainRecOffset) + sizeof(mcu::McuChainRec))
                         : min_stride;

    if (fc.chain_enabled && min_stride > mcu::kMcuChainRecOffset) {
        return false;
    }
    if (!mcu::aql_hidden_args_fits(explicit_bytes, kernarg_seg_size)) {
        return false;
    }

    SlabBoundsChecker slot_layout(stride - (fc.inject_oob_1b ? 1u : 0u));
    if (!slot_layout.add(0u, explicit_bytes) ||
        !slot_layout.add(mcu::aql_hidden_args_offset(explicit_bytes), mcu::kAqlHiddenArgsBytes) ||
        !slot_layout.add(meta_off, 16u)) {
        return false;
    }
    if (fc.chain_enabled) {
        if (!slot_layout.add(mcu::kMcuChainRecOffset, sizeof(mcu::McuChainRec))) {
            return false;
        }
    }
    if (!slot_layout.verify_disjoint()) return false;

    std::size_t ring_bytes = 0u, ka_bytes = 0u, total = 0u;
    if (!checked_mul_sz(ring_size, mcu::kAqlPacketBytes, ring_bytes) ||
        !checked_mul_sz(slot_count, stride, ka_bytes) ||
        !checked_add_sz(ring_bytes, ka_bytes, total)) {
        return false;
    }
    SlabBoundsChecker aql_slab(total - (fc.inject_oob_1b ? 1u : 0u));
    if (!aql_slab.add(0u, ring_bytes) || !aql_slab.add(ring_bytes, ka_bytes)) {
        return false;
    }
    return aql_slab.verify_disjoint();
}

bool verify_batch_mtp_scratch_and_emitted_bounds(const FuzzCase& fc) {
    constexpr std::size_t kBatchMtpMaxVerifyRows = 64u;
    constexpr std::size_t kBatchMtpEmittedCap = 32u;
    constexpr std::size_t kYprimeTotalElems = 1048576u;
    constexpr std::size_t kYprimeEmbedElems = 262144u;
    constexpr std::size_t kYprimeKvPairElems = 131072u;

    const std::size_t stride = static_cast<std::size_t>(fc.k_drafts) + 1u;
    if (stride == 0u || stride > 4u) return false;
    const std::size_t active_slots = std::min<std::size_t>(fc.c, 16u);
    const std::size_t verify_rows = active_slots * stride;
    if (verify_rows == 0u || verify_rows > kBatchMtpMaxVerifyRows) return false;

    const std::size_t clamped_rounds =
        std::max<std::size_t>(1u, std::min<std::size_t>(fc.burst, kBatchMtpEmittedCap / stride));
    const std::size_t eff_rounds =
        fc.inject_batch_mtp_emitted_overflow ? (kBatchMtpEmittedCap / stride + 1u) : clamped_rounds;
    std::size_t max_emitted = 0u;
    if (!checked_mul_sz(eff_rounds, stride, max_emitted) || max_emitted > kBatchMtpEmittedCap) {
        return false;
    }

    const std::size_t yprime_cap =
        kYprimeTotalElems * sizeof(float) - (fc.inject_oob_1b ? 1u : 0u);
    {
        SlabBoundsChecker yp_full(yprime_cap);
        if (!yp_full.add(0u, kYprimeTotalElems * sizeof(float), 1u)) {
            return false;
        }
    }
    const std::size_t split2_rows = std::min<std::size_t>(active_slots, 16u);
    const std::size_t split2_elems = split2_rows * 4u * 2u * 2048u;
    const std::size_t embed_bytes =
        kYprimeEmbedElems * sizeof(float) + (fc.inject_yprime_overlap_1b ? 1u : 0u);
    {
        SlabBoundsChecker yp(yprime_cap);
        if (!yp.add(0u, embed_bytes, 1u) ||
            !yp.add(kYprimeEmbedElems * sizeof(float), split2_elems * sizeof(float), 2u)) {
            return false;
        }
        if (!yp.verify_disjoint()) return false;
    }
    {
        SlabBoundsChecker yp_kv(yprime_cap);
        if (!yp_kv.add(0u, kYprimeKvPairElems * sizeof(float), 1u) ||
            !yp_kv.add(kYprimeKvPairElems * sizeof(float), kYprimeKvPairElems * sizeof(float), 2u)) {
            return false;
        }
        if (!yp_kv.verify_disjoint()) return false;
    }
    constexpr std::size_t kNgRingBytes = 16384u * sizeof(int32_t);
    constexpr std::size_t kNgBucketBytes = 16384u * 4u * sizeof(uint32_t);
    constexpr std::size_t kNgBankBytes = kNgRingBytes + 2u * kNgBucketBytes;
    std::size_t ng_total = 0u;
    if (!checked_mul_sz(active_slots, kNgBankBytes, ng_total)) return false;
    SlabBoundsChecker ng_slab(ng_total - (fc.inject_oob_1b ? 1u : 0u));
    for (std::size_t s = 0u; s < active_slots; ++s) {
        if (!ng_slab.add(s * kNgBankBytes, kNgBankBytes, s + 1u)) return false;
    }
    if (!ng_slab.verify_disjoint()) return false;
    return true;
}

bool verify_in_wgp_sampling_bounds_and_budget(const FuzzCase& fc) {
    constexpr uint32_t kVocab = 248320u;
    constexpr uint32_t kVocabAllocStride = 262144u;
    constexpr uint64_t kMaxSingleWgpOpsPerStep = 4294967296ull;

    mcu::sampling::InWgpSamplingState st{};
    st.layout.history_ring_len = mcu::sampling::kInWgpDefaultHistoryRingLen;
    st.layout.penalty_table_entries = mcu::sampling::kInWgpDefaultPenaltyTableEntries;
    st.layout.dfa_table_bytes = 0u;
    st.layout.scratch_bytes = mcu::sampling::kInWgpDefaultScratchBytes;
    st.layout.lds_budget_bytes = mcu::sampling::kInWgpSamplingLdsBudgetBytes;
    st.vocab_size = kVocab;
    st.history_ring_len = mcu::sampling::kInWgpDefaultHistoryRingLen;
    st.in_wgp_execution_allowed = 1u;
    st.host_fallback_enabled = 1u;
    if (mcu::sampling::validate_in_wgp_sampling_plan(st) != mcu::sampling::InWgpSamplingError::Ok) {
        return false;
    }

    const std::size_t rows = static_cast<std::size_t>(fc.k_drafts) + 1u;
    const bool trace_mode = (fc.burst > 16u);
    const std::size_t max_rows = mcu::kMcuMultiWgpMaxRows;
    const std::size_t alloc_rows = trace_mode ? (256u + max_rows) : max_rows;
    const std::size_t alloc_bytes =
        alloc_rows * kVocabAllocStride * sizeof(float) - (fc.inject_oob_1b ? 1u : 0u);
    const std::size_t oob_base =
        (alloc_rows + 1u > rows) ? (alloc_rows + 1u - rows) : 257u;
    const std::size_t base_row = trace_mode ? (fc.inject_sampling_trace_oob ? oob_base : 256u) : 0u;
    std::size_t last_row = 0u;
    std::size_t req_bytes = 0u;
    if (!checked_add_sz(base_row, rows, last_row) ||
        !checked_mul_sz(last_row, static_cast<std::size_t>(kVocab) * sizeof(float), req_bytes)) {
        return false;
    }
    const std::size_t max_indexed_bytes =
        alloc_rows * static_cast<std::size_t>(kVocab) * sizeof(float);
    if (req_bytes > alloc_bytes || req_bytes > max_indexed_bytes) {
        return false;
    }

    const std::size_t bitset_words = (static_cast<std::size_t>(kVocab) + 31u) >> 5u;
    const std::size_t ring_bytes =
        static_cast<std::size_t>(st.layout.history_ring_len) * sizeof(int32_t);
    const std::size_t bitset_bytes = bitset_words * sizeof(uint32_t);
    std::size_t samp_slab_cap = 0u;
    if (!checked_add_sz(ring_bytes, bitset_bytes, samp_slab_cap)) return false;
    SlabBoundsChecker samp_slab(samp_slab_cap - (fc.inject_oob_1b ? 1u : 0u));
    if (!samp_slab.add(0u, ring_bytes, 1u) || !samp_slab.add(ring_bytes, bitset_bytes, 2u)) {
        return false;
    }
    if (!samp_slab.verify_disjoint()) return false;

    const uint64_t attempts = fc.inject_sampling_work_budget_overflow ? 4096ull : 16ull;
    const uint64_t passes_per_attempt = 2ull;
    const uint64_t per_tok_scan = fc.inject_sampling_work_budget_overflow
        ? static_cast<uint64_t>(st.layout.history_ring_len)
        : 1ull;
    if (attempts * passes_per_attempt * static_cast<uint64_t>(kVocab) * per_tok_scan >
        kMaxSingleWgpOpsPerStep) {
        return false;
    }
    return true;
}

bool verify_full_case(const FuzzCase& fc) {
    return verify_qwen4_decode_scratch(fc) &&
           verify_qwen4_verify_scratch(fc) &&
           verify_mtp_draft_and_kv(fc) &&
           verify_flashnext_scratch(fc) &&
           verify_multireq_and_state_pools(fc) &&
           verify_aql_and_kernarg_slab(fc) &&
           verify_batch_mtp_scratch_and_emitted_bounds(fc) &&
           verify_in_wgp_sampling_bounds_and_budget(fc);
}

void test_negative_self_checks(shelf_test::TestContext& ctx) {
    FuzzCase base{};
    base.c = 4u;
    base.m_rows = 16u;
    base.pp = 4096u;
    base.k_drafts = 3u;
    base.burst = 16u;
    base.page_tokens = 16u;
    base.mtp_window = 4096u;
    base.max_tokens = 2u;
    base.splits = 4u;
    base.grid_blocks = 128u;
    base.slot_mask = 0x5Au;
    base.chain_enabled = true;
    ctx.check(verify_full_case(base), "neg_selftest: baseline case passes");

    {
        FuzzCase oob = base;
        oob.inject_oob_1b = true;
        ctx.check(!verify_qwen4_decode_scratch(oob), "neg_selftest: 1B OOB in decode scratch caught");
        ctx.check(!verify_qwen4_verify_scratch(oob), "neg_selftest: 1B OOB in verify scratch caught");
        ctx.check(!verify_mtp_draft_and_kv(oob), "neg_selftest: 1B OOB in mtp/draft_kv caught");
        ctx.check(!verify_flashnext_scratch(oob), "neg_selftest: 1B OOB in flashnext scratch caught");
        ctx.check(!verify_multireq_and_state_pools(oob), "neg_selftest: 1B OOB in multireq/state/c1_commit caught");
        ctx.check(!verify_aql_and_kernarg_slab(oob), "neg_selftest: 1B OOB in aql/kernarg slab caught");
        ctx.check(!verify_batch_mtp_scratch_and_emitted_bounds(oob),
                  "neg_selftest: 1B OOB in batch_mtp Yprime caught");
        ctx.check(!verify_in_wgp_sampling_bounds_and_budget(oob),
                  "neg_selftest: 1B OOB in in_wgp sampling slab caught");
    }
    {
        FuzzCase ov = base;
        ov.inject_yprime_overlap_1b = true;
        ctx.check(!verify_qwen4_decode_scratch(ov), "neg_selftest: 1B Yprime/QCodes overlap caught (decode)");
        ctx.check(!verify_qwen4_verify_scratch(ov), "neg_selftest: 1B Yprime/QCodes overlap caught (verify)");
        ctx.check(!verify_mtp_draft_and_kv(ov), "neg_selftest: 1B EmbedProj/Yprime overlap caught (mtp)");
        ctx.check(!verify_batch_mtp_scratch_and_emitted_bounds(ov),
                  "neg_selftest: 1B Embed/Split2 Yprime overlap caught (batch_mtp)");
    }
    {
        FuzzCase bem = base;
        bem.inject_batch_mtp_emitted_overflow = true;
        ctx.check(!verify_batch_mtp_scratch_and_emitted_bounds(bem),
                  "neg_selftest: batch_mtp emitted_cap overflow caught");
    }
    {
        FuzzCase stb = base;
        stb.burst = 32u;
        stb.inject_sampling_trace_oob = true;
        ctx.check(!verify_in_wgp_sampling_bounds_and_budget(stb),
                  "neg_selftest: in_wgp sampling trace_rows OOB caught");
    }
    {
        ctx.check(mcu::kMcuMultiWgpMaxRows == 16u,
                  "neg_selftest: kMcuMultiWgpMaxRows == 16");
        FuzzCase m16_samp = base;
        m16_samp.k_drafts = 15u;
        m16_samp.burst = 16u;
        ctx.check(verify_in_wgp_sampling_bounds_and_budget(m16_samp),
                  "neg_selftest: in_wgp sampling M=16 cand_logits fits within 16 rows");
        FuzzCase m16_trace = m16_samp;
        m16_trace.burst = 32u;
        ctx.check(verify_in_wgp_sampling_bounds_and_budget(m16_trace),
                  "neg_selftest: in_wgp sampling M=16 trace_rows=272 fits");
        FuzzCase m16_trace_oob = m16_trace;
        m16_trace_oob.inject_sampling_trace_oob = true;
        ctx.check(!verify_in_wgp_sampling_bounds_and_budget(m16_trace_oob),
                  "neg_selftest: in_wgp sampling M=16 trace_rows OOB caught");
    }
    {
        FuzzCase swb = base;
        swb.inject_sampling_work_budget_overflow = true;
        ctx.check(!verify_in_wgp_sampling_bounds_and_budget(swb),
                  "neg_selftest: single-WGP stochastic sampling work-budget hazard caught");
    }
    {
        FuzzCase m16 = base;
        m16.mtp_draft_rows = k::kQwen4_35bMtpMaxM;
        ctx.check(verify_mtp_draft_and_kv(m16),
                  "neg_selftest: mtp_draft M=16 dense routed P1 prequant fits within 8 MiB scratch");
        FuzzCase m16_sparse = m16;
        m16_sparse.inject_mtp_p1_sparse_overflow = true;
        ctx.check(!verify_mtp_draft_and_kv(m16_sparse),
                  "neg_selftest: mtp_draft M=16 sparse routed P1 prequant overflow caught");
    }
    {
        FuzzCase rov = base;
        rov.inject_ring_meta_overlap_1b = true;
        ctx.check(!verify_multireq_and_state_pools(rov), "neg_selftest: 1B output ring/metadata overlap caught");
    }
    {
        FuzzCase cov = base;
        cov.inject_chain_overlap = true;
        ctx.check(!verify_aql_and_kernarg_slab(cov), "neg_selftest: kernarg/McuChainRec overlap caught");
    }
    {
        uint32_t u32_out = 0u;
        std::size_t sz_out = 0u;
        ctx.check(!checked_add_u32(0xFFFFFFFFu, 1u, u32_out), "neg_selftest: u32 add overflow caught");
        ctx.check(!checked_mul_u32(0x10000u, 0x10000u, u32_out), "neg_selftest: u32 mul overflow caught");
        ctx.check(!checked_add_sz(std::numeric_limits<std::size_t>::max(), 1u, sz_out),
                  "neg_selftest: size_t add overflow caught");
        ctx.check(!checked_mul_sz(std::numeric_limits<std::size_t>::max() / 2u + 1u, 2u, sz_out),
                  "neg_selftest: size_t mul overflow caught");
    }
    {
        mcu::McuMultiReqPlanSpec bad{};
        bad.table.capacity = 2u;
        bad.table.output_ring_cap = 64u;
        bad.table.max_gdn_slots = 4u;
        bad.table.max_kv_pages = 32u;
        bad.table.max_output_slots = 4u;
        bad.table.slots.resize(2u);
        for (uint32_t i = 0u; i < 2u; ++i) {
            auto& s = bad.table.slots[i];
            s.active = true;
            s.seq_id = 10u + i;
            s.gdn_state_slot = i;
            s.output_ring_slot = i;
            s.output_ring_pos = 0u;
            s.active_rows = 1u;
            s.kv_pages = {5u};
            s.kv_write_page = 5u;
        }
        bad.table.active_mask = bad.table.compute_active_mask();
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::SlotAliasingConflict,
                  "neg_selftest: shared KV page aliasing caught");
    }
}

void test_12000_pattern_fuzz(shelf_test::TestContext& ctx) {
    constexpr uint32_t kFuzzPatterns = 12000u;
    constexpr uint32_t kSplitsTable[3] = {1u, 2u, 4u};
    constexpr uint32_t kPpBoundaryTable[10] = {
        1u, 15u, 16u, 17u, 255u, 1024u, 4096u, 32768u, 65536u, 131072u
    };

    Rng64 rng;
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t passed_patterns = 0u;

    for (uint32_t iter = 0u; iter < kFuzzPatterns; ++iter) {
        FuzzCase fc{};
        fc.c = rng.range_u32(1u, 16u);
        fc.m_rows = (iter < 64u) ? (iter + 1u) : rng.range_u32(1u, 64u);
        fc.pp = (iter % 10u == 0u) ? kPpBoundaryTable[(iter / 10u) % 10u]
                                   : rng.range_u32(1u, 131072u);
        fc.k_drafts = rng.range_u32(1u, 3u);
        fc.mtp_draft_rows = (iter < k::kQwen4_35bMtpMaxM)
            ? (iter + 1u)
            : rng.range_u32(1u, k::kQwen4_35bMtpMaxM);
        fc.burst = rng.range_u32(1u, 32u);
        fc.page_tokens = 16u;
        fc.mtp_window = (rng.next() & 1ull) ? 4096u : 0u;
        fc.max_tokens = rng.range_u32(1u, 3u);
        fc.splits = kSplitsTable[rng.range_u32(0u, 2u)];
        fc.shared_wgp = (rng.next() & 1ull) != 0ull;
        fc.grid_blocks = fc.shared_wgp ? 128u : 124u;
        fc.chain_enabled = (rng.next() & 1ull) != 0ull;
        fc.ring_cap = mcu::kMultiReqDefaultOutputRingCap;

        uint32_t mask = 0u;
        uint32_t picked = 0u;
        uint32_t guard = 0u;
        while (picked < fc.c && guard < 128u) {
            const uint32_t bit = rng.range_u32(0u, 15u);
            if ((mask & (1u << bit)) == 0u) {
                mask |= (1u << bit);
                ++picked;
            }
            ++guard;
        }
        if (mask == 0u) mask = 1u;
        fc.slot_mask = mask;

        if (!verify_full_case(fc)) {
            std::fprintf(stderr,
                         "FAIL fuzz iter=%u c=%u M=%u pp=%u K=%u burst=%u win=%u max_tok=%u splits=%u mask=0x%x\n",
                         iter, fc.c, fc.m_rows, fc.pp, fc.k_drafts, fc.burst,
                         fc.mtp_window, fc.max_tokens, fc.splits, fc.slot_mask);
            ctx.check(false, "fuzz pattern failed bounds/disjoint check");
            return;
        }
        ++passed_patterns;
    }

    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("[fuzz] patterns=%u passed=%u elapsed_ms=%lld\n",
                kFuzzPatterns, passed_patterns, static_cast<long long>(elapsed_ms));
    ctx.check(passed_patterns == kFuzzPatterns, "all 12000 deterministic fuzz patterns passed");
    ctx.check(elapsed_ms < 3000, "12000 fuzz patterns completed within 3000 ms budget");
}

}

int main() {
    shelf_test::TestContext ctx;
    test_negative_self_checks(ctx);
    test_12000_pattern_fuzz(ctx);
    return ctx.finish("test_gpu_mcu_bounds_fuzz_cpu");
}
