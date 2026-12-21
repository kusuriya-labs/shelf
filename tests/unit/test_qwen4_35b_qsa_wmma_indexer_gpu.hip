#include "shelf/models/qwen4/kernels/qwen4_35b/detail/common_device.h"
#include "support/test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace shelf::kernel;
using shelf::bf16_t;

__global__ __launch_bounds__(256) void kernel_topk_ref(
    const uint32_t* scores, uint32_t visible, uint32_t complete, uint32_t max_blocks,
    uint32_t top_k, uint32_t* dst_blocks, uint32_t* dst_cnt) {
    __shared__ Qwen4VerifySharedMem s;
    qsa_cta_local_topk(scores, visible, complete, max_blocks, top_k, dst_blocks, dst_cnt, s, threadIdx.x);
}

template <bool kCache>
__global__ __launch_bounds__(256) void kernel_topk_fast(
    const uint32_t* scores, uint32_t visible, uint32_t complete, uint32_t max_blocks,
    uint32_t top_k, uint32_t* dst_blocks, uint32_t* dst_cnt) {
    __shared__ Qwen4VerifySharedMem s;
    qsa_cta_local_topk_fast<kCache>(
        scores, visible, complete, max_blocks, top_k, dst_blocks, dst_cnt, s, threadIdx.x);
}

__global__ __launch_bounds__(256) void kernel_score_ref(
    Qwen4_35bMegakernelArgs args, Qwen4_35bLayerDesc ld, const bf16_t* shared_idx_q,
    uint32_t* scores_out, uint32_t row_stride, uint64_t lo, uint64_t hi, uint32_t n_rows) {
    __shared__ Qwen4VerifySharedMem s;
    qsa_score_rows_parallel(
        args, ld, shared_idx_q, scores_out, row_stride, lo, hi, 0u, n_rows,
        blockIdx.x, gridDim.x, s, threadIdx.x);
}

__global__ __launch_bounds__(256) void kernel_score_runs(
    Qwen4_35bMegakernelArgs args, Qwen4_35bLayerDesc ld, const bf16_t* shared_idx_q,
    uint32_t* scores_out, uint32_t row_stride, const uint32_t* grp_pack,
    const uint32_t* grp_out_pack, const uint8_t* grp_cnt, uint32_t num_groups) {
    __shared__ Qwen4VerifySharedMem s;
    qsa_score_runs_parallel(
        args, ld, shared_idx_q, scores_out, row_stride, grp_pack, grp_out_pack,
        grp_cnt, num_groups, blockIdx.x, gridDim.x, s, threadIdx.x);
}

__global__ __launch_bounds__(256) void kernel_quant_rotg4_kv(
    Qwen4_35bMegakernelArgs args, const bf16_t* k_in, const bf16_t* v_in, uint32_t n_tok) {
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (warp >= 2u) return;
    const bool is_k = (warp == 0u);
    const uint32_t pt = args.rotg4_page_tokens;
    const uint32_t pg = t / pt;
    const uint32_t tok_in_pg = t % pt;
    const uint32_t phys = args.table.block_tables[pg];
    const uint32_t kv_head = 0u;
    float x[8];
    const bf16_t* src = (is_k ? k_in : v_in) + static_cast<size_t>(t) * 256u + lane * 8u;
    const uint32_t salt = is_k ? rot::kSaltKQ : rot::kSaltVO;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        x[j] = bf16_ptr(src + j) * rot::sign_of(lane * 8u + j, salt);
    }
    rot::wht32_warp(x, lane);
    uint32_t sid = 0xFFFFFFFFu;
    if (args.rotg4_format.sink_tokens > 0u && t < args.rotg4_format.sink_tokens &&
        args.rotg4_page_sink_ids != nullptr && tok_in_pg < args.rotg4_sink_slot_tokens) {
        sid = args.rotg4_page_sink_ids[phys];
    }
    if (sid < args.rotg4_sink_slots) {
        const uint64_t soff =
            static_cast<uint64_t>(sid) * args.rotg4_sink_slot_tokens * args.rotg4_kv_heads * 256u +
            static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads * 256u + lane * 8u;
        uint16_t* dst = (is_k ? args.k_rotg4_sink_pool_mut : args.v_rotg4_sink_pool_mut) + soff;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) dst[j] = __half_as_ushort(__float2half(x[j]));
        return;
    }
    const uint32_t bits = is_k ? args.rotg4_format.k_bits : 4u;
    const uint32_t slot_bytes = (bits == 5u) ? 168u : 136u;
    const uint64_t gvec = (static_cast<uint64_t>(phys) * pt + tok_in_pg) * args.rotg4_kv_heads + kv_head;
    uint8_t* slot_ptr = (is_k ? args.k_rotg4_pool_mut : args.v_rotg4_pool_mut) + gvec * slot_bytes;
    const uint32_t g = lane >> 2u;
    float sq = 0.0f, amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sq += x[j] * x[j];
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const float rms_g = sqrtf(rot::sub4_sum(sq) * (1.0f / 32.0f) + 1e-12f);
    const float amax_g = rot::sub4_max(amax);
    uint32_t p4 = 0u, m8 = 0u, final_rg = 0u, final_mode = 0u;
    uint16_t final_h16 = 0u;
    if (bits == 5u) {
        const float best_s = rms_g;
        const float sv = rot::groups_max(best_s);
        const __half hv = __float2half(fminf(sv, 65504.0f));
        const float svq = __half2float(hv);
        uint32_t rg = svq > 0.0f ? static_cast<uint32_t>(min(63, max(0, static_cast<int>(lrintf(63.0f * (best_s / svq)))))) : 0u;
        final_rg = rg;
        final_mode = 0u;
        final_h16 = static_cast<uint16_t>(__half_as_ushort(hv) & 0x7FFFu);
        const float invf = 1.0f / fmaxf(svq * (static_cast<float>(rg) * rot::kInv63), 1e-12f);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t c = rot::nearest_g5(x[j] * invf);
            p4 |= (c & 0xFu) << (j * 4u);
            m8 |= ((c >> 4u) & 1u) << j;
        }
    } else {
        const bool use_mr = ((t & 1u) != 0u);
        if (use_mr) {
            const float s1 = amax_g / rot::kMidRiseMaxF32;
            const float sv1 = rot::groups_max(s1);
            const __half hv1 = __float2half(fminf(sv1, 65504.0f));
            const float sv1q = __half2float(hv1);
            const uint32_t rg1 = sv1q > 0.0f ? static_cast<uint32_t>(min(63, max(0, static_cast<int>(lrintf(63.0f * (s1 / sv1q)))))) : 0u;
            final_mode = 1u;
            final_rg = rg1;
            final_h16 = static_cast<uint16_t>(__half_as_ushort(hv1) & 0x7FFFu);
            const float invf = 1.0f / fmaxf((sv1q * (static_cast<float>(rg1) * rot::kInv63)) * rot::kInv55, 1e-12f);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) p4 |= (rot::nearest_m4(x[j] * invf) & 0xFu) << (j * 4u);
        } else {
            const float s0 = rms_g;
            const float sv0 = rot::groups_max(s0);
            const __half hv0 = __float2half(fminf(sv0, 65504.0f));
            const float sv0q = __half2float(hv0);
            const uint32_t rg0 = sv0q > 0.0f ? static_cast<uint32_t>(min(63, max(0, static_cast<int>(lrintf(63.0f * (s0 / sv0q)))))) : 0u;
            final_mode = 0u;
            final_rg = rg0;
            final_h16 = static_cast<uint16_t>(__half_as_ushort(hv0) & 0x7FFFu);
            const float invf = 1.0f / fmaxf(sv0q * (static_cast<float>(rg0) * rot::kInv63), 1e-12f);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) p4 |= (rot::nearest_g4(x[j] * invf) & 0xFu) << (j * 4u);
        }
    }
    reinterpret_cast<uint32_t*>(slot_ptr)[lane] = p4;
    if (bits == 5u) {
        const uint32_t sub_l = lane & 3u;
        uint32_t mw = m8 << (sub_l * 8u);
        mw |= __shfl_xor(mw, 1, 32);
        mw |= __shfl_xor(mw, 2, 32);
        if (sub_l == 0u) reinterpret_cast<uint32_t*>(slot_ptr + 128u)[g] = mw;
    }
    const uint64_t rc = ((lane & 3u) == 0u)
        ? (static_cast<uint64_t>(final_rg & 0x3Full) << (g * 6u)) : 0ull;
    uint32_t rlo = static_cast<uint32_t>(rc), rhi = static_cast<uint32_t>(rc >> 32u);
    rlo |= __shfl_xor(rlo, 4, 32); rlo |= __shfl_xor(rlo, 8, 32); rlo |= __shfl_xor(rlo, 16, 32);
    rhi |= __shfl_xor(rhi, 4, 32); rhi |= __shfl_xor(rhi, 8, 32); rhi |= __shfl_xor(rhi, 16, 32);
    if (lane == 0u) {
        const uint64_t hdr = static_cast<uint64_t>(final_h16) |
            (static_cast<uint64_t>(final_mode & 1u) << 15u) |
            ((static_cast<uint64_t>(rlo) | (static_cast<uint64_t>(rhi) << 32u)) << 16u);
        rot::store_rotg4_hdr(slot_ptr, slot_bytes, hdr);
    }
}

template <bool kLowVgpr>
__global__ __launch_bounds__(256) void kernel_rotg4_wmma_splits(
    Qwen4_35bMegakernelArgs args, Qwen4_35bLayerDesc ld, const bf16_t* q_rot,
    float* partials, uint32_t visible_tok, uint32_t sel_cnt, uint32_t splits) {
    __shared__ Qwen4VerifySharedMem s;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s.tile = 0u;
    lds_barrier();
    const uint32_t cta = blockIdx.x;
    const uint32_t sb_begin = (cta * sel_cnt) / splits;
    const uint32_t sb_end = ((cta + 1u) * sel_cnt) / splits;
    const uint32_t complete = visible_tok / args.qsa_compress_ratio;
    const uint32_t vis_blks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    rotg4_wmma_attn_cta<kLowVgpr>(
        args, ld, q_rot, partials, cta, 0u, 0u, 0u, 0u, visible_tok, complete, vis_blks,
        true, sb_begin, sb_end, true, 1.0f / sqrtf(256.0f), s, tid);
}

__global__ __launch_bounds__(256) void kernel_rotg4_scalar_splits(
    Qwen4_35bMegakernelArgs args, Qwen4_35bLayerDesc ld, const bf16_t* q_rot,
    float* partials, uint32_t visible_tok, uint32_t sel_cnt, uint32_t splits) {
    __shared__ Qwen4VerifySharedMem s;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s.tile = 0u;
    lds_barrier();
    const uint32_t cta = blockIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t sb_begin = (cta * sel_cnt) / splits;
    const uint32_t sb_end = ((cta + 1u) * sel_cnt) / splits;
    float* dst = partials + (static_cast<size_t>(cta) * 8u + warp) * kRotG4PartialFloats;
    if (sb_begin >= sb_end) {
        if (lane == 0u) { dst[0] = -1e30f; dst[1] = 0.0f; }
        return;
    }
    const float attn_scale = 1.0f / sqrtf(256.0f);
    float q_reg[8];
    const bf16_t* qp = q_rot + static_cast<size_t>(warp) * 256u + lane * 8u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] = bf16_ptr(qp + j) * rot::sign_of(lane * 8u + j, rot::kSaltKQ);
    rot::wht32_warp(q_reg, lane);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] *= attn_scale;
    const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
    const uint32_t pt = args.rotg4_page_tokens;
    const float g4_lut = rot::kG4F32[lane & 15u];
    const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
    const uint64_t sink_elems_slot = static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
    float o_acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run = -1e30f, l_run = 0.0f;
    for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
        const uint32_t tok0 = sb * args.qsa_compress_ratio;
        if (tok0 >= visible_tok) continue;
        const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
            ? (visible_tok - tok0) : args.qsa_compress_ratio;
        for (uint32_t c = 0u; c < cells; ++c) {
            const uint32_t kpos = tok0 + c;
            const uint32_t pg_idx = kpos / pt;
            const uint32_t tok_in_pg = kpos % pt;
            const uint32_t phys = args.table.block_tables[pg_idx];
            uint32_t sid = 0xFFFFFFFFu;
            if (args.rotg4_format.sink_tokens > 0u && kpos < args.rotg4_format.sink_tokens &&
                tok_in_pg < args.rotg4_sink_slot_tokens) {
                sid = args.rotg4_page_sink_ids[phys];
            }
            const bool use_sink = (sid < args.rotg4_sink_slots);
            const uint64_t gvec = (static_cast<uint64_t>(phys) * pt + tok_in_pg) * args.rotg4_kv_heads;
            rotg4_attn_step(
                args, 0u, 0u, lane, g, k_slot_bytes, sink_elems_tok, sink_elems_slot,
                tok_in_pg, sid, use_sink,
                args.k_rotg4_pool + gvec * k_slot_bytes,
                args.v_rotg4_pool + gvec * 136u,
                g4_lut, q_reg, m_run, l_run, o_acc);
        }
    }
    if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
    if (l_run > 0.0f) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) dst[2u + lane * 8u + j] = o_acc[j];
    }
}

__global__ __launch_bounds__(256) void kernel_reduce_rotg4(
    const float* partials, uint32_t splits, float* out) {
    __shared__ Qwen4VerifySharedMem s;
    const uint32_t tid = threadIdx.x;
    const uint32_t qh = blockIdx.x;
    float gm = -1e30f, gl = 0.0f, go = 0.0f;
    for (uint32_t sp = 0u; sp < splits; ++sp) {
        const float* p = partials + (static_cast<size_t>(sp) * 8u + qh) * kRotG4PartialFloats;
        const float ms = p[0], ls = p[1];
        if (ls <= 0.0f || ms <= -1e29f) continue;
        const float os = p[2u + tid];
        if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
        else {
            const float mn = fmaxf(gm, ms);
            const float ao = expf(gm - mn), as = expf(ms - mn);
            go = go * ao + os * as;
            gl = gl * ao + ls * as;
            gm = mn;
        }
    }
    float val = gl > 0.0f ? (go / gl) : 0.0f;
#pragma unroll
    for (uint32_t half = 1u; half < 32u; half <<= 1u) {
        const float other = __shfl_xor(val, half, 32);
        val = ((tid & half) != 0u) ? (other - val) : (val + other);
    }
    for (uint32_t half = 32u; half < 256u; half <<= 1u) {
        s.red[tid] = val;
        lds_barrier();
        const float other = s.red[tid ^ half];
        lds_barrier();
        val = ((tid & half) != 0u) ? (other - val) : (val + other);
    }
    out[qh * 256u + tid] = (val * rot::kInvSqrt256) * rot::sign_of(tid, rot::kSaltVO);
}

void test_phys_split_bijection(shelf_test::TestContext& ctx) {
    for (uint32_t grid : {124u, 128u}) {
        for (uint32_t kv : {1u, 2u}) {
            for (uint32_t batch = 1u; batch <= grid / kv; ++batch) {
                const uint32_t groups = batch * kv;
                const uint32_t base = grid / groups;
                const uint32_t rem = grid - groups * base;
                const uint32_t big_ctas = rem * (base + 1u);
                std::vector<uint32_t> seen(grid, 0u);
                for (uint32_t cta = 0u; cta < grid; ++cta) {
                    const QsaPhysSplit ps = qsa_phys_split(groups, cta, grid);
                    const uint32_t g_splits = (ps.group < rem) ? (base + 1u) : base;
                    const uint32_t first = (ps.group < rem)
                        ? (ps.group * (base + 1u))
                        : (big_ctas + (ps.group - rem) * base);
                    ctx.check(ps.group < groups && ps.splits == g_splits && ps.split < g_splits,
                              "phys_split bounds");
                    ctx.check(first + ps.split == cta, "phys_split cta bijection");
                    if (first + ps.split < grid) ++seen[first + ps.split];
                }
                ctx.check(std::all_of(seen.begin(), seen.end(), [](uint32_t x) { return x == 1u; }),
                          "phys_split exact coverage");
            }
        }
    }
}

void test_topk_exact_parity(shelf_test::TestContext& ctx) {
    constexpr uint32_t kMaxVis = 32768u;
    constexpr uint32_t kCap = kQwen4_35bIdxTopK + 1u;
    uint32_t* d_scores = nullptr;
    uint32_t* d_ref = nullptr;
    uint32_t* d_fast = nullptr;
    uint32_t* d_ref_cnt = nullptr;
    uint32_t* d_fast_cnt = nullptr;
    ctx.check(hipMalloc(&d_scores, kMaxVis * sizeof(uint32_t)) == hipSuccess, "malloc scores");
    ctx.check(hipMalloc(&d_ref, kCap * sizeof(uint32_t)) == hipSuccess, "malloc ref");
    ctx.check(hipMalloc(&d_fast, kCap * sizeof(uint32_t)) == hipSuccess, "malloc fast");
    ctx.check(hipMalloc(&d_ref_cnt, sizeof(uint32_t)) == hipSuccess, "malloc ref_cnt");
    ctx.check(hipMalloc(&d_fast_cnt, sizeof(uint32_t)) == hipSuccess, "malloc fast_cnt");

    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> dist(0.0f, 100.0f);
    for (uint32_t vis : {513u, 514u, 1024u, 2048u, 2049u, 4096u, kMaxVis}) {
        for (int pattern = 0; pattern < 4; ++pattern) {
            std::vector<uint32_t> h_scores(vis);
            for (uint32_t i = 0u; i < vis; ++i) {
                float v = 0.0f;
                if (pattern == 0) v = dist(rng);
                else if (pattern == 1) v = static_cast<float>(rng() % 5u) * 1.25f;
                else if (pattern == 2) v = 0.0f;
                else v = static_cast<float>((i * 17u) % 64u);
                uint32_t bits = 0u;
                std::memcpy(&bits, &v, sizeof(bits));
                h_scores[i] = v > 0.0f ? bits : 0u;
            }
            ctx.check(hipMemcpy(d_scores, h_scores.data(), vis * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess, "h2d scores");
            std::vector<uint32_t> order(vis);
            for (uint32_t i = 0u; i < vis; ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return h_scores[a] > h_scores[b];
            });
            for (uint32_t top_k : {0u, 1u, kQwen4_35bIdxTopK}) {
                std::vector<uint32_t> expected(order.begin(), order.begin() + top_k);
                std::sort(expected.begin(), expected.end());
                for (uint32_t extra : {0u, 1u}) {
                    kernel_topk_ref<<<1, 256>>>(d_scores, vis, vis, vis + extra, top_k, d_ref, d_ref_cnt);
                    if (vis <= 2048u) {
                        kernel_topk_fast<true><<<1, 256>>>(d_scores, vis, vis, vis + extra, top_k, d_fast, d_fast_cnt);
                    } else {
                        kernel_topk_fast<false><<<1, 256>>>(d_scores, vis, vis, vis + extra, top_k, d_fast, d_fast_cnt);
                    }
                    ctx.check(hipDeviceSynchronize() == hipSuccess, "sync topk");
                    uint32_t ref_cnt = 0u, fast_cnt = 0u;
                    std::vector<uint32_t> h_ref(kCap, 0u), h_fast(kCap, 0u);
                    ctx.check(hipMemcpy(&ref_cnt, d_ref_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h ref_cnt");
                    ctx.check(hipMemcpy(&fast_cnt, d_fast_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h fast_cnt");
                    ctx.check(hipMemcpy(h_ref.data(), d_ref, kCap * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h ref");
                    ctx.check(hipMemcpy(h_fast.data(), d_fast, kCap * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h fast");
                    ctx.check(ref_cnt == fast_cnt, "topk count exact match");
                    bool all_eq = (ref_cnt == fast_cnt);
                    for (uint32_t j = 0u; j < std::min(ref_cnt, kCap); ++j) {
                        if (h_ref[j] != h_fast[j]) { all_eq = false; break; }
                    }
                    ctx.check(all_eq, "topk block list 100% bit-exact match");
                    ctx.check(fast_cnt == top_k + extra &&
                              std::equal(expected.begin(), expected.end(), h_fast.begin()) &&
                              (!extra || h_fast[top_k] == vis), "stable descending score and ascending block ID");
                }
            }
        }
    }
    (void)hipFree(d_scores);
    (void)hipFree(d_ref);
    (void)hipFree(d_fast);
    (void)hipFree(d_ref_cnt);
    (void)hipFree(d_fast_cnt);
}

void test_score_runs_exact_parity(shelf_test::TestContext& ctx) {
    constexpr uint32_t kRows = 12u;
    constexpr uint32_t kSeqs = 4u;
    constexpr uint32_t kMaxBlks = 1024u;
    constexpr uint32_t kStride = 1024u;
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<uint32_t> h_slots = {0u, 0u, 0u, 1u, 1u, 1u, 2u, 2u, 2u, 2u, 3u, 3u};
    std::vector<uint32_t> h_pos = {2047u, 2048u, 2051u, 2500u, 2501u, 2502u, 3000u, 3001u, 3002u, 3003u, 2200u, 2201u};
    std::vector<uint32_t> h_grp_pack = {
        0u | (1u << 8u) | (2u << 16u),
        3u | (4u << 8u) | (5u << 16u),
        6u | (7u << 8u) | (8u << 16u) | (9u << 24u),
        10u | (11u << 8u),
    };
    std::vector<uint8_t> h_grp_cnt = {3u, 3u, 4u, 2u};

    std::vector<bf16_t> h_idx_q(kRows * 512u);
    for (auto& x : h_idx_q) {
        const __hip_bfloat16 b = __float2bfloat16(dist(rng));
        uint16_t raw = 0u;
        std::memcpy(&raw, &b, sizeof(raw));
        x.data = raw;
    }

    uint32_t* d_slots = nullptr;
    uint32_t* d_pos = nullptr;
    bf16_t* d_idx_q = nullptr;
    uint32_t* d_grp_pack = nullptr;
    uint8_t* d_grp_cnt = nullptr;
    uint32_t* d_ref = nullptr;
    uint32_t* d_run = nullptr;
    ctx.check(hipMalloc(&d_slots, kRows * sizeof(uint32_t)) == hipSuccess, "malloc slots");
    ctx.check(hipMalloc(&d_pos, kRows * sizeof(uint32_t)) == hipSuccess, "malloc pos");
    ctx.check(hipMalloc(&d_idx_q, h_idx_q.size() * sizeof(bf16_t)) == hipSuccess, "malloc idx_q");
    ctx.check(hipMalloc(&d_grp_pack, h_grp_pack.size() * sizeof(uint32_t)) == hipSuccess, "malloc grp_pack");
    ctx.check(hipMalloc(&d_grp_cnt, h_grp_cnt.size()) == hipSuccess, "malloc grp_cnt");
    ctx.check(hipMalloc(&d_ref, kRows * kStride * sizeof(uint32_t)) == hipSuccess, "malloc sc_ref");
    ctx.check(hipMalloc(&d_run, kRows * kStride * sizeof(uint32_t)) == hipSuccess, "malloc sc_run");
    ctx.check(hipMemcpy(d_slots, h_slots.data(), kRows * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess, "h2d slots");
    ctx.check(hipMemcpy(d_pos, h_pos.data(), kRows * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess, "h2d pos");
    ctx.check(hipMemcpy(d_idx_q, h_idx_q.data(), h_idx_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d idx_q");
    ctx.check(hipMemcpy(d_grp_pack, h_grp_pack.data(), h_grp_pack.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess, "h2d grp_pack");
    ctx.check(hipMemcpy(d_grp_cnt, h_grp_cnt.data(), h_grp_cnt.size(), hipMemcpyHostToDevice) == hipSuccess, "h2d grp_cnt");

    for (uint32_t dt : {detail::qsa::kQsaIndexBf16, detail::qsa::kQsaIndexInt8Scaled}) {
        void* d_pooled = nullptr;
        uint16_t* d_scales = nullptr;
        if (dt == detail::qsa::kQsaIndexBf16) {
            std::vector<bf16_t> h_pk(kSeqs * kMaxBlks * 128u);
            for (auto& x : h_pk) {
                const __hip_bfloat16 b = __float2bfloat16(dist(rng));
                uint16_t raw = 0u;
                std::memcpy(&raw, &b, sizeof(raw));
                x.data = raw;
            }
            ctx.check(hipMalloc(&d_pooled, h_pk.size() * sizeof(bf16_t)) == hipSuccess, "malloc pk bf16");
            ctx.check(hipMemcpy(d_pooled, h_pk.data(), h_pk.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d pk bf16");
        } else {
            std::vector<int8_t> h_pk(kSeqs * kMaxBlks * 128u);
            for (auto& x : h_pk) x = static_cast<int8_t>((rng() % 255u) - 127);
            std::vector<uint16_t> h_sc(kSeqs * kMaxBlks);
            for (auto& x : h_sc) {
                const __half h = __float2half(0.01f + 0.05f * std::fabs(dist(rng)));
                x = __half_as_ushort(h);
            }
            ctx.check(hipMalloc(&d_pooled, h_pk.size()) == hipSuccess, "malloc pk i8");
            ctx.check(hipMalloc(&d_scales, h_sc.size() * sizeof(uint16_t)) == hipSuccess, "malloc sc i8");
            ctx.check(hipMemcpy(d_pooled, h_pk.data(), h_pk.size(), hipMemcpyHostToDevice) == hipSuccess, "h2d pk i8");
            ctx.check(hipMemcpy(d_scales, h_sc.data(), h_sc.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d sc i8");
        }
        ctx.check(hipMemset(d_ref, 0, kRows * kStride * sizeof(uint32_t)) == hipSuccess, "zero ref");
        ctx.check(hipMemset(d_run, 0, kRows * kStride * sizeof(uint32_t)) == hipSuccess, "zero run");

        Qwen4_35bMegakernelArgs args{};
        args.slots = d_slots;
        args.positions = d_pos;
        args.qsa_compress_ratio = 4u;
        args.qsa_max_blocks = kMaxBlks;
        args.qsa_top_k = 512u;
        args.qsa_scale = 1.0f / std::sqrt(128.0f);
        args.qsa_state.pooled_base = static_cast<bf16_t*>(d_pooled);
        args.qsa_state.pooled_scales_base = d_scales;
        args.qsa_state.num_qsa_states = 1u;
        args.qsa_state.max_blocks = kMaxBlks;
        args.qsa_state.max_sequences = kSeqs;
        args.qsa_state.index_dtype = static_cast<shelf::state::QsaIndexDType>(dt);
        Qwen4_35bLayerDesc ld{};
        ld.state_index = 0u;

        uint64_t lo = 0ull, hi = 0ull;
        for (uint32_t r = 0u; r < kRows; ++r) {
            if (r < 8u) lo |= static_cast<uint64_t>(r) << (r * 8u);
            else hi |= static_cast<uint64_t>(r) << ((r - 8u) * 8u);
        }
        kernel_score_ref<<<128, 256>>>(args, ld, d_idx_q, d_ref, kStride, lo, hi, kRows);
        kernel_score_runs<<<128, 256>>>(args, ld, d_idx_q, d_run, kStride, d_grp_pack, d_grp_pack, d_grp_cnt, 4u);
        ctx.check(hipDeviceSynchronize() == hipSuccess, "sync score");

        std::vector<uint32_t> h_ref(kRows * kStride), h_run(kRows * kStride);
        ctx.check(hipMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h ref");
        ctx.check(hipMemcpy(h_run.data(), d_run, h_run.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h run");
        bool exact = true;
        for (uint32_t r = 0u; r < kRows; ++r) {
            const uint32_t vis = (h_pos[r] + 1u) / 4u;
            for (uint32_t b = 0u; b < vis; ++b) {
                if (h_ref[r * kStride + b] != h_run[r * kStride + b]) { exact = false; break; }
            }
        }
        ctx.check(exact, dt == detail::qsa::kQsaIndexBf16
                             ? "score_runs bf16 100% bit-exact"
                             : "score_runs int8_scaled 100% bit-exact");
        (void)hipFree(d_pooled);
        if (d_scales) (void)hipFree(d_scales);
    }
    (void)hipFree(d_slots);
    (void)hipFree(d_pos);
    (void)hipFree(d_idx_q);
    (void)hipFree(d_grp_pack);
    (void)hipFree(d_grp_cnt);
    (void)hipFree(d_ref);
    (void)hipFree(d_run);
}

void test_rotg4_wmma_parity(shelf_test::TestContext& ctx) {
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kMaxTokens = 32768u;
    constexpr uint32_t kNumPages = kMaxTokens / kPageTokens;
    std::mt19937 rng(12345u);
    std::normal_distribution<float> nd(0.0f, 0.8f);

    std::vector<bf16_t> h_q(8u * 256u), h_k(kMaxTokens * 256u), h_v(kMaxTokens * 256u);
    auto fill_bf16 = [&](std::vector<bf16_t>& vec) {
        for (auto& x : vec) {
            const __hip_bfloat16 b = __float2bfloat16(nd(rng));
            uint16_t raw = 0u;
            std::memcpy(&raw, &b, sizeof(raw));
            x.data = raw;
        }
    };
    fill_bf16(h_q);
    fill_bf16(h_k);
    fill_bf16(h_v);

    std::vector<uint32_t> h_bt(kNumPages);
    std::vector<uint32_t> h_sink_ids(kNumPages, 0xFFFFFFFFu);
    for (uint32_t p = 0u; p < kNumPages; ++p) h_bt[p] = (p * 7u + 3u) % kNumPages;
    h_sink_ids[h_bt[0]] = 0u;

    bf16_t* d_q = nullptr;
    bf16_t* d_k_raw = nullptr;
    bf16_t* d_v_raw = nullptr;
    uint32_t* d_bt = nullptr;
    uint32_t* d_sink_ids = nullptr;
    uint16_t* d_ksink = nullptr;
    uint16_t* d_vsink = nullptr;
    float* d_part_w = nullptr;
    float* d_part_s = nullptr;
    float* d_out_w = nullptr;
    float* d_out_s = nullptr;
    ctx.check(hipMalloc(&d_q, h_q.size() * sizeof(bf16_t)) == hipSuccess, "malloc q");
    ctx.check(hipMalloc(&d_k_raw, h_k.size() * sizeof(bf16_t)) == hipSuccess, "malloc kr");
    ctx.check(hipMalloc(&d_v_raw, h_v.size() * sizeof(bf16_t)) == hipSuccess, "malloc vr");
    ctx.check(hipMalloc(&d_bt, kNumPages * sizeof(uint32_t)) == hipSuccess, "malloc bt");
    ctx.check(hipMalloc(&d_sink_ids, kNumPages * sizeof(uint32_t)) == hipSuccess, "malloc sids");
    ctx.check(hipMalloc(&d_ksink, 16u * 256u * sizeof(uint16_t)) == hipSuccess, "malloc ksink");
    ctx.check(hipMalloc(&d_vsink, 16u * 256u * sizeof(uint16_t)) == hipSuccess, "malloc vsink");
    ctx.check(hipMalloc(&d_part_w, kQwen4_35bVerifyAttnPartialSlots * 8u * kRotG4PartialFloats * sizeof(float)) == hipSuccess, "malloc pw");
    ctx.check(hipMalloc(&d_part_s, 16u * 8u * kRotG4PartialFloats * sizeof(float)) == hipSuccess, "malloc ps");
    ctx.check(hipMalloc(&d_out_w, 8u * 256u * sizeof(float)) == hipSuccess, "malloc ow");
    ctx.check(hipMalloc(&d_out_s, 8u * 256u * sizeof(float)) == hipSuccess, "malloc os");
    ctx.check(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d q");
    ctx.check(hipMemcpy(d_k_raw, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d k");
    ctx.check(hipMemcpy(d_v_raw, h_v.data(), h_v.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "h2d v");
    ctx.check(hipMemcpy(d_bt, h_bt.data(), kNumPages * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess, "h2d bt");
    ctx.check(hipMemcpy(d_sink_ids, h_sink_ids.data(), kNumPages * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess, "h2d sids");

    for (uint32_t kbits : {4u, 5u}) {
        const uint32_t k_slot_bytes = (kbits == 5u) ? 168u : 136u;
        uint8_t* d_kpool = nullptr;
        uint8_t* d_vpool = nullptr;
        ctx.check(hipMalloc(&d_kpool, static_cast<size_t>(kMaxTokens) * k_slot_bytes) == hipSuccess, "malloc kp");
        ctx.check(hipMalloc(&d_vpool, static_cast<size_t>(kMaxTokens) * 136u) == hipSuccess, "malloc vp");

        Qwen4_35bMegakernelArgs args{};
        args.table.block_tables = d_bt;
        args.table.block_table_stride = kNumPages;
        args.table.max_sequences = 1u;
        args.k_rotg4_pool = d_kpool;
        args.v_rotg4_pool = d_vpool;
        args.k_rotg4_pool_mut = d_kpool;
        args.v_rotg4_pool_mut = d_vpool;
        args.k_rotg4_sink_pool = d_ksink;
        args.v_rotg4_sink_pool = d_vsink;
        args.k_rotg4_sink_pool_mut = d_ksink;
        args.v_rotg4_sink_pool_mut = d_vsink;
        args.rotg4_page_sink_ids = d_sink_ids;
        args.rotg4_sink_slots = 1u;
        args.rotg4_sink_slot_tokens = 16u;
        args.rotg4_num_pages = kNumPages;
        args.rotg4_vram_num_pages = kNumPages;
        args.rotg4_page_tokens = kPageTokens;
        args.rotg4_kv_heads = 1u;
        args.rotg4_format.k_bits = kbits;
        args.rotg4_format.sink_tokens = 16u;
        args.qsa_compress_ratio = 4u;
        args.qsa_max_blocks = kMaxTokens / 4u;
        args.qsa_top_k = 512u;
        Qwen4_35bLayerDesc ld{};
        ld.state_index = 0u;

        kernel_quant_rotg4_kv<<<kMaxTokens, 256>>>(args, d_k_raw, d_v_raw, kMaxTokens);
        ctx.check(hipDeviceSynchronize() == hipSuccess, "quant rotg4 kv");

        for (uint32_t vis_tok : {0u, 1u, 15u, 16u, 17u, 128u, 1920u, 2048u, 4096u, kMaxTokens}) {
            const uint32_t sel_cnt = std::min(vis_tok / 4u + 1u, args.qsa_max_blocks);
            const uint32_t splits = (vis_tok == 128u) ? 16u : 8u;
            kernel_rotg4_scalar_splits<<<splits, 256>>>(args, ld, d_q, d_part_s, vis_tok, sel_cnt, splits);
            kernel_reduce_rotg4<<<8, 256>>>(d_part_s, splits, d_out_s);
            ctx.check(hipDeviceSynchronize() == hipSuccess, "sync rotg4 scalar");
            std::vector<float> h_ow(8u * 256u), h_os(8u * 256u);
            ctx.check(hipMemcpy(h_os.data(), d_out_s, h_os.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h os");

            for (int low_vgpr = 0; low_vgpr <= 1; ++low_vgpr) {
                if (low_vgpr == 0) {
                    kernel_rotg4_wmma_splits<false><<<splits, 256>>>(args, ld, d_q, d_part_w, vis_tok, sel_cnt, splits);
                } else {
                    kernel_rotg4_wmma_splits<true><<<splits, 256>>>(args, ld, d_q, d_part_w, vis_tok, sel_cnt, splits);
                }
                kernel_reduce_rotg4<<<8, 256>>>(d_part_w, splits, d_out_w);
                ctx.check(hipDeviceSynchronize() == hipSuccess, "sync rotg4 wmma");
                ctx.check(hipMemcpy(h_ow.data(), d_out_w, h_ow.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h ow");

                double dot = 0.0, nw = 0.0, ns = 0.0, max_err = 0.0;
                for (size_t i = 0u; i < h_ow.size(); ++i) {
                    dot += static_cast<double>(h_ow[i]) * static_cast<double>(h_os[i]);
                    nw += static_cast<double>(h_ow[i]) * static_cast<double>(h_ow[i]);
                    ns += static_cast<double>(h_os[i]) * static_cast<double>(h_os[i]);
                    max_err = std::max(max_err, std::fabs(static_cast<double>(h_ow[i] - h_os[i])));
                }
                const double cos_sim = dot / (std::sqrt(nw * ns) + 1e-18);
                std::printf("[rotg4_wmma] low_vgpr=%d kbits=%u vis=%u splits=%u cos_sim=%.7f max_abs_err=%.6f\n",
                            low_vgpr, kbits, vis_tok, splits, cos_sim, max_err);
                ctx.check(vis_tok == 0u ? nw == 0.0 && ns == 0.0 : cos_sim >= 0.9999 && max_err < 1e-2,
                          "rotg4 wmma parity vs scalar");
            }
        }
        for (uint16_t raw : {0x7fc0u, 0x7f80u, 0xff80u}) {
            std::vector<bf16_t> invalid(h_q.size(), bf16_t{raw});
            ctx.check(hipMemcpy(d_q, invalid.data(), invalid.size() * sizeof(bf16_t),
                                hipMemcpyHostToDevice) == hipSuccess, "non-finite query");
            kernel_rotg4_wmma_splits<true><<<1, 256>>>(args, ld, d_q, d_part_w, 17u, 5u, 1u);
            kernel_reduce_rotg4<<<8, 256>>>(d_part_w, 1u, d_out_w);
            std::vector<float> out(h_q.size());
            ctx.check(hipMemcpy(out.data(), d_out_w, out.size() * sizeof(float),
                                hipMemcpyDeviceToHost) == hipSuccess, "non-finite score reduction");
            ctx.check(std::all_of(out.begin(), out.end(), [](float v) { return v == 0.0f; }),
                      "no finite scores produce zero attention");
        }
        ctx.check(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t),
                            hipMemcpyHostToDevice) == hipSuccess, "restore query");
        (void)hipFree(d_kpool);
        (void)hipFree(d_vpool);
    }

    (void)hipFree(d_q);
    (void)hipFree(d_k_raw);
    (void)hipFree(d_v_raw);
    (void)hipFree(d_bt);
    (void)hipFree(d_sink_ids);
    (void)hipFree(d_ksink);
    (void)hipFree(d_vsink);
    (void)hipFree(d_part_w);
    (void)hipFree(d_part_s);
    (void)hipFree(d_out_w);
    (void)hipFree(d_out_s);
}

__global__ __launch_bounds__(256) void kernel_quant_rotg4_kv_multi(
    Qwen4_35bMegakernelArgs args, uint32_t state_index, uint32_t slot, uint32_t kv_head,
    const bf16_t* k_in, const bf16_t* v_in, uint32_t n_tok) {
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (warp >= 2u) return;
    const bool is_k = (warp == 0u);
    const uint32_t pt = args.rotg4_page_tokens;
    const uint32_t pg = t / pt;
    const uint32_t tok_in_pg = t % pt;
    const uint32_t* bt = args.table.block_tables + static_cast<size_t>(slot) * args.table.block_table_stride;
    const uint32_t phys = bt[pg];
    float x[8];
    const bf16_t* src = (is_k ? k_in : v_in) + static_cast<size_t>(t) * 256u + lane * 8u;
    const uint32_t salt = is_k ? rot::kSaltKQ : rot::kSaltVO;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        x[j] = bf16_ptr(src + j) * rot::sign_of(lane * 8u + j, salt);
    }
    rot::wht32_warp(x, lane);
    uint32_t sid = 0xFFFFFFFFu;
    if (args.rotg4_format.sink_tokens > 0u && t < args.rotg4_format.sink_tokens &&
        args.rotg4_page_sink_ids != nullptr && tok_in_pg < args.rotg4_sink_slot_tokens) {
        sid = args.rotg4_page_sink_ids[phys];
    }
    if (sid < args.rotg4_sink_slots) {
        const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
        const uint64_t sink_elems_slot = static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
        const uint64_t soff =
            static_cast<uint64_t>(state_index) * args.rotg4_sink_slots * sink_elems_slot +
            static_cast<uint64_t>(sid) * sink_elems_slot +
            static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
            static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
        uint16_t* dst = (is_k ? args.k_rotg4_sink_pool_mut : args.v_rotg4_sink_pool_mut) + soff;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) dst[j] = __half_as_ushort(__float2half(x[j]));
        return;
    }
    const uint32_t bits = is_k ? args.rotg4_format.k_bits : 4u;
    const uint32_t slot_bytes = (bits == 5u) ? 168u : 136u;
    bool is_host = false;
    const uint64_t gvec = rotg4_tiered_gvec(args, state_index, phys, pt, tok_in_pg, kv_head, is_host);
    uint8_t* slot_ptr = (is_k ? args.k_rotg4_pool_mut : args.v_rotg4_pool_mut) + gvec * slot_bytes;
    const uint32_t g = lane >> 2u;
    float sq = 0.0f, amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sq += x[j] * x[j];
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const float rms_g = sqrtf(rot::sub4_sum(sq) * (1.0f / 32.0f) + 1e-12f);
    const float amax_g = rot::sub4_max(amax);
    uint32_t p4 = 0u, final_rg = 0u, final_mode = 0u;
    uint16_t final_h16 = 0u;
    const bool use_mr = ((t & 1u) != 0u);
    if (use_mr) {
        const float s1 = amax_g / rot::kMidRiseMaxF32;
        const float sv1 = rot::groups_max(s1);
        const __half hv1 = __float2half(fminf(sv1, 65504.0f));
        const float sv1q = __half2float(hv1);
        const uint32_t rg1 = sv1q > 0.0f ? static_cast<uint32_t>(min(63, max(0, static_cast<int>(lrintf(63.0f * (s1 / sv1q)))))) : 0u;
        final_mode = 1u; final_rg = rg1;
        final_h16 = static_cast<uint16_t>(__half_as_ushort(hv1) & 0x7FFFu);
        const float invf = 1.0f / fmaxf((sv1q * (static_cast<float>(rg1) * rot::kInv63)) * rot::kInv55, 1e-12f);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) p4 |= (rot::nearest_m4(x[j] * invf) & 0xFu) << (j * 4u);
    } else {
        const float s0 = rms_g;
        const float sv0 = rot::groups_max(s0);
        const __half hv0 = __float2half(fminf(sv0, 65504.0f));
        const float sv0q = __half2float(hv0);
        const uint32_t rg0 = sv0q > 0.0f ? static_cast<uint32_t>(min(63, max(0, static_cast<int>(lrintf(63.0f * (s0 / sv0q)))))) : 0u;
        final_mode = 0u; final_rg = rg0;
        final_h16 = static_cast<uint16_t>(__half_as_ushort(hv0) & 0x7FFFu);
        const float invf = 1.0f / fmaxf(sv0q * (static_cast<float>(rg0) * rot::kInv63), 1e-12f);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) p4 |= (rot::nearest_g4(x[j] * invf) & 0xFu) << (j * 4u);
    }
    reinterpret_cast<uint32_t*>(slot_ptr)[lane] = p4;
    const uint64_t rc = ((lane & 3u) == 0u)
        ? (static_cast<uint64_t>(final_rg & 0x3Full) << (g * 6u)) : 0ull;
    uint32_t rlo = static_cast<uint32_t>(rc), rhi = static_cast<uint32_t>(rc >> 32u);
    rlo |= __shfl_xor(rlo, 4, 32); rlo |= __shfl_xor(rlo, 8, 32); rlo |= __shfl_xor(rlo, 16, 32);
    rhi |= __shfl_xor(rhi, 4, 32); rhi |= __shfl_xor(rhi, 8, 32); rhi |= __shfl_xor(rhi, 16, 32);
    if (lane == 0u) {
        const uint64_t hdr = static_cast<uint64_t>(final_h16) |
            (static_cast<uint64_t>(final_mode & 1u) << 15u) |
            ((static_cast<uint64_t>(rlo) | (static_cast<uint64_t>(rhi) << 32u)) << 16u);
        rot::store_rotg4_hdr(slot_ptr, slot_bytes, hdr);
    }
}

template <bool kLowVgpr>
__global__ __launch_bounds__(256) void kernel_rotg4_wmma_sparse_multi(
    Qwen4_35bMegakernelArgs args, Qwen4_35bLayerDesc ld, const bf16_t* q_rot,
    float* partials, uint32_t m, uint32_t kv_head, uint32_t slot,
    uint32_t visible_tok, uint32_t sel_cnt, uint32_t splits) {
    __shared__ Qwen4VerifySharedMem s;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s.tile = 0u;
    lds_barrier();
    const uint32_t cta = blockIdx.x;
    const uint32_t sb_begin = (cta * sel_cnt) / splits;
    const uint32_t sb_end = ((cta + 1u) * sel_cnt) / splits;
    const uint32_t complete = visible_tok / args.qsa_compress_ratio;
    const uint32_t vis_blks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    rotg4_wmma_attn_cta<kLowVgpr>(
        args, ld, q_rot, partials, cta, 0u, m, kv_head, slot, visible_tok, complete, vis_blks,
        false, sb_begin, sb_end, true, 1.0f / sqrtf(256.0f), s, tid);
}

__global__ __launch_bounds__(256) void kernel_rotg4_scalar_sparse_multi(
    Qwen4_35bMegakernelArgs args, Qwen4_35bLayerDesc ld, const bf16_t* q_rot,
    float* partials, uint32_t m, uint32_t kv_head, uint32_t slot,
    uint32_t visible_tok, uint32_t sel_cnt, uint32_t splits) {
    __shared__ Qwen4VerifySharedMem s;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) s.tile = 0u;
    lds_barrier();
    const uint32_t cta = blockIdx.x;
    const uint32_t sb_begin = (cta * sel_cnt) / splits;
    const uint32_t sb_end = ((cta + 1u) * sel_cnt) / splits;
    const uint32_t complete = visible_tok / args.qsa_compress_ratio;
    const uint32_t vis_blks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    rotg4_scalar_attn_cta(
        args, ld, q_rot, partials, cta, 0u, m, kv_head, slot, visible_tok, complete, vis_blks,
        false, sb_begin, sb_end, true, 1.0f / sqrtf(256.0f), s, tid);
}

void test_rotg4_wmma_sparse_multihead_spiky(shelf_test::TestContext& ctx) {
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kSeqs = 2u;
    constexpr uint32_t kLayers = 2u;
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kVisibleTok = 4097u;
    constexpr uint32_t kMaxTokens = 4112u;
    constexpr uint32_t kPagesPerSeq = kMaxTokens / kPageTokens;
    constexpr uint32_t kNumPages = kSeqs * kPagesPerSeq;
    constexpr uint32_t kSlot = 1u;
    constexpr uint32_t kStateIndex = 1u;
    constexpr uint32_t kRowM = 3u;
    constexpr uint32_t kSelCnt = kQwen4_35bIdxTopK + 1u;

    std::mt19937 rng(20261215u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto to_b16 = [](float v) {
        const __hip_bfloat16 b = __float2bfloat16(v);
        uint16_t raw = 0u;
        std::memcpy(&raw, &b, sizeof(raw));
        return bf16_t{raw};
    };

    std::vector<bf16_t> h_q(16u * 256u);
    std::vector<bf16_t> h_k(kMaxTokens * 256u);
    std::vector<bf16_t> h_v(kMaxTokens * 256u);
    for (auto& x : h_q) x = to_b16(nd(rng));
    for (uint32_t t = 0u; t < kMaxTokens; ++t) {
        const float v_scale = (t % 7u == 0u) ? 4.5f : ((t % 11u == 0u) ? 0.08f : 1.0f);
        for (uint32_t d = 0u; d < 256u; ++d) {
            h_k[t * 256u + d] = to_b16(nd(rng));
            h_v[t * 256u + d] = to_b16(nd(rng) * v_scale);
        }
    }
    for (uint32_t d = 0u; d < 256u; ++d) {
        const float q0 = shelf_test::bf16_to_f32(h_q[8u * 256u + d].data);
        h_k[0u * 256u + d] = to_b16(q0 * 1.4f);
        h_k[3005u * 256u + d] = to_b16(q0 * 1.6f);
        h_k[4096u * 256u + d] = to_b16(q0 * 1.5f);
    }

    std::vector<uint32_t> h_bt(kSeqs * kPagesPerSeq);
    std::vector<uint32_t> h_sink_ids(kNumPages, 0xFFFFFFFFu);
    for (uint32_t s = 0u; s < kSeqs; ++s) {
        for (uint32_t p = 0u; p < kPagesPerSeq; ++p) {
            h_bt[s * kPagesPerSeq + p] = s * kPagesPerSeq + ((p * 13u + 5u) % kPagesPerSeq);
        }
    }
    h_sink_ids[h_bt[kSlot * kPagesPerSeq + 0u]] = 1u;

    Qwen4_35bVerifyCtrl h_vctrl{};
    uint32_t idx = 0u;
    h_vctrl.qsa_batch_sel_blocks[kRowM][idx++] = 0u;
    for (uint32_t b = 1u; idx < kQwen4_35bIdxTopK; ++b) {
        const uint32_t blk = (b * 2u) % 1024u;
        if (blk == 0u) continue;
        h_vctrl.qsa_batch_sel_blocks[kRowM][idx++] = blk;
    }
    h_vctrl.qsa_batch_sel_blocks[kRowM][751u % kQwen4_35bIdxTopK] = 3005u / 4u;
    h_vctrl.qsa_batch_sel_blocks[kRowM][kQwen4_35bIdxTopK] = kVisibleTok / 4u;
    h_vctrl.qsa_batch_sel_cnt[kRowM] = kSelCnt;

    bf16_t *d_q = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr;
    uint32_t *d_bt = nullptr, *d_sink_ids = nullptr;
    uint16_t *d_ksink = nullptr, *d_vsink = nullptr;
    uint8_t *d_kpool = nullptr, *d_vpool = nullptr;
    float *d_part_w0 = nullptr, *d_part_w1 = nullptr, *d_part_s = nullptr;
    float *d_out_w0 = nullptr, *d_out_w1 = nullptr, *d_out_s = nullptr;
    Qwen4_35bVerifyCtrl* d_vctrl = nullptr;

    const size_t pool_vecs = static_cast<size_t>(kLayers) * kNumPages * kPageTokens * kKvHeads;
    const size_t sink_elems = static_cast<size_t>(kLayers) * 2u * 16u * kKvHeads * 256u;
    ctx.check(hipMalloc(&d_q, h_q.size() * sizeof(bf16_t)) == hipSuccess, "sparse malloc q");
    ctx.check(hipMalloc(&d_k_raw, h_k.size() * sizeof(bf16_t)) == hipSuccess, "sparse malloc kr");
    ctx.check(hipMalloc(&d_v_raw, h_v.size() * sizeof(bf16_t)) == hipSuccess, "sparse malloc vr");
    ctx.check(hipMalloc(&d_bt, h_bt.size() * sizeof(uint32_t)) == hipSuccess, "sparse malloc bt");
    ctx.check(hipMalloc(&d_sink_ids, h_sink_ids.size() * sizeof(uint32_t)) == hipSuccess, "sparse malloc sids");
    ctx.check(hipMalloc(&d_ksink, sink_elems * sizeof(uint16_t)) == hipSuccess, "sparse malloc ksink");
    ctx.check(hipMalloc(&d_vsink, sink_elems * sizeof(uint16_t)) == hipSuccess, "sparse malloc vsink");
    ctx.check(hipMalloc(&d_kpool, pool_vecs * 136u) == hipSuccess, "sparse malloc kp");
    ctx.check(hipMalloc(&d_vpool, pool_vecs * 136u) == hipSuccess, "sparse malloc vp");
    ctx.check(hipMalloc(&d_vctrl, sizeof(Qwen4_35bVerifyCtrl)) == hipSuccess, "sparse malloc vctrl");
    ctx.check(hipMalloc(&d_part_w0, kQwen4_35bVerifyAttnPartialSlots * 8u * kRotG4PartialFloats * sizeof(float)) == hipSuccess, "sparse malloc pw0");
    ctx.check(hipMalloc(&d_part_w1, kQwen4_35bVerifyAttnPartialSlots * 8u * kRotG4PartialFloats * sizeof(float)) == hipSuccess, "sparse malloc pw1");
    ctx.check(hipMalloc(&d_part_s, 64u * 8u * kRotG4PartialFloats * sizeof(float)) == hipSuccess, "sparse malloc ps");
    ctx.check(hipMalloc(&d_out_w0, 8u * 256u * sizeof(float)) == hipSuccess, "sparse malloc ow0");
    ctx.check(hipMalloc(&d_out_w1, 8u * 256u * sizeof(float)) == hipSuccess, "sparse malloc ow1");
    ctx.check(hipMalloc(&d_out_s, 8u * 256u * sizeof(float)) == hipSuccess, "sparse malloc os");

    ctx.check(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "sparse h2d q");
    ctx.check(hipMemcpy(d_k_raw, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "sparse h2d k");
    ctx.check(hipMemcpy(d_v_raw, h_v.data(), h_v.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess, "sparse h2d v");
    ctx.check(hipMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess, "sparse h2d bt");
    ctx.check(hipMemcpy(d_sink_ids, h_sink_ids.data(), h_sink_ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess, "sparse h2d sids");
    ctx.check(hipMemcpy(d_vctrl, &h_vctrl, sizeof(Qwen4_35bVerifyCtrl), hipMemcpyHostToDevice) == hipSuccess, "sparse h2d vctrl");

    Qwen4_35bMegakernelArgs args{};
    args.verify_ctrl = d_vctrl;
    args.table.block_tables = d_bt;
    args.table.block_table_stride = kPagesPerSeq;
    args.table.max_sequences = kSeqs;
    args.k_rotg4_pool = d_kpool;
    args.v_rotg4_pool = d_vpool;
    args.k_rotg4_pool_mut = d_kpool;
    args.v_rotg4_pool_mut = d_vpool;
    args.k_rotg4_sink_pool = d_ksink;
    args.v_rotg4_sink_pool = d_vsink;
    args.k_rotg4_sink_pool_mut = d_ksink;
    args.v_rotg4_sink_pool_mut = d_vsink;
    args.rotg4_page_sink_ids = d_sink_ids;
    args.rotg4_sink_slots = 2u;
    args.rotg4_sink_slot_tokens = 16u;
    args.rotg4_num_pages = kNumPages;
    args.rotg4_vram_num_pages = kNumPages;
    args.rotg4_page_tokens = kPageTokens;
    args.rotg4_kv_heads = kKvHeads;
    args.rotg4_format.k_bits = 4u;
    args.rotg4_format.sink_tokens = 16u;
    args.qsa_compress_ratio = 4u;
    args.qsa_max_blocks = kMaxTokens / 4u;
    args.qsa_top_k = kQwen4_35bIdxTopK;
    Qwen4_35bLayerDesc ld{};
    ld.state_index = kStateIndex;

    for (uint32_t kvh : {0u, 1u}) {
        if (kvh == 1u) {
            for (auto& v : h_v) v.data ^= 0x8000u;
            ctx.check(hipMemcpy(d_v_raw, h_v.data(), h_v.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                      "sparse h2d second head v");
        }
        kernel_quant_rotg4_kv_multi<<<kMaxTokens, 256>>>(args, kStateIndex, kSlot, kvh, d_k_raw, d_v_raw, kMaxTokens);
        ctx.check(hipDeviceSynchronize() == hipSuccess, "sparse quant sync");
        kernel_rotg4_scalar_sparse_multi<<<64, 256>>>(args, ld, d_q, d_part_s, kRowM, kvh, kSlot, kVisibleTok, kSelCnt, 64u);
        kernel_reduce_rotg4<<<8, 256>>>(d_part_s, 64u, d_out_s);
        kernel_rotg4_wmma_sparse_multi<false><<<16, 256>>>(args, ld, d_q, d_part_w0, kRowM, kvh, kSlot, kVisibleTok, kSelCnt, 16u);
        kernel_reduce_rotg4<<<8, 256>>>(d_part_w0, 16u, d_out_w0);
        kernel_rotg4_wmma_sparse_multi<true><<<16, 256>>>(args, ld, d_q, d_part_w1, kRowM, kvh, kSlot, kVisibleTok, kSelCnt, 16u);
        kernel_reduce_rotg4<<<8, 256>>>(d_part_w1, 16u, d_out_w1);
        ctx.check(hipDeviceSynchronize() == hipSuccess, "sparse attn sync");

        std::vector<float> h_s(8u * 256u), h_w0(8u * 256u), h_w1(8u * 256u);
        ctx.check(hipMemcpy(h_s.data(), d_out_s, h_s.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sparse d2h s");
        ctx.check(hipMemcpy(h_w0.data(), d_out_w0, h_w0.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sparse d2h w0");
        ctx.check(hipMemcpy(h_w1.data(), d_out_w1, h_w1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "sparse d2h w1");

        double dot0 = 0.0, nw0 = 0.0, ns = 0.0, diff0 = 0.0, max_err0 = 0.0;
        for (size_t i = 0u; i < h_s.size(); ++i) {
            const double ds = h_s[i], dw0 = h_w0[i];
            dot0 += dw0 * ds;
            nw0 += dw0 * dw0;
            ns += ds * ds;
            diff0 += (dw0 - ds) * (dw0 - ds);
            max_err0 = std::max(max_err0, std::fabs(dw0 - ds));
        }
        const auto low_diff = shelf_test::compare_f32(h_w1.data(), h_w0.data(), h_w0.size());
        const double cos_sim = dot0 / (std::sqrt(nw0 * ns) + 1e-18);
        const double rel_l2 = std::sqrt(diff0 / (ns + 1e-18));
        std::printf("[rotg4_wmma_sparse_multi] kv_head=%u state=%u slot=%u m=%u vis=%u cos=%.7f rel_l2=%.6f max_err=%.6f low_vgpr_diff=%.7f\n",
                    kvh, kStateIndex, kSlot, kRowM, kVisibleTok, cos_sim, rel_l2, max_err0, low_diff.max_abs);
        ctx.check(cos_sim >= 0.9999 && rel_l2 < 1.5e-3 && max_err0 < 2.0e-2,
                  "sparse multihead spiky rotg4 wmma parity vs scalar64");
        ctx.check(low_diff.non_finite == 0 && low_diff.max_abs < 1e-5, "sparse multihead low_vgpr matches normal wmma");
    }

    void* allocations[] = {d_q, d_k_raw, d_v_raw, d_bt, d_sink_ids, d_ksink, d_vsink,
                           d_kpool, d_vpool, d_vctrl, d_part_w0, d_part_w1, d_part_s,
                           d_out_w0, d_out_w1, d_out_s};
    for (void* allocation : allocations) {
        ctx.check(hipFree(allocation) == hipSuccess, "sparse free");
    }
}

}

int main() {
    shelf_test::TestContext ctx;
    test_phys_split_bijection(ctx);
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    ctx.check(qwen4_35b_verify_megakernel_supported(), "qwen4_35b_verify_megakernel_supported");
    test_topk_exact_parity(ctx);
    test_score_runs_exact_parity(ctx);
    test_rotg4_wmma_parity(ctx);
    test_rotg4_wmma_sparse_multihead_spiky(ctx);
    return ctx.finish("test_qwen4_35b_qsa_wmma_indexer_gpu");
}
