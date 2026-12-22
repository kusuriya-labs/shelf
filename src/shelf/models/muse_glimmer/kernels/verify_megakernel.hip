#include <shelf/models/muse_glimmer/kernels/detail/common_device.h>

#include <atomic>
#include <cstdint>

namespace shelf::kernel {
namespace {

using namespace muse_glimmer_detail;

inline constexpr uint32_t kVerifyYprimeFloats = 4194304u;
inline constexpr uint32_t kVerifyAttnPartialFloats = 2621440u;

struct alignas(256) MuseGlimmerVerifyWorkspace {
    uint32_t arrival;
    uint32_t pad0[31];
    uint32_t epoch;
    uint32_t pad1[31];
    uint32_t num_chunks;
    uint8_t chunk_begin[kMuseGlimmerMaxVerifyRows];
    uint8_t chunk_count[kMuseGlimmerMaxVerifyRows];
    uint32_t chunk_slot[kMuseGlimmerMaxVerifyRows];
    alignas(16) bf16_t hidden[kMuseGlimmerMaxVerifyRows * kMuseGlimmerMaxHidden];
    alignas(16) bf16_t residual[kMuseGlimmerMaxVerifyRows * kMuseGlimmerMaxHidden];
    alignas(16) uint16_t q_buf[kMuseGlimmerMaxVerifyRows * kMuseGlimmerMaxQuery];
    alignas(16) bf16_t gate_buf[kMuseGlimmerMaxVerifyRows * kMuseGlimmerMaxQuery];
    alignas(16) int8_t codes[4u * kMuseGlimmerMaxVerifyRows * kMuseGlimmerMaxHidden];
    alignas(16) float scales[4u * kMuseGlimmerMaxVerifyRows * (kMuseGlimmerMaxHidden / 128u)];
    alignas(16) float yprime[kVerifyYprimeFloats];
    alignas(16) float attn_partials[kVerifyAttnPartialFloats];
};

static_assert(sizeof(MuseGlimmerVerifyWorkspace) <= kMuseGlimmerVerifyWorkspaceBytes);
static_assert(4u * kMuseGlimmerMaxVerifyRows * kMuseGlimmerMaxHidden >=
              kMuseGlimmerMaxVerifyRows * kMuseGlimmerMaxInter);
static_assert(4u * kMuseGlimmerMaxVerifyRows * (kMuseGlimmerMaxHidden / 128u) >=
              kMuseGlimmerMaxVerifyRows * (kMuseGlimmerMaxInter / 128u));

struct alignas(16) MuseGlimmerVerifyShared {
    alignas(16) uint8_t args_buf[sizeof(MuseGlimmerVerifyArgs)];
    alignas(16) uint8_t ld_buf[sizeof(MuseGlimmerVerifyLayerDesc)];
    float wsum[8];
    uint32_t num_chunks;
    uint32_t active_splits;
    uint32_t cta;
    uint32_t layer;
    uint32_t epoch;
    uint32_t pad0;
    union {
        bf16_t res[kMuseGlimmerMaxHidden];
        struct {
            union {
                struct {
                    short k_tile[16][132];
                    short v_tile[128][20];
                    float k_svec[16];
                    float v_svec[16];
                    uint32_t tok_pos[16];
                    uint32_t tok_ok[16];
                } coop;
                float merge[8][16][16];
            } u;
            float s_m[8][16];
            float s_l[8][16];
        } attn;
    } body;
};

static_assert(sizeof(MuseGlimmerVerifyShared) <= 16384u);

template <KVCacheDType kKvDtype, uint32_t kKBits>
__device__ __forceinline__ void verify_decode_kv_tile_coop(
    const MuseGlimmerVerifyArgs& a,
    MuseGlimmerVerifyShared& smem,
    const uint32_t* table,
    uint32_t kv_layer,
    bool is_swa,
    uint32_t slot_c,
    uint32_t kv_head,
    uint32_t tile_tokens_in) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t kv_heads = a.kv_size >> 7u;
    const uint32_t page_tokens = is_swa
        ? (kKvDtype == KVCacheDType::ROTG4
               ? a.swa_kv_rotg4.page_tokens
               : (kKvDtype == KVCacheDType::FP8_E4M3 ? a.swa_kv_fp8.page_tokens : a.swa_kv_bf16.page_tokens))
        : (kKvDtype == KVCacheDType::ROTG4
               ? a.kv_rotg4.page_tokens
               : (kKvDtype == KVCacheDType::FP8_E4M3 ? a.kv_fp8.page_tokens : a.kv_bf16.page_tokens));
    const uint32_t num_pages = is_swa
        ? (kKvDtype == KVCacheDType::ROTG4
               ? a.swa_kv_rotg4.num_pages
               : (kKvDtype == KVCacheDType::FP8_E4M3 ? a.swa_kv_fp8.num_pages : a.swa_kv_bf16.num_pages))
        : (kKvDtype == KVCacheDType::ROTG4
               ? a.kv_rotg4.num_pages
               : (kKvDtype == KVCacheDType::FP8_E4M3 ? a.kv_fp8.num_pages : a.kv_bf16.num_pages));
    const uint32_t layer = kv_layer;
    int lut5_reg = 0;
    int lut4_reg = 0;
    if constexpr (kKvDtype == KVCacheDType::ROTG4) {
        if constexpr (kKBits == 5u) lut5_reg = static_cast<int>(rot::kG5F16[lane]);
        lut4_reg = static_cast<int>((lane < 16u) ? rot::kG4F16[lane] : rot::kM4OddF16[lane - 16u]);
    }

    const uint32_t tok = tid >> 4u;
    const uint32_t dim = (tid & 15u) * 8u;
    bool ok = (tok < tile_tokens_in) && (smem.body.attn.u.coop.tok_ok[tok] != 0u);
    const uint32_t pos_t = ok ? smem.body.attn.u.coop.tok_pos[tok] : 0u;
    const uint32_t pg = ok ? (pos_t / page_tokens) : 0u;
    const uint32_t tok_in_pg = ok ? (pos_t % page_tokens) : 0u;
    const uint32_t phys = ok
        ? (is_swa
               ? (slot_c * a.swa_ring_pages + (pg % a.swa_ring_pages))
               : (pg < a.table.block_table_stride ? table[pg] : num_pages))
        : num_pages;
    if (phys >= num_pages) ok = false;

    if constexpr (kKvDtype == KVCacheDType::ROTG4) {
        uint32_t z0 = 0u;
        asm("" : "+s"(z0));
        const auto& kv = is_swa ? (&a)[z0].swa_kv_rotg4 : (&a)[z0].kv_rotg4;
        const uint32_t sid =
            (ok && kv.format.sink_tokens > 0u && pos_t < kv.format.sink_tokens &&
             kv.page_sink_ids != nullptr && kv.sink_slots > 0u &&
             kv.k_sink_pool != nullptr && kv.v_sink_pool != nullptr &&
             tok_in_pg < kv.sink_slot_tokens)
                ? kv.page_sink_ids[phys]
                : 0xFFFFFFFFu;
        const bool is_sink = ok && (sid < kv.sink_slots);
        const bool is_quant = ok && !is_sink;
        const uint32_t quant_mask = static_cast<uint32_t>(__ballot(is_quant));
        if (!ok) {
            *reinterpret_cast<uint4*>(&smem.body.attn.u.coop.k_tile[tok][dim]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) smem.body.attn.u.coop.v_tile[dim + e][tok] = 0;
            if (dim == 0u) {
                smem.body.attn.u.coop.k_svec[tok] = 0.0f;
                smem.body.attn.u.coop.v_svec[tok] = 0.0f;
            }
        } else if (is_sink) {
            const uint64_t sink_elems_tok = static_cast<uint64_t>(kv_heads) * 128u;
            const uint64_t sink_elems_slot =
                static_cast<uint64_t>(kv.sink_slot_tokens) * sink_elems_tok;
            const uint64_t soff =
                (static_cast<uint64_t>(layer) * kv.sink_slots + sid) * sink_elems_slot +
                static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
                static_cast<uint64_t>(kv_head) * 128u + dim;
            __builtin_memcpy(&smem.body.attn.u.coop.k_tile[tok][dim], kv.k_sink_pool + soff, 16u);
            short vbuf[8];
            __builtin_memcpy(vbuf, kv.v_sink_pool + soff, 16u);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) smem.body.attn.u.coop.v_tile[dim + e][tok] = vbuf[e];
            if (dim == 0u) {
                smem.body.attn.u.coop.k_svec[tok] = 1.0f;
                smem.body.attn.u.coop.v_svec[tok] = 1.0f;
            }
        }
        if (quant_mask != 0u) {
            constexpr uint32_t kKBytes = (kKBits == 5u) ? 88u : 72u;
            const uint32_t first_ql = static_cast<uint32_t>(__ffs(quant_mask) - 1);
            const uint32_t q_phys = is_quant
                ? phys
                : static_cast<uint32_t>(__shfl(static_cast<int>(phys), static_cast<int>(first_ql), 32));
            const uint32_t q_tin = is_quant
                ? tok_in_pg
                : static_cast<uint32_t>(__shfl(static_cast<int>(tok_in_pg), static_cast<int>(first_ql), 32));
            const uint32_t vram_pages = kv.vram_num_pages != 0u ? kv.vram_num_pages : num_pages;
            const bool is_host = (kv.k_host_pool != nullptr && kv.v_host_pool != nullptr && q_phys >= vram_pages);
            const uint32_t local_phys = is_host ? (q_phys - vram_pages) : q_phys;
            const uint32_t stride_pages = is_host ? kv.host_num_pages : vram_pages;
            const uint64_t vecs_per_layer = static_cast<uint64_t>(stride_pages) * page_tokens * kv_heads;
            const uint64_t gvec = static_cast<uint64_t>(layer) * vecs_per_layer +
                (static_cast<uint64_t>(local_phys) * page_tokens + q_tin) * kv_heads + kv_head;
            const uint32_t g = dim >> 5u;

            {
                const uint8_t* ks = (is_host ? kv.k_host_pool : kv.k_pool) + gvec * kKBytes;
                const uint64_t khdr = rot::load_rotg4_hdr(ks, kKBytes);
                const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
                const _Float16 krg = bits_to_f16(__half_as_ushort(
                    rot::make_rg_scale_f16(rot::unpack_rotg4_rg(khdr, g), kmode)));
                const f16x2_t krg2 = {krg, krg};
                const uint32_t kw4 = reinterpret_cast<const uint32_t*>(ks)[dim >> 3u];
                short qk[8];
                if constexpr (kKBits == 5u) {
                    const uint32_t msb_w = reinterpret_cast<const uint32_t*>(ks + 64u)[g];
                    const uint32_t msb8 = (msb_w >> (dim & 31u)) & 0xFFu;
#pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t c0 = ((kw4 >> (p * 8u)) & 0xFu) | (((msb8 >> (p * 2u)) & 1u) << 4u);
                        const uint32_t c1 = ((kw4 >> (p * 8u + 4u)) & 0xFu) | (((msb8 >> (p * 2u + 1u)) & 1u) << 4u);
                        const f16x2_t v01 = f16x2_t{bits_to_f16(shfl_lut(lut5_reg, c0)),
                                                    bits_to_f16(shfl_lut(lut5_reg, c1))} * krg2;
                        const _Float16 v0 = v01[0];
                        const _Float16 v1 = v01[1];
                        qk[p * 2u] = __builtin_bit_cast(short, v0);
                        qk[p * 2u + 1u] = __builtin_bit_cast(short, v1);
                    }
                } else {
                    const uint32_t kmo = kmode << 4u;
#pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const uint32_t c0 = ((kw4 >> (p * 8u)) & 0xFu) | kmo;
                        const uint32_t c1 = ((kw4 >> (p * 8u + 4u)) & 0xFu) | kmo;
                        const f16x2_t v01 = f16x2_t{bits_to_f16(shfl_lut(lut4_reg, c0)),
                                                    bits_to_f16(shfl_lut(lut4_reg, c1))} * krg2;
                        const _Float16 v0 = v01[0];
                        const _Float16 v1 = v01[1];
                        qk[p * 2u] = __builtin_bit_cast(short, v0);
                        qk[p * 2u + 1u] = __builtin_bit_cast(short, v1);
                    }
                }
                if (is_quant) {
                    __builtin_memcpy(&smem.body.attn.u.coop.k_tile[tok][dim], qk, 16u);
                    if (dim == 0u) smem.body.attn.u.coop.k_svec[tok] = rot::unpack_rotg4_eff_svec(khdr);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const uint8_t* vs = (is_host ? kv.v_host_pool : kv.v_pool) + gvec * 72ull;
                const uint64_t vhdr = rot::load_rotg4_hdr(vs, 72u);
                const uint32_t vmode = rot::unpack_rotg4_mode(vhdr);
                const _Float16 vrg = bits_to_f16(__half_as_ushort(
                    rot::make_rg_scale_f16(rot::unpack_rotg4_rg(vhdr, g), vmode)));
                const f16x2_t vrg2 = {vrg, vrg};
                const uint32_t vw4 = reinterpret_cast<const uint32_t*>(vs)[dim >> 3u];
                const uint32_t vmo = vmode << 4u;
                short qv[8];
#pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t c0 = ((vw4 >> (p * 8u)) & 0xFu) | vmo;
                    const uint32_t c1 = ((vw4 >> (p * 8u + 4u)) & 0xFu) | vmo;
                    const f16x2_t v01 = f16x2_t{bits_to_f16(shfl_lut(lut4_reg, c0)),
                                                bits_to_f16(shfl_lut(lut4_reg, c1))} * vrg2;
                    const _Float16 v0 = v01[0];
                    const _Float16 v1 = v01[1];
                    qv[p * 2u] = __builtin_bit_cast(short, v0);
                    qv[p * 2u + 1u] = __builtin_bit_cast(short, v1);
                }
                if (is_quant) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) smem.body.attn.u.coop.v_tile[dim + e][tok] = qv[e];
                    if (dim == 0u) smem.body.attn.u.coop.v_svec[tok] = rot::unpack_rotg4_eff_svec(vhdr);
                }
            }
        }
    } else if (!ok) {
        *reinterpret_cast<uint4*>(&smem.body.attn.u.coop.k_tile[tok][dim]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) smem.body.attn.u.coop.v_tile[dim + e][tok] = 0;
        if (dim == 0u) {
            smem.body.attn.u.coop.k_svec[tok] = 0.0f;
            smem.body.attn.u.coop.v_svec[tok] = 0.0f;
        }
    } else if constexpr (kKvDtype == KVCacheDType::FP8_E4M3) {
        const auto& kv = is_swa ? a.swa_kv_fp8 : a.kv_fp8;
        const size_t base = static_cast<size_t>(layer) * kv.elems_per_layer +
            static_cast<size_t>(phys) * kv.elems_per_page +
            static_cast<size_t>(tok_in_pg) * kv.elems_per_token +
            static_cast<size_t>(kv_head) * 128u + dim;
        const uint2 rk = *reinterpret_cast<const uint2*>(kv.k_pool + base);
        const uint2 rv = *reinterpret_cast<const uint2*>(kv.v_pool + base);
        short kbuf[8];
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const auto kp = __builtin_amdgcn_cvt_pk_f32_fp8(
                static_cast<int>((p < 2u ? rk.x : rk.y) >> ((p & 1u) * 16u)), false);
            const auto vp = __builtin_amdgcn_cvt_pk_f32_fp8(
                static_cast<int>((p < 2u ? rv.x : rv.y) >> ((p & 1u) * 16u)), false);
            kbuf[p * 2u] = static_cast<short>(__float_as_uint(kp[0]) >> 16u);
            kbuf[p * 2u + 1u] = static_cast<short>(__float_as_uint(kp[1]) >> 16u);
            smem.body.attn.u.coop.v_tile[dim + p * 2u][tok] =
                static_cast<short>(__float_as_uint(vp[0]) >> 16u);
            smem.body.attn.u.coop.v_tile[dim + p * 2u + 1u][tok] =
                static_cast<short>(__float_as_uint(vp[1]) >> 16u);
        }
        __builtin_memcpy(&smem.body.attn.u.coop.k_tile[tok][dim], kbuf, 16u);
        if (dim == 0u) {
            const size_t si =
                ((static_cast<size_t>(layer) * kv.num_pages + phys) * page_tokens + tok_in_pg) *
                    kv_heads + kv_head;
            smem.body.attn.u.coop.k_svec[tok] = kv.k_scale_pool[si];
            smem.body.attn.u.coop.v_svec[tok] = kv.v_scale_pool[si];
        }
    } else {
        const auto& kv = is_swa ? a.swa_kv_bf16 : a.kv_bf16;
        const size_t base = static_cast<size_t>(layer) * kv.elems_per_layer +
            static_cast<size_t>(phys) * kv.elems_per_page +
            static_cast<size_t>(tok_in_pg) * kv.elems_per_token +
            static_cast<size_t>(kv_head) * 128u + dim;
        __builtin_memcpy(&smem.body.attn.u.coop.k_tile[tok][dim], kv.k_pool + base, 16u);
        short vbuf[8];
        __builtin_memcpy(vbuf, kv.v_pool + base, 16u);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) smem.body.attn.u.coop.v_tile[dim + e][tok] = vbuf[e];
        if (dim == 0u) {
            smem.body.attn.u.coop.k_svec[tok] = 1.0f;
            smem.body.attn.u.coop.v_svec[tok] = 1.0f;
        }
    }
}

template <KVCacheDType kKvDtype, uint32_t kKBits>
__device__ __forceinline__ void verify_attention_split(
    const MuseGlimmerVerifyArgs& a,
    const MuseGlimmerVerifyLayerDesc& l,
    MuseGlimmerVerifyWorkspace& w,
    MuseGlimmerVerifyShared& smem,
    uint32_t layer,
    uint32_t c_idx,
    uint32_t kv_head,
    uint32_t split) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;
    const uint32_t Q = a.query_size;
    const uint32_t q_heads = Q >> 7u;
    const uint32_t kv_heads = a.kv_size >> 7u;
    const uint32_t gqa = q_heads / kv_heads;
    const uint32_t active_splits = smem.active_splits;
    const uint32_t r0 = w.chunk_begin[c_idx];
    const uint32_t rcnt = w.chunk_count[c_idx];
    const uint32_t slot_c = w.chunk_slot[c_idx];
    if (slot_c >= a.table.max_sequences) return;
    const uint32_t* table =
        a.table.block_tables + static_cast<size_t>(slot_c) * a.table.block_table_stride;
    const bool is_swa = (l.is_swa_ring != 0u) && (a.swa_ring_pages > 0u);
    const uint32_t kv_layer = l.kv_layer_index;
    const bool is_tree = (a.tree_anc_offsets != nullptr) &&
        (a.has_tree_mask_dev == nullptr || *a.has_tree_mask_dev != 0u);
    const uint32_t win = l.sliding_window;
    const float scale_log2e = a.attn_scale * kLog2E;

    const bool wave_active = wave < rcnt;
    const uint32_t row_w = r0 + (wave_active ? wave : 0u);
    const uint32_t q_pos_w = a.positions[row_w];
    const uint32_t row_min_pos = (win != 0u && q_pos_w + 1u > win) ? (q_pos_w + 1u - win) : 0u;
    const uint32_t row_vis_committed = is_tree
        ? (a.tree_committed_end_rows != nullptr ? a.tree_committed_end_rows[row_w] : a.tree_committed_end)
        : (a.positions[row_w] + 1u);

    uint32_t chunk_min_pos = UINT32_MAX;
    uint32_t chunk_max_vis = 0u;
    for (uint32_t r = 0u; r < rcnt; ++r) {
        const uint32_t rm = r0 + r;
        const uint32_t qp = a.positions[rm];
        const uint32_t mp = (win != 0u && qp + 1u > win) ? (qp + 1u - win) : 0u;
        const uint32_t vis = is_tree
            ? (a.tree_committed_end_rows != nullptr ? a.tree_committed_end_rows[rm] : a.tree_committed_end)
            : (a.positions[rm] + 1u);
        if (mp < chunk_min_pos) chunk_min_pos = mp;
        if (vis > chunk_max_vis) chunk_max_vis = vis;
    }
    if (chunk_min_pos == UINT32_MAX) chunk_min_pos = 0u;

    const uint32_t tile_count = (chunk_max_vis + 15u) >> 4u;
    const uint32_t min_tile = chunk_min_pos >> 4u;
    const uint32_t active_tiles = tile_count > min_tile ? (tile_count - min_tile) : 0u;
    const uint32_t tiles_per_split = (active_tiles + active_splits - 1u) / active_splits;
    const uint32_t t_begin = min_tile + split * tiles_per_split;
    const uint32_t t_end = min(tile_count, t_begin + tiles_per_split);

    const uint16_t* q_row_base =
        w.q_buf + static_cast<size_t>(row_w) * Q + static_cast<size_t>(kv_head * gqa) * 128u;

    f32x8_t o_acc[8]{};
    float m_run = -1e30f;
    float l_run = 0.0f;

    auto consume_tile = [&](uint32_t tile_tokens_in, bool check_tree_anc,
                            uint32_t anc_begin_w, uint32_t anc_end_w) {
        if (!wave_active) return;
        f32x8_t scores{};
        if constexpr (kKvDtype == KVCacheDType::ROTG4) {
#pragma unroll 1
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const short* kp = &smem.body.attn.u.coop.k_tile[lo][ks * 16u + hi * 4u];
                const uint2 ka = *reinterpret_cast<const uint2*>(kp);
                const uint2 kb = *reinterpret_cast<const uint2*>(kp + 8u);
                const f16x8_t kf = __builtin_bit_cast(f16x8_t, make_uint4(ka.x, ka.y, kb.x, kb.y));
                f16x8_t qf{};
                if (lo < gqa) {
                    const uint16_t* qp = q_row_base + static_cast<size_t>(lo) * 128u + ks * 16u + hi * 4u;
                    const uint2 qa = *reinterpret_cast<const uint2*>(qp);
                    const uint2 qb = *reinterpret_cast<const uint2*>(qp + 8u);
                    qf = __builtin_bit_cast(f16x8_t, make_uint4(qa.x, qa.y, qb.x, qb.y));
                }
                scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qf, scores);
            }
        } else {
#pragma unroll 1
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const short* kp = &smem.body.attn.u.coop.k_tile[lo][ks * 16u + hi * 4u];
                const uint2 ka = *reinterpret_cast<const uint2*>(kp);
                const uint2 kb = *reinterpret_cast<const uint2*>(kp + 8u);
                const short8_t kf = __builtin_bit_cast(short8_t, make_uint4(ka.x, ka.y, kb.x, kb.y));
                short8_t qf{};
                if (lo < gqa) {
                    const uint16_t* qp = q_row_base + static_cast<size_t>(lo) * 128u + ks * 16u + hi * 4u;
                    const uint2 qa = *reinterpret_cast<const uint2*>(qp);
                    const uint2 qb = *reinterpret_cast<const uint2*>(qp + 8u);
                    qf = __builtin_bit_cast(short8_t, make_uint4(qa.x, qa.y, qb.x, qb.y));
                }
                scores = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kf, qf, scores);
            }
        }
        float m_tile = -1e30f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t t = hi * 8u + e;
            bool ok = (t < tile_tokens_in) && (smem.body.attn.u.coop.tok_ok[t] != 0u);
            if (ok) {
                const uint32_t pt = smem.body.attn.u.coop.tok_pos[t];
                if (!check_tree_anc) {
                    ok = (pt >= row_min_pos) && (pt < row_vis_committed);
                } else {
                    bool found = false;
                    for (uint32_t ai = anc_begin_w; ai < anc_end_w; ++ai) {
                        if (a.tree_anc_positions[ai] == pt) {
                            found = true;
                            break;
                        }
                    }
                    ok = found && (pt >= row_min_pos) && (pt >= row_vis_committed);
                }
            }
            scores[e] = ok ? (scores[e] * scale_log2e * smem.body.attn.u.coop.k_svec[t]) : -1e30f;
            m_tile = fmaxf(m_tile, scores[e]);
        }
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));
        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = (m_run > -1e29f)
            ? ((m_tile > -1e29f) ? ((m_new == m_run) ? 1.0f : fast_exp2(m_run - m_new)) : 1.0f)
            : 0.0f;
        float l_sub = 0.0f;
        short p_h[8], p_l[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t t = hi * 8u + e;
            const float p = (scores[e] > -1e29f) ? fast_exp2(scores[e] - m_new) : 0.0f;
            l_sub += p;
            const float pv = p * smem.body.attn.u.coop.v_svec[t];
            if constexpr (kKvDtype == KVCacheDType::ROTG4) {
                p_h[e] = __builtin_bit_cast(short, static_cast<_Float16>(pv));
                p_l[e] = 0;
            } else {
                p_h[e] = bf16_pack(pv);
                p_l[e] = bf16_pack(pv - bf16_bits_to_f32(static_cast<uint16_t>(p_h[e])));
            }
        }
        l_run = l_run * alpha + (l_sub + __shfl_xor(l_sub, 16, 32));
        m_run = m_new;
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) o_acc[ns] *= alpha;
        short8_t ph, pl;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const int oh = __shfl_xor(static_cast<int>(hi != 0u ? p_h[e] : p_h[e + 4u]), 16, 32);
            ph[e] = static_cast<short>(hi != 0u ? oh : p_h[e]);
            ph[4u + e] = static_cast<short>(hi != 0u ? p_h[e + 4u] : oh);
            if constexpr (kKvDtype != KVCacheDType::ROTG4) {
                const int ol = __shfl_xor(static_cast<int>(hi != 0u ? p_l[e] : p_l[e + 4u]), 16, 32);
                pl[e] = static_cast<short>(hi != 0u ? ol : p_l[e]);
                pl[4u + e] = static_cast<short>(hi != 0u ? p_l[e + 4u] : ol);
            }
        }
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            const short* vrow = &smem.body.attn.u.coop.v_tile[ns * 16u + lo][0];
            const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
            const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
            if constexpr (kKvDtype == KVCacheDType::ROTG4) {
                const f16x8_t vf = __builtin_bit_cast(f16x8_t, make_uint4(va.x, va.y, vb.x, vb.y));
                o_acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    vf, __builtin_bit_cast(f16x8_t, ph), o_acc[ns]);
            } else {
                const short8_t vf = __builtin_bit_cast(short8_t, make_uint4(va.x, va.y, vb.x, vb.y));
                o_acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vf, ph, o_acc[ns]);
                o_acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vf, pl, o_acc[ns]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    uint32_t anc_begin_w = 0u;
    uint32_t anc_end_w = 0u;
    uint32_t total_anc_begin = 0u;
    uint32_t total_anc_end = 0u;
    if (is_tree && split == 0u) {
        if (wave_active) {
            anc_begin_w = a.tree_anc_offsets[row_w];
            anc_end_w = a.tree_anc_offsets[row_w + 1u];
        }
        total_anc_begin = a.tree_anc_offsets[r0];
        total_anc_end = a.tree_anc_offsets[r0 + rcnt];
    }

    uint32_t tl = t_begin;
    uint32_t cursor = total_anc_begin;
    for (;;) {
        bool anc_phase = false;
        uint32_t n_here = 16u;
        if (tl < t_end) {
            const uint32_t tile_start = tl << 4u;
            if (tid < 16u) {
                const uint32_t pt = tile_start + tid;
                smem.body.attn.u.coop.tok_pos[tid] = pt;
                smem.body.attn.u.coop.tok_ok[tid] =
                    (pt >= chunk_min_pos && pt < chunk_max_vis) ? 1u : 0u;
            }
            ++tl;
        } else if (is_tree && split == 0u && cursor < total_anc_end) {
            anc_phase = true;
            if (tid == 0u) {
                uint32_t c = cursor;
                uint32_t nh = 0u;
                while (c < total_anc_end && nh < 16u) {
                    const uint32_t ap = a.tree_anc_positions[c++];
                    bool dup = false;
                    for (uint32_t k = total_anc_begin; k < c - 1u; ++k) {
                        if (a.tree_anc_positions[k] == ap) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        smem.body.attn.u.coop.tok_pos[nh] = ap;
                        smem.body.attn.u.coop.tok_ok[nh] = 1u;
                        ++nh;
                    }
                }
                for (uint32_t z = nh; z < 16u; ++z) {
                    smem.body.attn.u.coop.tok_pos[z] = 0u;
                    smem.body.attn.u.coop.tok_ok[z] = 0u;
                }
                smem.wsum[0] = __uint_as_float(c);
                smem.wsum[1] = __uint_as_float(nh);
            }
            lds_barrier();
            cursor = __float_as_uint(smem.wsum[0]);
            n_here = __float_as_uint(smem.wsum[1]);
            if (n_here == 0u) break;
        } else {
            break;
        }
        lds_barrier();
        (void)layer;
        verify_decode_kv_tile_coop<kKvDtype, kKBits>(
            a, smem, table, kv_layer, is_swa, slot_c, kv_head, n_here);
        lds_barrier();
        consume_tile(n_here, anc_phase, anc_begin_w, anc_end_w);
        lds_barrier();
    }

    if (wave_active && lo < gqa) {
        const uint32_t gqh = kv_head * gqa + lo;
        float* dst = w.attn_partials +
            ((static_cast<size_t>(row_w) * q_heads + gqh) * active_splits + split) *
                kMuseGlimmerPartialFloats;
        const float m_nat = (l_run > 0.0f && m_run > -1e29f) ? (m_run * kLn2) : -1e30f;
        if (hi == 0u) {
            dst[0] = m_nat;
            dst[1] = l_run;
        }
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                dst[2u + ns * 16u + hi * 8u + e] = o_acc[ns][e];
            }
        }
    }
}

template <int kMT>
__device__ __forceinline__ void verify_gemm_stage_proj(
    const int8_t* codes, const float* scales, const uint32_t* trellis, float* yprime,
    uint32_t bits, uint32_t rows, uint32_t n_dim, uint32_t k_dim, uint32_t splits,
    uint32_t row_blocks, uint32_t task_base, uint32_t task_end, uint32_t grid_size) {
    const uint32_t b = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t n_blocks = n_dim >> 7u;
    for (uint32_t task = b; task < task_end; task += grid_size) {
        if (task >= task_base) {
            const uint32_t lt = task - task_base;
            const uint32_t tile_z = lt / (n_blocks * row_blocks);
            const uint32_t rem = lt - tile_z * (n_blocks * row_blocks);
            gemm_exl3_wmma_wave<kMT>(
                codes, scales, trellis, yprime, bits, rows, n_dim, k_dim, splits,
                rem % row_blocks, rem / row_blocks, tile_z);
        }
    }
}

template <KVCacheDType kKvDtype, uint32_t kKBits, int kMT>
__global__ __launch_bounds__(kMuseGlimmerThreads) __attribute__((amdgpu_waves_per_eu(8, 12)))
void muse_glimmer_verify_mk_kernel(MuseGlimmerVerifyArgs in_args) {
    __shared__ MuseGlimmerVerifyShared smem;
    const uint32_t init_tid = threadIdx.x;

    if (init_tid == 0u) {
        *reinterpret_cast<MuseGlimmerVerifyArgs*>(smem.args_buf) = in_args;
        smem.cta = blockIdx.x;
        smem.layer = 0u;
        smem.epoch = 0u;
    }
    lds_barrier();

    const MuseGlimmerVerifyArgs& a =
        *reinterpret_cast<const MuseGlimmerVerifyArgs*>(smem.args_buf);
    const MuseGlimmerVerifyLayerDesc& l =
        *reinterpret_cast<const MuseGlimmerVerifyLayerDesc*>(smem.ld_buf);

    if (init_tid * 4u < sizeof(MuseGlimmerVerifyLayerDesc)) {
        reinterpret_cast<uint32_t*>(smem.ld_buf)[init_tid] =
            reinterpret_cast<const uint32_t*>(&a.layers[0])[init_tid];
    }
    if (smem.cta == 0u && init_tid == 0u) {
        auto& w = *static_cast<MuseGlimmerVerifyWorkspace*>(a.workspace);
        uint32_t nc = 0u;
        uint32_t r = 0u;
        while (r < a.rows) {
            const uint32_t sl = a.slots[r];
            uint32_t cnt = 1u;
            while (r + cnt < a.rows && cnt < 8u && a.slots[r + cnt] == sl) ++cnt;
            w.chunk_begin[nc] = static_cast<uint8_t>(r);
            w.chunk_count[nc] = static_cast<uint8_t>(cnt);
            w.chunk_slot[nc] = sl;
            ++nc;
            r += cnt;
        }
        w.num_chunks = nc;
    }
    lds_barrier();

    uint32_t pc = 0u;
    for (;;) {
        uint32_t tid_pc = threadIdx.x;
        uint32_t cta_pc = smem.cta;
        asm("" : "+v"(tid_pc), "+v"(cta_pc));
        const uint32_t tid = tid_pc;
        const uint32_t b = __builtin_amdgcn_readfirstlane(cta_pc);
        const uint32_t wave = tid >> 5u;
        const uint32_t lane = tid & 31u;
        auto& w = *static_cast<MuseGlimmerVerifyWorkspace*>(a.workspace);

        uint32_t gemm_projs = 0u;
        uint32_t gemm_first_pid = 0u;
        uint32_t gemm_k = 0u;
        uint32_t gemm_splits = 1u;
        uint32_t gemm_n_main = 0u;
        uint32_t gemm_n_alt = 0u;
        uint32_t next_pc = pc + 1u;
        bool done = false;

        if (pc == 0u) {
            const uint32_t rows = a.rows;
            const uint32_t H = a.hidden_size;
            const uint32_t h_groups = H >> 7u;
            const bf16_t* nw = static_cast<const bf16_t*>(
                a.params[l.params[MuseGlimmerInputNorm]].device_ptr);
            for (uint32_t task = b; task < rows * 4u; task += a.grid_size) {
                const uint32_t m = task >> 2u;
                const uint32_t proj = task & 3u;
                const bf16_t* in_row = a.input + static_cast<size_t>(m) * a.input_stride;
                float sum0 = 0.0f;
                for (uint32_t i = tid; i < H; i += kMuseGlimmerThreads) {
                    const float v = bf16_to_f(in_row[i]);
                    sum0 += v * v;
                }
                sum0 = wave_sum_f32(sum0);
                if (lane == 0u) smem.wsum[wave] = sum0;
                lds_barrier();
                float tot0 = 0.0f;
#pragma unroll
                for (uint32_t ww = 0u; ww < 8u; ++ww) tot0 += smem.wsum[ww];
                const float inv0 = rsqrtf(tot0 / static_cast<float>(H) + a.rms_norm_eps);
                bf16_t* hid_row = w.hidden + static_cast<size_t>(m) * H;
                float sum1 = 0.0f;
                for (uint32_t i = tid; i < H; i += kMuseGlimmerThreads) {
                    const uint16_t xb = f32_to_bf16_rne_device(bf16_to_f(in_row[i]) * inv0);
                    smem.body.res[i].data = xb;
                    if (proj == 0u) hid_row[i].data = xb;
                    const float xf = bf16_bits_to_f32(xb);
                    sum1 += xf * xf;
                }
                sum1 = wave_sum_f32(sum1);
                if (lane == 0u) smem.wsum[wave] = sum1;
                lds_barrier();
                float tot1 = 0.0f;
#pragma unroll
                for (uint32_t ww = 0u; ww < 8u; ++ww) tot1 += smem.wsum[ww];
                const float inv1 = rsqrtf(tot1 / static_cast<float>(H) + a.rms_norm_eps);
                const uint16_t* suh = static_cast<const uint16_t*>(
                    a.weights[l.weights[proj]].payload.exl3.suh);
                int8_t* c_dst = w.codes + (static_cast<size_t>(proj) * rows + m) * H;
                float* s_dst = w.scales + (static_cast<size_t>(proj) * rows + m) * h_groups;
                for (uint32_t g = wave; g < h_groups; g += 8u) {
                    const uint32_t col = g * 128u + lane * 4u;
                    const uint2 xr = *reinterpret_cast<const uint2*>(smem.body.res + col);
                    const uint2 wr = *reinterpret_cast<const uint2*>(nw + col);
                    auto nm = [&](uint16_t xb, uint16_t wb) {
                        return round_bf16((bf16_bits_to_f32(xb) * inv1) *
                                          (1.0f + bf16_bits_to_f32(wb)));
                    };
                    rotate_quant_group(
                        suh, c_dst, s_dst, g,
                        {nm(static_cast<uint16_t>(xr.x & 0xFFFFu), static_cast<uint16_t>(wr.x & 0xFFFFu)),
                         nm(static_cast<uint16_t>(xr.x >> 16u), static_cast<uint16_t>(wr.x >> 16u)),
                         nm(static_cast<uint16_t>(xr.y & 0xFFFFu), static_cast<uint16_t>(wr.y & 0xFFFFu)),
                         nm(static_cast<uint16_t>(xr.y >> 16u), static_cast<uint16_t>(wr.y >> 16u))});
                }
                lds_barrier();
            }
        } else if (pc == 1u) {
            if (smem.layer == 0u && tid == 0u) {
                smem.num_chunks = w.num_chunks;
            }
            gemm_projs = 4u;
            gemm_first_pid = MuseGlimmerQ;
            gemm_k = a.hidden_size;
            gemm_splits = a.stage_splits[0];
            gemm_n_main = a.query_size;
            gemm_n_alt = a.kv_size;
        } else if (pc == 2u) {
            const uint32_t rows = a.rows;
            const uint32_t Q = a.query_size;
            const uint32_t KV = a.kv_size;
            const uint32_t q_heads = Q >> 7u;
            const uint32_t kv_heads = KV >> 7u;
            const uint32_t s0 = a.stage_splits[0];
            const bool is_swa = (l.is_swa_ring != 0u) && (a.swa_ring_pages > 0u);
            const uint32_t kv_layer = l.kv_layer_index;
            const uint32_t page_tokens = is_swa
                ? (kKvDtype == KVCacheDType::ROTG4
                       ? a.swa_kv_rotg4.page_tokens
                       : (kKvDtype == KVCacheDType::FP8_E4M3 ? a.swa_kv_fp8.page_tokens : a.swa_kv_bf16.page_tokens))
                : (kKvDtype == KVCacheDType::ROTG4
                       ? a.kv_rotg4.page_tokens
                       : (kKvDtype == KVCacheDType::FP8_E4M3 ? a.kv_fp8.page_tokens : a.kv_bf16.page_tokens));
            const uint32_t num_pages = is_swa
                ? (kKvDtype == KVCacheDType::ROTG4
                       ? a.swa_kv_rotg4.num_pages
                       : (kKvDtype == KVCacheDType::FP8_E4M3 ? a.swa_kv_fp8.num_pages : a.swa_kv_bf16.num_pages))
                : (kKvDtype == KVCacheDType::ROTG4
                       ? a.kv_rotg4.num_pages
                       : (kKvDtype == KVCacheDType::FP8_E4M3 ? a.kv_fp8.num_pages : a.kv_bf16.num_pages));
            const uint32_t groups_per_row = q_heads + kv_heads + q_heads;
            const uint32_t total_jobs = rows * groups_per_row;
            const uint32_t y_k = Q * rows * s0;
            const uint32_t y_v = (Q + KV) * rows * s0;
            const uint32_t y_ag = (Q + 2u * KV) * rows * s0;
            for (uint32_t job = b * 8u + wave; job < total_jobs; job += a.grid_size * 8u) {
                const uint32_t m = job / groups_per_row;
                const uint32_t g_idx = job - m * groups_per_row;
                const uint32_t pos_m = a.positions[m];
                const bool use_rope_pos = (a.rope_positions != nullptr) &&
                    (a.has_tree_mask_dev == nullptr || *a.has_tree_mask_dev != 0u);
                const uint32_t rpos_m = use_rope_pos ? a.rope_positions[m] : pos_m;
                if (g_idx < q_heads) {
                    const float4 qv = restore_exl3_group(
                        w.yprime,
                        static_cast<const uint16_t*>(a.weights[l.weights[MuseGlimmerQ]].payload.exl3.svh),
                        Q, rows, m, s0, g_idx);
                    float q4[4];
                    apply_weightless_norm_and_rope_warp(
                        qv, lane, a.rms_norm_eps, l.has_rope != 0u, l.rope_inv_freq, rpos_m, q4);
                    store_q_head_warp<kKvDtype>(
                        w.q_buf + static_cast<size_t>(m) * Q + static_cast<size_t>(g_idx) * 128u, q4, lane);
                } else if (g_idx < q_heads + kv_heads) {
                    const uint32_t kh = g_idx - q_heads;
                    const uint32_t slot_m = a.slots[m];
                    const uint32_t lp = pos_m / page_tokens;
                    if (slot_m < a.table.max_sequences && (is_swa || lp < a.table.block_table_stride)) {
                        const uint32_t phys = is_swa
                            ? (slot_m * a.swa_ring_pages + (lp % a.swa_ring_pages))
                            : a.table.block_tables[static_cast<size_t>(slot_m) * a.table.block_table_stride + lp];
                        if (phys < num_pages) {
                            const float4 kv = restore_exl3_group(
                                w.yprime + y_k,
                                static_cast<const uint16_t*>(a.weights[l.weights[MuseGlimmerK]].payload.exl3.svh),
                                KV, rows, m, s0, kh);
                            const float4 vv = restore_exl3_group(
                                w.yprime + y_v,
                                static_cast<const uint16_t*>(a.weights[l.weights[MuseGlimmerV]].payload.exl3.svh),
                                KV, rows, m, s0, kh);
                            float k4[4];
                            apply_weightless_norm_and_rope_warp(
                                kv, lane, a.rms_norm_eps, l.has_rope != 0u, l.rope_inv_freq, rpos_m, k4);
                            store_kv_head_warp<kKvDtype, kKBits>(
                                a, is_swa, kv_layer, kh, pos_m, phys, k4, vv, lane);
                        } else if (lane == 0u && a.error_word) {
                            __scoped_atomic_fetch_or(
                                as_global(a.error_word), 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                        }
                    } else if (lane == 0u && a.error_word) {
                        __scoped_atomic_fetch_or(
                            as_global(a.error_word), 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    }
                } else {
                    const uint32_t ag = g_idx - q_heads - kv_heads;
                    const float4 gv = restore_exl3_group(
                        w.yprime + y_ag,
                        static_cast<const uint16_t*>(a.weights[l.weights[MuseGlimmerAttnGate]].payload.exl3.svh),
                        Q, rows, m, s0, ag);
                    const uint2 gp = make_uint2(
                        static_cast<uint32_t>(f32_to_bf16_rne_device(gv.x)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne_device(gv.y)) << 16u),
                        static_cast<uint32_t>(f32_to_bf16_rne_device(gv.z)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne_device(gv.w)) << 16u));
                    *reinterpret_cast<uint2*>(
                        w.gate_buf + static_cast<size_t>(m) * Q + static_cast<size_t>(ag) * 128u + lane * 4u) = gp;
                }
            }
            if (tid == 0u) {
                const uint32_t nc = smem.num_chunks;
                const uint32_t win = l.sliding_window;
                const bool is_tree = (a.tree_anc_offsets != nullptr) &&
        (a.has_tree_mask_dev == nullptr || *a.has_tree_mask_dev != 0u);
                uint32_t max_active_tiles = 0u;
                for (uint32_t c = 0u; c < nc; ++c) {
                    const uint32_t r0 = w.chunk_begin[c];
                    const uint32_t rcnt = w.chunk_count[c];
                    uint32_t c_min = UINT32_MAX;
                    uint32_t c_max = 0u;
                    for (uint32_t r = 0u; r < rcnt; ++r) {
                        const uint32_t rm = r0 + r;
                        const uint32_t qp = a.positions[rm];
                        const uint32_t mp = (win != 0u && qp + 1u > win) ? (qp + 1u - win) : 0u;
                        const uint32_t vis = is_tree
                            ? (a.tree_committed_end_rows != nullptr ? a.tree_committed_end_rows[rm] : a.tree_committed_end)
                            : (qp + 1u);
                        if (mp < c_min) c_min = mp;
                        if (vis > c_max) c_max = vis;
                    }
                    if (c_min == UINT32_MAX) c_min = 0u;
                    const uint32_t tc = (c_max + 15u) >> 4u;
                    const uint32_t mt = c_min >> 4u;
                    const uint32_t at = tc > mt ? (tc - mt) : 0u;
                    if (at > max_active_tiles) max_active_tiles = at;
                }
                const uint32_t max_mem =
                    kVerifyAttnPartialFloats / (rows * q_heads * kMuseGlimmerPartialFloats);
                const uint32_t max_grid = max(1u, a.grid_size / (nc * kv_heads));
                const uint32_t want_splits = (max_active_tiles + 7u) >> 3u;
                smem.active_splits = max(1u, min(64u, min(want_splits, min(max_mem, max_grid))));
            }
        } else if (pc == 3u) {
            const uint32_t kv_heads = a.kv_size >> 7u;
            const uint32_t active_splits = smem.active_splits;
            const uint32_t total_attn_ctas = smem.num_chunks * kv_heads * active_splits;
            for (uint32_t task = b; task < total_attn_ctas; task += a.grid_size) {
                const uint32_t split = task % active_splits;
                const uint32_t ck = task / active_splits;
                verify_attention_split<kKvDtype, kKBits>(
                    a, l, w, smem, smem.layer, ck / kv_heads, ck % kv_heads, split);
            }
        } else if (pc == 4u) {
            const uint32_t Q = a.query_size;
            const uint32_t q_heads = Q >> 7u;
            const uint32_t active_splits = smem.active_splits;
            const uint32_t total_qh = a.rows * q_heads;
            const uint16_t* o_suh = static_cast<const uint16_t*>(
                a.weights[l.weights[MuseGlimmerO]].payload.exl3.suh);
            for (uint32_t job = b * 8u + wave; job < total_qh; job += a.grid_size * 8u) {
                const uint32_t m = job / q_heads;
                const uint32_t qh = job - m * q_heads;
                reduce_attn_head_and_rotate_o<kKvDtype>(
                    w.attn_partials + (static_cast<size_t>(job) * active_splits) * kMuseGlimmerPartialFloats,
                    active_splits,
                    w.gate_buf + static_cast<size_t>(m) * Q + static_cast<size_t>(qh) * 128u,
                    o_suh,
                    w.codes + static_cast<size_t>(m) * Q,
                    w.scales + static_cast<size_t>(m) * q_heads,
                    qh, lane);
            }
        } else if (pc == 5u) {
            gemm_projs = 1u;
            gemm_first_pid = MuseGlimmerO;
            gemm_k = a.query_size;
            gemm_splits = a.stage_splits[1];
            gemm_n_main = a.hidden_size;
            gemm_n_alt = a.hidden_size;
        } else if (pc == 6u) {
            const uint32_t rows = a.rows;
            const uint32_t H = a.hidden_size;
            const uint32_t h_groups = H >> 7u;
            const uint32_t s1 = a.stage_splits[1];
            const uint16_t* o_svh = static_cast<const uint16_t*>(
                a.weights[l.weights[MuseGlimmerO]].payload.exl3.svh);
            const bf16_t* panw = static_cast<const bf16_t*>(
                a.params[l.params[MuseGlimmerPostAttnNorm]].device_ptr);
            const bf16_t* pfnw = static_cast<const bf16_t*>(
                a.params[l.params[MuseGlimmerPreFfnNorm]].device_ptr);
            for (uint32_t task = b; task < rows * 2u; task += a.grid_size) {
                const uint32_t m = task >> 1u;
                const uint32_t proj = task & 1u;
                float sum_post = 0.0f;
                for (uint32_t g = wave; g < h_groups; g += 8u) {
                    const float4 ov = restore_exl3_group(w.yprime, o_svh, H, rows, m, s1, g);
                    const uint32_t col = g * 128u + lane * 4u;
                    const uint2 pk = make_uint2(
                        static_cast<uint32_t>(f32_to_bf16_rne_device(ov.x)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne_device(ov.y)) << 16u),
                        static_cast<uint32_t>(f32_to_bf16_rne_device(ov.z)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne_device(ov.w)) << 16u));
                    *reinterpret_cast<uint2*>(smem.body.res + col) = pk;
                    sum_post += ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w;
                }
                sum_post = wave_sum_f32(sum_post);
                if (lane == 0u) smem.wsum[wave] = sum_post;
                lds_barrier();
                float tot_post = 0.0f;
#pragma unroll
                for (uint32_t ww = 0u; ww < 8u; ++ww) tot_post += smem.wsum[ww];
                const float inv_post = rsqrtf(tot_post / static_cast<float>(H) + a.post_norm_eps);
                const bf16_t* hid_row = w.hidden + static_cast<size_t>(m) * H;
                bf16_t* res_row = w.residual + static_cast<size_t>(m) * H;
                float sum_pre = 0.0f;
                for (uint32_t i = tid; i < H; i += kMuseGlimmerThreads) {
                    const float post_v = round_bf16((bf16_to_f(smem.body.res[i]) * inv_post) *
                                                    (1.0f + bf16_to_f(panw[i])));
                    const uint16_t arb = f32_to_bf16_rne_device(bf16_to_f(hid_row[i]) + post_v);
                    smem.body.res[i].data = arb;
                    if (proj == 0u) res_row[i].data = arb;
                    const float arf = bf16_bits_to_f32(arb);
                    sum_pre += arf * arf;
                }
                sum_pre = wave_sum_f32(sum_pre);
                if (lane == 0u) smem.wsum[wave] = sum_pre;
                lds_barrier();
                float tot_pre = 0.0f;
#pragma unroll
                for (uint32_t ww = 0u; ww < 8u; ++ww) tot_pre += smem.wsum[ww];
                const float inv_pre = rsqrtf(tot_pre / static_cast<float>(H) + a.rms_norm_eps);
                const uint16_t* suh = static_cast<const uint16_t*>(
                    a.weights[l.weights[MuseGlimmerMlpGate + proj]].payload.exl3.suh);
                int8_t* c_dst = w.codes + (static_cast<size_t>(proj) * rows + m) * H;
                float* s_dst = w.scales + (static_cast<size_t>(proj) * rows + m) * h_groups;
                for (uint32_t g = wave; g < h_groups; g += 8u) {
                    const uint32_t col = g * 128u + lane * 4u;
                    const uint2 rv = *reinterpret_cast<const uint2*>(smem.body.res + col);
                    const uint2 wr = *reinterpret_cast<const uint2*>(pfnw + col);
                    auto nm = [&](uint16_t xb, uint16_t wb) {
                        return round_bf16((bf16_bits_to_f32(xb) * inv_pre) *
                                          (1.0f + bf16_bits_to_f32(wb)));
                    };
                    rotate_quant_group(
                        suh, c_dst, s_dst, g,
                        {nm(static_cast<uint16_t>(rv.x & 0xFFFFu), static_cast<uint16_t>(wr.x & 0xFFFFu)),
                         nm(static_cast<uint16_t>(rv.x >> 16u), static_cast<uint16_t>(wr.x >> 16u)),
                         nm(static_cast<uint16_t>(rv.y & 0xFFFFu), static_cast<uint16_t>(wr.y & 0xFFFFu)),
                         nm(static_cast<uint16_t>(rv.y >> 16u), static_cast<uint16_t>(wr.y >> 16u))});
                }
                lds_barrier();
            }
        } else if (pc == 7u) {
            gemm_projs = 2u;
            gemm_first_pid = MuseGlimmerMlpGate;
            gemm_k = a.hidden_size;
            gemm_splits = a.stage_splits[2];
            gemm_n_main = a.intermediate_size;
            gemm_n_alt = a.intermediate_size;
        } else if (pc == 8u) {
            const uint32_t rows = a.rows;
            const uint32_t F = a.intermediate_size;
            const uint32_t f_groups = F >> 7u;
            const uint32_t s2 = a.stage_splits[2];
            const uint32_t total_jobs = rows * f_groups;
            const uint16_t* g_svh = static_cast<const uint16_t*>(
                a.weights[l.weights[MuseGlimmerMlpGate]].payload.exl3.svh);
            const uint16_t* u_svh = static_cast<const uint16_t*>(
                a.weights[l.weights[MuseGlimmerMlpUp]].payload.exl3.svh);
            const uint16_t* d_suh = static_cast<const uint16_t*>(
                a.weights[l.weights[MuseGlimmerMlpDown]].payload.exl3.suh);
            const float* y_up = w.yprime + static_cast<size_t>(rows) * F * s2;
            for (uint32_t job = b * 8u + wave; job < total_jobs; job += a.grid_size * 8u) {
                const uint32_t m = job / f_groups;
                const uint32_t g = job - m * f_groups;
                const float4 gv = restore_exl3_group(w.yprime, g_svh, F, rows, m, s2, g);
                const float4 uv = restore_exl3_group(y_up, u_svh, F, rows, m, s2, g);
                auto prod = [](float gx, float ux) {
                    return round_bf16(ux * (gx / (1.0f + __expf(-gx))));
                };
                rotate_quant_group(
                    d_suh,
                    w.codes + static_cast<size_t>(m) * F,
                    w.scales + static_cast<size_t>(m) * f_groups,
                    g,
                    {prod(gv.x, uv.x), prod(gv.y, uv.y), prod(gv.z, uv.z), prod(gv.w, uv.w)});
            }
        } else if (pc == 9u) {
            gemm_projs = 1u;
            gemm_first_pid = MuseGlimmerMlpDown;
            gemm_k = a.intermediate_size;
            gemm_splits = a.stage_splits[3];
            gemm_n_main = a.hidden_size;
            gemm_n_alt = a.hidden_size;
        } else {
            const uint32_t rows = a.rows;
            const uint32_t H = a.hidden_size;
            const uint32_t h_groups = H >> 7u;
            const uint32_t s3 = a.stage_splits[3];
            const uint32_t cur_layer = smem.layer;
            const bool is_last = (cur_layer + 1u == a.layer_count);
            const uint16_t* d_svh = static_cast<const uint16_t*>(
                a.weights[l.weights[MuseGlimmerMlpDown]].payload.exl3.svh);
            const bf16_t* pfnw = static_cast<const bf16_t*>(
                a.params[l.params[MuseGlimmerPostFfnNorm]].device_ptr);
            const uint8_t tap = l.tap_slot;
            bf16_t* tap_base = (tap < kMuseGlimmerMaxTaps) ? a.tap_outputs[tap] : nullptr;
            const uint32_t tap_stride = (tap < kMuseGlimmerMaxTaps) ? a.tap_strides[tap] : 0u;
            const uint32_t mult = is_last ? 1u : 4u;
            for (uint32_t task = b; task < rows * mult; task += a.grid_size) {
                const uint32_t m = is_last ? task : (task >> 2u);
                const uint32_t proj = is_last ? 0u : (task & 3u);
                float sum_post = 0.0f;
                for (uint32_t g = wave; g < h_groups; g += 8u) {
                    const float4 dv = restore_exl3_group(w.yprime, d_svh, H, rows, m, s3, g);
                    const uint32_t col = g * 128u + lane * 4u;
                    const uint2 pk = make_uint2(
                        static_cast<uint32_t>(f32_to_bf16_rne_device(dv.x)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne_device(dv.y)) << 16u),
                        static_cast<uint32_t>(f32_to_bf16_rne_device(dv.z)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne_device(dv.w)) << 16u));
                    *reinterpret_cast<uint2*>(smem.body.res + col) = pk;
                    sum_post += dv.x * dv.x + dv.y * dv.y + dv.z * dv.z + dv.w * dv.w;
                }
                sum_post = wave_sum_f32(sum_post);
                if (lane == 0u) smem.wsum[wave] = sum_post;
                lds_barrier();
                float tot_post = 0.0f;
#pragma unroll
                for (uint32_t ww = 0u; ww < 8u; ++ww) tot_post += smem.wsum[ww];
                const float inv_post = rsqrtf(tot_post / static_cast<float>(H) + a.post_norm_eps);
                const bf16_t* res_row = w.residual + static_cast<size_t>(m) * H;
                bf16_t* hid_row = w.hidden + static_cast<size_t>(m) * H;
                bf16_t* out_row = a.output + static_cast<size_t>(m) * a.output_stride;
                bf16_t* tap_row = tap_base != nullptr ? (tap_base + static_cast<size_t>(m) * tap_stride) : nullptr;
                float sum_next = 0.0f;
                for (uint32_t i = tid; i < H; i += kMuseGlimmerThreads) {
                    const float post_v = round_bf16((bf16_to_f(smem.body.res[i]) * inv_post) *
                                                    (1.0f + bf16_to_f(pfnw[i])));
                    const uint16_t xb = f32_to_bf16_rne_device(bf16_to_f(res_row[i]) + post_v);
                    if (is_last) {
                        out_row[i].data = xb;
                        if (tap_row != nullptr) tap_row[i].data = xb;
                    } else {
                        smem.body.res[i].data = xb;
                        if (proj == 0u) {
                            hid_row[i].data = xb;
                            if (tap_row != nullptr) tap_row[i].data = xb;
                        }
                        const float xf = bf16_bits_to_f32(xb);
                        sum_next += xf * xf;
                    }
                }
                if (!is_last) {
                    sum_next = wave_sum_f32(sum_next);
                    if (lane == 0u) smem.wsum[wave] = sum_next;
                    lds_barrier();
                    float tot_next = 0.0f;
#pragma unroll
                    for (uint32_t ww = 0u; ww < 8u; ++ww) tot_next += smem.wsum[ww];
                    const float inv_next = rsqrtf(tot_next / static_cast<float>(H) + a.rms_norm_eps);
                    const MuseGlimmerVerifyLayerDesc& next_l = a.layers[cur_layer + 1u];
                    const bf16_t* inw = static_cast<const bf16_t*>(
                        a.params[next_l.params[MuseGlimmerInputNorm]].device_ptr);
                    const uint16_t* suh = static_cast<const uint16_t*>(
                        a.weights[next_l.weights[proj]].payload.exl3.suh);
                    int8_t* c_dst = w.codes + (static_cast<size_t>(proj) * rows + m) * H;
                    float* s_dst = w.scales + (static_cast<size_t>(proj) * rows + m) * h_groups;
                    for (uint32_t g = wave; g < h_groups; g += 8u) {
                        const uint32_t col = g * 128u + lane * 4u;
                        const uint2 hv = *reinterpret_cast<const uint2*>(smem.body.res + col);
                        const uint2 wr = *reinterpret_cast<const uint2*>(inw + col);
                        auto nm = [&](uint16_t xb, uint16_t wb) {
                            return round_bf16((bf16_bits_to_f32(xb) * inv_next) *
                                              (1.0f + bf16_bits_to_f32(wb)));
                        };
                        rotate_quant_group(
                            suh, c_dst, s_dst, g,
                            {nm(static_cast<uint16_t>(hv.x & 0xFFFFu), static_cast<uint16_t>(wr.x & 0xFFFFu)),
                             nm(static_cast<uint16_t>(hv.x >> 16u), static_cast<uint16_t>(wr.x >> 16u)),
                             nm(static_cast<uint16_t>(hv.y & 0xFFFFu), static_cast<uint16_t>(wr.y & 0xFFFFu)),
                             nm(static_cast<uint16_t>(hv.y >> 16u), static_cast<uint16_t>(wr.y >> 16u))});
                    }
                }
                lds_barrier();
            }
            if (is_last) {
                done = true;
            } else {
                lds_barrier();
                if (tid * 4u < sizeof(MuseGlimmerVerifyLayerDesc)) {
                    reinterpret_cast<uint32_t*>(smem.ld_buf)[tid] =
                        reinterpret_cast<const uint32_t*>(&a.layers[cur_layer + 1u])[tid];
                }
                if (tid == 0u) smem.layer = cur_layer + 1u;
                lds_barrier();
                next_pc = 1u;
            }
        }

        if (gemm_projs != 0u) {
            const uint32_t rows = a.rows;
            const uint32_t k_groups = gemm_k >> 7u;
            const uint32_t row_blocks = (rows + (16u * kMT) - 1u) / (16u * kMT);
            uint32_t task_base = 0u;
            uint32_t accum_base = 0u;
#pragma nounroll
            for (uint32_t p = 0u; p < gemm_projs; ++p) {
                const uint32_t n_dim = (gemm_projs == 4u && (p == 1u || p == 2u))
                    ? gemm_n_alt : gemm_n_main;
                const uint32_t n_blocks = n_dim >> 7u;
                const uint32_t task_end = task_base + n_blocks * row_blocks * gemm_splits;
                const uint32_t pid = gemm_first_pid + p;
                verify_gemm_stage_proj<kMT>(
                    w.codes + static_cast<size_t>(p) * rows * gemm_k,
                    w.scales + static_cast<size_t>(p) * rows * k_groups,
                    reinterpret_cast<const uint32_t*>(a.weights[l.weights[pid]].payload.exl3.codes),
                    w.yprime + accum_base,
                    l.bits[pid], rows, n_dim, gemm_k, gemm_splits, row_blocks,
                    task_base, task_end, a.grid_size);
                task_base = task_end;
                accum_base += n_dim * rows * gemm_splits;
            }
        }

        if (done) break;
        const uint32_t ep = smem.epoch + 1u;
        if (tid == 0u) smem.epoch = ep;
        grid_barrier(&w.arrival, &w.epoch, a.grid_size, ep);
        pc = next_pc;
    }
}

template <KVCacheDType kKvDtype, uint32_t kKBits, int kMT>
uint32_t probe_verify_grid() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return 0u;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0 ? static_cast<uint32_t>(prev) : 0u;
    hipDeviceProp_t prop{};
    int blocks = 0;
    uint32_t grid = 0u;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        prop.cooperativeLaunch && prop.warpSize == 32 &&
        prop.maxThreadsPerBlock >= int(kMuseGlimmerThreads) &&
        ::shelf::gpu::is_rdna4_arch_name(prop.gcnArchName) &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, muse_glimmer_verify_mk_kernel<kKvDtype, kKBits, kMT>,
            kMuseGlimmerThreads, 0) == hipSuccess &&
        blocks > 0 && prop.multiProcessorCount > 0) {
        const uint32_t candidates[] = {128u, 96u, 64u, 48u, 32u};
        for (uint32_t c : candidates) {
            if (c >= 96u && !::shelf::gpu::supports_128_cta_megakernel(prop)) continue;
            if (::shelf::gpu::cooperative_grid_fits(prop, blocks, c)) {
                grid = c;
                break;
            }
        }
    }
    cached[dev].store(grid > 0u ? static_cast<int>(grid) : -1, std::memory_order_release);
    return grid;
}

}

uint32_t muse_glimmer_verify_grid_size(KVCacheDType kv_dtype, uint32_t rotg4_k_bits, bool wide_mt) {
    if (kv_dtype == KVCacheDType::ROTG4) {
        if (rotg4_k_bits == 5u) {
            return wide_mt ? probe_verify_grid<KVCacheDType::ROTG4, 5u, 2>()
                           : probe_verify_grid<KVCacheDType::ROTG4, 5u, 1>();
        }
        if (rotg4_k_bits == 4u) {
            return wide_mt ? probe_verify_grid<KVCacheDType::ROTG4, 4u, 2>()
                           : probe_verify_grid<KVCacheDType::ROTG4, 4u, 1>();
        }
        return 0u;
    }
    if (kv_dtype == KVCacheDType::FP8_E4M3) {
        return wide_mt ? probe_verify_grid<KVCacheDType::FP8_E4M3, 0u, 2>()
                       : probe_verify_grid<KVCacheDType::FP8_E4M3, 0u, 1>();
    }
    if (kv_dtype == KVCacheDType::BF16) {
        return wide_mt ? probe_verify_grid<KVCacheDType::BF16, 0u, 2>()
                       : probe_verify_grid<KVCacheDType::BF16, 0u, 1>();
    }
    return 0u;
}

hipError_t launch_muse_glimmer_verify_mk(const MuseGlimmerVerifyArgs& args_in, hipStream_t stream) {
    if (args_in.rows < 2u || args_in.rows > kMuseGlimmerMaxVerifyRows ||
        args_in.layers == nullptr || args_in.layer_count == 0u ||
        args_in.layer_count > kMuseGlimmerMaxLayers ||
        !args_in.workspace || args_in.workspace_bytes < kMuseGlimmerVerifyWorkspaceBytes ||
        (reinterpret_cast<uintptr_t>(args_in.workspace) & 255u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (!args_in.input || !args_in.output || !args_in.positions || !args_in.slots ||
        !args_in.weights || !args_in.params || !args_in.error_word ||
        !args_in.table.block_tables || !args_in.table.max_sequences ||
        !args_in.table.block_table_stride) {
        return hipErrorInvalidValue;
    }
    if (args_in.hidden_size == 0u || args_in.hidden_size > kMuseGlimmerMaxHidden ||
        (args_in.hidden_size % 128u) != 0u || args_in.query_size == 0u ||
        args_in.query_size > kMuseGlimmerMaxQuery || (args_in.query_size % 128u) != 0u ||
        args_in.kv_size == 0u || args_in.kv_size > kMuseGlimmerMaxKv ||
        (args_in.kv_size % 128u) != 0u || args_in.intermediate_size == 0u ||
        args_in.intermediate_size > kMuseGlimmerMaxInter ||
        (args_in.intermediate_size % 128u) != 0u ||
        (args_in.query_size % args_in.kv_size) != 0u ||
        (args_in.query_size / args_in.kv_size) > 16u) {
        return hipErrorInvalidValue;
    }
    if (args_in.stage_splits[0] == 0u || args_in.stage_splits[1] == 0u ||
        args_in.stage_splits[2] == 0u || args_in.stage_splits[3] == 0u) {
        return hipErrorInvalidValue;
    }
    const uint64_t attn_partial_min =
        static_cast<uint64_t>(args_in.rows) * (args_in.query_size >> 7u) *
        kMuseGlimmerPartialFloats;
    if (attn_partial_min > kVerifyAttnPartialFloats) {
        return hipErrorInvalidValue;
    }
    const uint64_t y0 = static_cast<uint64_t>(args_in.rows) *
        (2ull * args_in.query_size + 2ull * args_in.kv_size) * args_in.stage_splits[0];
    const uint64_t y1 = static_cast<uint64_t>(args_in.rows) * args_in.hidden_size * args_in.stage_splits[1];
    const uint64_t y2 = static_cast<uint64_t>(args_in.rows) * 2ull * args_in.intermediate_size * args_in.stage_splits[2];
    const uint64_t y3 = static_cast<uint64_t>(args_in.rows) * args_in.hidden_size * args_in.stage_splits[3];
    if (y0 > kVerifyYprimeFloats || y1 > kVerifyYprimeFloats ||
        y2 > kVerifyYprimeFloats || y3 > kVerifyYprimeFloats) {
        return hipErrorInvalidValue;
    }
    const bool wide_mt = args_in.rows > 16u;
    const uint32_t grid = muse_glimmer_verify_grid_size(args_in.kv_dtype, args_in.rotg4_k_bits, wide_mt);
    if (grid == 0u) return hipErrorNotSupported;
    const hipError_t reset = hipMemsetAsync(args_in.workspace, 0, 256u, stream);
    if (reset != hipSuccess) return reset;
    MuseGlimmerVerifyArgs a = args_in;
    a.grid_size = grid;
    void* kargs[] = {&a};
    if (a.kv_dtype == KVCacheDType::ROTG4) {
        if (a.rotg4_k_bits == 5u) {
            return wide_mt
                ? hipLaunchCooperativeKernel(
                      muse_glimmer_verify_mk_kernel<KVCacheDType::ROTG4, 5u, 2>,
                      grid, kMuseGlimmerThreads, kargs, 0, stream)
                : hipLaunchCooperativeKernel(
                      muse_glimmer_verify_mk_kernel<KVCacheDType::ROTG4, 5u, 1>,
                      grid, kMuseGlimmerThreads, kargs, 0, stream);
        }
        return wide_mt
            ? hipLaunchCooperativeKernel(
                  muse_glimmer_verify_mk_kernel<KVCacheDType::ROTG4, 4u, 2>,
                  grid, kMuseGlimmerThreads, kargs, 0, stream)
            : hipLaunchCooperativeKernel(
                  muse_glimmer_verify_mk_kernel<KVCacheDType::ROTG4, 4u, 1>,
                  grid, kMuseGlimmerThreads, kargs, 0, stream);
    }
    if (a.kv_dtype == KVCacheDType::FP8_E4M3) {
        return wide_mt
            ? hipLaunchCooperativeKernel(
                  muse_glimmer_verify_mk_kernel<KVCacheDType::FP8_E4M3, 0u, 2>,
                  grid, kMuseGlimmerThreads, kargs, 0, stream)
            : hipLaunchCooperativeKernel(
                  muse_glimmer_verify_mk_kernel<KVCacheDType::FP8_E4M3, 0u, 1>,
                  grid, kMuseGlimmerThreads, kargs, 0, stream);
    }
    return wide_mt
        ? hipLaunchCooperativeKernel(
              muse_glimmer_verify_mk_kernel<KVCacheDType::BF16, 0u, 2>,
              grid, kMuseGlimmerThreads, kargs, 0, stream)
        : hipLaunchCooperativeKernel(
              muse_glimmer_verify_mk_kernel<KVCacheDType::BF16, 0u, 1>,
              grid, kMuseGlimmerThreads, kargs, 0, stream);
}

}
