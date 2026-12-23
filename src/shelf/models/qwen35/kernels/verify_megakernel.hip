#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/models/qwen35/kernels/megakernel.h>
#include "detail/common_device.h"

#include <atomic>

namespace shelf::kernel {
namespace {

using namespace gdn_dense_detail;

struct alignas(16) GdnDenseVerifyQCache {
    alignas(16) uint32_t codes[64u * 34u];
    float scales[64u];
};

struct GdnDenseVerifyLinCfg {
    uint32_t n_projs;
    uint32_t w_idx[3];
    uint32_t n_blocks[3];
    uint32_t q_off[3];
    uint32_t out_off[3];
    uint32_t out_stride[3];
    uint32_t in_off;
    uint32_t in_stride;
    uint32_t k_elems;
    uint32_t k_chunks;
    uint32_t splits;
    uint32_t total_n_blocks;
    uint32_t use_splitk;
};

struct alignas(16) GdnDenseVerifySharedMem {
    alignas(16) uint8_t args_buf[sizeof(GdnDenseMegakernelArgs)];
    alignas(16) uint8_t ld_buf[sizeof(GdnDenseLayerDesc)];
    uint64_t base_epoch;
    uint32_t cta_lds;
    uint32_t pad0;
    GdnDenseVerifyLinCfg lin;
    alignas(16) float red[256];
    union {
        GdnDenseVerifyQCache qcache;
        alignas(16) float accum[kGdnDenseVerifyTileM * 128u];
        struct {
            float4 kv[8][16];
            float4 sq[8][16];
            float kq[8];
            float d_t;
            float beta;
        } gdn;
        struct {
            float q_lds[256];
            bf16_t tmp_bf[256];
        } attn;
    } u;
};

static_assert(sizeof(GdnDenseVerifySharedMem) <= 16384u);

__device__ __forceinline__ uint32_t choose_verify_splits(uint32_t total_nb, uint32_t k_chunks, uint32_t m_count) {
    uint32_t max_sp = static_cast<uint32_t>(
        kGdnDenseVerifyYprimeBytes / (static_cast<uint64_t>(total_nb) * m_count * 128ull * sizeof(float)));
    if (max_sp > 8u) max_sp = 8u;
    if (max_sp > k_chunks) max_sp = k_chunks;
    if (max_sp < 1u) max_sp = 1u;
    if (total_nb >= kGrid) return 1u;
    uint32_t sp = kGrid / total_nb;
    if (sp > max_sp) sp = max_sp;
    if (sp < 1u) sp = 1u;
    return sp;
}

__device__ __forceinline__ int32x8_t wmma_i32_16x16x16_i8(
    int32x2_t a, int32x2_t b, int32x8_t acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc, false);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

template <uint32_t kMT>
__device__ __forceinline__ void gemm_exl3_prequant_f32_mt(
    bool nmajor,
    const uint32_t* trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    uint32_t m_base,
    uint32_t m_count,
    const uint32_t* __restrict__ q_codes_base,
    const float* __restrict__ q_scales_base,
    uint32_t q_row_chunks_stride,
    uint32_t q_chunk_off,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    bool do_rotate,
    const uint16_t* svh128,
    bf16_t* out_base,
    uint32_t out_row_stride,
    uint32_t nb_col_off,
    float* partial_out_m,
    uint32_t partial_m_stride,
    GdnDenseVerifySharedMem& s,
    uint32_t tid) {
    const bool nm_u = uniform_bool(nmajor);
    const uint32_t rate_u = uniform_u32(rate_x2);
    const uint32_t m_cnt_u = uniform_u32(m_count);
    const uint32_t kc0_u = uniform_u32(kc0);
    const uint32_t kc1_u = uniform_u32(kc1);
    const bool do_rot_u = uniform_bool(do_rotate);
    asm("" : "+v"(tid));
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t k_tiles_total = k >> 4u;
    const uint32_t n_tiles_total = n >> 4u;
    const uint32_t local_nt = local_nt_base + warp;
    const uint32_t kWords = 4u * rate_u;
    const uint32_t kt_stride = nm_u ? kWords : (n_tiles_total * kWords);
    const uint64_t base_tile = nm_u
        ? (static_cast<uint64_t>(local_nt) * k_tiles_total + static_cast<uint64_t>(kc0_u) * 8u)
        : (static_cast<uint64_t>(kc0_u) * 8u * n_tiles_total + local_nt);

    uint32_t qrow_off[kMT];
    uint32_t qscale_idx[kMT];
    {
        const uint32_t last_m_hi = m_cnt_u - (kMT - 1u) * 16u;
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t rm = ((mt + 1u < kMT) || (lane16 < last_m_hi)) ? (mt * 16u + lane16) : 0u;
            qscale_idx[mt] = rm;
            qrow_off[mt] = rm * 34u + lane_high * 2u;
        }
    }

    f32x8_t acc[kMT];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
        acc[mt] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    constexpr bool kDoubleBufQ = (kMT <= 2u);
    constexpr uint32_t kBufRowStride = kDoubleBufQ ? (kMT * 16u) : 0u;
    ConstGlobalPtr<uint32_t> qc_g = as_global(q_codes_base);
    ConstGlobalPtr<float> qs_g = as_global(q_scales_base);

    auto load_qcache = [&](uint32_t kc_idx, uint32_t buf_row_off) {
        for (uint32_t m = warp; m < m_cnt_u; m += 8u) {
            const size_t q_slot = static_cast<size_t>(m_base + m) * q_row_chunks_stride + q_chunk_off + kc_idx;
            s.u.qcache.codes[(buf_row_off + m) * 34u + lane] = qc_g[q_slot * 32u + lane];
        }
        if (tid < m_cnt_u) {
            const size_t q_slot = static_cast<size_t>(m_base + tid) * q_row_chunks_stride + q_chunk_off + kc_idx;
            s.u.qcache.scales[buf_row_off + tid] = qs_g[q_slot];
        }
        lds_barrier();
    };

    if (kc0_u < kc1_u) {
        ConstGlobalPtr<uint32_t> wp = as_global(trellis_base) + base_tile * kWords;
        const bool use_nt = (kMT == 1u) && (m_cnt_u <= 4u);

        if (rate_u == 8u) {
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            uint32_t cur[4]{};
            uint32_t nxt[4]{};
            auto load4 = [&](uint32_t dst[4]) {
                if (nm_u) {
#pragma unroll
                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                        dst[s_i] = use_nt ? load_nt_u32(wp_fast + s_i * 32u) : wp_fast[s_i * 32u];
                    }
                    wp_fast += 128u;
                } else {
#pragma unroll
                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                        dst[s_i] = use_nt ? load_nt_u32(wp_fast) : *wp_fast;
                        wp_fast += kt_stride;
                    }
                }
            };
            load4(cur);
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t buf_row = kDoubleBufQ ? ((kc & 1u) * kBufRowStride) : 0u;
                const uint32_t buf_code_off = buf_row * 34u;
                load_qcache(kc, buf_row);
                float row_scale[kMT];
                int32x8_t acci[kMT];
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    row_scale[mt] = s.u.qcache.scales[buf_row + qscale_idx[mt]];
                    acci[mt] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
#pragma clang loop unroll(disable)
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    if (kh == 0u || kc + 1u < kc1_u) load4(nxt);
                    const uint32_t kh_off = buf_code_off + kh * 16u;
#pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const int32x2_t a = fast_decode_tile_rate8<false>(cur[ks], lane);
                        const uint32_t qoff = kh_off + ks * 4u;
#pragma unroll
                        for (uint32_t mt = 0u; mt < kMT; ++mt) {
                            const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                                s.u.qcache.codes + qrow_off[mt] + qoff);
                            const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                            acci[mt] = wmma_i32_16x16x16_i8(a, b, acci[mt]);
                        }
                    }
                    if (kh == 0u || kc + 1u < kc1_u) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) cur[s_i] = nxt[s_i];
                    }
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[mt][j] += static_cast<float>(acci[mt][j]) * row_scale[mt];
                    }
                }
                if constexpr (!kDoubleBufQ) lds_barrier();
            }
        } else if (rate_u == 9u && nm_u) {
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            auto ld_u32 = [&](uint32_t off) -> uint32_t {
                return use_nt ? load_nt_u32(wp_fast + off) : wp_fast[off];
            };
            uint32_t c0 = ld_u32(0u), c1 = ld_u32(32u), c2 = ld_u32(64u), c3 = ld_u32(96u), c4 = ld_u32(128u);
            wp_fast += 160u;
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t buf_row = kDoubleBufQ ? ((kc & 1u) * kBufRowStride) : 0u;
                uint32_t buf_code_off = buf_row * 34u;
                if constexpr (kDoubleBufQ) asm("" : "+v"(buf_code_off));
                load_qcache(kc, buf_row);
                float row_scale[kMT];
                int32x8_t acci[kMT];
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    row_scale[mt] = s.u.qcache.scales[buf_row + qscale_idx[mt]];
                    acci[mt] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
                uint32_t n0 = ld_u32(0u), n1 = ld_u32(32u), n2 = ld_u32(64u), n3 = ld_u32(96u);
                wp_fast += 128u;
                uint32_t r0 = c0, r1 = c1, r2 = c2, r3 = c3, r4 = c4;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    const int32x2_t a = decode_exl3_tile_a_rate9_step<false>(r0, r1, lane, ks << 2u);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4;
                    const uint32_t qoff = buf_code_off + ks * 4u;
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                            s.u.qcache.codes + qrow_off[mt] + qoff);
                        const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                        acci[mt] = wmma_i32_16x16x16_i8(a, b, acci[mt]);
                    }
                }
                if (kc + 1u < kc1_u) {
                    c0 = ld_u32(0u); c1 = ld_u32(32u); c2 = ld_u32(64u); c3 = ld_u32(96u); c4 = ld_u32(128u);
                    wp_fast += 160u;
                }
                r1 = n0; r2 = n1; r3 = n2; r4 = n3;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 4u; ks < 8u; ++ks) {
                    const int32x2_t a = decode_exl3_tile_a_rate9_step<false>(r0, r1, lane, ks << 2u);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4;
                    const uint32_t qoff = buf_code_off + ks * 4u;
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                            s.u.qcache.codes + qrow_off[mt] + qoff);
                        const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                        acci[mt] = wmma_i32_16x16x16_i8(a, b, acci[mt]);
                    }
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[mt][j] += static_cast<float>(acci[mt][j]) * row_scale[mt];
                    }
                }
                if constexpr (!kDoubleBufQ) lds_barrier();
            }
        } else {
            uint32_t step_v = kt_stride;
            asm("" : "+v"(step_v));
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t buf_row = kDoubleBufQ ? ((kc & 1u) * kBufRowStride) : 0u;
                uint32_t buf_code_off = buf_row * 34u;
                if constexpr (kDoubleBufQ) asm("" : "+v"(buf_code_off));
                load_qcache(kc, buf_row);
                float row_scale[kMT];
                int32x8_t acci[kMT];
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    row_scale[mt] = s.u.qcache.scales[buf_row + qscale_idx[mt]];
                    acci[mt] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
                uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    int32x2_t a;
                    if (rate_u == 7u && nm_u) {
                        if (ks == 0u) {
                            w0 = use_nt ? load_nt_u32(wp_fast + 0u) : wp_fast[0u];
                            w1 = use_nt ? load_nt_u32(wp_fast + 32u) : wp_fast[32u];
                            w2 = use_nt ? load_nt_u32(wp_fast + 64u) : wp_fast[64u];
                            w3 = use_nt ? load_nt_u32(wp_fast + 96u) : wp_fast[96u];
                            wp_fast += 128u;
                            a = decode_exl3_tile_a_rate7_step<false>(w0, w0, lane, 0u);
                        } else {
                            if (ks == 4u) {
                                w1 = use_nt ? load_nt_u32(wp_fast + 0u) : wp_fast[0u];
                                w2 = use_nt ? load_nt_u32(wp_fast + 32u) : wp_fast[32u];
                                w3 = use_nt ? load_nt_u32(wp_fast + 64u) : wp_fast[64u];
                                wp_fast += 96u;
                            }
                            a = decode_exl3_tile_a_rate7_step<false>(w0, w1, lane, (32u - (ks << 2u)) & 31u);
                            w0 = w1; w1 = w2; w2 = w3;
                        }
                    } else {
                        uint32_t rate_v = rate_u;
                        asm("" : "+v"(rate_v));
                        a = decode_exl3_tile_a(wp, rate_v, lane);
                        wp += step_v;
                    }
                    const uint32_t qoff = buf_code_off + ks * 4u;
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                            s.u.qcache.codes + qrow_off[mt] + qoff);
                        const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                        acci[mt] = wmma_i32_16x16x16_i8(a, b, acci[mt]);
                    }
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[mt][j] += static_cast<float>(acci[mt][j]) * row_scale[mt];
                    }
                }
                if constexpr (!kDoubleBufQ) lds_barrier();
            }
        }
    }

    if constexpr (kDoubleBufQ) lds_barrier();
    const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
    const uint32_t last_m_hi_ep = m_cnt_u - (kMT - 1u) * 16u;
    if (do_rot_u) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t tile_m = (mt + 1u < kMT) ? 16u : last_m_hi_ep;
            if (lane16 < tile_m) {
                float* dst = s.u.accum + static_cast<size_t>(lane16) * 128u +
                             warp * 16u + lane_high * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j] = acc[mt][j] * grid_step;
            }
            lds_barrier();
            for (uint32_t wm = warp; wm < tile_m; wm += 8u) {
                const float* yp = s.u.accum + static_cast<size_t>(wm) * 128u;
                float v0 = yp[lane * 4u + 0u];
                float v1 = yp[lane * 4u + 1u];
                float v2 = yp[lane * 4u + 2u];
                float v3 = yp[lane * 4u + 3u];
                exl3_detail::fwht128(v0, v1, v2, v3, lane);
                bf16_t* dst_b = out_base +
                    static_cast<size_t>(m_base + mt * 16u + wm) * out_row_stride + nb_col_off;
                dst_b[lane * 4u + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 0u]));
                dst_b[lane * 4u + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 1u]));
                dst_b[lane * 4u + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 2u]));
                dst_b[lane * 4u + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 3u]));
            }
            lds_barrier();
        }
    } else {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t tile_m = (mt + 1u < kMT) ? 16u : last_m_hi_ep;
            if (lane16 < tile_m) {
                float* dst = partial_out_m +
                             static_cast<size_t>(m_base + mt * 16u + lane16) * partial_m_stride +
                             warp * 16u + lane_high * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j] = acc[mt][j] * grid_step;
            }
        }
        lds_barrier();
    }
}

template <uint32_t kMT>
__device__ __forceinline__ void gemm_fp8_prequant_f32_mt(
    const uint8_t* w_codes,
    const float* w_scales,
    uint32_t w_scale_stride_bytes,
    uint32_t w_scale_group,
    uint32_t nb,
    uint32_t m_base,
    uint32_t m_count,
    const uint32_t* __restrict__ q_codes_base,
    const float* __restrict__ q_scales_base,
    uint32_t q_row_chunks_stride,
    uint32_t q_chunk_off,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    bool direct_bf16_out,
    bf16_t* out_base,
    uint32_t out_row_stride,
    uint32_t nb_col_off,
    float* partial_out_m,
    uint32_t partial_m_stride,
    GdnDenseVerifySharedMem& s,
    uint32_t tid) {
    const uint32_t m_cnt_u = uniform_u32(m_count);
    const uint32_t kc0_u = uniform_u32(kc0);
    const uint32_t kc1_u = uniform_u32(kc1);
    const bool direct_u = uniform_bool(direct_bf16_out);
    const uint32_t scale_col_shift = uniform_u32(w_scale_group == 128u ? 1u : 0u);
    asm("" : "+v"(tid));
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;

    const uint8_t* wrow = w_codes +
        static_cast<uint64_t>(nb * 8u + warp) * (static_cast<uint64_t>(k) * 16u) +
        static_cast<uint64_t>(lane) * ::shelf::quantization::fp8::kFragLaneBytes;
    const float* wsrow = w_scales +
        static_cast<uint64_t>(nb) * (w_scale_stride_bytes >> 2u);

    uint32_t qrow_off[kMT];
    uint32_t qscale_idx[kMT];
    {
        const uint32_t last_m_hi = m_cnt_u - (kMT - 1u) * 16u;
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t rm = ((mt + 1u < kMT) || (lane16 < last_m_hi)) ? (mt * 16u + lane16) : 0u;
            qscale_idx[mt] = rm;
            qrow_off[mt] = rm * 34u + lane_high * 2u;
        }
    }

    f32x8_t acc[kMT];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
        acc[mt] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    constexpr bool kDoubleBufQ = (kMT <= 2u);
    constexpr uint32_t kBufRowStride = kDoubleBufQ ? (kMT * 16u) : 0u;
    ConstGlobalPtr<uint32_t> qc_g = as_global(q_codes_base);
    ConstGlobalPtr<float> qs_g = as_global(q_scales_base);
    const bool use_nt = (kMT == 1u) && (m_cnt_u <= 4u);

    auto load_qcache = [&](uint32_t kc_idx, uint32_t buf_row_off) {
        for (uint32_t m = warp; m < m_cnt_u; m += 8u) {
            const size_t q_slot = static_cast<size_t>(m_base + m) * q_row_chunks_stride + q_chunk_off + kc_idx;
            s.u.qcache.codes[(buf_row_off + m) * 34u + lane] = qc_g[q_slot * 32u + lane];
        }
        if (tid < m_cnt_u) {
            const size_t q_slot = static_cast<size_t>(m_base + tid) * q_row_chunks_stride + q_chunk_off + kc_idx;
            s.u.qcache.scales[buf_row_off + tid] = qs_g[q_slot];
        }
        lds_barrier();
    };

    for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
        const uint32_t buf_row = kDoubleBufQ ? ((kc & 1u) * kBufRowStride) : 0u;
        const uint32_t buf_code_off = buf_row * 34u;
        load_qcache(kc, buf_row);
        float row_scale[kMT];
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            row_scale[mt] = s.u.qcache.scales[buf_row + qscale_idx[mt]];
        }
#pragma unroll
        for (uint32_t bj = 0u; bj < 2u; ++bj) {
            const uint32_t blk = kc * 2u + bj;
            ConstGlobalPtr<i32x4_t> wp = reinterpret_cast<ConstGlobalPtr<i32x4_t>>(
                as_global(wrow + static_cast<size_t>(blk) * ::shelf::quantization::fp8::kFragBlockBytes));
            const i32x4_t wl = use_nt ? __builtin_nontemporal_load(wp) : wp[0];
            const i32x4_t wh = use_nt ? __builtin_nontemporal_load(wp + 1) : wp[1];
            const float ws_b = wsrow[blk >> scale_col_shift];
            const uint32_t bj_off = buf_code_off + bj * 16u;
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t qbase = qrow_off[mt] + bj_off;
                const u32x2_t b0 = *reinterpret_cast<const u32x2_t*>(s.u.qcache.codes + qbase + 0u);
                const u32x2_t b1 = *reinterpret_cast<const u32x2_t*>(s.u.qcache.codes + qbase + 4u);
                const u32x2_t b2 = *reinterpret_cast<const u32x2_t*>(s.u.qcache.codes + qbase + 8u);
                const u32x2_t b3 = *reinterpret_cast<const u32x2_t*>(s.u.qcache.codes + qbase + 12u);
                f32x8_t c{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                c = wmma_f32_16x16x16_fp8(
                    int32x2_t{wl[0], wl[1]},
                    int32x2_t{static_cast<int32_t>(b0[0]), static_cast<int32_t>(b0[1])}, c);
                c = wmma_f32_16x16x16_fp8(
                    int32x2_t{wl[2], wl[3]},
                    int32x2_t{static_cast<int32_t>(b1[0]), static_cast<int32_t>(b1[1])}, c);
                c = wmma_f32_16x16x16_fp8(
                    int32x2_t{wh[0], wh[1]},
                    int32x2_t{static_cast<int32_t>(b2[0]), static_cast<int32_t>(b2[1])}, c);
                c = wmma_f32_16x16x16_fp8(
                    int32x2_t{wh[2], wh[3]},
                    int32x2_t{static_cast<int32_t>(b3[0]), static_cast<int32_t>(b3[1])}, c);
                const float sc = ws_b * row_scale[mt];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[mt][j] = __fmaf_rn(c[j], sc, acc[mt][j]);
                }
            }
        }
        if constexpr (!kDoubleBufQ) lds_barrier();
    }

    if constexpr (kDoubleBufQ) lds_barrier();
    const uint32_t last_m_hi_ep = m_cnt_u - (kMT - 1u) * 16u;
    if (direct_u) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t tile_m = (mt + 1u < kMT) ? 16u : last_m_hi_ep;
            if (lane16 < tile_m) {
                bf16_t* dst = out_base +
                    static_cast<size_t>(m_base + mt * 16u + lane16) * out_row_stride +
                    nb_col_off + warp * 16u + lane_high * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j] = to_bf16(acc[mt][j]);
            }
        }
    } else {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t tile_m = (mt + 1u < kMT) ? 16u : last_m_hi_ep;
            if (lane16 < tile_m) {
                float* dst = partial_out_m +
                    static_cast<size_t>(m_base + mt * 16u + lane16) * partial_m_stride +
                    warp * 16u + lane_high * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j] = acc[mt][j];
            }
        }
    }
    lds_barrier();
}

__device__ __forceinline__ void verify_rmsnorm_prequant_multi(
    const GdnDenseMegakernelArgs& args,
    const bf16_t* h_in,
    uint32_t p_norm,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t n_projs,
    uint32_t h_blocks,
    uint32_t m_count,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t H = args.hidden_size;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_warps = m_count * n_projs * h_blocks;
    uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseVerifyOffQCodes);
    float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseVerifyOffQScales);
    bf16_t* normed_out = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseVerifyOffNormed);

    for (uint32_t widx = cta * 8u + warp; widx < total_warps; widx += kGrid * 8u) {
        const uint32_t kc = widx % h_blocks;
        const uint32_t t1 = widx / h_blocks;
        const uint32_t proj_idx = t1 % n_projs;
        const uint32_t m = t1 / n_projs;

        float total_sq = 0.0f;
        for (uint32_t b = 0u; b < h_blocks; ++b) {
            total_sq += args.verify_ctrl->norm_partials[m][b];
        }
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + args.eps);
        const uint32_t col0 = kc * 128u + lane * 4u;
        const bf16_t* xp = h_in + static_cast<size_t>(m) * H + col0;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[p_norm].device_ptr) + col0;

        const bf16_t n0 = to_bf16((bf16_ptr(xp + 0u) * inv_rms) * (1.0f + bf16_ptr(nw + 0u)));
        const bf16_t n1 = to_bf16((bf16_ptr(xp + 1u) * inv_rms) * (1.0f + bf16_ptr(nw + 1u)));
        const bf16_t n2 = to_bf16((bf16_ptr(xp + 2u) * inv_rms) * (1.0f + bf16_ptr(nw + 2u)));
        const bf16_t n3 = to_bf16((bf16_ptr(xp + 3u) * inv_rms) * (1.0f + bf16_ptr(nw + 3u)));

        if (proj_idx == 0u) {
            bf16_t* dst = normed_out + static_cast<size_t>(m) * H + col0;
            dst[0] = n0;
            dst[1] = n1;
            dst[2] = n2;
            dst[3] = n3;
        }
        const uint32_t w_idx = (proj_idx == 0u) ? w0 : ((proj_idx == 1u) ? w1 : w2);
        const auto& w = args.weights[w_idx];
        if (w.format == kEncFp8) {
            if (proj_idx == 0u || args.weights[w0].format != kEncFp8) {
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk_fp8(
                    bf16_ptr(&n0), bf16_ptr(&n1), bf16_ptr(&n2), bf16_ptr(&n3),
                    lane, qsc);
                const size_t q_slot =
                    static_cast<size_t>(m) * kGdnDenseVerifyQMaxChunksPerRow + proj_idx * h_blocks + kc;
                qc[q_slot * 32u + lane] = packed;
                if (lane == 0u) qs[q_slot] = qsc;
            }
        } else if (w.format != kEncBf16) {
            const uint16_t* suh = static_cast<const uint16_t*>(w.payload.exl3.suh) + col0;
            float qsc = 0.0f;
            const uint32_t packed = quantize_128_chunk(
                bf16_ptr(&n0) * f16_bits_to_f32(suh[0]),
                bf16_ptr(&n1) * f16_bits_to_f32(suh[1]),
                bf16_ptr(&n2) * f16_bits_to_f32(suh[2]),
                bf16_ptr(&n3) * f16_bits_to_f32(suh[3]),
                lane, qsc);
            const size_t q_slot =
                static_cast<size_t>(m) * kGdnDenseVerifyQMaxChunksPerRow + proj_idx * h_blocks + kc;
            qc[q_slot * 32u + lane] = packed;
            if (lane == 0u) qs[q_slot] = qsc;
        }
    }
}

__device__ __forceinline__ void verify_reduce_splitk_residual_norm(
    const GdnDenseMegakernelArgs& args,
    uint32_t w_idx,
    uint32_t h_blocks,
    uint32_t splits,
    uint32_t m_count,
    const bf16_t* res_in,
    bf16_t* res_out,
    bf16_t* tap_out,
    bf16_t* final_out,
    bool compute_norm_partials,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t H = args.hidden_size;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col = lane * 4u;
    const uint32_t total_warps = m_count * h_blocks;
    const auto& w = args.weights[w_idx];
    const float* yprime_split = reinterpret_cast<const float*>(args.scratch + kGdnDenseVerifyOffYprime);

    for (uint32_t widx = cta * 8u + warp; widx < total_warps; widx += kGrid * 8u) {
        const uint32_t nb = widx % h_blocks;
        const uint32_t m = widx / h_blocks;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (uint32_t sp = 0u; sp < splits; ++sp) {
            const float* yp = yprime_split +
                (static_cast<size_t>(sp * h_blocks + nb) * m_count + m) * 128u + col;
            v0 += yp[0];
            v1 += yp[1];
            v2 += yp[2];
            v3 += yp[3];
        }
        bf16_t o0, o1, o2, o3;
        if (w.format == kEncBf16 || w.format == kEncFp8) {
            o0 = to_bf16(v0);
            o1 = to_bf16(v1);
            o2 = to_bf16(v2);
            o3 = to_bf16(v3);
        } else {
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            const uint16_t* svh = static_cast<const uint16_t*>(w.payload.exl3.svh) + nb * 128u + col;
            o0 = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh[0]));
            o1 = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh[1]));
            o2 = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh[2]));
            o3 = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh[3]));
        }
        const size_t row_off = static_cast<size_t>(m) * H + nb * 128u + col;
        const bf16_t* rp = res_in + row_off;
        const bf16_t r0 = to_bf16(bf16_ptr(&o0) + bf16_ptr(rp + 0u));
        const bf16_t r1 = to_bf16(bf16_ptr(&o1) + bf16_ptr(rp + 1u));
        const bf16_t r2 = to_bf16(bf16_ptr(&o2) + bf16_ptr(rp + 2u));
        const bf16_t r3 = to_bf16(bf16_ptr(&o3) + bf16_ptr(rp + 3u));
        bf16_t* dst = res_out + row_off;
        dst[0] = r0;
        dst[1] = r1;
        dst[2] = r2;
        dst[3] = r3;
        if (tap_out != nullptr) {
            bf16_t* tp = tap_out + row_off;
            tp[0] = r0;
            tp[1] = r1;
            tp[2] = r2;
            tp[3] = r3;
        }
        if (final_out != nullptr) {
            bf16_t* fp = final_out + row_off;
            fp[0] = r0;
            fp[1] = r1;
            fp[2] = r2;
            fp[3] = r3;
        }
        if (compute_norm_partials) {
            const float f0 = bf16_ptr(&r0);
            const float f1 = bf16_ptr(&r1);
            const float f2 = bf16_ptr(&r2);
            const float f3 = bf16_ptr(&r3);
            float sq = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) sq += __shfl_xor(sq, off, 32);
            if (lane == 0u) args.verify_ctrl->norm_partials[m][nb] = sq;
        }
    }
}

__device__ __forceinline__ void run_gdn_verify_core(
    const GdnDenseMegakernelArgs& args,
    const GdnDenseLayerDesc& ld,
    uint32_t m_count,
    GdnDenseVerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t key_heads = args.gdn_key_heads;
    const uint32_t val_heads = args.gdn_val_heads;
    const uint32_t qkv_blocks = 2u * key_heads + val_heads;
    const uint32_t H = args.hidden_size;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    auto gdn_bf16 = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(
            args.scratch + kGdnDenseVerifyOffUnion + static_cast<size_t>(m) * kGdnDenseVerifyGdnTokStride + off);
    };
    auto gdn_f32 = [&](uint32_t m, size_t off) -> float* {
        return reinterpret_cast<float*>(
            args.scratch + kGdnDenseVerifyOffUnion + static_cast<size_t>(m) * kGdnDenseVerifyGdnTokStride + off);
    };

    const bf16_t* normed = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseVerifyOffNormed);
    const uint32_t total_ab = m_count * 2u * val_heads;
    for (uint32_t ab_i = cta * 8u + warp; ab_i < total_ab; ab_i += kGrid * 8u) {
        const uint32_t vh = ab_i % val_heads;
        const uint32_t t1 = ab_i / val_heads;
        const uint32_t is_a = t1 & 1u;
        const uint32_t m = t1 >> 1u;
        const auto& abw = args.weights[is_a != 0u ? ld.w_attn3 : ld.w_attn2];
        ConstGlobalPtr<bf16_t> wrow = as_global(
            static_cast<const bf16_t*>(abw.payload.bf16.data) + static_cast<uint64_t>(vh) * H);
        ConstGlobalPtr<bf16_t> xp = as_global(normed + static_cast<size_t>(m) * H);
        float acc = 0.0f;
        for (uint32_t c = lane * 8u; c < H; c += 256u) {
            const short8_t wv = load_nt_s8(wrow + c);
            const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(xp + c);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc = __fmaf_rn(bf16_short(wv[j]), bf16_short(xv[j]), acc);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_xor(acc, off, 32);
        if (lane == 0u) {
            bf16_t* ab_dst = gdn_bf16(m, kGdnDenseVerifyGdnOffAB) + (is_a != 0u ? val_heads : 0u);
            ab_dst[vh] = to_bf16(acc);
        }
    }

    const uint32_t run_count = args.verify_ctrl->run_count;
    const uint32_t qk_blocks = 2u * key_heads;
    const uint32_t conv_tasks = run_count * qkv_blocks;
    for (uint32_t tc = cta; tc < conv_tasks; tc += kGrid) {
        const uint32_t r_idx = tc / qkv_blocks;
        const uint32_t nb = tc % qkv_blocks;
        const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
        if (run_slot >= args.gdn_state.max_sequences) continue;
        const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
        const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
        const uint32_t ch = nb * 128u + tid;
        bf16_t* cstate = args.gdn_state.conv_base +
            static_cast<uint64_t>(run_slot) * args.gdn_state.conv_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        if (tid < 128u) {
            s0 = bf16_ptr(cstate + ch);
            s1 = bf16_ptr(cstate + args.gdn_state.conv_history_stride + ch);
            s2 = bf16_ptr(cstate + 2ull * args.gdn_state.conv_history_stride + ch);
            const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_attn0].device_ptr) +
                               static_cast<uint64_t>(ch) * 4u;
            w0 = bf16_ptr(cw + 0u);
            w1 = bf16_ptr(cw + 1u);
            w2 = bf16_ptr(cw + 2u);
            w3 = bf16_ptr(cw + 3u);
        }
        for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
            const uint32_t m = m_beg + k_i;
            float xf = 0.0f;
            if (tid < 128u) {
                const bf16_t x_b = gdn_bf16(m, kGdnDenseVerifyGdnOffQkv)[ch];
                const float x = bf16_ptr(&x_b);
                const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                const bf16_t act_bf = to_bf16(y / (1.0f + expf(-y)));
                s0 = s1;
                s1 = s2;
                s2 = x;
                if (args.gdn_conv_history_store != nullptr && m < args.gdn_conv_history_capture_rows) {
                    bf16_t* hp = args.gdn_conv_history_store +
                        static_cast<uint64_t>(m) * args.gdn_conv_history_row_stride +
                        static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
                    hp[ch] = to_bf16(s0);
                    hp[args.gdn_state.conv_history_stride + ch] = to_bf16(s1);
                    hp[2ull * args.gdn_state.conv_history_stride + ch] = x_b;
                }
                if (nb >= qk_blocks) {
                    gdn_bf16(m, kGdnDenseVerifyGdnOffAct)[ch] = act_bf;
                } else {
                    xf = bf16_ptr(&act_bf);
                    float ss = xf * xf;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off, 32);
                    if (lane == 0u) s.red[warp] = ss;
                }
            }
            if (nb < qk_blocks) {
                lds_barrier();
                if (tid < 128u) {
                    const bool is_k = (nb >= key_heads);
                    const uint32_t head = is_k ? (nb - key_heads) : nb;
                    const float hss = s.red[0] + s.red[1] + s.red[2] + s.red[3];
                    const float inv = rsqrtf(hss + 1e-6f);
                    const float post = is_k ? 1.0f : kInvSqrt128;
                    float* dst = gdn_f32(m, is_k ? kGdnDenseVerifyGdnOffNk : kGdnDenseVerifyGdnOffNq) +
                                 head * kGdnDenseGdnHeadDim;
                    dst[tid] = (xf * inv) * post;
                }
                lds_barrier();
            }
        }
        if (tid < 128u) {
            cstate[ch] = to_bf16(s0);
            cstate[args.gdn_state.conv_history_stride + ch] = to_bf16(s1);
            cstate[2ull * args.gdn_state.conv_history_stride + ch] = to_bf16(s2);
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    {
        const uint32_t repeat = val_heads / key_heads;
        const uint32_t gdn_key_feat = key_heads * 128u;
        constexpr uint32_t kVTile = 64u;
        constexpr uint32_t kV4 = kVTile / 4u;
        constexpr uint32_t kWk = 128u;
        constexpr uint32_t kWarps = 8u;
        constexpr uint32_t kRowsPerWave = kWk / kWarps;
        constexpr uint32_t kKStride = 32u / kV4;
        constexpr uint32_t kReps = kRowsPerWave / kKStride;
        constexpr uint32_t kVgPerHead = 128u / kVTile;
        const uint32_t gdn_rec_ctas = val_heads * kVgPerHead;

        for (uint32_t gr = cta; gr < run_count * gdn_rec_ctas; gr += kGrid) {
            const uint32_t r_idx = gr / gdn_rec_ctas;
            const uint32_t g_cta = gr % gdn_rec_ctas;
            const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
            if (run_slot >= args.gdn_state.max_sequences) continue;

            const uint32_t v_head = g_cta / kVgPerHead;
            const uint32_t vg = g_cta % kVgPerHead;
            const uint32_t v0 = vg * kVTile;
            const uint32_t qk_head = v_head / repeat;
            const uint32_t lane_v4 = lane & (kV4 - 1u);
            const uint32_t lane_k = lane / kV4;

            float* const state_head = args.gdn_state.recurrent_base +
                static_cast<uint64_t>(run_slot) * args.gdn_state.recurrent_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.gdn_state.recurrent_layer_stride +
                static_cast<uint64_t>(v_head) * kWk * 128u + v0 + lane_v4 * 4u;
            GlobalPtr<float> state_head_g = as_global(state_head);

            float4 s_reg[kReps];
            const uint32_t k_wave_base = warp * kRowsPerWave;
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                s_reg[r] = load_nt_f4(reinterpret_cast<ConstGlobalPtr<float4>>(
                    state_head_g + static_cast<size_t>(kk) * 128u));
            }

            const float dt_b = bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn1].device_ptr) + v_head);
            const float neg_exp_a = -__expf(
                bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr) + v_head));

            const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
            const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
            for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
                const uint32_t m = m_beg + k_i;
                const bf16_t* b_buf = gdn_bf16(m, kGdnDenseVerifyGdnOffAB);
                const bf16_t* a_buf = b_buf + val_heads;
                if (tid == 0u) {
                    const float bv = bf16_ptr(b_buf + v_head);
                    const float av = bf16_ptr(a_buf + v_head);
                    s.u.gdn.beta = 1.0f / (1.0f + __expf(-bv));
                    s.u.gdn.d_t = __expf(neg_exp_a * __logf(1.0f + __expf(av + dt_b)));
                }
                const float* __restrict__ k_row = gdn_f32(m, kGdnDenseVerifyGdnOffNk) + qk_head * kWk;
                const float* __restrict__ q_row = gdn_f32(m, kGdnDenseVerifyGdnOffNq) + qk_head * kWk;
                float kq_local = 0.0f;
                float kl = 0.0f, ql = 0.0f;
                if (lane < kRowsPerWave) {
                    kl = k_row[k_wave_base + lane];
                    ql = q_row[k_wave_base + lane];
                    kq_local = kl * ql;
                }
#pragma unroll
                for (uint32_t off = 8u; off >= 1u; off >>= 1u) kq_local += __shfl_xor(kq_local, off, 32);

                float4 kv_acc{0.0f, 0.0f, 0.0f, 0.0f};
                float4 sq_acc{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (uint32_t r = 0u; r < kReps; ++r) {
                    const float4 sv = s_reg[r];
                    const float kr = __shfl(kl, r * kKStride + lane_k);
                    const float qr = __shfl(ql, r * kKStride + lane_k);
                    kv_acc.x = __fmaf_rn(sv.x, kr, kv_acc.x);
                    kv_acc.y = __fmaf_rn(sv.y, kr, kv_acc.y);
                    kv_acc.z = __fmaf_rn(sv.z, kr, kv_acc.z);
                    kv_acc.w = __fmaf_rn(sv.w, kr, kv_acc.w);
                    sq_acc.x = __fmaf_rn(sv.x, qr, sq_acc.x);
                    sq_acc.y = __fmaf_rn(sv.y, qr, sq_acc.y);
                    sq_acc.z = __fmaf_rn(sv.z, qr, sq_acc.z);
                    sq_acc.w = __fmaf_rn(sv.w, qr, sq_acc.w);
                }
#pragma unroll
                for (uint32_t off = kV4; off < 32u; off <<= 1u) {
                    kv_acc.x += __shfl_xor(kv_acc.x, off, 32);
                    kv_acc.y += __shfl_xor(kv_acc.y, off, 32);
                    kv_acc.z += __shfl_xor(kv_acc.z, off, 32);
                    kv_acc.w += __shfl_xor(kv_acc.w, off, 32);
                    sq_acc.x += __shfl_xor(sq_acc.x, off, 32);
                    sq_acc.y += __shfl_xor(sq_acc.y, off, 32);
                    sq_acc.z += __shfl_xor(sq_acc.z, off, 32);
                    sq_acc.w += __shfl_xor(sq_acc.w, off, 32);
                }
                if (lane_k == 0u) {
                    s.u.gdn.kv[warp][lane_v4] = kv_acc;
                    s.u.gdn.sq[warp][lane_v4] = sq_acc;
                }
                if (lane == 0u) s.u.gdn.kq[warp] = kq_local;
                lds_barrier();

                float4 kv_sum = s.u.gdn.kv[0][lane_v4];
                float4 sq_sum = s.u.gdn.sq[0][lane_v4];
                float kq_dot = s.u.gdn.kq[0];
#pragma unroll
                for (uint32_t w = 1u; w < kWarps; ++w) {
                    kv_sum.x += s.u.gdn.kv[w][lane_v4].x;
                    kv_sum.y += s.u.gdn.kv[w][lane_v4].y;
                    kv_sum.z += s.u.gdn.kv[w][lane_v4].z;
                    kv_sum.w += s.u.gdn.kv[w][lane_v4].w;
                    sq_sum.x += s.u.gdn.sq[w][lane_v4].x;
                    sq_sum.y += s.u.gdn.sq[w][lane_v4].y;
                    sq_sum.z += s.u.gdn.sq[w][lane_v4].z;
                    sq_sum.w += s.u.gdn.sq[w][lane_v4].w;
                    kq_dot += s.u.gdn.kq[w];
                }
                const float d_t = s.u.gdn.d_t;
                const float beta = s.u.gdn.beta;
                const bf16_t* vp = gdn_bf16(m, kGdnDenseVerifyGdnOffAct) +
                                   2u * gdn_key_feat + v_head * 128u + v0 + lane_v4 * 4u;
                float4 delta;
                delta.x = (bf16_ptr(vp + 0u) - kv_sum.x * d_t) * beta;
                delta.y = (bf16_ptr(vp + 1u) - kv_sum.y * d_t) * beta;
                delta.z = (bf16_ptr(vp + 2u) - kv_sum.z * d_t) * beta;
                delta.w = (bf16_ptr(vp + 3u) - kv_sum.w * d_t) * beta;

                if (warp == 0u && lane_k == 0u) {
                    float4 out4;
                    out4.x = __fmaf_rn(sq_sum.x, d_t, delta.x * kq_dot);
                    out4.y = __fmaf_rn(sq_sum.y, d_t, delta.y * kq_dot);
                    out4.z = __fmaf_rn(sq_sum.z, d_t, delta.z * kq_dot);
                    out4.w = __fmaf_rn(sq_sum.w, d_t, delta.w * kq_dot);
                    *reinterpret_cast<float4*>(
                        gdn_f32(m, kGdnDenseVerifyGdnOffRec) + v_head * 128u + v0 + lane_v4 * 4u) = out4;
                    if (args.gdn_compact_delta != nullptr) {
                        const uint64_t off =
                            static_cast<uint64_t>(ld.state_index) * args.gdn_compact_delta_layer_stride +
                            static_cast<uint64_t>(m) * (val_heads * 128u) +
                            static_cast<uint64_t>(v_head) * 128u + v0 + lane_v4 * 4u;
                        *reinterpret_cast<float4*>(args.gdn_compact_delta + off) = delta;
                    }
                }
                const bool write_anchor =
                    (args.gdn_defer_state_store == 2u) && (k_i == 0u) &&
                    (m_len <= 8u) && (d_t >= 0.85f) && isfinite(d_t);
                if (vg == 0u) {
                    if (tid == 0u && args.gdn_compact_a != nullptr) {
                        const uint64_t aoff =
                            static_cast<uint64_t>(ld.state_index) * args.gdn_compact_a_layer_stride +
                            static_cast<uint64_t>(m) * val_heads + v_head;
                        args.gdn_compact_a[aoff] = write_anchor ? -d_t : d_t;
                    }
                    if (tid < 128u && args.gdn_compact_k != nullptr) {
                        const uint64_t koff =
                            static_cast<uint64_t>(ld.state_index) * args.gdn_compact_k_layer_stride +
                            static_cast<uint64_t>(m) * (val_heads * 128u) +
                            static_cast<uint64_t>(v_head) * 128u + tid;
                        args.gdn_compact_k[koff] = k_row[tid];
                    }
                }
#pragma unroll
                for (uint32_t r = 0u; r < kReps; ++r) {
                    const float kr = __shfl(kl, r * kKStride + lane_k);
                    s_reg[r].x = __fmaf_rn(s_reg[r].x, d_t, kr * delta.x);
                    s_reg[r].y = __fmaf_rn(s_reg[r].y, d_t, kr * delta.y);
                    s_reg[r].z = __fmaf_rn(s_reg[r].z, d_t, kr * delta.z);
                    s_reg[r].w = __fmaf_rn(s_reg[r].w, d_t, kr * delta.w);
                    if (write_anchor) {
                        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                        store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                            state_head_g + static_cast<size_t>(kk) * 128u), s_reg[r]);
                    }
                }
                lds_barrier();
            }
            if (args.gdn_defer_state_store == 0u) {
#pragma unroll
                for (uint32_t r = 0u; r < kReps; ++r) {
                    const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                    store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                        state_head_g + static_cast<size_t>(kk) * 128u), s_reg[r]);
                }
            }
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseVerifyOffQCodes);
    float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseVerifyOffQScales);
    const uint32_t total_g = m_count * val_heads;
    const auto& w_out = args.weights[ld.w_attn4];
    for (uint32_t g_i = cta * 8u + warp; g_i < total_g; g_i += kGrid * 8u) {
        const uint32_t m = g_i / val_heads;
        const uint32_t v_head = g_i % val_heads;
        const float* rv = gdn_f32(m, kGdnDenseVerifyGdnOffRec) + v_head * 128u;
        const bf16_t* zv = gdn_bf16(m, kGdnDenseVerifyGdnOffZ) + v_head * 128u;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
        const float x0 = rv[lane * 4u + 0u];
        const float x1 = rv[lane * 4u + 1u];
        const float x2 = rv[lane * 4u + 2u];
        const float x3 = rv[lane * 4u + 3u];
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off, 32);
        const float inv = rsqrtf(ss / 128.0f + args.eps);
        auto apply = [&](uint32_t k, float x) -> bf16_t {
            const float x_norm = __bfloat162float(__float2bfloat16(x * inv));
            const float rn = x_norm * bf16_ptr(nw + k);
            const float zf = bf16_ptr(zv + k);
            const float gz = zf / (1.0f + expf(-zf));
            return to_bf16(rn * gz);
        };
        const bf16_t b0 = apply(lane * 4u + 0u, x0);
        const bf16_t b1 = apply(lane * 4u + 1u, x1);
        const bf16_t b2 = apply(lane * 4u + 2u, x2);
        const bf16_t b3 = apply(lane * 4u + 3u, x3);
        if (w_out.format == kEncBf16) {
            bf16_t* dst = gdn_bf16(m, kGdnDenseVerifyGdnOffGated) + v_head * 128u;
            dst[lane * 4u + 0u] = b0;
            dst[lane * 4u + 1u] = b1;
            dst[lane * 4u + 2u] = b2;
            dst[lane * 4u + 3u] = b3;
        } else if (w_out.format == kEncFp8) {
            float qsc = 0.0f;
            const uint32_t packed = quantize_128_chunk_fp8(
                bf16_ptr(&b0), bf16_ptr(&b1), bf16_ptr(&b2), bf16_ptr(&b3),
                lane, qsc);
            const size_t q_slot = static_cast<size_t>(m) * kGdnDenseVerifyQMaxChunksPerRow + v_head;
            qc[q_slot * 32u + lane] = packed;
            if (lane == 0u) qs[q_slot] = qsc;
        } else {
            const uint16_t* suh =
                static_cast<const uint16_t*>(w_out.payload.exl3.suh) + v_head * 128u + lane * 4u;
            float qsc = 0.0f;
            const uint32_t packed = quantize_128_chunk(
                bf16_ptr(&b0) * f16_bits_to_f32(suh[0]),
                bf16_ptr(&b1) * f16_bits_to_f32(suh[1]),
                bf16_ptr(&b2) * f16_bits_to_f32(suh[2]),
                bf16_ptr(&b3) * f16_bits_to_f32(suh[3]),
                lane, qsc);
            const size_t q_slot = static_cast<size_t>(m) * kGdnDenseVerifyQMaxChunksPerRow + v_head;
            qc[q_slot * 32u + lane] = packed;
            if (lane == 0u) qs[q_slot] = qsc;
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);
}

template <KVCacheDType kKvDType>
__device__ __forceinline__ void run_attn_verify_core(
    const GdnDenseMegakernelArgs& args,
    const GdnDenseLayerDesc& ld,
    uint32_t m_count,
    GdnDenseVerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    asm("" : "+v"(tid));
    const uint32_t q_heads = args.q_heads;
    const uint32_t kv_heads = args.kv_heads;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    auto attn_bf16 = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(
            args.scratch + kGdnDenseVerifyOffUnion + static_cast<size_t>(m) * kGdnDenseVerifyAttnTokStride + off);
    };
    float* attn_partials = reinterpret_cast<float*>(args.scratch + kGdnDenseVerifyOffAttnPartials);
    uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseVerifyOffQCodes);
    float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseVerifyOffQScales);

    const uint32_t heads_per_row = q_heads + kv_heads;
    const uint32_t total_head_tasks = m_count * heads_per_row;
    for (uint32_t ht = cta; ht < total_head_tasks; ht += kGrid) {
        const uint32_t m = ht / heads_per_row;
        const uint32_t local_h = ht % heads_per_row;
        const bool is_k = (local_h >= q_heads);
        const uint32_t h = is_k ? (local_h - q_heads) : local_h;
        const bf16_t* src = is_k
            ? (attn_bf16(m, kGdnDenseVerifyAttnOffKRaw) + h * 256u)
            : (attn_bf16(m, kGdnDenseVerifyAttnOffQproj) + h * 512u);
        const bf16_t* nw = static_cast<const bf16_t*>(
            args.params[is_k ? ld.p_attn1 : ld.p_attn0].device_ptr);
        const float x = bf16_ptr(src + tid);
        float ss = x * x;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off, 32);
        if (lane == 0u) s.red[warp] = ss;
        lds_barrier();
        const float total_ss =
            s.red[0] + s.red[1] + s.red[2] + s.red[3] + s.red[4] + s.red[5] + s.red[6] + s.red[7];
        const float inv = rsqrtf(total_ss / 256.0f + args.eps);
        s.u.attn.q_lds[tid] = (x * inv) * (1.0f + bf16_ptr(nw + tid));
        lds_barrier();
        float y = s.u.attn.q_lds[tid];
        if (tid < 64u) {
            const uint32_t pi = tid < 32u ? tid : (tid - 32u);
            const uint32_t partner = tid < 32u ? (tid + 32u) : (tid - 32u);
            const float cs = args.verify_ctrl->rope_cos[m][pi];
            const float sn = args.verify_ctrl->rope_sin[m][pi];
            const float xp = s.u.attn.q_lds[partner];
            y = (tid < 32u) ? __fmaf_rn(y, cs, -__fmul_rn(xp, sn))
                            : __fmaf_rn(y, cs, __fmul_rn(xp, sn));
        }
        bf16_t* dst = is_k
            ? (attn_bf16(m, kGdnDenseVerifyAttnOffKRot) + h * 256u)
            : (attn_bf16(m, kGdnDenseVerifyAttnOffQRot) + h * 256u);
        dst[tid] = to_bf16(y);
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    if (tid < 64u) {
        const bool is_v = (tid >= 32u);
        uint32_t kv_lane = tid & 31u;
        asm("" : "+v"(kv_lane));
        const uint32_t total_kv_tasks = m_count * kv_heads;
        for (uint32_t kvt = cta; kvt < total_kv_tasks; kvt += kGrid) {
            const uint32_t m = kvt / kv_heads;
            const uint32_t h = kvt % kv_heads;
            const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
            const uint32_t pos = args.positions != nullptr ? args.positions[m] : 0u;
            const bf16_t* kv_src = is_v
                ? (attn_bf16(m, kGdnDenseVerifyAttnOffVRaw) + h * 256u)
                : (attn_bf16(m, kGdnDenseVerifyAttnOffKRot) + h * 256u);
            if constexpr (kKvDType == KVCacheDType::ROTG4) {
                rotg4_append_warp(args, ld.state_index, slot, pos, h, is_v, kv_src, kv_lane);
            } else if constexpr (kKvDType == KVCacheDType::FP8_E4M3) {
                fp8_append_warp(args, ld.state_index, slot, pos, h, is_v, kv_src, kv_lane);
            } else {
                bf16_append_warp(args, ld.state_index, slot, pos, h, is_v, kv_src, kv_lane);
            }
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    const uint32_t q_per_kv = q_heads / kv_heads;
    const uint32_t run_count = args.verify_ctrl->run_count;
    const uint32_t splits = args.verify_ctrl->attn_splits;
    const uint32_t total_attn_tasks = args.verify_ctrl->attn_total_tasks;
    const auto& w_o = args.weights[ld.w_attn3];

    for (uint32_t task = cta; task < total_attn_tasks; task += kGrid) {
        const uint32_t split = task % splits;
        const uint32_t qkv_tile = task / splits;
        const uint32_t kv_head = qkv_tile % kv_heads;
        const uint32_t tile_global = qkv_tile / kv_heads;

        uint32_t r_idx = 0u;
        while (r_idx + 1u < run_count &&
               args.verify_ctrl->attn_run_tile_off[r_idx + 1u] <= tile_global) {
            ++r_idx;
        }
        const uint32_t local_q_tile = tile_global - args.verify_ctrl->attn_run_tile_off[r_idx];
        const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
        const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
        const uint32_t slot = args.verify_ctrl->run_slot[r_idx];
        const uint32_t q_total = m_len * q_per_kv;
        const uint32_t q_idx = local_q_tile * 8u + warp;

        if (q_idx < q_total) {
            const uint32_t m = m_beg + (q_idx / q_per_kv);
            const uint32_t ql = q_idx % q_per_kv;
            const uint32_t qh = kv_head * q_per_kv + ql;
            const uint32_t pos = args.positions != nullptr ? args.positions[m] : 0u;
            const uint32_t visible_tok = pos + 1u;
            const uint32_t last_pos = args.positions != nullptr ? args.positions[m_beg + m_len - 1u] : pos;
            const uint32_t max_vis = last_pos + 1u;
            const uint32_t tok_per_split = (max_vis + splits - 1u) / splits;
            const uint32_t kv_begin = split * tok_per_split;
            const uint32_t kv_end_raw = kv_begin + tok_per_split;
            const uint32_t kv_end = kv_end_raw < visible_tok ? kv_end_raw : visible_tok;
            const bool valid_slot = (slot < args.table.max_sequences);

            float o_acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m_run = -1e30f;
            float l_run = 0.0f;

            if (valid_slot && kv_begin < kv_end) {
                const float attn_scale = 0.0625f;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                float q_reg[8];
                const bf16_t* qp = attn_bf16(m, kGdnDenseVerifyAttnOffQRot) +
                                   static_cast<size_t>(qh) * 256u + lane * 8u;
                if constexpr (kKvDType == KVCacheDType::ROTG4) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        q_reg[j] = bf16_ptr(qp + j) * rotg4_sign_nohoist(lane * 8u + j, rot::kSaltKQ);
                    }
                    rot::wht32_warp(q_reg, lane);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] *= attn_scale;

                    const uint32_t pt = args.rotg4_page_tokens;
                    const uint32_t g = lane >> 2u;
                    const float g4_lut = rot::kG4F32[lane & 15u];
                    const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                    rotg4_attn_range_fast(
                        args, ld.state_index, bt, pt, kv_begin, kv_end, kv_head, lane, g,
                        k_slot_bytes, g4_lut, q_reg, m_run, l_run, o_acc);
                } else if constexpr (kKvDType == KVCacheDType::FP8_E4M3) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] = bf16_ptr(qp + j) * attn_scale;
                    const auto& kv = args.kv_fp8;
                    const uint64_t layer_base = static_cast<uint64_t>(ld.state_index) * kv.elems_per_layer;
                    for (uint32_t kpos = kv_begin; kpos < kv_end; ++kpos) {
                        const uint32_t pg_idx = kpos / kv.page_tokens;
                        const uint32_t off = kpos % kv.page_tokens;
                        const uint32_t phys = pg_idx < args.table.block_table_stride
                            ? bt[pg_idx] : kv.num_pages;
                        if (phys >= kv.num_pages) continue;
                        const uint64_t base = layer_base +
                            static_cast<uint64_t>(phys) * kv.elems_per_page +
                            static_cast<uint64_t>(off) * kv.elems_per_token +
                            static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
                        const uint64_t si =
                            ((static_cast<uint64_t>(ld.state_index) * kv.num_pages + phys) * kv.page_tokens + off) *
                            kv.kv_heads + kv_head;
                        const uint2 kw = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint8_t*>(kv.k_pool) + base);
                        const float4 kf0 = fp8_decode_x4(kw.x);
                        const float4 kf1 = fp8_decode_x4(kw.y);
                        float dot = q_reg[0] * kf0.x + q_reg[1] * kf0.y + q_reg[2] * kf0.z + q_reg[3] * kf0.w +
                                    q_reg[4] * kf1.x + q_reg[5] * kf1.y + q_reg[6] * kf1.z + q_reg[7] * kf1.w;
#pragma unroll
                        for (uint32_t sh = 16u; sh > 0u; sh >>= 1u) dot += __shfl_xor(dot, sh, 32);
                        dot *= kv.k_scale_pool[si];
                        const float m_new = fmaxf(m_run, dot);
                        const float alpha = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;
                        const float w = __expf(dot - m_new);
                        m_run = m_new;
                        l_run = l_run * alpha + w;
                        const float wv = w * kv.v_scale_pool[si];
                        const uint2 vw = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint8_t*>(kv.v_pool) + base);
                        const float4 vf0 = fp8_decode_x4(vw.x);
                        const float4 vf1 = fp8_decode_x4(vw.y);
                        o_acc[0] = __fmaf_rn(o_acc[0], alpha, wv * vf0.x);
                        o_acc[1] = __fmaf_rn(o_acc[1], alpha, wv * vf0.y);
                        o_acc[2] = __fmaf_rn(o_acc[2], alpha, wv * vf0.z);
                        o_acc[3] = __fmaf_rn(o_acc[3], alpha, wv * vf0.w);
                        o_acc[4] = __fmaf_rn(o_acc[4], alpha, wv * vf1.x);
                        o_acc[5] = __fmaf_rn(o_acc[5], alpha, wv * vf1.y);
                        o_acc[6] = __fmaf_rn(o_acc[6], alpha, wv * vf1.z);
                        o_acc[7] = __fmaf_rn(o_acc[7], alpha, wv * vf1.w);
                    }
                } else {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] = bf16_ptr(qp + j) * attn_scale;
                    const auto& kv = args.kv_bf16;
                    const uint64_t layer_base = static_cast<uint64_t>(ld.state_index) * kv.elems_per_layer;
                    for (uint32_t kpos = kv_begin; kpos < kv_end; ++kpos) {
                        const uint32_t pg_idx = kpos / kv.page_tokens;
                        const uint32_t off = kpos % kv.page_tokens;
                        const uint32_t phys = pg_idx < args.table.block_table_stride
                            ? bt[pg_idx] : kv.num_pages;
                        if (phys >= kv.num_pages) continue;
                        const uint64_t base = layer_base +
                            static_cast<uint64_t>(phys) * kv.elems_per_page +
                            static_cast<uint64_t>(off) * kv.elems_per_token +
                            static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
                        const short8_t ks = load_nt_s8(as_global(kv.k_pool + base));
                        float dot = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) dot = __fmaf_rn(q_reg[j], bf16_short(ks[j]), dot);
#pragma unroll
                        for (uint32_t sh = 16u; sh > 0u; sh >>= 1u) dot += __shfl_xor(dot, sh, 32);
                        const float m_new = fmaxf(m_run, dot);
                        const float alpha = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;
                        const float w = __expf(dot - m_new);
                        m_run = m_new;
                        l_run = l_run * alpha + w;
                        const short8_t vs = load_nt_s8(as_global(kv.v_pool + base));
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) o_acc[j] = __fmaf_rn(o_acc[j], alpha, w * bf16_short(vs[j]));
                    }
                }
            }

            if (splits == 1u) {
                const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) o_acc[j] *= inv_l;
                if constexpr (kKvDType == KVCacheDType::ROTG4) {
                    rot::wht32_warp(o_acc, lane);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        o_acc[j] *= rotg4_sign_nohoist(lane * 8u + j, rot::kSaltVO);
                    }
                }
                const bf16_t* gp = attn_bf16(m, kGdnDenseVerifyAttnOffQproj) + qh * 512u + 256u + lane * 8u;
                bf16_t* dst = attn_bf16(m, kGdnDenseVerifyAttnOffGated) + qh * 256u + lane * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float gv = bf16_ptr(gp + j);
                    const float gs = 1.0f / (1.0f + __expf(-gv));
                    dst[j] = to_bf16(o_acc[j] * gs);
                }
            } else {
                float* p_dst = attn_partials +
                    (static_cast<size_t>(task) * 8u + warp) * kGdnDensePartialFloats;
                if (lane == 0u) {
                    p_dst[0] = m_run;
                    p_dst[1] = l_run;
                }
                if (l_run > 0.0f) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) p_dst[2u + lane * 8u + j] = o_acc[j];
                }
            }
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    if (splits > 1u) {
        const uint32_t total_qh = m_count * q_heads;
        for (uint32_t t = cta; t < total_qh; t += kGrid) {
            const uint32_t m = t / q_heads;
            const uint32_t qh = t % q_heads;
            const uint32_t kvh = qh / q_per_kv;
            const uint32_t ql = qh % q_per_kv;

            uint32_t r_idx = 0u;
            while (r_idx + 1u < run_count &&
                   args.verify_ctrl->run_begin[r_idx + 1u] <= m) {
                ++r_idx;
            }
            const uint32_t local_m = m - args.verify_ctrl->run_begin[r_idx];
            const uint32_t q_idx = local_m * q_per_kv + ql;
            const uint32_t tile_global = args.verify_ctrl->attn_run_tile_off[r_idx] + (q_idx >> 3u);
            const uint32_t qkv_tile = tile_global * kv_heads + kvh;
            const uint32_t q_warp = q_idx & 7u;

            float m_max = -1e30f;
            for (uint32_t sp = 0u; sp < splits; ++sp) {
                const uint32_t task_id = qkv_tile * splits + sp;
                const float* p = attn_partials +
                    (static_cast<size_t>(task_id) * 8u + q_warp) * kGdnDensePartialFloats;
                if (p[1] > 0.0f) m_max = fmaxf(m_max, p[0]);
            }
            float l_sum = 0.0f;
            float val = 0.0f;
            for (uint32_t sp = 0u; sp < splits; ++sp) {
                const uint32_t task_id = qkv_tile * splits + sp;
                const float* p = attn_partials +
                    (static_cast<size_t>(task_id) * 8u + q_warp) * kGdnDensePartialFloats;
                const float l_sp = p[1];
                if (l_sp > 0.0f) {
                    const float w = __expf(p[0] - m_max);
                    l_sum += l_sp * w;
                    val += p[2u + tid] * w;
                }
            }
            val = (l_sum > 0.0f) ? (val / l_sum) : 0.0f;
            if constexpr (kKvDType == KVCacheDType::ROTG4) {
                for (uint32_t half = 1u; half < 256u; half <<= 1u) {
                    s.red[tid] = val;
                    lds_barrier();
                    const float other = s.red[tid ^ half];
                    lds_barrier();
                    val = ((tid & half) != 0u) ? (other - val) : (val + other);
                }
                val = val * rot::kInvSqrt256 * rotg4_sign_nohoist(tid, rot::kSaltVO);
            }
            const float gv = bf16_ptr(attn_bf16(m, kGdnDenseVerifyAttnOffQproj) + qh * 512u + 256u + tid);
            const float gs = 1.0f / (1.0f + __expf(-gv));
            const bf16_t att_b = to_bf16(val * gs);
            if (w_o.format == kEncBf16) {
                attn_bf16(m, kGdnDenseVerifyAttnOffGated)[qh * 256u + tid] = att_b;
            } else {
                s.u.attn.tmp_bf[tid] = att_b;
                lds_barrier();
                if (tid < 64u) {
                    const uint32_t half_c = tid >> 5u;
                    const uint32_t q_lane = tid & 31u;
                    const uint32_t kc = qh * 2u + half_c;
                    const size_t q_slot = static_cast<size_t>(m) * kGdnDenseVerifyQMaxChunksPerRow + kc;
                    if (w_o.format == kEncFp8) {
                        quantize_128_chunk_fp8_bf16(
                            s.u.attn.tmp_bf + half_c * 128u, q_lane,
                            qc + q_slot * 32u, qs + q_slot);
                    } else {
                        const uint16_t* suh = static_cast<const uint16_t*>(w_o.payload.exl3.suh) + kc * 128u;
                        quantize_128_chunk_suh(
                            s.u.attn.tmp_bf + half_c * 128u, suh, q_lane,
                            qc + q_slot * 32u, qs + q_slot);
                    }
                }
                lds_barrier();
            }
        }
        grid_barrier(args.ctrl, s.base_epoch, tid);
    } else if (w_o.format != kEncBf16) {
        const uint32_t o_k_chunks = q_heads * 2u;
        const uint32_t total_pq = m_count * o_k_chunks;
        for (uint32_t widx = cta * 8u + warp; widx < total_pq; widx += kGrid * 8u) {
            const uint32_t kc = widx % o_k_chunks;
            const uint32_t m = widx / o_k_chunks;
            const bf16_t* src = attn_bf16(m, kGdnDenseVerifyAttnOffGated) + kc * 128u;
            const size_t q_slot = static_cast<size_t>(m) * kGdnDenseVerifyQMaxChunksPerRow + kc;
            if (w_o.format == kEncFp8) {
                quantize_128_chunk_fp8_bf16(src, lane, qc + q_slot * 32u, qs + q_slot);
            } else {
                const uint16_t* suh = static_cast<const uint16_t*>(w_o.payload.exl3.suh) + kc * 128u;
                quantize_128_chunk_suh(src, suh, lane, qc + q_slot * 32u, qs + q_slot);
            }
        }
        grid_barrier(args.ctrl, s.base_epoch, tid);
    }
}

template <KVCacheDType kKvDType>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(9, 12)))
void gdn_dense_verify_megakernel_kernel(GdnDenseMegakernelArgs in_args) {
    const uint32_t tid = threadIdx.x;
    __shared__ GdnDenseVerifySharedMem s;
    static_assert(sizeof(GdnDenseMegakernelArgs) % 4u == 0u);
    static_assert(sizeof(GdnDenseLayerDesc) % 4u == 0u);
    static_assert(sizeof(GdnDenseLayerDesc) <= kThreads * 4u);

    if (tid == 0u) {
        *reinterpret_cast<GdnDenseMegakernelArgs*>(s.args_buf) = in_args;
        s.base_epoch = __scoped_atomic_load_n(&in_args.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.cta_lds = blockIdx.x;
    }
    lds_barrier();

    const GdnDenseMegakernelArgs& args = *reinterpret_cast<const GdnDenseMegakernelArgs*>(s.args_buf);
    const GdnDenseLayerDesc& ld = *reinterpret_cast<const GdnDenseLayerDesc*>(s.ld_buf);
    const uint32_t cta = s.cta_lds;
    const uint32_t m_count = uniform_u32(args.rows);
    const uint32_t H = args.hidden_size;
    const uint32_t h_blocks = H >> 7u;

    {
        const auto& ew = args.weights[args.w_embed];
        const bool is_int8_w32 = (ew.format == kEncInt8W32);
        const bool has_table = is_int8_w32
            ? (ew.payload.block.codes != nullptr && ew.payload.block.scales != nullptr)
            : (ew.format == kEncBf16 && ew.payload.bf16.data != nullptr);
        bool all_valid = has_table;
        if (all_valid) {
            for (uint32_t m = 0u; m < m_count; ++m) {
                const int32_t tok = args.token_ids[m];
                if (tok < 0 || static_cast<uint32_t>(tok) >= ew.rows) {
                    all_valid = false;
                    break;
                }
            }
        }
        if (!all_valid) {
            if (cta == 0u && tid == 0u && args.error_word != nullptr) {
                atomicCAS(args.error_word,
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
            }
            const uint32_t total_e = m_count * H;
            for (uint32_t idx = cta * kThreads + tid; idx < total_e; idx += kGrid * kThreads) {
                if (args.final_hidden_out != nullptr) args.final_hidden_out[idx] = bf16_t{0};
                for (uint32_t t = 0u; t < kGdnDenseMaxTaps; ++t) {
                    if (args.tap_outputs[t] != nullptr) args.tap_outputs[t][idx] = bf16_t{0};
                }
            }
            return;
        }

        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t total_w = m_count * h_blocks;
        bf16_t* h_a = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseVerifyOffHiddenA);
        for (uint32_t widx = cta * 8u + warp; widx < total_w; widx += kGrid * 8u) {
            const uint32_t nb = widx % h_blocks;
            const uint32_t m = widx / h_blocks;
            const int32_t tok = args.token_ids[m];
            const uint32_t col0 = nb * 128u + lane * 4u;
            bf16_t v[4];
            if (is_int8_w32) {
                const size_t codes_stride =
                    ew.payload.block.codes_row_stride_bytes != 0u
                        ? ew.payload.block.codes_row_stride_bytes : H;
                const size_t scale_stride =
                    ew.payload.block.scale_row_stride_bytes != 0u
                        ? ew.payload.block.scale_row_stride_bytes : ((H >> 5u) * 2u);
                const int8_t* rc =
                    static_cast<const int8_t*>(ew.payload.block.codes) +
                    static_cast<size_t>(tok) * codes_stride + col0;
                const uint16_t* rs = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(ew.payload.block.scales) +
                    static_cast<size_t>(tok) * scale_stride);
                const float sc_f = f16_bits_to_f32(rs[col0 >> 5u]);
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) v[j] = to_bf16(static_cast<float>(rc[j]) * sc_f);
            } else {
                const bf16_t* src = static_cast<const bf16_t*>(ew.payload.bf16.data) +
                                    static_cast<size_t>(tok) * H + col0;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) v[j] = src[j];
            }
            bf16_t* dst = h_a + static_cast<size_t>(m) * H + col0;
            float sq = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                dst[j] = v[j];
                const float vf = bf16_ptr(&v[j]);
                sq = __fmaf_rn(vf, vf, sq);
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) sq += __shfl_xor(sq, off, 32);
            if (lane == 0u) args.verify_ctrl->norm_partials[m][nb] = sq;
        }

        if (cta == 0u && tid == 0u) {
            uint32_t rc = 0u;
            uint32_t m = 0u;
            uint32_t total_q_tiles = 0u;
            const uint32_t q_per_kv = args.kv_heads != 0u ? (args.q_heads / args.kv_heads) : 1u;
            while (m < m_count) {
                const uint32_t sl = args.slots != nullptr ? args.slots[m] : 0u;
                uint32_t len = 1u;
                while (m + len < m_count &&
                       (args.slots != nullptr ? args.slots[m + len] : 0u) == sl) {
                    ++len;
                }
                args.verify_ctrl->run_begin[rc] = m;
                args.verify_ctrl->run_len[rc] = len;
                args.verify_ctrl->run_slot[rc] = sl;
                const uint32_t q_tiles = (len * q_per_kv + 7u) >> 3u;
                args.verify_ctrl->attn_run_q_tiles[rc] = q_tiles;
                args.verify_ctrl->attn_run_tile_off[rc] = total_q_tiles;
                total_q_tiles += q_tiles;
                ++rc;
                m += len;
            }
            args.verify_ctrl->run_count = rc;
            const uint32_t base_tasks = total_q_tiles * args.kv_heads;
            const uint32_t splits = (base_tasks > 0u && base_tasks <= 64u) ? (kGrid / base_tasks) : 1u;
            args.verify_ctrl->attn_splits = splits;
            args.verify_ctrl->attn_total_tasks = base_tasks * splits;
        }

        if (cta >= 1u && cta <= m_count && tid < 32u) {
            const uint32_t m = cta - 1u;
            const uint32_t pos = args.positions != nullptr ? args.positions[m] : 0u;
            const uint32_t rope_pos = args.rope_positions != nullptr ? args.rope_positions[m] : pos;
            const double freq = args.rope_has_inv_freq != 0u && args.rope_inv_freq != nullptr
                ? args.rope_inv_freq[tid]
                : 1.0 / pow(static_cast<double>(args.rope_theta), static_cast<double>(tid) / 32.0);
            double sn = 0.0, cs = 0.0;
            sincos(static_cast<double>(rope_pos) * freq, &sn, &cs);
            args.verify_ctrl->rope_cos[m][tid] = static_cast<float>(cs) * args.rope_attention_factor;
            args.verify_ctrl->rope_sin[m][tid] = static_cast<float>(sn) * args.rope_attention_factor;
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    constexpr uint32_t kGdnTokBf16Stride = static_cast<uint32_t>(kGdnDenseVerifyGdnTokStride / sizeof(bf16_t));
    constexpr uint32_t kAttnTokBf16Stride = static_cast<uint32_t>(kGdnDenseVerifyAttnTokStride / sizeof(bf16_t));

    for (uint32_t li = 0u; li < args.layer_count; ++li) {
        if (tid < sizeof(GdnDenseLayerDesc) / 4u) {
            reinterpret_cast<uint32_t*>(s.ld_buf)[tid] =
                reinterpret_cast<const uint32_t*>(args.layers + li)[tid];
        }
        lds_barrier();

        for (uint32_t stage = 0u; stage < 4u; ++stage) {
            if (stage == 0u) {
                const bf16_t* h_a = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseVerifyOffHiddenA);
                if (ld.is_gdn != 0u) {
                    verify_rmsnorm_prequant_multi(args, h_a, ld.p_input_norm, ld.w_attn0, ld.w_attn1, 0u, 2u, h_blocks, m_count, cta, tid);
                    if (tid == 0u) {
                        const uint32_t qkv_b = 2u * args.gdn_key_heads + args.gdn_val_heads;
                        const uint32_t val_b = args.gdn_val_heads;
                        s.lin.n_projs = 2u;
                        s.lin.w_idx[0] = ld.w_attn0; s.lin.w_idx[1] = ld.w_attn1; s.lin.w_idx[2] = 0u;
                        s.lin.n_blocks[0] = qkv_b; s.lin.n_blocks[1] = val_b; s.lin.n_blocks[2] = 0u;
                        const bool fp8_share =
                            args.weights[ld.w_attn0].format == kEncFp8 &&
                            args.weights[ld.w_attn1].format == kEncFp8;
                        s.lin.q_off[0] = 0u;
                        s.lin.q_off[1] = fp8_share ? 0u : h_blocks;
                        s.lin.q_off[2] = 0u;
                        s.lin.out_off[0] = static_cast<uint32_t>(kGdnDenseVerifyOffUnion + kGdnDenseVerifyGdnOffQkv);
                        s.lin.out_off[1] = static_cast<uint32_t>(kGdnDenseVerifyOffUnion + kGdnDenseVerifyGdnOffZ);
                        s.lin.out_off[2] = 0u;
                        s.lin.out_stride[0] = kGdnTokBf16Stride;
                        s.lin.out_stride[1] = kGdnTokBf16Stride;
                        s.lin.out_stride[2] = 0u;
                        s.lin.in_off = static_cast<uint32_t>(kGdnDenseVerifyOffNormed);
                        s.lin.in_stride = H;
                        s.lin.k_elems = H;
                        s.lin.k_chunks = h_blocks;
                        s.lin.total_n_blocks = qkv_b + val_b;
                        s.lin.splits = 1u;
                        s.lin.use_splitk = 0u;
                    }
                } else {
                    verify_rmsnorm_prequant_multi(args, h_a, ld.p_input_norm, ld.w_attn0, ld.w_attn1, ld.w_attn2, 3u, h_blocks, m_count, cta, tid);
                    if (tid == 0u) {
                        const uint32_t q_b = 4u * args.q_heads;
                        const uint32_t kv_b = 2u * args.kv_heads;
                        s.lin.n_projs = 3u;
                        s.lin.w_idx[0] = ld.w_attn0; s.lin.w_idx[1] = ld.w_attn1; s.lin.w_idx[2] = ld.w_attn2;
                        s.lin.n_blocks[0] = q_b; s.lin.n_blocks[1] = kv_b; s.lin.n_blocks[2] = kv_b;
                        const bool w0_fp8 = args.weights[ld.w_attn0].format == kEncFp8;
                        s.lin.q_off[0] = 0u;
                        s.lin.q_off[1] = (w0_fp8 && args.weights[ld.w_attn1].format == kEncFp8) ? 0u : h_blocks;
                        s.lin.q_off[2] = (w0_fp8 && args.weights[ld.w_attn2].format == kEncFp8) ? 0u : (2u * h_blocks);
                        s.lin.out_off[0] = static_cast<uint32_t>(kGdnDenseVerifyOffUnion + kGdnDenseVerifyAttnOffQproj);
                        s.lin.out_off[1] = static_cast<uint32_t>(kGdnDenseVerifyOffUnion + kGdnDenseVerifyAttnOffKRaw);
                        s.lin.out_off[2] = static_cast<uint32_t>(kGdnDenseVerifyOffUnion + kGdnDenseVerifyAttnOffVRaw);
                        s.lin.out_stride[0] = kAttnTokBf16Stride;
                        s.lin.out_stride[1] = kAttnTokBf16Stride;
                        s.lin.out_stride[2] = kAttnTokBf16Stride;
                        s.lin.in_off = static_cast<uint32_t>(kGdnDenseVerifyOffNormed);
                        s.lin.in_stride = H;
                        s.lin.k_elems = H;
                        s.lin.k_chunks = h_blocks;
                        s.lin.total_n_blocks = q_b + 2u * kv_b;
                        s.lin.splits = 1u;
                        s.lin.use_splitk = 0u;
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, tid);
            } else if (stage == 1u) {
                if (ld.is_gdn != 0u) {
                    run_gdn_verify_core(args, ld, m_count, s, cta, tid);
                    if (tid == 0u) {
                        const uint32_t k_e = args.gdn_val_heads * 128u;
                        s.lin.n_projs = 1u;
                        s.lin.w_idx[0] = ld.w_attn4;
                        s.lin.n_blocks[0] = h_blocks;
                        s.lin.q_off[0] = 0u;
                        s.lin.out_off[0] = 0u;
                        s.lin.out_stride[0] = 0u;
                        s.lin.in_off = static_cast<uint32_t>(kGdnDenseVerifyOffUnion + kGdnDenseVerifyGdnOffGated);
                        s.lin.in_stride = kGdnTokBf16Stride;
                        s.lin.k_elems = k_e;
                        s.lin.k_chunks = k_e >> 7u;
                        s.lin.total_n_blocks = h_blocks;
                        s.lin.splits = choose_verify_splits(h_blocks, k_e >> 7u, m_count);
                        s.lin.use_splitk = 1u;
                    }
                } else {
                    run_attn_verify_core<kKvDType>(args, ld, m_count, s, cta, tid);
                    if (tid == 0u) {
                        const uint32_t k_e = args.q_heads * 256u;
                        s.lin.n_projs = 1u;
                        s.lin.w_idx[0] = ld.w_attn3;
                        s.lin.n_blocks[0] = h_blocks;
                        s.lin.q_off[0] = 0u;
                        s.lin.out_off[0] = 0u;
                        s.lin.out_stride[0] = 0u;
                        s.lin.in_off = static_cast<uint32_t>(kGdnDenseVerifyOffUnion + kGdnDenseVerifyAttnOffGated);
                        s.lin.in_stride = kAttnTokBf16Stride;
                        s.lin.k_elems = k_e;
                        s.lin.k_chunks = k_e >> 7u;
                        s.lin.total_n_blocks = h_blocks;
                        s.lin.splits = choose_verify_splits(h_blocks, k_e >> 7u, m_count);
                        s.lin.use_splitk = 1u;
                    }
                }
                lds_barrier();
            } else if (stage == 2u) {
                const bf16_t* h_b = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseVerifyOffHiddenB);
                verify_rmsnorm_prequant_multi(args, h_b, ld.p_post_norm, ld.w_mlp_gate, ld.w_mlp_up, 0u, 2u, h_blocks, m_count, cta, tid);
                if (tid == 0u) {
                    const uint32_t ib = args.intermediate_size >> 7u;
                    s.lin.n_projs = 2u;
                    s.lin.w_idx[0] = ld.w_mlp_gate; s.lin.w_idx[1] = ld.w_mlp_up; s.lin.w_idx[2] = 0u;
                    s.lin.n_blocks[0] = ib; s.lin.n_blocks[1] = ib; s.lin.n_blocks[2] = 0u;
                    const bool fp8_share =
                        args.weights[ld.w_mlp_gate].format == kEncFp8 &&
                        args.weights[ld.w_mlp_up].format == kEncFp8;
                    s.lin.q_off[0] = 0u;
                    s.lin.q_off[1] = fp8_share ? 0u : h_blocks;
                    s.lin.q_off[2] = 0u;
                    s.lin.out_off[0] = static_cast<uint32_t>(kGdnDenseVerifyOffFfnGate);
                    s.lin.out_off[1] = static_cast<uint32_t>(kGdnDenseVerifyOffFfnUp);
                    s.lin.out_off[2] = 0u;
                    s.lin.out_stride[0] = args.intermediate_size;
                    s.lin.out_stride[1] = args.intermediate_size;
                    s.lin.out_stride[2] = 0u;
                    s.lin.in_off = static_cast<uint32_t>(kGdnDenseVerifyOffNormed);
                    s.lin.in_stride = H;
                    s.lin.k_elems = H;
                    s.lin.k_chunks = h_blocks;
                    s.lin.total_n_blocks = 2u * ib;
                    s.lin.splits = 1u;
                    s.lin.use_splitk = 0u;
                }
                grid_barrier(args.ctrl, s.base_epoch, tid);
            } else {
                const uint32_t inter = args.intermediate_size;
                const uint32_t ib = inter >> 7u;
                const bf16_t* ffn_g = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseVerifyOffFfnGate);
                const bf16_t* ffn_u = reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseVerifyOffFfnUp);
                bf16_t* swiglu_b = reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseVerifyOffFfnSwiglu);
                uint32_t* qc = reinterpret_cast<uint32_t*>(args.scratch + kGdnDenseVerifyOffQCodes);
                float* qs = reinterpret_cast<float*>(args.scratch + kGdnDenseVerifyOffQScales);
                const auto& w_dn = args.weights[ld.w_mlp_down];
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const uint32_t total_w = m_count * ib;
                for (uint32_t widx = cta * 8u + warp; widx < total_w; widx += kGrid * 8u) {
                    const uint32_t nb = widx % ib;
                    const uint32_t m = widx / ib;
                    const size_t base_off = static_cast<size_t>(m) * inter + nb * 128u + lane * 4u;
                    auto swi = [&](uint32_t j) -> bf16_t {
                        const float g = bf16_ptr(ffn_g + base_off + j);
                        const float u = bf16_ptr(ffn_u + base_off + j);
                        return to_bf16((g / (1.0f + __expf(-g))) * u);
                    };
                    const bf16_t v0 = swi(0u);
                    const bf16_t v1 = swi(1u);
                    const bf16_t v2 = swi(2u);
                    const bf16_t v3 = swi(3u);
                    if (w_dn.format == kEncBf16) {
                        bf16_t* dst = swiglu_b + base_off;
                        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                    } else if (w_dn.format == kEncFp8) {
                        float qsc = 0.0f;
                        const uint32_t packed = quantize_128_chunk_fp8(
                            bf16_ptr(&v0), bf16_ptr(&v1), bf16_ptr(&v2), bf16_ptr(&v3),
                            lane, qsc);
                        const size_t q_slot = static_cast<size_t>(m) * kGdnDenseVerifyQMaxChunksPerRow + nb;
                        qc[q_slot * 32u + lane] = packed;
                        if (lane == 0u) qs[q_slot] = qsc;
                    } else {
                        const uint16_t* suh =
                            static_cast<const uint16_t*>(w_dn.payload.exl3.suh) + nb * 128u + lane * 4u;
                        float qsc = 0.0f;
                        const uint32_t packed = quantize_128_chunk(
                            bf16_ptr(&v0) * f16_bits_to_f32(suh[0]),
                            bf16_ptr(&v1) * f16_bits_to_f32(suh[1]),
                            bf16_ptr(&v2) * f16_bits_to_f32(suh[2]),
                            bf16_ptr(&v3) * f16_bits_to_f32(suh[3]),
                            lane, qsc);
                        const size_t q_slot = static_cast<size_t>(m) * kGdnDenseVerifyQMaxChunksPerRow + nb;
                        qc[q_slot * 32u + lane] = packed;
                        if (lane == 0u) qs[q_slot] = qsc;
                    }
                }
                if (tid == 0u) {
                    s.lin.n_projs = 1u;
                    s.lin.w_idx[0] = ld.w_mlp_down;
                    s.lin.n_blocks[0] = h_blocks;
                    s.lin.q_off[0] = 0u;
                    s.lin.out_off[0] = 0u;
                    s.lin.out_stride[0] = 0u;
                    s.lin.in_off = static_cast<uint32_t>(kGdnDenseVerifyOffFfnSwiglu);
                    s.lin.in_stride = inter;
                    s.lin.k_elems = inter;
                    s.lin.k_chunks = ib;
                    s.lin.total_n_blocks = h_blocks;
                    s.lin.splits = choose_verify_splits(h_blocks, ib, m_count);
                    s.lin.use_splitk = 1u;
                }
                grid_barrier(args.ctrl, s.base_epoch, tid);
            }

            {
                const uint32_t total_nb = s.lin.total_n_blocks;
                const uint32_t splits = s.lin.splits;
                const uint32_t k_elems = s.lin.k_elems;
                const uint32_t k_chunks = s.lin.k_chunks;
                const bool do_rot = (s.lin.use_splitk == 0u);
                const uint32_t total_tasks = total_nb * splits;
                const uint32_t base_per = k_chunks / splits;
                const uint32_t rem = k_chunks % splits;
                const bf16_t* x_bf16 = reinterpret_cast<const bf16_t*>(args.scratch + s.lin.in_off);
                const uint32_t x_stride = s.lin.in_stride;
                const uint32_t* qc_all = reinterpret_cast<const uint32_t*>(args.scratch + kGdnDenseVerifyOffQCodes);
                const float* qs_all = reinterpret_cast<const float*>(args.scratch + kGdnDenseVerifyOffQScales);
                float* yprime_split = reinterpret_cast<float*>(args.scratch + kGdnDenseVerifyOffYprime);

                for (uint32_t task = cta; task < total_tasks; task += kGrid) {
                    const uint32_t g_nb = task % total_nb;
                    const uint32_t sp = task / total_nb;
                    uint32_t proj = 0u;
                    uint32_t nb = g_nb;
                    if (nb >= s.lin.n_blocks[0]) {
                        nb -= s.lin.n_blocks[0];
                        proj = 1u;
                        if (nb >= s.lin.n_blocks[1]) {
                            nb -= s.lin.n_blocks[1];
                            proj = 2u;
                        }
                    }
                    const uint32_t kc0 = sp * base_per + (sp < rem ? sp : rem);
                    const uint32_t kc1 = kc0 + base_per + (sp < rem ? 1u : 0u);
                    const auto& w = args.weights[s.lin.w_idx[proj]];
                    const uint32_t q_off = s.lin.q_off[proj];
                    bf16_t* out_base = do_rot
                        ? reinterpret_cast<bf16_t*>(args.scratch + s.lin.out_off[proj])
                        : nullptr;
                    const uint32_t out_stride = do_rot ? s.lin.out_stride[proj] : 0u;
                    float* yp_dst = do_rot
                        ? nullptr
                        : (yprime_split + static_cast<size_t>(sp * total_nb + g_nb) * m_count * 128u);

                    if (w.format == kEncBf16) {
                        const bf16_t* wb = static_cast<const bf16_t*>(w.payload.bf16.data);
                        for (uint32_t m = 0u; m < m_count; ++m) {
                            gemv_bf16_block_f32(
                                wb, x_bf16 + static_cast<size_t>(m) * x_stride, nb, k_elems, kc0, kc1,
                                s.u.accum, tid);
                            if (do_rot) {
                                if (tid < 128u) {
                                    out_base[static_cast<size_t>(m) * out_stride + nb * 128u + tid] =
                                        to_bf16(s.u.accum[tid]);
                                }
                            } else {
                                if (tid < 128u) {
                                    yp_dst[static_cast<size_t>(m) * 128u + tid] = s.u.accum[tid];
                                }
                            }
                            lds_barrier();
                        }
                    } else if (w.format == kEncFp8) {
                        const uint8_t* w_codes = static_cast<const uint8_t*>(w.payload.block.codes);
                        const float* w_scales = static_cast<const float*>(w.payload.block.scales);
                        const uint32_t w_sstride = w.payload.block.storage_scale_stride_bytes;
                        const uint32_t w_sgroup = w.payload.block.weight_scale_group;
                        for (uint32_t m0 = 0u; m0 < m_count; m0 += 48u) {
                            const uint32_t m_sub = uniform_u32(
                                (m_count - m0) > 48u ? 48u : (m_count - m0));
                            if (m_sub <= 16u) {
                                gemm_fp8_prequant_f32_mt<1u>(
                                    w_codes, w_scales, w_sstride, w_sgroup, nb, m0, m_sub,
                                    qc_all, qs_all, kGdnDenseVerifyQMaxChunksPerRow, q_off,
                                    k_elems, kc0, kc1, do_rot,
                                    out_base, out_stride, nb * 128u, yp_dst, 128u, s, tid);
                            } else if (m_sub <= 32u) {
                                gemm_fp8_prequant_f32_mt<2u>(
                                    w_codes, w_scales, w_sstride, w_sgroup, nb, m0, m_sub,
                                    qc_all, qs_all, kGdnDenseVerifyQMaxChunksPerRow, q_off,
                                    k_elems, kc0, kc1, do_rot,
                                    out_base, out_stride, nb * 128u, yp_dst, 128u, s, tid);
                            } else {
                                gemm_fp8_prequant_f32_mt<3u>(
                                    w_codes, w_scales, w_sstride, w_sgroup, nb, m0, m_sub,
                                    qc_all, qs_all, kGdnDenseVerifyQMaxChunksPerRow, q_off,
                                    k_elems, kc0, kc1, do_rot,
                                    out_base, out_stride, nb * 128u, yp_dst, 128u, s, tid);
                            }
                        }
                    } else {
                        const uint32_t* trellis = nullptr;
                        uint32_t rate_x2 = 0u;
                        uint32_t local_nt_base = 0u;
                        bool nmajor = true;
                        resolve_exl3_block(w, nb, trellis, rate_x2, local_nt_base, nmajor);
                        const uint16_t* svh = static_cast<const uint16_t*>(w.payload.exl3.svh) + nb * 128u;
                        for (uint32_t m0 = 0u; m0 < m_count; m0 += 48u) {
                            const uint32_t m_sub = uniform_u32(
                                (m_count - m0) > 48u ? 48u : (m_count - m0));
                            if (m_sub <= 16u) {
                                gemm_exl3_prequant_f32_mt<1u>(
                                    nmajor, trellis, rate_x2, local_nt_base, m0, m_sub,
                                    qc_all, qs_all, kGdnDenseVerifyQMaxChunksPerRow, q_off,
                                    w.rows, k_elems, kc0, kc1, do_rot, svh,
                                    out_base, out_stride, nb * 128u, yp_dst, 128u, s, tid);
                            } else if (m_sub <= 32u) {
                                gemm_exl3_prequant_f32_mt<2u>(
                                    nmajor, trellis, rate_x2, local_nt_base, m0, m_sub,
                                    qc_all, qs_all, kGdnDenseVerifyQMaxChunksPerRow, q_off,
                                    w.rows, k_elems, kc0, kc1, do_rot, svh,
                                    out_base, out_stride, nb * 128u, yp_dst, 128u, s, tid);
                            } else {
                                gemm_exl3_prequant_f32_mt<3u>(
                                    nmajor, trellis, rate_x2, local_nt_base, m0, m_sub,
                                    qc_all, qs_all, kGdnDenseVerifyQMaxChunksPerRow, q_off,
                                    w.rows, k_elems, kc0, kc1, do_rot, svh,
                                    out_base, out_stride, nb * 128u, yp_dst, 128u, s, tid);
                            }
                        }
                    }
                }
            }
            grid_barrier(args.ctrl, s.base_epoch, tid);

            if (stage == 1u) {
                verify_reduce_splitk_residual_norm(
                    args, s.lin.w_idx[0], h_blocks, s.lin.splits, m_count,
                    reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseVerifyOffHiddenA),
                    reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseVerifyOffHiddenB),
                    nullptr, nullptr, true, cta, tid);
                grid_barrier(args.ctrl, s.base_epoch, tid);
            } else if (stage == 3u) {
                const bool is_last = (li + 1u == args.layer_count);
                bf16_t* tap_ptr = (ld.tap_index < kGdnDenseMaxTaps) ? args.tap_outputs[ld.tap_index] : nullptr;
                bf16_t* final_ptr = is_last ? args.final_hidden_out : nullptr;
                verify_reduce_splitk_residual_norm(
                    args, s.lin.w_idx[0], h_blocks, s.lin.splits, m_count,
                    reinterpret_cast<const bf16_t*>(args.scratch + kGdnDenseVerifyOffHiddenB),
                    reinterpret_cast<bf16_t*>(args.scratch + kGdnDenseVerifyOffHiddenA),
                    tap_ptr, final_ptr, !is_last, cta, tid);
                if (!is_last) {
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                }
            }
        }
    }
}

bool verify_supported_impl() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0;
    hipDeviceProp_t prop{};
    auto fits = [&](auto kernel) {
        int blocks = 0;
        return hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kThreads, 0) == hipSuccess &&
               blocks > 0 && static_cast<uint64_t>(blocks) * prop.multiProcessorCount >= kGrid;
    };
    const bool ok = hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        ::shelf::gpu::supports_128_cta_megakernel(prop) && prop.multiProcessorCount > 0 &&
        fits(gdn_dense_verify_megakernel_kernel<KVCacheDType::BF16>) &&
        fits(gdn_dense_verify_megakernel_kernel<KVCacheDType::FP8_E4M3>) &&
        fits(gdn_dense_verify_megakernel_kernel<KVCacheDType::ROTG4>);
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

}

bool gdn_dense_verify_megakernel_supported() {
    return verify_supported_impl();
}

hipError_t launch_gdn_dense_verify_megakernel(const GdnDenseMegakernelArgs& args, hipStream_t stream) {
    if (args.rows < 2u || args.rows > kGdnDenseVerifyMaxM ||
        args.layer_count == 0u || args.layer_count > kGdnDenseMaxLayers ||
        args.hidden_size == 0u || args.hidden_size > kGdnDenseMaxHidden ||
        (args.hidden_size & 127u) != 0u ||
        args.intermediate_size == 0u || args.intermediate_size > kGdnDenseMaxInter ||
        (args.intermediate_size & 127u) != 0u ||
        args.gdn_key_heads > kGdnDenseMaxGdnKeyHeads ||
        args.gdn_val_heads > kGdnDenseMaxGdnValHeads ||
        args.q_heads > kGdnDenseMaxQHeads ||
        args.kv_heads > kGdnDenseMaxKvHeads ||
        args.layers == nullptr || args.weights == nullptr || args.params == nullptr ||
        args.token_ids == nullptr || args.final_hidden_out == nullptr ||
        args.ctrl == nullptr || args.verify_ctrl == nullptr || args.scratch == nullptr) {
        return hipErrorInvalidValue;
    }
    if (!gdn_dense_verify_megakernel_supported()) return hipErrorNotSupported;
    void* kargs[] = {const_cast<GdnDenseMegakernelArgs*>(&args)};
    auto launch = [&](auto kernel) {
        return hipLaunchCooperativeKernel(kernel, dim3(kGrid), dim3(kThreads), kargs, 0, stream);
    };
    if (args.kv_dtype == KVCacheDType::ROTG4) {
        return launch(gdn_dense_verify_megakernel_kernel<KVCacheDType::ROTG4>);
    }
    if (args.kv_dtype == KVCacheDType::FP8_E4M3) {
        return launch(gdn_dense_verify_megakernel_kernel<KVCacheDType::FP8_E4M3>);
    }
    return launch(gdn_dense_verify_megakernel_kernel<KVCacheDType::BF16>);
}

}
