#include <shelf/kernels/optimized/gdn/recurrence.h>
#include <shelf/kernels/optimized/detail/device_arch.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>
#include <cstdlib>

namespace shelf::kernel {
namespace gdn_prefill_impl {

using h2 = _Float16 __attribute__((ext_vector_type(2)));
using h4 = _Float16 __attribute__((ext_vector_type(4)));
using h8 = _Float16 __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));

constexpr uint32_t kC = 64u;
constexpr uint32_t kD = 128u;
constexpr uint32_t kSV = 64u;
constexpr uint32_t kKP = 136u;
constexpr uint32_t kCP = 72u;
constexpr uint32_t kLP = 68u;
constexpr uint32_t kAP = 68u;
constexpr uint32_t kWsRowsHp = 1024u;
constexpr uint32_t kWsRowsFast = 1024u;
constexpr uint32_t kMaxRepeat = 4u;
constexpr uint32_t kHiPrecMaxRows = 255u;

size_t __host__ __device__ __forceinline__ align256(size_t x) {
    return (x + 255u) & ~static_cast<size_t>(255u);
}

struct Ws {
    uint8_t* base = nullptr;
    uint32_t seg = 0;
    uint32_t seg_rows = 0;
    uint32_t ws_rows = 0;
    uint32_t scan_blocks = 0;
};

struct WsView {
    uint32_t* nf_any;
    uint32_t* nf_chunk;
    _Float16* t16;
    _Float16* t16l;
    _Float16* sc16;
    _Float16* sc16l;
    float* g;
    float* beta;
    _Float16* k16;
    _Float16* k16l;
    _Float16* q16;
    _Float16* q16l;
};

__host__ __device__ __forceinline__ size_t ws_bytes_nf(size_t scan_blocks) {
    return align256((1u + scan_blocks) * sizeof(uint32_t));
}
__host__ __device__ __forceinline__ size_t ws_bytes_t(size_t nvh, size_t ws_rows) {
    return align256(ws_rows * nvh * kC * 2u);
}
__host__ __device__ __forceinline__ size_t ws_bytes_g(size_t nvh, size_t ws_rows) {
    return align256(ws_rows * nvh * 4u);
}
__host__ __device__ __forceinline__ size_t ws_bytes_k(size_t kh, size_t ws_rows) {
    return align256(ws_rows * kh * kD * 2u);
}

template <bool kHiPrec>
__host__ __device__ __forceinline__ size_t ws_bytes(size_t nvh, size_t kh, size_t ws_rows,
                                                    size_t scan_blocks) {
    constexpr size_t kNt = kHiPrec ? 4u : 3u;
    constexpr size_t kNk = kHiPrec ? 4u : 2u;
    return ws_bytes_nf(scan_blocks) + kNt * ws_bytes_t(nvh, ws_rows) +
           2u * ws_bytes_g(nvh, ws_rows) + kNk * ws_bytes_k(kh, ws_rows);
}

template <bool kHiPrec>
__device__ __forceinline__ WsView ws_view(uint8_t* b, size_t nvh, size_t kh, size_t ws_rows,
                                          size_t scan_blocks) {
    const size_t bnf = ws_bytes_nf(scan_blocks);
    const size_t bt = ws_bytes_t(nvh, ws_rows);
    const size_t bg = ws_bytes_g(nvh, ws_rows);
    const size_t bk = ws_bytes_k(kh, ws_rows);
    WsView v{};
    v.nf_any = reinterpret_cast<uint32_t*>(b);
    v.nf_chunk = v.nf_any + 1u;
    uint8_t* p = b + bnf;
    v.t16 = reinterpret_cast<_Float16*>(p);
    v.t16l = reinterpret_cast<_Float16*>(p + bt);
    v.sc16 = reinterpret_cast<_Float16*>(p + 2u * bt);
    size_t off;
    if constexpr (kHiPrec) {
        v.sc16l = reinterpret_cast<_Float16*>(p + 3u * bt);
        off = 4u * bt;
    } else {
        off = 3u * bt;
    }
    v.g = reinterpret_cast<float*>(p + off);
    v.beta = reinterpret_cast<float*>(p + off + bg);
    off += 2u * bg;
    if constexpr (kHiPrec) {
        v.k16 = reinterpret_cast<_Float16*>(p + off);
        v.k16l = reinterpret_cast<_Float16*>(p + off + bk);
        v.q16 = reinterpret_cast<_Float16*>(p + off + 2u * bk);
        v.q16l = reinterpret_cast<_Float16*>(p + off + 3u * bk);
    } else {
        v.k16 = reinterpret_cast<_Float16*>(p + off);
        v.q16 = reinterpret_cast<_Float16*>(p + off + bk);
    }
    return v;
}

__device__ __forceinline__ float bf2f(const bf16_t* p) {
    return __bfloat162float(*reinterpret_cast<const __hip_bfloat16*>(p));
}

__device__ __forceinline__ f8 wmma(h8 a, h8 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ h8 frag(const _Float16* row, uint32_t kk, uint32_t hi) {
    const h4 x = *reinterpret_cast<const h4*>(row + kk * 16u + 4u * hi);
    const h4 y = *reinterpret_cast<const h4*>(row + kk * 16u + 8u + 4u * hi);
    return h8{x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]};
}

__device__ __forceinline__ h8 frag_swz128(const h4 (*mat)[32u], uint32_t row, uint32_t kk, uint32_t hi) {
    const uint32_t rsw = row & 15u;
    const h4 x = mat[row][(kk * 4u + hi) ^ rsw];
    const h4 y = mat[row][(kk * 4u + 2u + hi) ^ rsw];
    return h8{x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]};
}

__device__ __forceinline__ uint32_t h8_bad(const h8& v) {
    uint4 u;
    __builtin_memcpy(&u, &v, 16);
    const uint32_t mask = 0x7c007c00u;
    const uint32_t add = 0x04000400u;
    const uint32_t hi = 0x80008000u;
    return ((((u.x & mask) + add) | ((u.y & mask) + add) |
             ((u.z & mask) + add) | ((u.w & mask) + add)) & hi);
}

struct Frag2f {
    h8 h;
    h8 l;
};

__device__ __forceinline__ Frag2f split(const float (&x)[8]) {
    Frag2f f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        f.h[e] = static_cast<_Float16>(x[e]);
        f.l[e] = static_cast<_Float16>(x[e] - static_cast<float>(f.h[e]));
    }
    return f;
}

__device__ __forceinline__ void split4(const float4& v, h4& h, h4& l) {
    const float a[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        h[e] = static_cast<_Float16>(a[e]);
        l[e] = static_cast<_Float16>(a[e] - static_cast<float>(h[e]));
    }
}

__device__ __forceinline__ bool request_rows(const GdnRecurrenceArgs& a, uint32_t r,
                                             uint32_t& row_begin, uint32_t& row_count,
                                             uint32_t& slot) {
    if (r >= a.num_requests) return false;
    const ::shelf::runtime::DeviceRequestDescriptor req = a.requests[r];
    if (a.execution_class_filter == 1u &&
        req.execution_class != ::shelf::runtime::ExecutionClass::SPEC_VERIFY) return false;
    if (a.execution_class_filter == 2u &&
        req.execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY) return false;
    slot = req.request_handle.slot;
    if (slot >= a.max_sequences) return false;
    row_begin = req.row_begin;
    row_count = req.row_count;
    if (row_begin >= a.actual_rows) return false;
    if (row_count > a.actual_rows - row_begin) row_count = a.actual_rows - row_begin;
    return row_count != 0u;
}

template <bool kHiPrec>
struct PrepLdsIn;

template <>
struct alignas(16) PrepLdsIn<false> {
    h4 k[kC][32u];
    h4 q[16u][32u];
};

template <>
struct alignas(16) PrepLdsIn<true> {
    _Float16 k[kC][kKP];
    _Float16 kl[kC][kKP];
    _Float16 q[kC][kKP];
};

template <bool kHiPrec>
struct PrepLdsMid;

template <>
struct alignas(16) PrepLdsMid<false> {
    union {
        float L[kC][kLP];
        _Float16 sc[kC][kAP];
    };
};

template <>
struct alignas(16) PrepLdsMid<true> {
    float L[kC][kLP];
    float sc[kC][kLP];
};

template <bool kHiPrec>
struct alignas(16) PrepLds {
    union {
        PrepLdsIn<kHiPrec> in;
        PrepLdsMid<kHiPrec> mid;
    };
    float G[kC];
    float B[kC];
    float tot;
};

static_assert(sizeof(PrepLds<false>) <= 21504u);

__device__ __forceinline__ void gdn_prefill_prep_fast(const GdnRecurrenceArgs& a, const Ws& wsa) {
    const uint32_t cps = wsa.seg_rows / kC;
    const uint32_t r = blockIdx.x / cps;
    const uint32_t c = blockIdx.x % cps;
    const uint32_t kh = blockIdx.y;
    const uint32_t KH = a.key_heads;
    const uint32_t nvh = a.num_v_heads;
    const WsView ws = ws_view<false>(wsa.base, nvh, KH, wsa.ws_rows, wsa.scan_blocks);
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) {
        *ws.nf_any = 0u;
    }
    uint32_t row_begin = 0u, row_count = 0u, slot = 0u;
    if (!request_rows(a, r, row_begin, row_count, slot)) return;
    const uint32_t local0 = wsa.seg * wsa.seg_rows + c * kC;
    if (local0 >= row_count) return;
    const uint32_t nval = row_count - local0 < kC ? row_count - local0 : kC;
    const uint32_t abs0 = row_begin + local0;
    const uint32_t ws0 = r * wsa.seg_rows + c * kC;
    const uint32_t repeat = nvh / KH;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, w = tid >> 5u, lo = lane & 15u, hi = lane >> 4u;

    __shared__ PrepLds<false> s;

    #pragma unroll 8
    for (uint32_t it = 0u; it < 16u; ++it) {
        const uint32_t idx = tid + it * 128u;
        const uint32_t row = idx >> 5u, c4_idx = idx & 31u;
        const uint32_t rc = row < nval ? row : nval - 1u;
        float4 kv = *reinterpret_cast<const float4*>(
            a.k + static_cast<size_t>(abs0 + rc) * a.k_row_stride + kh * kD + c4_idx * 4u);
        if (row >= nval) kv = make_float4(0.f, 0.f, 0.f, 0.f);
        const h4 kh4{static_cast<_Float16>(kv.x), static_cast<_Float16>(kv.y),
                     static_cast<_Float16>(kv.z), static_cast<_Float16>(kv.w)};
        const size_t go = (static_cast<size_t>(ws0 + row) * KH + kh) * kD + c4_idx * 4u;
        s.in.k[row][c4_idx ^ (row & 15u)] = kh4;
        *reinterpret_cast<h4*>(ws.k16 + go) = kh4;
    }
    detail::lds_barrier();

    f8 acc[5];
    #pragma unroll
    for (uint32_t sidx = 0u; sidx < 3u; ++sidx) {
        const uint32_t ti = w + 4u * sidx;
        if (ti >= 10u) {
            acc[sidx] = f8{};
            continue;
        }
        const uint32_t I = ti < 1u ? 0u : ti < 3u ? 1u : ti < 6u ? 2u : 3u;
        const uint32_t J = ti - (I * (I + 1u)) / 2u;
        const uint32_t rA = I * 16u + lo;
        const uint32_t rB = J * 16u + lo;
        f8 cacc = {};
        #pragma unroll 4
        for (uint32_t kk = 0u; kk < kD / 16u; ++kk) {
            cacc = wmma(frag_swz128(s.in.k, rA, kk, hi), frag_swz128(s.in.k, rB, kk, hi), cacc);
        }
        acc[sidx] = cacc;
    }
    acc[3] = f8{};
    acc[4] = f8{};

    #pragma unroll 1
    for (uint32_t I = 0u; I < 4u; ++I) {
        #pragma unroll 4
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t lrow = idx >> 5u, c4_idx = idx & 31u;
            const uint32_t row = I * 16u + lrow;
            const uint32_t rc = row < nval ? row : nval - 1u;
            float4 qv = *reinterpret_cast<const float4*>(
                a.q + static_cast<size_t>(abs0 + rc) * a.q_row_stride + kh * kD + c4_idx * 4u);
            if (row >= nval) qv = make_float4(0.f, 0.f, 0.f, 0.f);
            const h4 qh4{static_cast<_Float16>(qv.x), static_cast<_Float16>(qv.y),
                         static_cast<_Float16>(qv.z), static_cast<_Float16>(qv.w)};
            const size_t go = (static_cast<size_t>(ws0 + row) * KH + kh) * kD + c4_idx * 4u;
            s.in.q[lrow][c4_idx ^ (lrow & 15u)] = qh4;
            *reinterpret_cast<h4*>(ws.q16 + go) = qh4;
        }
        detail::lds_barrier();

        const uint32_t tri_begin = (I * (I + 1u)) / 2u;
        const uint32_t tri_end = tri_begin + I + 1u;
        #pragma unroll
        for (uint32_t sidx = 2u; sidx < 5u; ++sidx) {
            const uint32_t ti = w + 4u * sidx;
            if (ti < 10u + tri_begin || ti >= 10u + tri_end) continue;
            const uint32_t J = ti - 10u - tri_begin;
            const uint32_t rB = J * 16u + lo;
            f8 cacc = {};
            #pragma unroll 4
            for (uint32_t kk = 0u; kk < kD / 16u; ++kk) {
                cacc = wmma(frag_swz128(s.in.q, lo, kk, hi), frag_swz128(s.in.k, rB, kk, hi), cacc);
            }
            acc[sidx] = cacc;
        }
        detail::lds_barrier();
    }

    float graw[kMaxRepeat] = {}, braw[kMaxRepeat] = {};
    if (tid < kC) {
        const size_t row = abs0 + (tid < nval ? tid : nval - 1u);
        #pragma unroll
        for (uint32_t q = 0u; q < kMaxRepeat; ++q) {
            if (q >= repeat) break;
            const uint32_t vh = kh * repeat + q;
            const float av = bf2f(a.a + row * a.a_row_stride + vh);
            const float bv = bf2f(a.b + row * a.b_row_stride + vh);
            const float dt_bias = bf2f(a.dt_bias + vh);
            const float neg_exp_a_log = -__expf(bf2f(a.a_log + vh));
            if (tid < nval) {
                braw[q] = 1.0f / (1.0f + __expf(-bv));
                graw[q] = neg_exp_a_log * __logf(1.0f + __expf(av + dt_bias));
            }
        }
    }

    #pragma unroll 1
    for (uint32_t sub = 0u; sub < repeat; ++sub) {
        const uint32_t vh = kh * repeat + sub;
        float gv = graw[0], bt = braw[0];
        #pragma unroll
        for (uint32_t q = 1u; q < kMaxRepeat; ++q)
            if (sub == q) { gv = graw[q]; bt = braw[q]; }
        if (tid < kC) {
            #pragma unroll
            for (uint32_t d = 1u; d < 32u; d <<= 1u) {
                const float up = __shfl_up(gv, d);
                if (lane >= d) gv += up;
            }
            if (tid == 31u) s.tot = gv;
        }
        detail::lds_barrier();
        if (tid < kC) {
            if (tid >= 32u) gv += s.tot;
            s.G[tid] = gv;
            s.B[tid] = bt;
            const size_t go = static_cast<size_t>(ws0 + tid) * nvh + vh;
            ws.g[go] = gv;
            ws.beta[go] = bt;
        }
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t sidx = 2u; sidx < 5u; ++sidx) {
            const uint32_t ti = w + 4u * sidx;
            if (ti < 10u) continue;
            const uint32_t tri = ti - 10u;
            const uint32_t I = tri < 1u ? 0u : tri < 3u ? 1u : tri < 6u ? 2u : 3u;
            const uint32_t J = tri - (I * (I + 1u)) / 2u;
            const uint32_t j = J * 16u + lo;
            const float gj = s.G[j];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = I * 16u + 8u * hi + e;
                const bool ok = j <= i && i < nval;
                s.mid.sc[i][j] = static_cast<_Float16>(
                    ok ? __expf(s.G[i] - gj) * acc[sidx][e] : 0.0f);
            }
        }
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t row = idx >> 3u, c8 = (idx & 7u) * 8u;
            if (c8 / 16u <= row / 16u) {
                const size_t go = (static_cast<size_t>(ws0 + row) * nvh + vh) * kC + c8;
                const h4 s0 = *reinterpret_cast<const h4*>(&s.mid.sc[row][c8]);
                const h4 s1 = *reinterpret_cast<const h4*>(&s.mid.sc[row][c8 + 4u]);
                *reinterpret_cast<h8*>(ws.sc16 + go) =
                    h8{s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]};
            }
        }
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t sidx = 0u; sidx < 3u; ++sidx) {
            const uint32_t ti = w + 4u * sidx;
            if (ti >= 10u) continue;
            const uint32_t I = ti < 1u ? 0u : ti < 3u ? 1u : ti < 6u ? 2u : 3u;
            const uint32_t J = ti - (I * (I + 1u)) / 2u;
            const uint32_t j = J * 16u + lo;
            const float gj = s.G[j];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = I * 16u + 8u * hi + e;
                const bool ok = j < i && i < nval;
                s.mid.L[i][j] = ok ? s.B[i] * __expf(s.G[i] - gj) * acc[sidx][e] : 0.0f;
            }
        }
        detail::lds_barrier();

        if (hi == 0u) {
            const uint32_t b0 = w * 16u;
            float d[16];
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                float4 lv[4];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    lv[q] = *reinterpret_cast<const float4*>(&s.mid.L[b0 + i][b0 + 4u * q]);
                }
                const float lf[16] = {lv[0].x, lv[0].y, lv[0].z, lv[0].w, lv[1].x, lv[1].y,
                                      lv[1].z, lv[1].w, lv[2].x, lv[2].y, lv[2].z, lv[2].w,
                                      lv[3].x, lv[3].y, lv[3].z, lv[3].w};
                float aacc = (i == lo) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t l = 0u; l < i; ++l) {
                    aacc -= lf[l] * d[l];
                }
                d[i] = aacc;
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                s.mid.L[b0 + i][b0 + lo] = d[i];
            }
        }
        detail::lds_barrier();

        {
            const uint32_t blk = w >> 1u;
            const uint32_t r0 = blk * 32u;
            const uint32_t row_base = ((w & 1u) * 2u + hi) * 4u;
            float tk[16];
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) tk[k] = s.mid.L[r0 + k][r0 + lo];
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                float xe = 0.0f;
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const float4 av =
                        *reinterpret_cast<const float4*>(&s.mid.L[r0 + 16u + row_base + e][r0 + 4u * q]);
                    xe = fmaf(av.x, tk[4u * q + 0u], xe);
                    xe = fmaf(av.y, tk[4u * q + 1u], xe);
                    xe = fmaf(av.z, tk[4u * q + 2u], xe);
                    xe = fmaf(av.w, tk[4u * q + 3u], xe);
                }
                s.mid.L[blk * 16u + row_base + e][32u + lo] = xe;
            }
            detail::lds_barrier();

            float xk[16];
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) xk[k] = s.mid.L[blk * 16u + k][32u + lo];
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                float te = 0.0f;
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const float4 dv =
                        *reinterpret_cast<const float4*>(&s.mid.L[r0 + 16u + row_base + e][r0 + 16u + 4u * q]);
                    te = fmaf(dv.x, xk[4u * q + 0u], te);
                    te = fmaf(dv.y, xk[4u * q + 1u], te);
                    te = fmaf(dv.z, xk[4u * q + 2u], te);
                    te = fmaf(dv.w, xk[4u * q + 3u], te);
                }
                s.mid.L[r0 + 16u + row_base + e][r0 + lo] = -te;
            }
            detail::lds_barrier();
        }

        {
            const uint32_t mt = w >> 1u;
            const uint32_t nt = w & 1u;
            const uint32_t col = nt * 16u + lo;
            const uint32_t q_begin = nt * 4u;
            float y[8] = {};
            #pragma unroll 1
            for (uint32_t q = q_begin; q < 8u; ++q) {
                const uint32_t k0 = 4u * q;
                const float t0 = s.mid.L[k0 + 0u][col];
                const float t1 = s.mid.L[k0 + 1u][col];
                const float t2 = s.mid.L[k0 + 2u][col];
                const float t3 = s.mid.L[k0 + 3u][col];
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float4 av =
                        *reinterpret_cast<const float4*>(&s.mid.L[32u + mt * 16u + 8u * hi + e][k0]);
                    y[e] = fmaf(av.x, t0, y[e]);
                    y[e] = fmaf(av.y, t1, y[e]);
                    y[e] = fmaf(av.z, t2, y[e]);
                    y[e] = fmaf(av.w, t3, y[e]);
                }
            }
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s.mid.L[mt * 16u + 8u * hi + e][32u + col] = y[e];
            }
            detail::lds_barrier();

            const uint32_t q_end = (mt + 1u) * 4u;
            float z[8] = {};
            #pragma unroll 1
            for (uint32_t q = 0u; q < q_end; ++q) {
                const uint32_t k0 = 4u * q;
                const float y0 = s.mid.L[k0 + 0u][32u + col];
                const float y1 = s.mid.L[k0 + 1u][32u + col];
                const float y2 = s.mid.L[k0 + 2u][32u + col];
                const float y3 = s.mid.L[k0 + 3u][32u + col];
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float4 dv =
                        *reinterpret_cast<const float4*>(&s.mid.L[32u + mt * 16u + 8u * hi + e][32u + k0]);
                    z[e] = fmaf(dv.x, y0, z[e]);
                    z[e] = fmaf(dv.y, y1, z[e]);
                    z[e] = fmaf(dv.z, y2, z[e]);
                    z[e] = fmaf(dv.w, y3, z[e]);
                }
            }
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s.mid.L[32u + mt * 16u + 8u * hi + e][col] = -z[e];
            }
            detail::lds_barrier();
        }

        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t row = idx >> 3u, c8 = (idx & 7u) * 8u;
            if (c8 / 16u <= row / 16u) {
                const size_t go = (static_cast<size_t>(ws0 + row) * nvh + vh) * kC + c8;
                const float4 x0 = *reinterpret_cast<const float4*>(&s.mid.L[row][c8]);
                const float4 x1 = *reinterpret_cast<const float4*>(&s.mid.L[row][c8 + 4u]);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                const Frag2f tv = split(xv);
                *reinterpret_cast<h8*>(ws.t16 + go) = tv.h;
                *reinterpret_cast<h8*>(ws.t16l + go) = tv.l;
            }
        }
        if (sub + 1u < repeat) detail::lds_barrier();
    }
}

__device__ __forceinline__ void gdn_prefill_prep_hp(const GdnRecurrenceArgs& a, const Ws& wsa) {
    const uint32_t cps = wsa.seg_rows / kC;
    const uint32_t r = blockIdx.x / cps;
    const uint32_t c = blockIdx.x % cps;
    const uint32_t kh = blockIdx.y;
    const uint32_t KH = a.key_heads;
    const uint32_t nvh = a.num_v_heads;
    const WsView ws = ws_view<true>(wsa.base, nvh, KH, wsa.ws_rows, wsa.scan_blocks);
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u) {
        *ws.nf_any = 0u;
    }
    uint32_t row_begin = 0u, row_count = 0u, slot = 0u;
    if (!request_rows(a, r, row_begin, row_count, slot)) return;
    const uint32_t local0 = wsa.seg * wsa.seg_rows + c * kC;
    if (local0 >= row_count) return;
    const uint32_t nval = row_count - local0 < kC ? row_count - local0 : kC;
    const uint32_t abs0 = row_begin + local0;
    const uint32_t ws0 = r * wsa.seg_rows + c * kC;
    const uint32_t repeat = nvh / KH;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, w = tid >> 5u, lo = lane & 15u, hi = lane >> 4u;

    __shared__ PrepLds<true> s;

    f8 acc[5];
    #pragma unroll 8
    for (uint32_t it = 0u; it < 16u; ++it) {
        const uint32_t idx = tid + it * 128u;
        const uint32_t row = idx >> 5u, c4 = (idx & 31u) * 4u;
        const uint32_t rc = row < nval ? row : nval - 1u;
        float4 kv = *reinterpret_cast<const float4*>(
            a.k + static_cast<size_t>(abs0 + rc) * a.k_row_stride + kh * kD + c4);
        float4 qv = *reinterpret_cast<const float4*>(
            a.q + static_cast<size_t>(abs0 + rc) * a.q_row_stride + kh * kD + c4);
        if (row >= nval) kv = qv = make_float4(0.f, 0.f, 0.f, 0.f);
        const size_t go = (static_cast<size_t>(ws0 + row) * KH + kh) * kD + c4;
        h4 kh4, kl4, qh4, ql4;
        split4(kv, kh4, kl4);
        split4(qv, qh4, ql4);
        *reinterpret_cast<h4*>(&s.in.k[row][c4]) = kh4;
        *reinterpret_cast<h4*>(&s.in.kl[row][c4]) = kl4;
        *reinterpret_cast<h4*>(&s.in.q[row][c4]) = qh4;
        *reinterpret_cast<h4*>(ws.k16 + go) = kh4;
        *reinterpret_cast<h4*>(ws.k16l + go) = kl4;
        *reinterpret_cast<h4*>(ws.q16 + go) = qh4;
        *reinterpret_cast<h4*>(ws.q16l + go) = ql4;
    }
    detail::lds_barrier();

    #pragma unroll
    for (uint32_t sidx = 0u; sidx < 5u; ++sidx) {
        const uint32_t ti = w + 4u * sidx;
        const uint32_t tri = ti % 10u;
        const uint32_t I = tri < 1u ? 0u : tri < 3u ? 1u : tri < 6u ? 2u : 3u;
        const uint32_t J = tri - (I * (I + 1u)) / 2u;
        const _Float16* xa = ti < 10u ? &s.in.k[I * 16u + lo][0] : &s.in.q[I * 16u + lo][0];
        const _Float16* xb = &s.in.k[J * 16u + lo][0];
        f8 cacc = {};
        #pragma unroll 2
        for (uint32_t kk = 0u; kk < kD / 16u; ++kk) {
            const h8 ah = frag(xa, kk, hi);
            const h8 bh = frag(xb, kk, hi);
            cacc = wmma(ah, bh, cacc);
            const h8 bl = frag(&s.in.kl[J * 16u + lo][0], kk, hi);
            cacc = wmma(ah, bl, cacc);
            if (ti < 10u) cacc = wmma(frag(&s.in.kl[I * 16u + lo][0], kk, hi), bh, cacc);
        }
        acc[sidx] = cacc;
    }
    detail::lds_barrier();
    #pragma unroll 8
    for (uint32_t it = 0u; it < 16u; ++it) {
        const uint32_t idx = tid + it * 128u;
        const uint32_t row = idx >> 5u, c4 = (idx & 31u) * 4u;
        const size_t go = (static_cast<size_t>(ws0 + row) * KH + kh) * kD + c4;
        *reinterpret_cast<h4*>(&s.in.q[row][c4]) = *reinterpret_cast<const h4*>(ws.q16l + go);
    }
    detail::lds_barrier();
    #pragma unroll
    for (uint32_t sidx = 0u; sidx < 5u; ++sidx) {
        const uint32_t ti = w + 4u * sidx;
        if (ti < 10u) continue;
        const uint32_t tri = ti - 10u;
        const uint32_t I = tri < 1u ? 0u : tri < 3u ? 1u : tri < 6u ? 2u : 3u;
        const uint32_t J = tri - (I * (I + 1u)) / 2u;
        const _Float16* xal = &s.in.q[I * 16u + lo][0];
        const _Float16* xb = &s.in.k[J * 16u + lo][0];
        f8 cacc = acc[sidx];
        #pragma unroll 2
        for (uint32_t kk = 0u; kk < kD / 16u; ++kk)
            cacc = wmma(frag(xal, kk, hi), frag(xb, kk, hi), cacc);
        acc[sidx] = cacc;
    }
    detail::lds_barrier();

    float graw[kMaxRepeat] = {}, braw[kMaxRepeat] = {};
    if (tid < kC) {
        const size_t row = abs0 + (tid < nval ? tid : nval - 1u);
        #pragma unroll
        for (uint32_t q = 0u; q < kMaxRepeat; ++q) {
            if (q >= repeat) break;
            const uint32_t vh = kh * repeat + q;
            const float av = bf2f(a.a + row * a.a_row_stride + vh);
            const float bv = bf2f(a.b + row * a.b_row_stride + vh);
            const float dt_bias = bf2f(a.dt_bias + vh);
            const float neg_exp_a_log = -__expf(bf2f(a.a_log + vh));
            if (tid < nval) {
                braw[q] = 1.0f / (1.0f + __expf(-bv));
                graw[q] = neg_exp_a_log * __logf(1.0f + __expf(av + dt_bias));
            }
        }
    }

    #pragma unroll 1
    for (uint32_t sub = 0u; sub < repeat; ++sub) {
        const uint32_t vh = kh * repeat + sub;
        float gv = graw[0], bt = braw[0];
        #pragma unroll
        for (uint32_t q = 1u; q < kMaxRepeat; ++q)
            if (sub == q) { gv = graw[q]; bt = braw[q]; }
        if (tid < kC) {
            #pragma unroll
            for (uint32_t d = 1u; d < 32u; d <<= 1u) {
                const float up = __shfl_up(gv, d);
                if (lane >= d) gv += up;
            }
            if (tid == 31u) s.tot = gv;
        }
        for (uint32_t x = tid; x < kC * kLP / 4u; x += 128u)
            reinterpret_cast<float4*>(&s.mid.sc[0][0])[x] = make_float4(0.f, 0.f, 0.f, 0.f);
        detail::lds_barrier();
        if (tid < kC) {
            if (tid >= 32u) gv += s.tot;
            s.G[tid] = gv;
            s.B[tid] = bt;
            const size_t go = static_cast<size_t>(ws0 + tid) * nvh + vh;
            ws.g[go] = gv;
            ws.beta[go] = bt;
        }
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t sidx = 0u; sidx < 5u; ++sidx) {
            const uint32_t ti = w + 4u * sidx;
            const uint32_t tri = ti % 10u;
            const uint32_t I = tri < 1u ? 0u : tri < 3u ? 1u : tri < 6u ? 2u : 3u;
            const uint32_t J = tri - (I * (I + 1u)) / 2u;
            const uint32_t j = J * 16u + lo;
            const float gj = s.G[j];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t i = I * 16u + 8u * hi + e;
                const float d = __expf(s.G[i] - gj);
                if (ti < 10u)
                    s.mid.L[i][j] = (j < i && i < nval) ? s.B[i] * d * acc[sidx][e] : 0.0f;
                else
                    s.mid.sc[i][j] = (j <= i && i < nval) ? d * acc[sidx][e] : 0.0f;
            }
        }
        detail::lds_barrier();

        if (hi == 0u) {
            const uint32_t base = w * 16u;
            float x[16];
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                float4 lv[4];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q)
                    lv[q] = *reinterpret_cast<const float4*>(&s.mid.L[base + i][base + 4u * q]);
                const float lf[16] = {lv[0].x, lv[0].y, lv[0].z, lv[0].w, lv[1].x, lv[1].y,
                                      lv[1].z, lv[1].w, lv[2].x, lv[2].y, lv[2].z, lv[2].w,
                                      lv[3].x, lv[3].y, lv[3].z, lv[3].w};
                float aacc = i == lo ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t l = 0u; l < i; ++l) aacc -= lf[l] * x[l];
                x[i] = aacc;
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) s.mid.L[base + i][base + lo] = x[i];
        }
        detail::lds_barrier();

        #pragma unroll 1
        for (uint32_t I = 1u; I < 4u; ++I) {
            const uint32_t J = w;
            float m[16] = {};
            if (J < I && hi == 0u) {
                for (uint32_t K = J; K < I; ++K) {
                    float4 av[4];
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q)
                        av[q] = *reinterpret_cast<const float4*>(&s.mid.L[I * 16u + lo][K * 16u + 4u * q]);
                    const float af[16] = {av[0].x, av[0].y, av[0].z, av[0].w, av[1].x, av[1].y,
                                          av[1].z, av[1].w, av[2].x, av[2].y, av[2].z, av[2].w,
                                          av[3].x, av[3].y, av[3].z, av[3].w};
                    #pragma unroll 1
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float a_ik = af[k];
                        float4 bv[4];
                        #pragma unroll
                        for (uint32_t q = 0u; q < 4u; ++q)
                            bv[q] = *reinterpret_cast<const float4*>(&s.mid.L[K * 16u + k][J * 16u + 4u * q]);
                        #pragma unroll
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            m[4u * q + 0u] += a_ik * bv[q].x;
                            m[4u * q + 1u] += a_ik * bv[q].y;
                            m[4u * q + 2u] += a_ik * bv[q].z;
                            m[4u * q + 3u] += a_ik * bv[q].w;
                        }
                    }
                }
            }
            detail::lds_barrier();
            if (J < I && hi == 0u) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q)
                    *reinterpret_cast<float4*>(&s.mid.L[I * 16u + lo][J * 16u + 4u * q]) =
                        make_float4(m[4u * q], m[4u * q + 1u], m[4u * q + 2u], m[4u * q + 3u]);
            }
            detail::lds_barrier();
            float aacc[16] = {};
            if (J < I && hi == 0u) {
                float4 dv[4];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q)
                    dv[q] = *reinterpret_cast<const float4*>(&s.mid.L[I * 16u + lo][I * 16u + 4u * q]);
                const float df[16] = {dv[0].x, dv[0].y, dv[0].z, dv[0].w, dv[1].x, dv[1].y,
                                      dv[1].z, dv[1].w, dv[2].x, dv[2].y, dv[2].z, dv[2].w,
                                      dv[3].x, dv[3].y, dv[3].z, dv[3].w};
                #pragma unroll 1
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float d_ik = -df[k];
                    float4 mv[4];
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q)
                        mv[q] = *reinterpret_cast<const float4*>(&s.mid.L[I * 16u + k][J * 16u + 4u * q]);
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        aacc[4u * q + 0u] += d_ik * mv[q].x;
                        aacc[4u * q + 1u] += d_ik * mv[q].y;
                        aacc[4u * q + 2u] += d_ik * mv[q].z;
                        aacc[4u * q + 3u] += d_ik * mv[q].w;
                    }
                }
            }
            detail::lds_barrier();
            if (J < I && hi == 0u) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q)
                    *reinterpret_cast<float4*>(&s.mid.L[I * 16u + lo][J * 16u + 4u * q]) =
                        make_float4(aacc[4u * q], aacc[4u * q + 1u], aacc[4u * q + 2u], aacc[4u * q + 3u]);
            }
            detail::lds_barrier();
        }

        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t row = idx >> 3u, c8 = (idx & 7u) * 8u;
            const size_t go = (static_cast<size_t>(ws0 + row) * nvh + vh) * kC + c8;
            Frag2f tv = {};
            if (c8 / 16u <= row / 16u) {
                const float4 x0 = *reinterpret_cast<const float4*>(&s.mid.L[row][c8]);
                const float4 x1 = *reinterpret_cast<const float4*>(&s.mid.L[row][c8 + 4u]);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                tv = split(xv);
            }
            *reinterpret_cast<h8*>(ws.t16 + go) = tv.h;
            *reinterpret_cast<h8*>(ws.t16l + go) = tv.l;
            Frag2f sv = {};
            if (c8 / 16u <= row / 16u) {
                const float4 y0 = *reinterpret_cast<const float4*>(&s.mid.sc[row][c8]);
                const float4 y1 = *reinterpret_cast<const float4*>(&s.mid.sc[row][c8 + 4u]);
                const float yv[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
                sv = split(yv);
            }
            *reinterpret_cast<h8*>(ws.sc16 + go) = sv.h;
            *reinterpret_cast<h8*>(ws.sc16l + go) = sv.l;
        }
        detail::lds_barrier();
    }
}

template <bool kHiPrec>
struct ScanLdsSt;

template <>
struct alignas(16) ScanLdsSt<false> {
    _Float16 h[kSV][kKP];
};

template <>
struct alignas(16) ScanLdsSt<true> {
    _Float16 h[kSV][kKP];
    _Float16 l[kSV][kKP];
};

struct alignas(16) ScanLdsZd {
    _Float16 zh[kSV][kCP];
    _Float16 zl[kSV][kCP];
};

template <bool kHiPrec>
struct alignas(16) ScanLds {
    _Float16 k[kC][kKP];
    union {
        ScanLdsSt<kHiPrec> st;
        ScanLdsZd zd;
    };
    float eG[kC];
    float B[kC];
    float dG[kC];
    float eg;
    uint32_t nonfinite;
};

struct alignas(16) ScanLdsFallback {
    float S[kD][kSV];
    float red[4][kSV];
    float q[kD];
    float k[kD];
    float d;
    float beta;
};

struct ScanPrefetch {
    h8 k[4];
    bf16_t v[2][8];
    float G, B, gl;
};

template <bool kHiPrec>
__device__ __forceinline__ void gdn_prefill_scan_impl(const GdnRecurrenceArgs& a, const Ws& wsa) {
    const uint32_t hv = a.head_v;
    const uint32_t nvh = a.num_v_heads;
    const uint32_t KH = a.key_heads;
    const WsView ws = ws_view<kHiPrec>(wsa.base, nvh, KH, wsa.ws_rows, wsa.scan_blocks);
    if (threadIdx.x == 0u) {
        ws.nf_chunk[blockIdx.x] = 0u;
    }
    const uint32_t vgroups = hv / kSV;
    const uint32_t vg = blockIdx.x % vgroups;
    const uint32_t vh = (blockIdx.x / vgroups) % nvh;
    const uint32_t r = blockIdx.x / (vgroups * nvh);
    uint32_t row_begin = 0u, row_count = 0u, slot = 0u;
    if (!request_rows(a, r, row_begin, row_count, slot)) return;
    const uint32_t local_begin = wsa.seg * wsa.seg_rows;
    if (local_begin >= row_count) return;
    const uint32_t local_end =
        row_count - local_begin < wsa.seg_rows ? row_count : local_begin + wsa.seg_rows;
    const uint32_t kh = vh / (nvh / KH);
    const uint32_t v0 = vg * kSV;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, w = tid >> 5u, lo = lane & 15u, hi = lane >> 4u;
    const uint32_t mt = w >> 1u, nt0 = (w & 1u) * 2u, kt0 = (w >> 1u) * 2u;

    ::shelf::state::GdnStateScalar* state_head = a.recurrent_state
        + static_cast<uint64_t>(slot) * a.recurrent_slot_stride
        + static_cast<uint64_t>(a.state_index) * a.recurrent_layer_stride
        + static_cast<uint64_t>(vh) * kD * hv;

    f8 S[4];
    #pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki)
        #pragma unroll
        for (uint32_t vj = 0u; vj < 2u; ++vj) {
            const ::shelf::state::GdnStateScalar* sp = state_head
                + static_cast<size_t>((kt0 + ki) * 16u + 8u * hi) * hv + v0 + (nt0 + vj) * 16u + lo;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) S[ki * 2u + vj][e] = sp[static_cast<size_t>(e) * hv];
        }

    __shared__ ScanLds<kHiPrec> s;

    auto load = [&](ScanPrefetch& pf, uint32_t local0) {
        const uint32_t nval = local_end - local0 < kC ? local_end - local0 : kC;
        const uint32_t abs0 = row_begin + local0;
        const uint32_t ws0 = r * wsa.seg_rows + (local0 - local_begin);
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 256u;
            pf.k[it] = *reinterpret_cast<const h8*>(
                ws.k16 + (static_cast<size_t>(ws0 + (idx >> 4u)) * KH + kh) * kD + (idx & 15u) * 8u);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = 16u * mt + 8u * hi + e;
                const uint32_t tc = t < nval ? t : nval - 1u;
                pf.v[j][e] = a.v[static_cast<size_t>(abs0 + tc) * a.v_row_stride +
                                 static_cast<size_t>(vh) * hv + v0 + (nt0 + j) * 16u + lo];
            }
        if (tid < kC) {
            pf.G = ws.g[static_cast<size_t>(ws0 + tid) * nvh + vh];
            pf.B = ws.beta[static_cast<size_t>(ws0 + tid) * nvh + vh];
            pf.gl = ws.g[static_cast<size_t>(ws0 + nval - 1u) * nvh + vh];
        }
    };

    ScanPrefetch pf;
    load(pf, local_begin);
    for (uint32_t local0 = local_begin; local0 < local_end; local0 += kC) {
        const uint32_t nval = local_end - local0 < kC ? local_end - local0 : kC;
        const uint32_t abs0 = row_begin + local0;
        const uint32_t ws0 = r * wsa.seg_rows + (local0 - local_begin);
        const uint32_t trow = ws0 + 16u * mt + lo;

        const _Float16* qrow = ws.q16 + (static_cast<size_t>(trow) * KH + kh) * kD;
        uint32_t bad = 0u;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 256u;
            bad |= h8_bad(pf.k[it]);
            *reinterpret_cast<h8*>(&s.k[idx >> 4u][(idx & 15u) * 8u]) = pf.k[it];
        }
        if (tid < kC) {
            s.eG[tid] = __expf(pf.G);
            s.dG[tid] = __expf(pf.gl - pf.G);
            s.B[tid] = pf.B;
            if (!isfinite(pf.G) || !isfinite(pf.gl) || !isfinite(pf.B) ||
                !isfinite(s.eG[tid]) || !isfinite(s.dG[tid])) bad |= 1u;
            if (tid == 0u) {
                s.eg = __expf(pf.gl);
                if (!isfinite(s.eg)) bad |= 1u;
            }
        }
        if (tid == 0u) s.nonfinite = 0u;
        #pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki)
            #pragma unroll
            for (uint32_t vj = 0u; vj < 2u; ++vj) {
                if constexpr (kHiPrec) {
                    float sv[8];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sv[e] = S[ki * 2u + vj][e];
                    const Frag2f sf = split(sv);
                    bad |= h8_bad(sf.h) | h8_bad(sf.l);
                    *reinterpret_cast<h8*>(&s.st.h[(nt0 + vj) * 16u + lo][(kt0 + ki) * 16u + 8u * hi]) = sf.h;
                    *reinterpret_cast<h8*>(&s.st.l[(nt0 + vj) * 16u + lo][(kt0 + ki) * 16u + 8u * hi]) = sf.l;
                } else {
                    h8 sh;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sh[e] = static_cast<_Float16>(S[ki * 2u + vj][e]);
                    bad |= h8_bad(sh);
                    *reinterpret_cast<h8*>(&s.st.h[(nt0 + vj) * 16u + lo][(kt0 + ki) * 16u + 8u * hi]) = sh;
                }
            }
        detail::lds_barrier();

        f8 U[2] = {}, O[2] = {};
        const _Float16* klrow = kHiPrec ? ws.k16l + (static_cast<size_t>(trow) * KH + kh) * kD : nullptr;
        const _Float16* qlrow = kHiPrec ? ws.q16l + (static_cast<size_t>(trow) * KH + kh) * kD : nullptr;
        #pragma unroll 1
        for (uint32_t kk = 0u; kk < kD / 16u; ++kk) {
            const h8 ak = frag(&s.k[16u * mt + lo][0], kk, hi);
            const h8 aq = frag(qrow, kk, hi);
            bad |= h8_bad(aq);
            if constexpr (kHiPrec) {
                const h8 akl = frag(klrow, kk, hi);
                const h8 aql = frag(qlrow, kk, hi);
                bad |= h8_bad(akl) | h8_bad(aql);
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const h8 bsh = frag(&s.st.h[(nt0 + j) * 16u + lo][0], kk, hi);
                    const h8 bsl = frag(&s.st.l[(nt0 + j) * 16u + lo][0], kk, hi);
                    U[j] = wmma(ak, bsh, U[j]);
                    U[j] = wmma(ak, bsl, U[j]);
                    U[j] = wmma(akl, bsh, U[j]);
                    O[j] = wmma(aq, bsh, O[j]);
                    O[j] = wmma(aq, bsl, O[j]);
                    O[j] = wmma(aql, bsh, O[j]);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const h8 bsh = frag(&s.st.h[(nt0 + j) * 16u + lo][0], kk, hi);
                    U[j] = wmma(ak, bsh, U[j]);
                    O[j] = wmma(aq, bsh, O[j]);
                }
            }
        }
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            float z[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = 16u * mt + 8u * hi + e;
                const float vv = t < nval ? bf2f(&pf.v[j][e]) : 0.0f;
                z[e] = s.B[t] * (vv - s.eG[t] * U[j][e]);
                O[j][e] *= s.eG[t];
            }
            const Frag2f zf = split(z);
            bad |= h8_bad(zf.h) | h8_bad(zf.l);
            *reinterpret_cast<h8*>(&s.zd.zh[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = zf.h;
            *reinterpret_cast<h8*>(&s.zd.zl[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = zf.l;
        }
        detail::lds_barrier();

        const size_t toff = (static_cast<size_t>(trow) * nvh + vh) * kC;
        const uint32_t blocks = kHiPrec ? kC / 16u : mt + 1u;
        f8 D[2] = {};
        #pragma unroll 1
        for (uint32_t kk = 0u; kk < blocks; ++kk) {
            const h8 ath = frag(ws.t16 + toff, kk, hi);
            const h8 atl = frag(ws.t16l + toff, kk, hi);
            bad |= h8_bad(ath) | h8_bad(atl);
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const h8 bzh = frag(&s.zd.zh[(nt0 + j) * 16u + lo][0], kk, hi);
                const h8 bzl = frag(&s.zd.zl[(nt0 + j) * 16u + lo][0], kk, hi);
                D[j] = wmma(ath, bzh, D[j]);
                D[j] = wmma(ath, bzl, D[j]);
                D[j] = wmma(atl, bzh, D[j]);
            }
        }
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            if constexpr (kHiPrec) {
                float dv[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) dv[e] = D[j][e];
                const Frag2f df = split(dv);
                bad |= h8_bad(df.h) | h8_bad(df.l);
                *reinterpret_cast<h8*>(&s.zd.zh[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = df.h;
                *reinterpret_cast<h8*>(&s.zd.zl[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = df.l;
            } else {
                h8 dh;
                #pragma unroll
                for (int e = 0; e < 8; ++e) dh[e] = static_cast<_Float16>(D[j][e]);
                bad |= h8_bad(dh);
                *reinterpret_cast<h8*>(&s.zd.zh[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = dh;
            }
        }
        detail::lds_barrier();

        #pragma unroll 1
        for (uint32_t kk = 0u; kk < blocks; ++kk) {
            const h8 asc = frag(ws.sc16 + toff, kk, hi);
            bad |= h8_bad(asc);
            if constexpr (kHiPrec) {
                const h8 ascl = frag(ws.sc16l + toff, kk, hi);
                bad |= h8_bad(ascl);
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const h8 bdh = frag(&s.zd.zh[(nt0 + j) * 16u + lo][0], kk, hi);
                    const h8 bdl = frag(&s.zd.zl[(nt0 + j) * 16u + lo][0], kk, hi);
                    O[j] = wmma(asc, bdh, O[j]);
                    O[j] = wmma(asc, bdl, O[j]);
                    O[j] = wmma(ascl, bdh, O[j]);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    O[j] = wmma(asc, frag(&s.zd.zh[(nt0 + j) * 16u + lo][0], kk, hi), O[j]);
                }
            }
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e)
                if (16u * mt + 8u * hi + e < nval && !isfinite(O[j][e])) bad |= 1u;
        if (bad != 0u) atomicOr(&s.nonfinite, 1u);
        detail::lds_barrier();
        if (s.nonfinite != 0u) {
            if (tid == 0u) {
                ws.nf_chunk[blockIdx.x] = local0 + 1u;
                __atomic_store_n(ws.nf_any, 1u, __ATOMIC_RELAXED);
            }
            break;
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = 16u * mt + 8u * hi + e;
                if (t < nval)
                    a.output[static_cast<size_t>(abs0 + t) * a.output_row_stride +
                             static_cast<size_t>(vh) * hv + v0 + (nt0 + j) * 16u + lo] = O[j][e];
            }
        }

        if (local0 + kC < local_end) load(pf, local0 + kC);

        const float egv = s.eg;
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t)
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) S[t][e] *= egv;
        #pragma unroll 1
        for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
            const h8 b0 = frag(&s.zd.zh[nt0 * 16u + lo][0], kk, hi);
            const h8 b1 = frag(&s.zd.zh[(nt0 + 1u) * 16u + lo][0], kk, hi);
            if constexpr (kHiPrec) {
                const h8 b0l = frag(&s.zd.zl[nt0 * 16u + lo][0], kk, hi);
                const h8 b1l = frag(&s.zd.zl[(nt0 + 1u) * 16u + lo][0], kk, hi);
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const uint32_t kcol = (kt0 + ki) * 16u + lo;
                    h8 akt, aktl;
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t ta = kk * 16u + 4u * hi + q, tb = ta + 8u;
                        const float kfa = static_cast<float>(s.k[ta][kcol]) +
                            static_cast<float>(ws.k16l[(static_cast<size_t>(ws0 + ta) * KH + kh) * kD + kcol]);
                        const float kfb = static_cast<float>(s.k[tb][kcol]) +
                            static_cast<float>(ws.k16l[(static_cast<size_t>(ws0 + tb) * KH + kh) * kD + kcol]);
                        const float va = kfa * s.dG[ta], vb = kfb * s.dG[tb];
                        akt[q] = static_cast<_Float16>(va);
                        aktl[q] = static_cast<_Float16>(va - static_cast<float>(akt[q]));
                        akt[4u + q] = static_cast<_Float16>(vb);
                        aktl[4u + q] = static_cast<_Float16>(vb - static_cast<float>(akt[4u + q]));
                    }
                    S[ki * 2u + 0u] = wmma(akt, b0, S[ki * 2u + 0u]);
                    S[ki * 2u + 1u] = wmma(akt, b1, S[ki * 2u + 1u]);
                    S[ki * 2u + 0u] = wmma(akt, b0l, S[ki * 2u + 0u]);
                    S[ki * 2u + 1u] = wmma(akt, b1l, S[ki * 2u + 1u]);
                    S[ki * 2u + 0u] = wmma(aktl, b0, S[ki * 2u + 0u]);
                    S[ki * 2u + 1u] = wmma(aktl, b1, S[ki * 2u + 1u]);
                }
            } else {
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const uint32_t kcol = (kt0 + ki) * 16u + lo;
                    h8 akt;
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t ta = kk * 16u + 4u * hi + q, tb = ta + 8u;
                        akt[q] = static_cast<_Float16>(static_cast<float>(s.k[ta][kcol]) * s.dG[ta]);
                        akt[4u + q] = static_cast<_Float16>(static_cast<float>(s.k[tb][kcol]) * s.dG[tb]);
                    }
                    S[ki * 2u + 0u] = wmma(akt, b0, S[ki * 2u + 0u]);
                    S[ki * 2u + 1u] = wmma(akt, b1, S[ki * 2u + 1u]);
                }
            }
        }
        detail::lds_barrier();
    }

    #pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki)
        #pragma unroll
        for (uint32_t vj = 0u; vj < 2u; ++vj) {
            ::shelf::state::GdnStateScalar* sp = state_head
                + static_cast<size_t>((kt0 + ki) * 16u + 8u * hi) * hv + v0 + (nt0 + vj) * 16u + lo;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sp[static_cast<size_t>(e) * hv] = S[ki * 2u + vj][e];
        }
}

extern "C" __global__ __launch_bounds__(128, 6)
void shelf_gdn_prefill_prep(GdnRecurrenceArgs a, Ws wsa) {
    gdn_prefill_prep_fast(a, wsa);
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gdn_prefill_prep_hp(GdnRecurrenceArgs a, Ws wsa) {
    gdn_prefill_prep_hp(a, wsa);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_prefill_scan(GdnRecurrenceArgs a, Ws wsa) {
    gdn_prefill_scan_impl<false>(a, wsa);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_prefill_scan_hp(GdnRecurrenceArgs a, Ws wsa) {
    gdn_prefill_scan_impl<true>(a, wsa);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_prefill_fallback(GdnRecurrenceArgs a, Ws wsa) {
    const uint32_t* nf_any = reinterpret_cast<const uint32_t*>(wsa.base);
    if (*nf_any == 0u) return;
    const uint32_t fail_tag = nf_any[1u + blockIdx.x];
    if (fail_tag == 0u) return;
    const uint32_t fail_local0 = fail_tag - 1u;

    const uint32_t hv = a.head_v;
    const uint32_t nvh = a.num_v_heads;
    const uint32_t KH = a.key_heads;
    const uint32_t vgroups = hv / kSV;
    const uint32_t vg = blockIdx.x % vgroups;
    const uint32_t vh = (blockIdx.x / vgroups) % nvh;
    const uint32_t r = blockIdx.x / (vgroups * nvh);
    uint32_t row_begin = 0u, row_count = 0u, slot = 0u;
    if (!request_rows(a, r, row_begin, row_count, slot)) return;
    const uint32_t local_begin = wsa.seg * wsa.seg_rows;
    if (local_begin >= row_count || fail_local0 < local_begin) return;
    const uint32_t local_end =
        row_count - local_begin < wsa.seg_rows ? row_count : local_begin + wsa.seg_rows;
    if (fail_local0 >= local_end) return;

    const uint32_t kh = vh / (nvh / KH);
    const uint32_t v0 = vg * kSV;
    const uint32_t tid = threadIdx.x;
    const uint32_t col = tid & 63u;
    const uint32_t grp = tid >> 6u;
    const uint32_t k_off = grp * 32u;
    const uint32_t out_col = vh * hv + v0 + col;
    const float dt_bias = bf2f(a.dt_bias + vh);
    const float neg_exp_a_log = -__expf(bf2f(a.a_log + vh));

    ::shelf::state::GdnStateScalar* state_head = a.recurrent_state
        + static_cast<uint64_t>(slot) * a.recurrent_slot_stride
        + static_cast<uint64_t>(a.state_index) * a.recurrent_layer_stride
        + static_cast<uint64_t>(vh) * kD * hv;

    __shared__ ScanLdsFallback fb;
    #pragma unroll 1
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t k_idx = k_off + i;
        fb.S[k_idx][col] = state_head[static_cast<size_t>(k_idx) * hv + v0 + col];
    }
    detail::lds_barrier();

    for (uint32_t local0 = fail_local0; local0 < local_end; local0 += kC) {
        const uint32_t nval = local_end - local0 < kC ? local_end - local0 : kC;
        const uint32_t abs0 = row_begin + local0;
        #pragma unroll 1
        for (uint32_t t = 0u; t < nval; ++t) {
            const size_t row = static_cast<size_t>(abs0 + t);
            if (tid < kD) {
                fb.q[tid] = a.q[row * a.q_row_stride + static_cast<size_t>(kh) * kD + tid];
                fb.k[tid] = a.k[row * a.k_row_stride + static_cast<size_t>(kh) * kD + tid];
            }
            if (tid == 0u) {
                const float av = bf2f(a.a + row * a.a_row_stride + vh);
                const float bv = bf2f(a.b + row * a.b_row_stride + vh);
                fb.beta = 1.0f / (1.0f + __expf(-bv));
                fb.d = __expf(neg_exp_a_log * __logf(1.0f + __expf(av + dt_bias)));
            }
            detail::lds_barrier();

            const float decay = fb.d;
            const float beta = fb.beta;
            float kv_part = 0.0f;
            #pragma unroll 1
            for (uint32_t i = 0u; i < 32u; ++i) {
                kv_part += fb.S[k_off + i][col] * decay * fb.k[k_off + i];
            }
            fb.red[grp][col] = kv_part;
            detail::lds_barrier();

            const float kv = fb.red[0][col] + fb.red[1][col] + fb.red[2][col] + fb.red[3][col];
            detail::lds_barrier();
            const float vv = bf2f(a.v + row * a.v_row_stride + out_col);
            const float delta = (vv - kv) * beta;
            float o_part = 0.0f;
            #pragma unroll 1
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint32_t k_idx = k_off + i;
                const float s_new = fb.S[k_idx][col] * decay + fb.k[k_idx] * delta;
                fb.S[k_idx][col] = s_new;
                o_part += s_new * fb.q[k_idx];
            }
            fb.red[grp][col] = o_part;
            detail::lds_barrier();

            if (grp == 0u) {
                a.output[row * a.output_row_stride + out_col] =
                    fb.red[0][col] + fb.red[1][col] + fb.red[2][col] + fb.red[3][col];
            }
            detail::lds_barrier();
        }
    }

    #pragma unroll 1
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t k_idx = k_off + i;
        state_head[static_cast<size_t>(k_idx) * hv + v0 + col] = fb.S[k_idx][col];
    }
}

}

hipError_t launch_gdn_recurrence_prefill_chunked(const GdnRecurrenceArgs& a,
                                                 hipStream_t stream, void* scratch, size_t scratch_bytes,
                                                 bool& launched) {
    launched = false;
    namespace p = gdn_prefill_impl;
    if (!detail::device_supports_gfx12_wmma()) return hipSuccess;
    static const bool enabled = [] {
        const char* e = std::getenv("SHELF_GDN_PREFILL_CHUNKED");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    static const uint32_t min_rows = [] {
        const char* e = std::getenv("SHELF_GDN_PREFILL_CHUNKED_MIN_ROWS");
        return e != nullptr && e[0] != '\0' ? static_cast<uint32_t>(std::atoi(e)) : 2u;
    }();
    if (!enabled || a.max_request_rows < min_rows || a.max_request_rows == 0u ||
        a.max_request_rows > UINT32_MAX - p::kWsRowsFast)
        return hipSuccess;
    if (a.head_k != p::kD || a.head_v == 0u || a.head_v % p::kSV != 0u) return hipSuccess;
    if (a.key_heads == 0u || a.num_v_heads % a.key_heads != 0u || a.num_requests == 0u ||
        a.num_v_heads / a.key_heads > p::kMaxRepeat)
        return hipSuccess;
    if (((reinterpret_cast<uintptr_t>(a.q) | reinterpret_cast<uintptr_t>(a.k)) & 15u) != 0u ||
        (a.q_row_stride & 3u) != 0u || (a.k_row_stride & 3u) != 0u)
        return hipSuccess;

    const bool hi_prec = a.max_request_rows <= p::kHiPrecMaxRows;
    const uint32_t ws_cap = hi_prec ? p::kWsRowsHp : p::kWsRowsFast;
    const uint32_t per_req = (ws_cap / a.num_requests) & ~(p::kC - 1u);
    const uint32_t need = (a.max_request_rows + p::kC - 1u) & ~(p::kC - 1u);
    uint32_t seg_rows = need < per_req ? need : per_req;
    if (seg_rows < p::kC) return hipSuccess;

    const size_t scan_blocks =
        static_cast<size_t>(a.num_requests) * a.num_v_heads * (a.head_v / p::kSV);
    auto calc_bytes = [&](uint32_t sr) -> size_t {
        const size_t wr = static_cast<size_t>(a.num_requests) * sr;
        return hi_prec
            ? p::ws_bytes<true>(a.num_v_heads, a.key_heads, wr, scan_blocks)
            : p::ws_bytes<false>(a.num_v_heads, a.key_heads, wr, scan_blocks);
    };

    const bool scratch_aligned = scratch != nullptr && (reinterpret_cast<uintptr_t>(scratch) & 15u) == 0u;
    size_t bytes = calc_bytes(seg_rows);
    if (scratch_aligned && bytes > scratch_bytes) {
        while (seg_rows > p::kC && bytes > scratch_bytes) {
            seg_rows = (seg_rows / 2u) & ~(p::kC - 1u);
            if (seg_rows < p::kC) seg_rows = p::kC;
            bytes = calc_bytes(seg_rows);
        }
    }
    const bool borrowed = scratch_aligned && scratch_bytes >= bytes;
    if (!borrowed) {
        const uint32_t fallback_cap = (p::kWsRowsHp / a.num_requests) & ~(p::kC - 1u);
        seg_rows = need < fallback_cap ? need : fallback_cap;
        if (seg_rows < p::kC) return hipSuccess;
        bytes = calc_bytes(seg_rows);
        hipStreamCaptureStatus capture{};
        hipError_t err = hipStreamIsCapturing(stream, &capture);
        if (err != hipSuccess) return err;
        if (capture != hipStreamCaptureStatusNone) return hipSuccess;
        err = hipMallocAsync(&scratch, bytes, stream);
        if (err == hipErrorOutOfMemory || err == hipErrorNotSupported) {
            (void)hipGetLastError();
            return hipSuccess;
        }
        if (err != hipSuccess) return err;
    }

    p::Ws ws;
    ws.base = static_cast<uint8_t*>(scratch);
    ws.seg_rows = seg_rows;
    ws.ws_rows = static_cast<uint32_t>(static_cast<size_t>(a.num_requests) * seg_rows);
    ws.scan_blocks = static_cast<uint32_t>(scan_blocks);

    const uint32_t nseg = (a.max_request_rows + seg_rows - 1u) / seg_rows;
    const dim3 prep_grid(a.num_requests * (seg_rows / p::kC), a.key_heads);
    const dim3 scan_grid(static_cast<uint32_t>(scan_blocks));
    launched = true;
    hipError_t err = hipSuccess;
    for (uint32_t seg = 0u; seg < nseg && err == hipSuccess; ++seg) {
        ws.seg = seg;
        if (hi_prec) {
            p::shelf_gdn_prefill_prep_hp<<<prep_grid, 128u, 0, stream>>>(a, ws);
            err = hipGetLastError();
            if (err != hipSuccess) break;
            p::shelf_gdn_prefill_scan_hp<<<scan_grid, 256u, 0, stream>>>(a, ws);
        } else {
            p::shelf_gdn_prefill_prep<<<prep_grid, 128u, 0, stream>>>(a, ws);
            err = hipGetLastError();
            if (err != hipSuccess) break;
            p::shelf_gdn_prefill_scan<<<scan_grid, 256u, 0, stream>>>(a, ws);
        }
        err = hipGetLastError();
        if (err != hipSuccess) break;
        p::shelf_gdn_prefill_fallback<<<scan_grid, 256u, 0, stream>>>(a, ws);
        err = hipGetLastError();
    }
    if (!borrowed) {
        const hipError_t freed = hipFreeAsync(scratch, stream);
        if (err == hipSuccess) err = freed;
    }
    return err;
}

}
