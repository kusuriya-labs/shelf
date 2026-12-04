#include <shelf/kernels/optimized/gdn/recurrence.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>
#include <cstdlib>

namespace shelf::kernel {
namespace gdn_prefill_impl {

using h4 = _Float16 __attribute__((ext_vector_type(4)));
using h8 = _Float16 __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));

constexpr uint32_t kC = 64u;
constexpr uint32_t kD = 128u;
constexpr uint32_t kSV = 64u;
constexpr uint32_t kKP = 136u;
constexpr uint32_t kCP = 72u;
constexpr uint32_t kLP = 68u;
constexpr uint32_t kWsRows = 1024u;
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
    const size_t nt = kHiPrec ? 4u : 3u;
    const size_t nk = kHiPrec ? 4u : 2u;
    return ws_bytes_nf(scan_blocks) + nt * ws_bytes_t(nvh, ws_rows) +
           2u * ws_bytes_g(nvh, ws_rows) + nk * ws_bytes_k(kh, ws_rows);
}

template <bool kHiPrec>
__device__ __forceinline__ WsView ws_view(uint8_t* b, size_t nvh, size_t kh, size_t ws_rows,
                                          size_t scan_blocks) {
    const size_t bnf = ws_bytes_nf(scan_blocks);
    const size_t bt = ws_bytes_t(nvh, ws_rows);
    const size_t bg = ws_bytes_g(nvh, ws_rows);
    const size_t bk = ws_bytes_k(kh, ws_rows);
    uint8_t* p = b + bnf;
    WsView v{};
    v.nf_any = reinterpret_cast<uint32_t*>(b);
    v.nf_chunk = v.nf_any + 1u;
    v.t16 = reinterpret_cast<_Float16*>(p);
    v.t16l = reinterpret_cast<_Float16*>(p + bt);
    v.sc16 = reinterpret_cast<_Float16*>(p + 2u * bt);
    size_t off = 3u * bt;
    if constexpr (kHiPrec) {
        v.sc16l = reinterpret_cast<_Float16*>(p + off);
        off += bt;
    }
    v.g = reinterpret_cast<float*>(p + off);
    v.beta = reinterpret_cast<float*>(p + off + bg);
    off += 2u * bg;
    v.k16 = reinterpret_cast<_Float16*>(p + off);
    off += bk;
    if constexpr (kHiPrec) {
        v.k16l = reinterpret_cast<_Float16*>(p + off);
        off += bk;
    }
    v.q16 = reinterpret_cast<_Float16*>(p + off);
    off += bk;
    if constexpr (kHiPrec) {
        v.q16l = reinterpret_cast<_Float16*>(p + off);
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

__device__ __forceinline__ h8 to_h8(const f8& v) {
    h8 r;
    #pragma unroll
    for (int e = 0; e < 8; ++e) r[e] = static_cast<_Float16>(v[e]);
    return r;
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

__device__ __forceinline__ void wave_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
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
    _Float16 k[kC][kKP];
    _Float16 q[kC][kKP];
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
    float L[kC][kLP];
    _Float16 sc[kC][kCP];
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

template <bool kHiPrec>
__device__ __forceinline__ void gdn_prefill_prep_impl(const GdnRecurrenceArgs& a, const Ws& wsa) {
    const uint32_t cps = wsa.seg_rows / kC;
    const uint32_t r = blockIdx.x / cps;
    const uint32_t c = blockIdx.x % cps;
    const uint32_t kh = blockIdx.y;
    const uint32_t KH = a.key_heads;
    const uint32_t nvh = a.num_v_heads;
    const WsView ws = ws_view<kHiPrec>(wsa.base, nvh, KH, wsa.ws_rows, wsa.scan_blocks);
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

    __shared__ PrepLds<kHiPrec> s;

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
        if constexpr (kHiPrec) {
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
        } else {
            const h4 kh4{static_cast<_Float16>(kv.x), static_cast<_Float16>(kv.y),
                         static_cast<_Float16>(kv.z), static_cast<_Float16>(kv.w)};
            const h4 qh4{static_cast<_Float16>(qv.x), static_cast<_Float16>(qv.y),
                         static_cast<_Float16>(qv.z), static_cast<_Float16>(qv.w)};
            *reinterpret_cast<h4*>(&s.in.k[row][c4]) = kh4;
            *reinterpret_cast<h4*>(&s.in.q[row][c4]) = qh4;
            *reinterpret_cast<h4*>(ws.k16 + go) = kh4;
            *reinterpret_cast<h4*>(ws.q16 + go) = qh4;
        }
    }
    detail::lds_barrier();

    f8 acc[5];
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
            if constexpr (kHiPrec) {
                const h8 bl = frag(&s.in.kl[J * 16u + lo][0], kk, hi);
                cacc = wmma(ah, bl, cacc);
                if (ti < 10u) cacc = wmma(frag(&s.in.kl[I * 16u + lo][0], kk, hi), bh, cacc);
            }
        }
        acc[sidx] = cacc;
    }
    if constexpr (kHiPrec) {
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
        if constexpr (kHiPrec) {
            for (uint32_t x = tid; x < kC * kLP / 4u; x += 128u)
                reinterpret_cast<float4*>(&s.mid.sc[0][0])[x] = make_float4(0.f, 0.f, 0.f, 0.f);
        } else {
            for (uint32_t x = tid; x < kC * kCP / 8u; x += 128u)
                reinterpret_cast<h8*>(&s.mid.sc[0][0])[x] = h8{};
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
                else if constexpr (kHiPrec)
                    s.mid.sc[i][j] = (j <= i && i < nval) ? d * acc[sidx][e] : 0.0f;
                else
                    s.mid.sc[i][j] = static_cast<_Float16>(
                        (j <= i && i < nval) ? d * acc[sidx][e] : 0.0f);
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
                float acc = i == lo ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t l = 0u; l < i; ++l) acc -= lf[l] * x[l];
                x[i] = acc;
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) s.mid.L[base + i][base + lo] = x[i];
        }
        detail::lds_barrier();
        #pragma unroll 1
        for (uint32_t I = 1u; I < 4u; ++I) {
            const uint32_t J = w;
            float r_cur[16];
            if (J < I) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const float4 v = *reinterpret_cast<const float4*>(&s.mid.L[I * 16u + lo][I * 16u + 4u * q]);
                    r_cur[4u * q + 0u] = v.x; r_cur[4u * q + 1u] = v.y;
                    r_cur[4u * q + 2u] = v.z; r_cur[4u * q + 3u] = v.w;
                }
            }
            float m[16] = {};
            if (J < I) {
                #pragma unroll 1
                for (uint32_t K = J; K < I; ++K) {
                    float a_row[16];
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const float4 v = *reinterpret_cast<const float4*>(&s.mid.L[I * 16u + lo][K * 16u + 4u * q]);
                        a_row[4u * q + 0u] = v.x; a_row[4u * q + 1u] = v.y;
                        a_row[4u * q + 2u] = v.z; a_row[4u * q + 3u] = v.w;
                    }
                    #pragma unroll
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float av = a_row[k];
                        const float* bp = &s.mid.L[K * 16u + k][J * 16u];
                        #pragma unroll
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            const float4 bv = *reinterpret_cast<const float4*>(bp + 4u * q);
                            m[4u * q + 0u] += av * bv.x; m[4u * q + 1u] += av * bv.y;
                            m[4u * q + 2u] += av * bv.z; m[4u * q + 3u] += av * bv.w;
                        }
                    }
                }
            }
            detail::lds_barrier();
            if (J < I) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q)
                    *reinterpret_cast<float4*>(&s.mid.L[I * 16u + lo][J * 16u + 4u * q]) =
                        make_float4(m[4u * q], m[4u * q + 1u], m[4u * q + 2u], m[4u * q + 3u]);
                wave_lds_sync();
                float acc[16] = {};
                #pragma unroll
                for (uint32_t p = 0u; p < 16u; ++p) {
                    const float cv = r_cur[p];
                    const float* mp = &s.mid.L[I * 16u + p][J * 16u];
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const float4 mv = *reinterpret_cast<const float4*>(mp + 4u * q);
                        acc[4u * q + 0u] -= cv * mv.x; acc[4u * q + 1u] -= cv * mv.y;
                        acc[4u * q + 2u] -= cv * mv.z; acc[4u * q + 3u] -= cv * mv.w;
                    }
                }
                wave_lds_sync();
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q)
                    *reinterpret_cast<float4*>(&s.mid.L[I * 16u + lo][J * 16u + 4u * q]) =
                        make_float4(acc[4u * q], acc[4u * q + 1u], acc[4u * q + 2u], acc[4u * q + 3u]);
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
            if constexpr (kHiPrec) {
                Frag2f sv = {};
                if (c8 / 16u <= row / 16u) {
                    const float4 y0 = *reinterpret_cast<const float4*>(&s.mid.sc[row][c8]);
                    const float4 y1 = *reinterpret_cast<const float4*>(&s.mid.sc[row][c8 + 4u]);
                    const float yv[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
                    sv = split(yv);
                }
                *reinterpret_cast<h8*>(ws.sc16 + go) = sv.h;
                *reinterpret_cast<h8*>(ws.sc16l + go) = sv.l;
            } else {
                *reinterpret_cast<h8*>(ws.sc16 + go) = *reinterpret_cast<const h8*>(&s.mid.sc[row][c8]);
            }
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
        h8 aq_cache[kHiPrec ? 1u : (kD / 16u)];
        if constexpr (!kHiPrec) {
            #pragma unroll
            for (uint32_t kk = 0u; kk < kD / 16u; ++kk) {
                aq_cache[kk] = frag(qrow, kk, hi);
                bad |= h8_bad(aq_cache[kk]);
            }
        }
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 256u;
            bad |= h8_bad(pf.k[it]);
            *reinterpret_cast<h8*>(&s.k[idx >> 4u][(idx & 15u) * 8u]) = pf.k[it];
        }
        if (tid < kC) {
            const float eg_t = __expf(pf.G);
            const float dg_t = __expf(pf.gl - pf.G);
            s.eG[tid] = eg_t;
            s.dG[tid] = dg_t;
            s.B[tid] = pf.B;
            if (!isfinite(pf.G) || !isfinite(pf.gl) || !isfinite(pf.B) ||
                !isfinite(eg_t) || !isfinite(dg_t)) {
                bad |= 1u;
            }
            if (tid == 0u) {
                const float egv = __expf(pf.gl);
                s.eg = egv;
                if (!isfinite(egv)) bad |= 1u;
                s.nonfinite = 0u;
            }
        }
        #pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki)
            #pragma unroll
            for (uint32_t vj = 0u; vj < 2u; ++vj) {
                if constexpr (kHiPrec) {
                    float sf[8];
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) sf[e] = S[ki * 2u + vj][e];
                    const Frag2f ss = split(sf);
                    bad |= h8_bad(ss.h);
                    *reinterpret_cast<h8*>(&s.st.h[(nt0 + vj) * 16u + lo][(kt0 + ki) * 16u + 8u * hi]) =
                        ss.h;
                    *reinterpret_cast<h8*>(&s.st.l[(nt0 + vj) * 16u + lo][(kt0 + ki) * 16u + 8u * hi]) =
                        ss.l;
                } else {
                    const h8 sh = to_h8(S[ki * 2u + vj]);
                    bad |= h8_bad(sh);
                    *reinterpret_cast<h8*>(&s.st.h[(nt0 + vj) * 16u + lo][(kt0 + ki) * 16u + 8u * hi]) =
                        sh;
                }
            }
        bf16_t vraw[2][8];
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) vraw[j][e] = pf.v[j][e];
        detail::lds_barrier();

        f8 U[2] = {}, O[2] = {};
        if constexpr (kHiPrec) {
            const _Float16* qlrow = ws.q16l + (static_cast<size_t>(trow) * KH + kh) * kD;
            const _Float16* klrow = ws.k16l + (static_cast<size_t>(trow) * KH + kh) * kD;
            #pragma unroll 2
            for (uint32_t kk = 0u; kk < kD / 16u; ++kk) {
                const h8 akh = frag(&s.k[16u * mt + lo][0], kk, hi);
                const h8 akl = frag(klrow, kk, hi);
                const h8 aqh = frag(qrow, kk, hi);
                const h8 aql = frag(qlrow, kk, hi);
                bad |= h8_bad(aqh);
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const h8 bsh = frag(&s.st.h[(nt0 + j) * 16u + lo][0], kk, hi);
                    const h8 bsl = frag(&s.st.l[(nt0 + j) * 16u + lo][0], kk, hi);
                    U[j] = wmma(akh, bsh, U[j]);
                    U[j] = wmma(akh, bsl, U[j]);
                    U[j] = wmma(akl, bsh, U[j]);
                    O[j] = wmma(aqh, bsh, O[j]);
                    O[j] = wmma(aqh, bsl, O[j]);
                    O[j] = wmma(aql, bsh, O[j]);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t kk = 0u; kk < kD / 16u; ++kk) {
                const h8 ak = frag(&s.k[16u * mt + lo][0], kk, hi);
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const h8 bs = frag(&s.st.h[(nt0 + j) * 16u + lo][0], kk, hi);
                    U[j] = wmma(ak, bs, U[j]);
                    O[j] = wmma(aq_cache[kk], bs, O[j]);
                }
            }
        }
        if (local0 + kC < local_end) load(pf, local0 + kC);
        const size_t toff = (static_cast<size_t>(trow) * nvh + vh) * kC;
        h8 ath[kHiPrec ? 1u : (kC / 16u)];
        h8 atl[kHiPrec ? 1u : (kC / 16u)];
        if constexpr (!kHiPrec) {
            #pragma unroll
            for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
                ath[kk] = frag(ws.t16 + toff, kk, hi);
                atl[kk] = frag(ws.t16l + toff, kk, hi);
                bad |= h8_bad(ath[kk]) | h8_bad(atl[kk]);
            }
        }
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            f8 z;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = 16u * mt + 8u * hi + e;
                const float vv = t < nval ? bf2f(&vraw[j][e]) : 0.0f;
                const float zi = s.B[t] * (vv - s.eG[t] * U[j][e]);
                z[e] = zi;
                O[j][e] *= s.eG[t];
                if (t < nval && (!isfinite(zi) || !isfinite(O[j][e]))) bad |= 1u;
            }
            float zf[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) zf[e] = z[e];
            const Frag2f zs = split(zf);
            bad |= h8_bad(zs.h);
            *reinterpret_cast<h8*>(&s.zd.zh[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = zs.h;
            *reinterpret_cast<h8*>(&s.zd.zl[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = zs.l;
        }
        if (bad != 0u) s.nonfinite = 1u;
        detail::lds_barrier();

        if (s.nonfinite != 0u) {
            if (tid == 0u) {
                ws.nf_chunk[blockIdx.x] = local0 + 1u;
                __atomic_store_n(ws.nf_any, 1u, __ATOMIC_RELAXED);
            }
            break;
        }

        f8 D[2] = {};
        uint32_t dbad = 0u;
        if constexpr (kHiPrec) {
            #pragma unroll 1
            for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
                const h8 t_h = frag(ws.t16 + toff, kk, hi);
                const h8 t_l = frag(ws.t16l + toff, kk, hi);
                dbad |= h8_bad(t_h);
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const h8 bh = frag(&s.zd.zh[(nt0 + j) * 16u + lo][0], kk, hi);
                    const h8 bl = frag(&s.zd.zl[(nt0 + j) * 16u + lo][0], kk, hi);
                    D[j] = wmma(t_h, bh, D[j]);
                    D[j] = wmma(t_h, bl, D[j]);
                    D[j] = wmma(t_l, bh, D[j]);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j)
                #pragma unroll
                for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
                    const h8 bh = frag(&s.zd.zh[(nt0 + j) * 16u + lo][0], kk, hi);
                    const h8 bl = frag(&s.zd.zl[(nt0 + j) * 16u + lo][0], kk, hi);
                    D[j] = wmma(ath[kk], bh, D[j]);
                    D[j] = wmma(ath[kk], bl, D[j]);
                    D[j] = wmma(atl[kk], bh, D[j]);
                }
        }
        detail::lds_barrier();
        #pragma unroll
        for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
            dbad |= h8_bad(frag(ws.sc16 + toff, kk, hi));
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            if constexpr (kHiPrec) {
                float df[8];
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) df[e] = D[j][e];
                const Frag2f ds = split(df);
                dbad |= h8_bad(ds.h);
                *reinterpret_cast<h8*>(&s.zd.zh[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = ds.h;
                *reinterpret_cast<h8*>(&s.zd.zl[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = ds.l;
            } else {
                const h8 dh = to_h8(D[j]);
                dbad |= h8_bad(dh);
                *reinterpret_cast<h8*>(&s.zd.zh[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = dh;
            }
        }
        if (dbad != 0u) s.nonfinite = 1u;
        detail::lds_barrier();

        if (s.nonfinite != 0u) {
            if (tid == 0u) {
                ws.nf_chunk[blockIdx.x] = local0 + 1u;
                __atomic_store_n(ws.nf_any, 1u, __ATOMIC_RELAXED);
            }
            break;
        }

        if constexpr (kHiPrec) {
            #pragma unroll 1
            for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
                const h8 asch = frag(ws.sc16 + toff, kk, hi);
                const h8 ascl = frag(ws.sc16l + toff, kk, hi);
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const h8 bh = frag(&s.zd.zh[(nt0 + j) * 16u + lo][0], kk, hi);
                    const h8 bl = frag(&s.zd.zl[(nt0 + j) * 16u + lo][0], kk, hi);
                    O[j] = wmma(asch, bh, O[j]);
                    O[j] = wmma(asch, bl, O[j]);
                    O[j] = wmma(ascl, bh, O[j]);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                #pragma unroll
                for (uint32_t kk = 0u; kk < kC / 16u; ++kk)
                    O[j] = wmma(frag(ws.sc16 + toff, kk, hi),
                                frag(&s.zd.zh[(nt0 + j) * 16u + lo][0], kk, hi), O[j]);
            }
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

        const float egv = s.eg;
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t)
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) S[t][e] *= egv;
        #pragma unroll
        for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
            const h8 b0h = frag(&s.zd.zh[nt0 * 16u + lo][0], kk, hi);
            const h8 b1h = frag(&s.zd.zh[(nt0 + 1u) * 16u + lo][0], kk, hi);
            if constexpr (kHiPrec) {
                const h8 b0l = frag(&s.zd.zl[nt0 * 16u + lo][0], kk, hi);
                const h8 b1l = frag(&s.zd.zl[(nt0 + 1u) * 16u + lo][0], kk, hi);
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const uint32_t kcol = (kt0 + ki) * 16u + lo;
                    float af[8];
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t ta = kk * 16u + 4u * hi + q, tb = ta + 8u;
                        const float ka = static_cast<float>(s.k[ta][kcol]) +
                                         static_cast<float>(ws.k16l[(static_cast<size_t>(ws0 + ta) * KH + kh) * kD + kcol]);
                        const float kb = static_cast<float>(s.k[tb][kcol]) +
                                         static_cast<float>(ws.k16l[(static_cast<size_t>(ws0 + tb) * KH + kh) * kD + kcol]);
                        af[q] = ka * s.dG[ta];
                        af[4u + q] = kb * s.dG[tb];
                    }
                    const Frag2f akt = split(af);
                    S[ki * 2u + 0u] = wmma(akt.h, b0h, S[ki * 2u + 0u]);
                    S[ki * 2u + 0u] = wmma(akt.h, b0l, S[ki * 2u + 0u]);
                    S[ki * 2u + 0u] = wmma(akt.l, b0h, S[ki * 2u + 0u]);
                    S[ki * 2u + 1u] = wmma(akt.h, b1h, S[ki * 2u + 1u]);
                    S[ki * 2u + 1u] = wmma(akt.h, b1l, S[ki * 2u + 1u]);
                    S[ki * 2u + 1u] = wmma(akt.l, b1h, S[ki * 2u + 1u]);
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
                    S[ki * 2u + 0u] = wmma(akt, b0h, S[ki * 2u + 0u]);
                    S[ki * 2u + 1u] = wmma(akt, b1h, S[ki * 2u + 1u]);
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

extern "C" __global__ __launch_bounds__(128)
void shelf_gdn_prefill_prep(const GdnRecurrenceArgs a, const Ws wsa) {
    gdn_prefill_prep_impl<false>(a, wsa);
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gdn_prefill_prep_hp(const GdnRecurrenceArgs a, const Ws wsa) {
    gdn_prefill_prep_impl<true>(a, wsa);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_prefill_scan(const GdnRecurrenceArgs a, const Ws wsa) {
    gdn_prefill_scan_impl<false>(a, wsa);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_prefill_scan_hp(const GdnRecurrenceArgs a, const Ws wsa) {
    gdn_prefill_scan_impl<true>(a, wsa);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_prefill_fallback(const GdnRecurrenceArgs a, const Ws wsa) {
    const uint32_t* nf_any = reinterpret_cast<const uint32_t*>(wsa.base);
    if (__builtin_expect(*nf_any == 0u, 1)) return;
    const uint32_t start1 = nf_any[1u + blockIdx.x];
    if (start1 == 0u) return;
    const uint32_t fail_local0 = start1 - 1u;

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
    static const bool enabled = [] {
        const char* e = std::getenv("SHELF_GDN_PREFILL_CHUNKED");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    static const uint32_t min_rows = [] {
        const char* e = std::getenv("SHELF_GDN_PREFILL_CHUNKED_MIN_ROWS");
        return e != nullptr && e[0] != '\0' ? static_cast<uint32_t>(std::atoi(e)) : 2u;
    }();
    if (!enabled || a.max_request_rows < min_rows || a.max_request_rows == 0u ||
        a.max_request_rows > UINT32_MAX - p::kWsRows)
        return hipSuccess;
    if (a.head_k != p::kD || a.head_v == 0u || a.head_v % p::kSV != 0u) return hipSuccess;
    if (a.key_heads == 0u || a.num_v_heads % a.key_heads != 0u || a.num_requests == 0u ||
        a.num_v_heads / a.key_heads > p::kMaxRepeat)
        return hipSuccess;
    if (((reinterpret_cast<uintptr_t>(a.q) | reinterpret_cast<uintptr_t>(a.k)) & 15u) != 0u ||
        (a.q_row_stride & 3u) != 0u || (a.k_row_stride & 3u) != 0u)
        return hipSuccess;
    const uint32_t per_req = (p::kWsRows / a.num_requests) & ~(p::kC - 1u);
    const uint32_t need = (a.max_request_rows + p::kC - 1u) & ~(p::kC - 1u);
    const uint32_t seg_rows = need < per_req ? need : per_req;
    if (seg_rows < p::kC) return hipSuccess;

    const bool hi_prec = a.max_request_rows <= p::kHiPrecMaxRows;
    const size_t ws_rows = static_cast<size_t>(a.num_requests) * seg_rows;
    const size_t scan_blocks =
        static_cast<size_t>(a.num_requests) * a.num_v_heads * (a.head_v / p::kSV);
    const size_t bytes = hi_prec
        ? p::ws_bytes<true>(a.num_v_heads, a.key_heads, ws_rows, scan_blocks)
        : p::ws_bytes<false>(a.num_v_heads, a.key_heads, ws_rows, scan_blocks);

    p::Ws ws;
    const bool borrowed = scratch != nullptr && scratch_bytes >= bytes &&
        (reinterpret_cast<uintptr_t>(scratch) & 15u) == 0u;
    if (!borrowed) {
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
    ws.base = static_cast<uint8_t*>(scratch);
    ws.seg_rows = seg_rows;
    ws.ws_rows = static_cast<uint32_t>(ws_rows);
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
