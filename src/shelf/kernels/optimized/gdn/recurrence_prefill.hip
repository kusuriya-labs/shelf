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

size_t __host__ __device__ __forceinline__ align256(size_t x) {
    return (x + 255u) & ~static_cast<size_t>(255u);
}

struct Ws {
    uint8_t* base = nullptr;
    uint32_t seg = 0;
    uint32_t seg_rows = 0;
};

struct WsView {
    _Float16* t16;
    _Float16* t16l;
    _Float16* sc16;
    float* g;
    float* beta;
    _Float16* k16;
    _Float16* q16;
};

__host__ __device__ __forceinline__ size_t ws_bytes_t(size_t nvh) { return align256(kWsRows * nvh * kC * 2u); }
__host__ __device__ __forceinline__ size_t ws_bytes_g(size_t nvh) { return align256(kWsRows * nvh * 4u); }
__host__ __device__ __forceinline__ size_t ws_bytes_k(size_t kh) { return align256(kWsRows * kh * kD * 2u); }
__host__ __device__ __forceinline__ size_t ws_bytes(size_t nvh, size_t kh) {
    return 3u * ws_bytes_t(nvh) + 2u * ws_bytes_g(nvh) + 2u * ws_bytes_k(kh);
}

__device__ __forceinline__ WsView ws_view(uint8_t* b, size_t nvh, size_t kh) {
    const size_t bt = ws_bytes_t(nvh), bg = ws_bytes_g(nvh), bk = ws_bytes_k(kh);
    WsView v;
    v.t16 = reinterpret_cast<_Float16*>(b);
    v.t16l = reinterpret_cast<_Float16*>(b + bt);
    v.sc16 = reinterpret_cast<_Float16*>(b + 2u * bt);
    v.g = reinterpret_cast<float*>(b + 3u * bt);
    v.beta = reinterpret_cast<float*>(b + 3u * bt + bg);
    v.k16 = reinterpret_cast<_Float16*>(b + 3u * bt + 2u * bg);
    v.q16 = reinterpret_cast<_Float16*>(b + 3u * bt + 2u * bg + bk);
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

__device__ __forceinline__ Frag2f row_frag(const float* row, uint32_t hi) {
    const float4 x = *reinterpret_cast<const float4*>(row + 4u * hi);
    const float4 y = *reinterpret_cast<const float4*>(row + 8u + 4u * hi);
    const float v[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
    return split(v);
}

__device__ __forceinline__ Frag2f col_frag(const float* col, uint32_t pitch, uint32_t hi) {
    float v[8];
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        v[q] = col[(4u * hi + q) * pitch];
        v[4u + q] = col[(8u + 4u * hi + q) * pitch];
    }
    return split(v);
}

__device__ __forceinline__ f8 wmma3(const Frag2f& a, const Frag2f& b, f8 c) {
    c = wmma(a.h, b.h, c);
    c = wmma(a.h, b.l, c);
    return wmma(a.l, b.h, c);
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

struct alignas(16) PrepLds {
    union {
        struct {
            _Float16 k[kC][kKP];
            _Float16 q[kC][kKP];
        } in;
        struct {
            float L[kC][kLP];
            _Float16 sc[kC][kCP];
        } mid;
    };
    float G[kC];
    float B[kC];
    float tot;
};

extern "C" __global__ __launch_bounds__(128)
void shelf_gdn_prefill_prep(const GdnRecurrenceArgs a, const Ws wsa) {
    const uint32_t cps = wsa.seg_rows / kC;
    const uint32_t r = blockIdx.x / cps;
    const uint32_t c = blockIdx.x % cps;
    const uint32_t kh = blockIdx.y;
    uint32_t row_begin = 0u, row_count = 0u, slot = 0u;
    if (!request_rows(a, r, row_begin, row_count, slot)) return;
    const uint32_t local0 = wsa.seg * wsa.seg_rows + c * kC;
    if (local0 >= row_count) return;
    const uint32_t nval = row_count - local0 < kC ? row_count - local0 : kC;
    const uint32_t abs0 = row_begin + local0;
    const uint32_t ws0 = r * wsa.seg_rows + c * kC;
    const uint32_t KH = a.key_heads;
    const uint32_t nvh = a.num_v_heads;
    const WsView ws = ws_view(wsa.base, nvh, KH);
    const uint32_t repeat = nvh / KH;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u, w = tid >> 5u, lo = lane & 15u, hi = lane >> 4u;

    __shared__ PrepLds s;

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
        const h4 kh4{static_cast<_Float16>(kv.x), static_cast<_Float16>(kv.y),
                     static_cast<_Float16>(kv.z), static_cast<_Float16>(kv.w)};
        const h4 qh4{static_cast<_Float16>(qv.x), static_cast<_Float16>(qv.y),
                     static_cast<_Float16>(qv.z), static_cast<_Float16>(qv.w)};
        *reinterpret_cast<h4*>(&s.in.k[row][c4]) = kh4;
        *reinterpret_cast<h4*>(&s.in.q[row][c4]) = qh4;
        const size_t go = (static_cast<size_t>(ws0 + row) * KH + kh) * kD + c4;
        *reinterpret_cast<h4*>(ws.k16 + go) = kh4;
        *reinterpret_cast<h4*>(ws.q16 + go) = qh4;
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
        for (uint32_t kk = 0u; kk < kD / 16u; ++kk)
            cacc = wmma(frag(xa, kk, hi), frag(xb, kk, hi), cacc);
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
        for (uint32_t x = tid; x < kC * kCP / 8u; x += 128u)
            reinterpret_cast<h8*>(&s.mid.sc[0][0])[x] = h8{};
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
            f8 mj = {};
            if (J < I) {
                #pragma unroll 1
                for (uint32_t K = J; K < I; ++K)
                    mj = wmma3(row_frag(&s.mid.L[I * 16u + lo][K * 16u], hi),
                               col_frag(&s.mid.L[K * 16u][J * 16u + lo], kLP, hi), mj);
            }
            detail::lds_barrier();
            if (J < I) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) s.mid.L[I * 16u + 8u * hi + e][J * 16u + lo] = mj[e];
                wave_lds_sync();
                const Frag2f bm = col_frag(&s.mid.L[I * 16u][J * 16u + lo], kLP, hi);
                wave_lds_sync();
                const f8 t = wmma3(row_frag(&s.mid.L[I * 16u + lo][I * 16u], hi), bm, f8{});
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) s.mid.L[I * 16u + 8u * hi + e][J * 16u + lo] = -t[e];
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
            *reinterpret_cast<h8*>(ws.sc16 + go) = *reinterpret_cast<const h8*>(&s.mid.sc[row][c8]);
        }
        detail::lds_barrier();
    }
}

struct alignas(16) ScanLds {
    _Float16 k[kC][kKP];
    union {
        _Float16 st[kSV][kKP];
        struct {
            _Float16 zh[kSV][kCP];
            _Float16 zl[kSV][kCP];
        } zd;
    };
    float eG[kC];
    float B[kC];
    float dG[kC];
    float eg;
};

struct ScanPrefetch {
    h8 k[4];
    bf16_t v[2][8];
    float G, B, gl;
};

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_prefill_scan(const GdnRecurrenceArgs a, const Ws wsa) {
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
    if (local_begin >= row_count) return;
    const uint32_t local_end =
        row_count - local_begin < wsa.seg_rows ? row_count : local_begin + wsa.seg_rows;
    const WsView ws = ws_view(wsa.base, nvh, KH);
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

    __shared__ ScanLds s;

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
        h8 aq[kD / 16u];
        #pragma unroll
        for (uint32_t kk = 0u; kk < kD / 16u; ++kk) aq[kk] = frag(qrow, kk, hi);
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 256u;
            *reinterpret_cast<h8*>(&s.k[idx >> 4u][(idx & 15u) * 8u]) = pf.k[it];
        }
        if (tid < kC) {
            s.eG[tid] = __expf(pf.G);
            s.dG[tid] = __expf(pf.gl - pf.G);
            s.B[tid] = pf.B;
            if (tid == 0u) s.eg = __expf(pf.gl);
        }
        #pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki)
            #pragma unroll
            for (uint32_t vj = 0u; vj < 2u; ++vj)
                *reinterpret_cast<h8*>(&s.st[(nt0 + vj) * 16u + lo][(kt0 + ki) * 16u + 8u * hi]) =
                    to_h8(S[ki * 2u + vj]);
        bf16_t vraw[2][8];
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) vraw[j][e] = pf.v[j][e];
        detail::lds_barrier();

        f8 U[2] = {}, O[2] = {};
        #pragma unroll
        for (uint32_t kk = 0u; kk < kD / 16u; ++kk) {
            const h8 ak = frag(&s.k[16u * mt + lo][0], kk, hi);
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const h8 bs = frag(&s.st[(nt0 + j) * 16u + lo][0], kk, hi);
                U[j] = wmma(ak, bs, U[j]);
                O[j] = wmma(aq[kk], bs, O[j]);
            }
        }
        if (local0 + kC < local_end) load(pf, local0 + kC);
        const size_t toff = (static_cast<size_t>(trow) * nvh + vh) * kC;
        h8 ath[kC / 16u], atl[kC / 16u], asc[kC / 16u];
        #pragma unroll
        for (uint32_t kk = 0u; kk < kC / 16u; ++kk) {
            ath[kk] = frag(ws.t16 + toff, kk, hi);
            atl[kk] = frag(ws.t16l + toff, kk, hi);
            asc[kk] = frag(ws.sc16 + toff, kk, hi);
        }
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            f8 z;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = 16u * mt + 8u * hi + e;
                const float vv = t < nval ? bf2f(&vraw[j][e]) : 0.0f;
                z[e] = s.B[t] * (vv - s.eG[t] * U[j][e]);
                O[j][e] *= s.eG[t];
            }
            float zf[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) zf[e] = z[e];
            const Frag2f zs = split(zf);
            *reinterpret_cast<h8*>(&s.zd.zh[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = zs.h;
            *reinterpret_cast<h8*>(&s.zd.zl[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = zs.l;
        }
        detail::lds_barrier();

        f8 D[2] = {};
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
        detail::lds_barrier();
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            *reinterpret_cast<h8*>(&s.zd.zh[(nt0 + j) * 16u + lo][16u * mt + 8u * hi]) = to_h8(D[j]);
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            #pragma unroll
            for (uint32_t kk = 0u; kk < kC / 16u; ++kk)
                O[j] = wmma(asc[kk], frag(&s.zd.zh[(nt0 + j) * 16u + lo][0], kk, hi), O[j]);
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
            const h8 b0 = frag(&s.zd.zh[nt0 * 16u + lo][0], kk, hi);
            const h8 b1 = frag(&s.zd.zh[(nt0 + 1u) * 16u + lo][0], kk, hi);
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
        return e != nullptr && e[0] != '\0' ? static_cast<uint32_t>(std::atoi(e)) : 64u;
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

    const size_t bytes = p::ws_bytes(a.num_v_heads, a.key_heads);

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

    const uint32_t nseg = (a.max_request_rows + seg_rows - 1u) / seg_rows;
    const dim3 prep_grid(a.num_requests * (seg_rows / p::kC), a.key_heads);
    const dim3 scan_grid(a.num_requests * a.num_v_heads * (a.head_v / p::kSV));
    launched = true;
    hipError_t err = hipSuccess;
    for (uint32_t seg = 0u; seg < nseg && err == hipSuccess; ++seg) {
        ws.seg = seg;
        p::shelf_gdn_prefill_prep<<<prep_grid, 128u, 0, stream>>>(a, ws);
        err = hipGetLastError();
        if (err != hipSuccess) break;
        p::shelf_gdn_prefill_scan<<<scan_grid, 256u, 0, stream>>>(a, ws);
        err = hipGetLastError();
    }
    if (!borrowed) {
        const hipError_t freed = hipFreeAsync(scratch, stream);
        if (err == hipSuccess) err = freed;
    }
    return err;
}

}
