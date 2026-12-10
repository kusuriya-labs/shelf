#include <shelf/kernels/optimized/gdn/recurrence.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstdlib>

namespace shelf::kernel {

namespace {

__device__ __forceinline__ float bf16f(const bf16_t* p) {
    return __bfloat162float(*reinterpret_cast<const __hip_bfloat16*>(p));
}

__device__ __forceinline__ bool gdn_request_selected(
    const GdnRecurrenceArgs& a, const ::shelf::runtime::DeviceRequestDescriptor& req) {
    if (a.execution_class_filter == 1u)
        return req.execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY;
    if (a.execution_class_filter == 2u)
        return req.execution_class != ::shelf::runtime::ExecutionClass::SPEC_VERIFY;
    return true;
}

__device__ __forceinline__ float ld_state(const ::shelf::state::GdnStateScalar* p) {
    return *p;
}

__device__ __forceinline__ void st_state(::shelf::state::GdnStateScalar* p, float v) {
    *p = v;
}

__device__ __forceinline__ float gdn_softplus_exact(float x) {
    return __logf(1.0f + __expf(x));
}

__global__ void gdn_recurrence_f32_impl(const GdnRecurrenceArgs a) {
    const uint32_t head_k = a.head_k;
    const uint32_t head_v = a.head_v;
    const uint32_t v_tiles = (head_v + 31u) >> 5;

    const uint32_t task = blockIdx.x;
    const uint32_t tile = task % v_tiles;
    const uint32_t tmp = task / v_tiles;
    const uint32_t v_head = tmp % a.num_v_heads;
    const uint32_t request_index = tmp / a.num_v_heads;

    const uint32_t lane = threadIdx.x;
    const uint32_t vcol = tile * 32u + lane;
    const bool vcol_valid = vcol < head_v;

    if (request_index >= a.num_requests) return;
    const ::shelf::runtime::DeviceRequestDescriptor req = a.requests[request_index];
    if (!gdn_request_selected(a, req)) return;
    const uint32_t slot = req.request_handle.slot;
    if (slot >= a.max_sequences) return;
    const uint32_t row_begin = req.row_begin;
    const uint32_t row_count = req.row_count;

    const uint32_t repeat = a.num_v_heads / a.key_heads;
    const uint32_t qk_head = v_head / repeat;

    ::shelf::state::GdnStateScalar* state_head = a.recurrent_state
        + static_cast<uint64_t>(slot) * a.recurrent_slot_stride
        + static_cast<uint64_t>(a.state_index) * a.recurrent_layer_stride
        + static_cast<uint64_t>(v_head) * head_k * head_v;
    ::shelf::state::GdnStateScalar* state_col = state_head + vcol;

    const float dt_bias = bf16f(a.dt_bias + v_head);
    const float neg_exp_a_log = -__expf(bf16f(a.a_log + v_head));

    const float* k_head = a.k + static_cast<size_t>(qk_head) * head_k;
    const float* q_head = a.q + static_cast<size_t>(qk_head) * head_k;

    for (uint32_t t = 0u; t < row_count; ++t) {
        const uint32_t row = row_begin + t;
        if (row >= a.actual_rows) continue;

        const float b_val = bf16f(a.b + static_cast<size_t>(row) * a.b_row_stride + v_head);
        const float a_val = bf16f(a.a + static_cast<size_t>(row) * a.a_row_stride + v_head);
        const float beta = 1.0f / (1.0f + __expf(-b_val));
        const float dt = a_val + dt_bias;
        const float g = neg_exp_a_log * gdn_softplus_exact(dt);
        const float d_t = __expf(g);

        const float* k_row = k_head + static_cast<size_t>(row) * a.k_row_stride;
        const float* q_row = q_head + static_cast<size_t>(row) * a.q_row_stride;

        const float v_val = vcol_valid
            ? bf16f(a.v + static_cast<size_t>(row) * a.v_row_stride + static_cast<size_t>(v_head) * head_v + vcol)
            : 0.0f;

        if (!vcol_valid) continue;

        float kv_mem = 0.0f;
        for (uint32_t kk = 0u; kk < head_k; ++kk) {
            const float s = ld_state(state_col + static_cast<uint64_t>(kk) * head_v);
            kv_mem += s * d_t * k_row[kk];
        }

        const float delta = (v_val - kv_mem) * beta;

        for (uint32_t kk = 0u; kk < head_k; ++kk) {
            ::shelf::state::GdnStateScalar* sc = state_col + static_cast<uint64_t>(kk) * head_v;
            st_state(sc, ld_state(sc) * d_t + k_row[kk] * delta);
        }

        float acc = 0.0f;
        for (uint32_t kk = 0u; kk < head_k; ++kk) {
            acc += ld_state(state_col + static_cast<uint64_t>(kk) * head_v) * q_row[kk];
        }

        a.output[static_cast<size_t>(row) * a.output_row_stride + static_cast<size_t>(v_head) * head_v + vcol] = acc;
    }
}

}  // namespace

hipError_t launch_gdn_recurrence_f32(
    const GdnRecurrenceArgs& args, hipStream_t stream) {
    if (args.head_k == 0u || args.head_k > 128u) return hipErrorInvalidValue;
    if (args.head_v == 0u) return hipErrorInvalidValue;
    if (args.key_heads == 0u || args.num_v_heads == 0u) return hipErrorInvalidValue;
    if (args.num_v_heads % args.key_heads != 0u) return hipErrorInvalidValue;
    if (args.num_requests == 0u || args.actual_rows == 0u) return hipErrorInvalidValue;
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr || args.a == nullptr || args.b == nullptr)
        return hipErrorInvalidValue;
    if (args.dt_bias == nullptr || args.a_log == nullptr) return hipErrorInvalidValue;
    if (args.recurrent_state == nullptr || args.output == nullptr) return hipErrorInvalidValue;
    if (args.requests == nullptr || args.max_sequences == 0u) return hipErrorInvalidValue;
    const uint32_t v_tiles = (args.head_v + 31u) >> 5;
    const uint64_t grid_x = static_cast<uint64_t>(args.num_requests) * args.num_v_heads * v_tiles;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const GdnRecurrenceArgs a = args;
    gdn_recurrence_f32_impl<<<dim3(static_cast<uint32_t>(grid_x)), 32, 0, stream>>>(a);
    return hipGetLastError();
}

namespace gdngfx12 {

using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

constexpr uint32_t kWt = 32u;
constexpr uint32_t kWv = 64u;
constexpr uint32_t kWk = 128u;
constexpr uint32_t kWthreads = 256u;
static_assert(kWthreads == kGdnRecurrenceWmmaThreads);
static_assert(kWv == kGdnRecurrenceWmmaVGroup);
constexpr uint32_t kSp = 68u;
constexpr uint32_t kWp = 68u;
constexpr uint32_t kAp = 34u;

__device__ __forceinline__ float wbf2f(const bf16_t* p) {
    return __bfloat162float(*reinterpret_cast<const __hip_bfloat16*>(p));
}

struct Frag2 {
    f16x8_t h;
    f16x8_t l;
};

__device__ __forceinline__ f32x8_t gdn_wmma(f16x8_t a, f16x8_t b, f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

template <bool kLossy = false>
__device__ __forceinline__ Frag2 gdn_decomp8(const float* x) {
    Frag2 f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const _Float16 h0 = static_cast<_Float16>(x[q]);
        f.h[q] = h0;
        if constexpr (kLossy) {
            f.l[q] = static_cast<_Float16>(0.0f);
        } else {
            f.l[q] = static_cast<_Float16>(x[q] - static_cast<float>(h0));
        }
    }
    return f;
}

__device__ __forceinline__ Frag2 gdn_decomp8_zero() {
    Frag2 f;
    f.h = {};
    f.l = {};
    return f;
}

template <bool kLossy = false>
__device__ __forceinline__ f32x8_t gdn_wmma2(f32x8_t acc, const Frag2& a, const Frag2& b) {
    acc = gdn_wmma(a.h, b.h, acc);
    if constexpr (!kLossy) {
        acc = gdn_wmma(a.h, b.l, acc);
        acc = gdn_wmma(a.l, b.h, acc);
        acc = gdn_wmma(a.l, b.l, acc);
    }
    return acc;
}

struct ChunkSmem {
    float A[kWt][kAp];
    float L[kWt][kAp];
    float W[kWt][kWp];
};

template <bool kStage = false>
struct LdsSmem {
    union {
        ChunkSmem mid;
        float S[kStage ? 64u : kWk][kSp];
    };
    float G[kWt];
    float raw_g[kWt];
    uint32_t ancestors[kWt];
    uint32_t chain;
    float de[kWt];
    float bt[kWt];
    float oe[kWt];
    float eg;
};

}  // namespace gdngfx12

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static_assert(sizeof(GdnRecurrenceArgs) == 296u);

using GdnConstArgsPtr = const GdnRecurrenceArgs __attribute__((address_space(4)))*;

__device__ __forceinline__ GdnConstArgsPtr gdn_phase_args_ptr() {
    auto raw = __builtin_amdgcn_kernarg_segment_ptr();
    GdnConstArgsPtr p = reinterpret_cast<GdnConstArgsPtr>(
        (__attribute__((address_space(4))) const char*)raw);
    asm("" : "+s"(p));
    return p;
}

template <bool kLossy, bool kSerialRows = false, bool kSingleRow = false, bool kChunkVerify = false, bool kTree = false, bool kStage = false>
__device__ __forceinline__ void gdn_recurrence_wmma_body(
    const GdnRecurrenceArgs a) {
    namespace g = gdngfx12;
    using g::f32x8_t;
    using g::Frag2;

    const uint32_t hd = a.head_k;
    const uint32_t hv = a.head_v;
    const uint32_t vgroups = hv / g::kWv;
    const uint32_t vg = blockIdx.x % vgroups;
    const uint32_t v_head = (blockIdx.x / vgroups) % a.num_v_heads;
    const uint32_t request_index = blockIdx.x / (vgroups * a.num_v_heads);
    if (request_index >= a.num_requests) return;
    const ::shelf::runtime::DeviceRequestDescriptor req = a.requests[request_index];
    if (!gdn_request_selected(a, req)) return;
    const uint32_t slot = req.request_handle.slot;
    if (slot >= a.max_sequences) return;
    const uint32_t row_begin = req.row_begin;
    uint32_t row_count = req.row_count;
    if (row_begin >= a.actual_rows) return;
    if (row_begin + row_count > a.actual_rows) row_count = a.actual_rows - row_begin;
    if (row_count == 0u) return;
    if constexpr (kSerialRows || kChunkVerify) {
        if (row_count > kGdnRecurrenceVerifyBatchRows) row_count = kGdnRecurrenceVerifyBatchRows;
    }
    const uint32_t repeat = a.num_v_heads / a.key_heads;
    const uint32_t qk_head = v_head / repeat;
    const uint32_t v0 = vg * g::kWv;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;
    const uint32_t kh = lane >> 4u;

    const float* __restrict__ qp_g = a.q + qk_head * hd;
    const float* __restrict__ kp_g = a.k + qk_head * hd;

    const float dt_bias = g::wbf2f(a.dt_bias + v_head);
    const float neg_exp_a_log = -__expf(g::wbf2f(a.a_log + v_head));

    __shared__ g::LdsSmem<kStage> s;

    float* Sst = &s.S[0][0];
    const uint32_t spitch = g::kSp;

    const uint32_t mt = warp & 1u;
    const uint32_t nt = warp >> 1u;
    const uint32_t kt0 = (warp >> 1u) * 2u;
    const uint32_t vt0 = (warp & 1u) * 2u;

    f32x8_t Sacc[4];
    {
        const ::shelf::state::GdnStateScalar* init_head = a.recurrent_state
            + static_cast<uint64_t>(slot) * a.recurrent_slot_stride
            + static_cast<uint64_t>(a.state_index) * a.recurrent_layer_stride
            + static_cast<uint64_t>(v_head) * hd * hv;
        #pragma unroll
        for (uint32_t ki = 0; ki < 2u; ++ki)
            #pragma unroll
            for (uint32_t vj = 0; vj < 2u; ++vj) {
                const uint32_t m0 = (kt0 + ki) * 16u + 8u * hi;
                const uint32_t n0 = (vt0 + vj) * 16u + lo;
                const ::shelf::state::GdnStateScalar* sp = init_head + static_cast<size_t>(m0) * hv + v0 + n0;
                #pragma unroll
                for (uint32_t e = 0; e < 8u; ++e) Sacc[ki * 2u + vj][e] = ld_state(sp + static_cast<size_t>(e) * hv);
            }
    }
    if constexpr (!kStage) {
        #pragma unroll
        for (uint32_t ki = 0; ki < 2u; ++ki)
            #pragma unroll
            for (uint32_t vj = 0; vj < 2u; ++vj) {
                const uint32_t kt = kt0 + ki, vt = vt0 + vj;
                #pragma unroll
                for (uint32_t e = 0; e < 8u; ++e)
                    Sst[static_cast<size_t>(kt * 16u + 8u * hi + e) * spitch + vt * 16u + lo] =
                        Sacc[ki * 2u + vj][e];
            }
        detail::lds_barrier();
    }

    const uint32_t nchunks = kSerialRows
        ? row_count
        : (row_count + g::kWt - 1u) / g::kWt;
    for (uint32_t ci = 0u; ci < nchunks; ++ci) {
        const uint32_t c0 = kSerialRows ? (row_begin + ci) : (row_begin + ci * g::kWt);
        uint32_t nval = kSerialRows ? 1u : (row_count - ci * g::kWt);
        if (nval > g::kWt) nval = g::kWt;

        if constexpr (kSerialRows) {
            const auto& ka = *gdn_phase_args_ptr();
            if (ka.row_parent != nullptr && ci > 0u) {
                const int32_t parent = ka.row_parent[c0];
                if (parent != static_cast<int32_t>(c0) - 1) {
                    const ::shelf::state::GdnStateScalar* src =
                        (parent >= 0 && ka.recurrent_history != nullptr &&
                         static_cast<uint32_t>(parent) < ka.capture_rows)
                            ? (ka.recurrent_history +
                               static_cast<uint64_t>(parent) * ka.recurrent_history_row_stride +
                               static_cast<uint64_t>(ka.state_index) * ka.recurrent_layer_stride +
                               static_cast<uint64_t>(v_head) * hd * hv)
                            : (ka.recurrent_state +
                               static_cast<uint64_t>(ka.requests[request_index].request_handle.slot) *
                                   ka.recurrent_slot_stride +
                               static_cast<uint64_t>(ka.state_index) * ka.recurrent_layer_stride +
                               static_cast<uint64_t>(v_head) * hd * hv);
                    #pragma unroll
                    for (uint32_t ki = 0; ki < 2u; ++ki)
                        #pragma unroll
                        for (uint32_t vj = 0; vj < 2u; ++vj) {
                            const uint32_t m0 = (kt0 + ki) * 16u + 8u * hi;
                            const uint32_t n0 = (vt0 + vj) * 16u + lo;
                            const ::shelf::state::GdnStateScalar* sp = src + static_cast<size_t>(m0) * hv + v0 + n0;
                            #pragma unroll
                            for (uint32_t e = 0; e < 8u; ++e)
                                Sacc[ki * 2u + vj][e] =
                                    ld_state(sp + static_cast<size_t>(e) * hv);
                        }
                    if constexpr (!kStage) {
                        #pragma unroll
                        for (uint32_t ki = 0; ki < 2u; ++ki)
                            #pragma unroll
                            for (uint32_t vj = 0; vj < 2u; ++vj) {
                                const uint32_t kt = kt0 + ki, vt = vt0 + vj;
                                #pragma unroll
                                for (uint32_t e = 0; e < 8u; ++e)
                                    Sst[static_cast<size_t>(kt * 16u + 8u * hi + e) * spitch +
                                        vt * 16u + lo] = Sacc[ki * 2u + vj][e];
                            }
                    }
                }
            }
        }

        if constexpr (kStage) {
            if (warp < 4u) {
                #pragma unroll
                for (uint32_t ki = 0; ki < 2u; ++ki)
                    #pragma unroll
                    for (uint32_t vj = 0; vj < 2u; ++vj) {
                        const uint32_t kt = kt0 + ki, vt = vt0 + vj;
                        #pragma unroll
                        for (uint32_t e = 0; e < 8u; ++e)
                            Sst[static_cast<size_t>(kt * 16u + 8u * hi + e) * spitch +
                                vt * 16u + lo] = Sacc[ki * 2u + vj][e];
                    }
            }
            detail::lds_barrier();
        }

        if (tid < g::kWt) {
            const bool ok = tid < nval;
            const float av = ok ? g::wbf2f(a.a + static_cast<size_t>(c0 + tid) * a.a_row_stride + v_head) : 0.0f;
            const float bv = ok ? g::wbf2f(a.b + static_cast<size_t>(c0 + tid) * a.b_row_stride + v_head) : 0.0f;
            s.bt[tid] = ok ? 1.0f / (1.0f + __expf(-bv)) : 0.0f;
            s.oe[tid] = ok ? neg_exp_a_log * __logf(1.0f + __expf(av + dt_bias)) : 0.0f;
            if constexpr (kTree) s.raw_g[tid] = s.oe[tid];
        }
        detail::lds_barrier();
        if (tid < 32u) {
            float val = s.oe[tid];
            #pragma unroll
            for (uint32_t d = 1u; d < 32u; d <<= 1u) {
                const float up = __shfl_up(val, d);
                if (tid >= d) val += up;
            }
            if constexpr (kTree) {
                const bool chain = __all(tid >= nval || a.row_parent[c0 + tid] ==
                    (tid == 0u ? -1 : static_cast<int32_t>(c0 + tid - 1u)));
                if (tid == 0u) s.chain = chain ? 1u : 0u;
                uint32_t mask = 0u;
                int32_t node = tid < nval ? static_cast<int32_t>(c0 + tid) : -1;
                float path = 0.0f;
                while (node >= static_cast<int32_t>(c0) && node < static_cast<int32_t>(c0 + nval)) {
                    const uint32_t local = static_cast<uint32_t>(node) - c0;
                    mask |= 1u << local;
                    path += s.raw_g[local];
                    node = a.row_parent[node];
                }
                s.ancestors[tid] = mask;
                s.G[tid] = chain ? val : path;
            } else {
                s.G[tid] = val;
            }
        }
        detail::lds_barrier();
        if (tid < g::kWt) {
            const float gl = s.G[g::kWt - 1u];
            s.oe[tid] = __expf(s.G[tid]);
            s.de[tid] = __expf(gl - s.G[tid]);
        }
        if (tid == 0u) s.eg = __expf(s.G[g::kWt - 1u]);
        detail::lds_barrier();

        f32x8_t p_acc = {};
        f32x8_t pk_acc = {};
        f32x8_t uacc = {};
        f32x8_t oacc = {};
        {
            const uint32_t ti = mt * 16u + lo;
            const uint32_t tj = nt * 16u + lo;
            const bool iok = ti < nval;
            const bool jok = tj < nval;
            const bool ppk = warp < 4u;
            const float* __restrict__ kp = kp_g + static_cast<size_t>(c0 + ti) * a.k_row_stride;
            const float* __restrict__ qp = qp_g + static_cast<size_t>(c0 + ti) * a.q_row_stride;
            const float* __restrict__ kpj = kp_g + static_cast<size_t>(c0 + tj) * a.k_row_stride;
            #pragma unroll
            for (uint32_t kk = 0; kk < g::kWk / 16u; ++kk) {
                if constexpr (kStage) {
                    if (kk == 4u) {
                        detail::lds_barrier();
                        if (warp >= 4u) {
                            #pragma unroll
                            for (uint32_t ki = 0; ki < 2u; ++ki)
                                #pragma unroll
                                for (uint32_t vj = 0; vj < 2u; ++vj) {
                                    const uint32_t kt = kt0 + ki - 4u, vt = vt0 + vj;
                                    #pragma unroll
                                    for (uint32_t e = 0; e < 8u; ++e)
                                        Sst[static_cast<size_t>(kt * 16u + 8u * hi + e) * spitch +
                                            vt * 16u + lo] = Sacc[ki * 2u + vj][e];
                                }
                        }
                        detail::lds_barrier();
                    }
                }
                const uint32_t skk = kStage ? (kk & 3u) : kk;
                float stmp[8];
                #pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    stmp[q] = Sst[static_cast<size_t>(skk * 16u + kh * 4u + q) * spitch + nt * 16u + lo];
                    stmp[4u + q] = Sst[static_cast<size_t>(skk * 16u + 8u + kh * 4u + q) * spitch + nt * 16u + lo];
                }
                const Frag2 bs = g::gdn_decomp8<kLossy>(stmp);
                float ktmp[8], qtmp[8];
                #pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    ktmp[q] = iok ? kp[kk * 16u + kh * 4u + q] : 0.0f;
                    ktmp[4u + q] = iok ? kp[kk * 16u + 8u + kh * 4u + q] : 0.0f;
                    qtmp[q] = iok ? qp[kk * 16u + kh * 4u + q] : 0.0f;
                    qtmp[4u + q] = iok ? qp[kk * 16u + 8u + kh * 4u + q] : 0.0f;
                }
                const Frag2 ak = g::gdn_decomp8<kLossy>(ktmp);
                const Frag2 aq = g::gdn_decomp8<kLossy>(qtmp);
                uacc = g::gdn_wmma2<kLossy>(uacc, ak, bs);
                oacc = g::gdn_wmma2<kLossy>(oacc, aq, bs);
                if (ppk) {
                    float kjtmp[8];
                    #pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        kjtmp[q] = jok ? kpj[kk * 16u + kh * 4u + q] : 0.0f;
                        kjtmp[4u + q] = jok ? kpj[kk * 16u + 8u + kh * 4u + q] : 0.0f;
                    }
                    const Frag2 akj = g::gdn_decomp8<kLossy>(kjtmp);
                    p_acc = g::gdn_wmma2<kLossy>(p_acc, aq, akj);
                    if constexpr (!kSerialRows)
                        pk_acc = g::gdn_wmma2<kLossy>(pk_acc, ak, akj);
                }
            }
        }
        detail::lds_barrier();
        if (warp < 4u) {
            const uint32_t i0 = mt * 16u + 8u * hi;
            const uint32_t j0 = nt * 16u + lo;
            const float gj = s.G[j0];
            #pragma unroll
            for (uint32_t e = 0; e < 8u; ++e) {
                const uint32_t i = i0 + e;
                const float d = __expf(s.G[i] - gj);
                const bool ancestor = !kTree || ((s.ancestors[i] >> j0) & 1u) != 0u;
                s.mid.A[i][j0] = (ancestor && j0 <= i) ? (d * p_acc[e]) : 0.0f;
                if constexpr (!kSerialRows)
                    s.mid.L[i][j0] = (ancestor && j0 < i) ? (s.bt[i] * d * pk_acc[e]) : 0.0f;
            }
        }
        #pragma unroll
        for (uint32_t e = 0; e < 8u; ++e) {
            const uint32_t i = mt * 16u + 8u * hi + e;
            const uint32_t v = nt * 16u + lo;
            const float vv = (i < nval)
                ? g::wbf2f(a.v + static_cast<size_t>(c0 + i) * a.v_row_stride + static_cast<size_t>(v_head) * hv + v0 + v)
                : 0.0f;
            s.mid.W[i][v] = s.bt[i] * (vv - s.oe[i] * uacc[e]);
        }
        #pragma unroll
        for (uint32_t e = 0; e < 8u; ++e) oacc[e] *= s.oe[mt * 16u + 8u * hi + e];
        detail::lds_barrier();

        if constexpr (!kSerialRows) {
        if (tid < g::kWv) {
            float dlt[g::kWt];
            #pragma unroll
            for (uint32_t i = 0; i < g::kWt; ++i) {
                float acc = s.mid.W[i][tid];
                #pragma unroll
                for (uint32_t l = 0; l < g::kWt; ++l)
                    if (l < i) acc -= s.mid.L[i][l] * dlt[l];
                dlt[i] = acc;
                s.mid.W[i][tid] = acc;
            }
        }
        detail::lds_barrier();
        }

        #pragma unroll
        for (uint32_t jt = 0; jt < ((kSingleRow || kSerialRows) ? 1u : g::kWt / 16u); ++jt) {
            float atmp[8];
            #pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) {
                atmp[q] = s.mid.A[mt * 16u + lo][jt * 16u + kh * 4u + q];
                atmp[4u + q] = s.mid.A[mt * 16u + lo][jt * 16u + 8u + kh * 4u + q];
            }
            float dtmp[8];
            #pragma unroll
            for (uint32_t q = 0; q < 4u; ++q) {
                dtmp[q] = s.mid.W[jt * 16u + kh * 4u + q][nt * 16u + lo];
                dtmp[4u + q] = s.mid.W[jt * 16u + 8u + kh * 4u + q][nt * 16u + lo];
            }
            const Frag2 aab = g::gdn_decomp8<kLossy>(atmp);
            const Frag2 bvb = g::gdn_decomp8<kLossy>(dtmp);
            oacc = g::gdn_wmma2<kLossy>(oacc, aab, bvb);
        }
        #pragma unroll
        for (uint32_t e = 0; e < 8u; ++e) {
            const uint32_t i = mt * 16u + 8u * hi + e;
            if (i < nval)
                a.output[static_cast<size_t>(c0 + i) * a.output_row_stride
                         + static_cast<size_t>(v_head) * hv + v0 + nt * 16u + lo] = oacc[e];
        }

        const float egv = s.eg;
        #pragma unroll
        for (uint32_t t = 0; t < 4u; ++t)
            #pragma unroll
            for (uint32_t e = 0; e < 8u; ++e) Sacc[t][e] *= egv;
        #pragma unroll
        for (uint32_t tstep = 0; tstep < ((kSingleRow || kSerialRows) ? 1u : g::kWt / 16u); ++tstep) {
            Frag2 bv[2];
            #pragma unroll
            for (uint32_t vj = 0; vj < 2u; ++vj) {
                float dtmp[8];
                #pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    dtmp[q] = s.mid.W[tstep * 16u + kh * 4u + q][(vt0 + vj) * 16u + lo];
                    dtmp[4u + q] = s.mid.W[tstep * 16u + 8u + kh * 4u + q][(vt0 + vj) * 16u + lo];
                }
                bv[vj] = g::gdn_decomp8<kLossy>(dtmp);
            }
            #pragma unroll
            for (uint32_t ki = 0; ki < 2u; ++ki) {
                float ktmp[8];
                #pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    const uint32_t ta = tstep * 16u + kh * 4u + q;
                    const uint32_t tb = tstep * 16u + 8u + kh * 4u + q;
                    ktmp[q] = (ta < nval)
                        ? kp_g[static_cast<size_t>(c0 + ta) * a.k_row_stride
                              + (kt0 + ki) * 16u + lo] * s.de[ta]
                        : 0.0f;
                    ktmp[4u + q] = (tb < nval)
                        ? kp_g[static_cast<size_t>(c0 + tb) * a.k_row_stride
                              + (kt0 + ki) * 16u + lo] * s.de[tb]
                        : 0.0f;
                }
                const Frag2 akT = g::gdn_decomp8<kLossy>(ktmp);
                #pragma unroll
                for (uint32_t vj = 0; vj < 2u; ++vj)
                    Sacc[ki * 2u + vj] = g::gdn_wmma2<kLossy>(Sacc[ki * 2u + vj], akT, bv[vj]);
            }
        }
        if constexpr (kChunkVerify) {
            const uint64_t dbase = static_cast<uint64_t>(a.state_index) * a.compact_delta_layer_stride;
            const uint64_t kbase = static_cast<uint64_t>(a.state_index) * a.compact_k_layer_stride;
            const uint64_t abase = static_cast<uint64_t>(a.state_index) * a.compact_a_layer_stride;
            const uint64_t vdim = static_cast<uint64_t>(a.num_v_heads) * hv;
            const uint64_t kdim = static_cast<uint64_t>(a.num_v_heads) * hd;
            for (uint32_t i = 0; i < nval; ++i) {
                if (tid < g::kWv)
                    a.compact_delta[dbase + static_cast<uint64_t>(c0 + i) * vdim +
                                    static_cast<uint64_t>(v_head) * hv + v0 + tid] = s.mid.W[i][tid];
                if (tid == 0u && vg == 0u)
                    a.compact_a[abase + static_cast<uint64_t>(c0 + i) * a.num_v_heads + v_head] =
                        kTree && s.chain == 0u ? __expf(s.raw_g[i]) :
                        __expf(s.G[i] - (i == 0u ? 0.0f : s.G[i - 1u]));
                if (vg == 0u)
                    for (uint32_t col = tid; col < hd; col += g::kWthreads)
                        a.compact_k[kbase + static_cast<uint64_t>(c0 + i) * kdim +
                                    static_cast<uint64_t>(v_head) * hd + col] =
                            a.k[static_cast<uint64_t>(c0 + i) * a.k_row_stride + qk_head * hd + col];
            }
        }
        if constexpr (kSerialRows) {
            const auto& ka = *gdn_phase_args_ptr();
            if (ka.recurrent_history != nullptr && c0 < ka.capture_rows &&
                (ka.recurrent_capture_mask == nullptr || ka.recurrent_capture_mask[c0] != 0u) &&
                (ka.capture_verify_only == 0u ||
                 ka.requests[request_index].execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY)) {
                ::shelf::state::GdnStateScalar* hist_head = ka.recurrent_history
                    + static_cast<uint64_t>(c0) * ka.recurrent_history_row_stride
                    + static_cast<uint64_t>(ka.state_index) * ka.recurrent_layer_stride
                    + static_cast<uint64_t>(v_head) * hd * hv;
                #pragma unroll
                for (uint32_t ki = 0; ki < 2u; ++ki)
                    #pragma unroll
                    for (uint32_t vj = 0; vj < 2u; ++vj) {
                        const uint32_t m0 = (kt0 + ki) * 16u + 8u * hi;
                        const uint32_t n0 = (vt0 + vj) * 16u + lo;
                        ::shelf::state::GdnStateScalar* hp = hist_head + static_cast<size_t>(m0) * hv + v0 + n0;
                        #pragma unroll
                        for (uint32_t e = 0; e < 8u; ++e)
                            st_state(hp + static_cast<size_t>(e) * hv, Sacc[ki * 2u + vj][e]);
                    }
            }
            if (ka.compact_delta != nullptr) {
                const uint64_t dbase =
                    static_cast<uint64_t>(ka.state_index) * ka.compact_delta_layer_stride;
                const uint64_t vdim = static_cast<uint64_t>(ka.num_v_heads) * hv;
                if (tid < g::kWv) {
                    ka.compact_delta[dbase + static_cast<size_t>(c0) * vdim +
                                     static_cast<size_t>(v_head) * hv + v0 + tid] =
                        s.mid.W[0][tid];
                }
                if (tid == 0u && ka.compact_a != nullptr) {
                    ka.compact_a[static_cast<uint64_t>(ka.state_index) * ka.compact_a_layer_stride +
                                 static_cast<size_t>(c0) * ka.num_v_heads + v_head] = s.eg;
                }
            }
            if (ka.compact_k != nullptr) {
                const uint64_t ckbase =
                    static_cast<uint64_t>(ka.state_index) * ka.compact_k_layer_stride;
                const uint64_t cqkdim = static_cast<uint64_t>(ka.num_v_heads) * hd;
                const float de0 = s.de[0u];
                const float* ksrc = kp_g + static_cast<size_t>(c0) * ka.k_row_stride;
                float* kdst = ka.compact_k + ckbase + static_cast<size_t>(c0) * cqkdim +
                              static_cast<size_t>(v_head) * hd;
                for (uint32_t col = tid; col < hd; col += g::kWthreads) {
                    kdst[col] = ksrc[col] * de0;
                }
            }
        }
        detail::lds_barrier();
        if constexpr (!kStage) {
            #pragma unroll
            for (uint32_t ki = 0; ki < 2u; ++ki)
                #pragma unroll
                for (uint32_t vj = 0; vj < 2u; ++vj) {
                    const uint32_t kt = kt0 + ki, vt = vt0 + vj;
                    #pragma unroll
                    for (uint32_t e = 0; e < 8u; ++e)
                        Sst[static_cast<size_t>(kt * 16u + 8u * hi + e) * spitch + vt * 16u + lo] =
                            Sacc[ki * 2u + vj][e];
                }
            detail::lds_barrier();
        }
    }

    if constexpr (kSerialRows || kChunkVerify) {
        if (a.skip_state_store != 0u) return;
    }
    const uint32_t slot_store = a.requests[request_index].request_handle.slot;
    ::shelf::state::GdnStateScalar* const store_head = a.recurrent_state
        + static_cast<uint64_t>(slot_store) * a.recurrent_slot_stride
        + static_cast<uint64_t>(a.state_index) * a.recurrent_layer_stride
        + static_cast<uint64_t>(v_head) * hd * hv;
    #pragma unroll
    for (uint32_t ki = 0; ki < 2u; ++ki)
        #pragma unroll
        for (uint32_t vj = 0; vj < 2u; ++vj) {
            const uint32_t m0 = (kt0 + ki) * 16u + 8u * hi;
            const uint32_t n0 = (vt0 + vj) * 16u + lo;
            ::shelf::state::GdnStateScalar* sp = store_head + static_cast<size_t>(m0) * hv + v0 + n0;
            #pragma unroll
            for (uint32_t e = 0; e < 8u; ++e) st_state(sp + static_cast<size_t>(e) * hv, Sacc[ki * 2u + vj][e]);
        }
}

// Experimental one-row specialization; the existing kernels retain their original loops.
extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_recurrence_wmma_single_row_lossy(GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<true, false, true>(a);
}

extern "C" __global__ __launch_bounds__(256)
__attribute__((amdgpu_num_vgpr(256)))
void shelf_gdn_recurrence_wmma_lossy(GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<true>(a);
}

extern "C" __global__ __launch_bounds__(256)
__attribute__((amdgpu_num_vgpr(256)))
void shelf_gdn_recurrence_wmma_exact(GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<false>(a);
}
#pragma clang diagnostic pop

struct RowSmem {
    float S[gdngfx12::kWk][gdngfx12::kSp];
    float delta[gdngfx12::kWv];
    float a00;
    _Float16 kqfrag[2][gdngfx12::kWk / 16u][32][16];
};

template <bool kLossy>
__device__ __forceinline__ void gdn_recurrence_wmma_commit_body(GdnRecurrenceArgs a, const GdnCommitBatch& batch) {
    namespace g = gdngfx12;
    using g::f32x8_t;
    using g::Frag2;

    const uint32_t hd = a.head_k;
    const uint32_t hv = a.head_v;
    const uint32_t vgroups = hv / g::kWv;
    const uint32_t vg = blockIdx.x % vgroups;
    const uint32_t v_head = (blockIdx.x / vgroups) % a.num_v_heads;
    const uint32_t request_index = blockIdx.x / (vgroups * a.num_v_heads);
    if (request_index >= a.num_requests) return;
    const GdnCommitEntry entry = a.requests == nullptr
        ? batch.entries[request_index]
        : GdnCommitEntry{a.requests[request_index].request_handle.slot,
                         a.requests[request_index].row_begin, a.compact_rows};
    const uint32_t slot = entry.slot;
    if (slot >= a.max_sequences) return;
    if (a.compact_delta == nullptr || a.compact_k == nullptr || a.compact_a == nullptr)
        return;
    const uint32_t req_rows = entry.row_count;
    if (req_rows == 0u || (a.compact_row_indices == nullptr &&
        static_cast<uint64_t>(entry.row_begin) + req_rows > a.compact_row_capacity)) return;
    __shared__ uint32_t bad_index;
    if (a.compact_row_indices != nullptr) {
        if (threadIdx.x == 0u) {
            bad_index = 0u;
            for (uint32_t i = 0u; i < req_rows; ++i) {
                const int32_t idx = a.compact_row_indices[i];
                if (idx < 0 || static_cast<uint32_t>(idx) >= a.compact_row_capacity) {
                    bad_index = 1u;
                    break;
                }
            }
        }
        detail::lds_barrier();
        if (bad_index != 0u) return;
    }

    const uint32_t v0 = vg * g::kWv;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;
    const uint32_t kh = lane >> 4u;

    const uint64_t vdim = static_cast<uint64_t>(a.num_v_heads) * hv;
    const uint64_t qkdim = static_cast<uint64_t>(a.num_v_heads) * hd;

    const uint32_t kt0 = (warp >> 1u) * 2u;
    const uint32_t vt0 = (warp & 1u) * 2u;
    const uint32_t row_begin = entry.row_begin;

    for (uint32_t li = 0u; li < a.num_gdn_states; ++li) {
        ::shelf::state::GdnStateScalar* state_head = a.recurrent_state
            + static_cast<uint64_t>(slot) * a.recurrent_slot_stride
            + static_cast<uint64_t>(li) * a.recurrent_layer_stride
            + static_cast<uint64_t>(v_head) * hd * hv;
        const uint64_t dbase = static_cast<uint64_t>(li) * a.compact_delta_layer_stride;
        const uint64_t kbase = static_cast<uint64_t>(li) * a.compact_k_layer_stride;
        const uint64_t abase = static_cast<uint64_t>(li) * a.compact_a_layer_stride;

        f32x8_t Sacc[4];
        #pragma unroll
        for (uint32_t ki = 0; ki < 2u; ++ki)
            #pragma unroll
            for (uint32_t vj = 0; vj < 2u; ++vj) {
                const uint32_t m0 = (kt0 + ki) * 16u + 8u * hi;
                const uint32_t n0 = (vt0 + vj) * 16u + lo;
                const ::shelf::state::GdnStateScalar* sp = state_head + static_cast<size_t>(m0) * hv + v0 + n0;
                #pragma unroll
                for (uint32_t e = 0; e < 8u; ++e)
                    Sacc[ki * 2u + vj][e] = ld_state(sp + static_cast<size_t>(e) * hv);
            }

        for (uint32_t i = 0u; i < req_rows; ++i) {
            const uint32_t row = a.compact_row_indices != nullptr
                                     ? static_cast<uint32_t>(a.compact_row_indices[i])
                                     : (row_begin + i);
            const float egv =
                a.compact_a[abase + static_cast<size_t>(row) * a.num_v_heads +
                            static_cast<size_t>(v_head)];
            #pragma unroll
            for (uint32_t t = 0; t < 4u; ++t)
                #pragma unroll
                for (uint32_t e = 0; e < 8u; ++e) Sacc[t][e] *= egv;
            #pragma unroll
            for (uint32_t tstep = 0; tstep < g::kWt / 16u; ++tstep) {
                Frag2 bv[2];
                #pragma unroll
                for (uint32_t vj = 0; vj < 2u; ++vj) {
                    float dtmp[8] = {};
                    if (tstep == 0u && kh == 0u)
                        dtmp[0] = a.compact_delta[
                            dbase + static_cast<size_t>(row) * vdim +
                            static_cast<size_t>(v_head) * hv + v0 + (vt0 + vj) * 16u + lo];
                    bv[vj] = g::gdn_decomp8<kLossy>(dtmp);
                }
                #pragma unroll
                for (uint32_t ki = 0; ki < 2u; ++ki) {
                    float ktmp[8] = {};
                    if (tstep == 0u && kh == 0u)
                        ktmp[0] = a.compact_k[
                            kbase + static_cast<size_t>(row) * qkdim +
                            static_cast<size_t>(v_head) * hd + (kt0 + ki) * 16u + lo];
                    const Frag2 akT = g::gdn_decomp8<kLossy>(ktmp);
                    #pragma unroll
                    for (uint32_t vj = 0; vj < 2u; ++vj)
                        Sacc[ki * 2u + vj] =
                            g::gdn_wmma2<kLossy>(Sacc[ki * 2u + vj], akT, bv[vj]);
                }
            }
        }

        #pragma unroll
        for (uint32_t ki = 0; ki < 2u; ++ki)
            #pragma unroll
            for (uint32_t vj = 0; vj < 2u; ++vj) {
                const uint32_t m0 = (kt0 + ki) * 16u + 8u * hi;
                const uint32_t n0 = (vt0 + vj) * 16u + lo;
                ::shelf::state::GdnStateScalar* sp = state_head + static_cast<size_t>(m0) * hv + v0 + n0;
                #pragma unroll
                for (uint32_t e = 0; e < 8u; ++e)
                    st_state(sp + static_cast<size_t>(e) * hv, Sacc[ki * 2u + vj][e]);
            }
    }
}


extern "C" __global__ __launch_bounds__(gdngfx12::kWthreads, 1u)
void shelf_gdn_recurrence_wmma_commit(GdnRecurrenceArgs a, const GdnCommitBatch batch) {
    gdn_recurrence_wmma_commit_body<true>(a, batch);
}

extern "C" __global__ __launch_bounds__(gdngfx12::kWthreads, 1u)
void shelf_gdn_recurrence_wmma_commit_exact(GdnRecurrenceArgs a, const GdnCommitBatch batch) {
    gdn_recurrence_wmma_commit_body<false>(a, batch);
}

extern "C" __global__ __launch_bounds__(gdngfx12::kWthreads, 1u)
void shelf_gdn_recurrence_wmma_verify_lossy(
    GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<true, true>(a);
}

extern "C" __global__ __launch_bounds__(gdngfx12::kWthreads) __attribute__((amdgpu_waves_per_eu(8)))
void shelf_gdn_recurrence_wmma_verify_lossy_stage(
    GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<true, true, false, false, false, true>(a);
}

extern "C" __global__ __launch_bounds__(gdngfx12::kWthreads, 1u)
void shelf_gdn_recurrence_wmma_verify_exact(
    GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<false, true>(a);
}

__global__ __launch_bounds__(gdngfx12::kWthreads)
void shelf_gdn_recurrence_wmma_verify_chunk_lossy(GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<true, false, false, true>(a);
}

__global__ __launch_bounds__(gdngfx12::kWthreads)
void shelf_gdn_recurrence_wmma_verify_chunk_exact(GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<false, false, false, true>(a);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_recurrence_wmma_verify_tree_lossy(GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<true, false, false, true, true>(a);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gdn_recurrence_wmma_verify_tree_exact(GdnRecurrenceArgs a) {
    gdn_recurrence_wmma_body<false, false, false, true, true>(a);
}

bool gdn_recurrence_lossy_enabled() {
    static const bool enabled = []() {
        const char* x = std::getenv("SHELF_GDN_RECURRENCE_EXACT");
        return x == nullptr || x[0] == '\0' || x[0] == '0';
    }();
    return enabled;
}

extern "C" __global__ void shelf_gdn_recurrence_wmma_lossy_v32(GdnRecurrenceArgs a);

hipError_t launch_gdn_recurrence_f32_wmma(
    const GdnRecurrenceArgs& args, hipStream_t stream, void* scratch, size_t scratch_bytes) {
    if (args.head_k != gdngfx12::kWk) return hipErrorInvalidValue;
    if (args.head_v == 0u || args.head_v % gdngfx12::kWv != 0u) return hipErrorInvalidValue;
    if (args.key_heads == 0u || args.num_v_heads == 0u) return hipErrorInvalidValue;
    if (args.num_v_heads % args.key_heads != 0u) return hipErrorInvalidValue;
    if (args.num_requests == 0u || args.actual_rows == 0u) return hipErrorInvalidValue;
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr || args.a == nullptr || args.b == nullptr)
        return hipErrorInvalidValue;
    if (args.dt_bias == nullptr || args.a_log == nullptr) return hipErrorInvalidValue;
    if (args.recurrent_state == nullptr || args.output == nullptr) return hipErrorInvalidValue;
    if (args.requests == nullptr || args.max_sequences == 0u) return hipErrorInvalidValue;
    const uint32_t vgroups = args.head_v / gdngfx12::kWv;
    const uint64_t grid_x = static_cast<uint64_t>(args.num_requests) * args.num_v_heads * vgroups;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const GdnRecurrenceArgs a = args;
    static const bool decode_vec = [] {
        const char* v = std::getenv("SHELF_GDN_DECODE_VEC");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    const bool is_single_row_batch =
        args.max_request_rows == 1u ||
        (args.actual_rows == 1u && args.num_requests == 1u);
    const bool state_aligned =
        (reinterpret_cast<uintptr_t>(args.recurrent_state) & 15u) == 0u &&
        (args.recurrent_slot_stride & 3u) == 0u &&
        (args.recurrent_layer_stride & 3u) == 0u;
    if (decode_vec && gdn_recurrence_lossy_enabled() && is_single_row_batch &&
        state_aligned && args.head_k == 128u && (args.head_v % 32u) == 0u) {
        return launch_gdn_recurrence_f32_decode_vec(a, stream);
    }
    if (gdn_recurrence_lossy_enabled()) {
        bool launched = false;
        const hipError_t pe = launch_gdn_recurrence_prefill_chunked(a, stream, scratch, scratch_bytes, launched);
        if (pe != hipSuccess || launched) return pe;
    }
    static const bool v32 = [] {
        const char* v = std::getenv("SHELF_GDN_V32");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    if (v32 && gdn_recurrence_lossy_enabled() && args.head_v % 32u == 0u) {
        const uint32_t vg32 = args.head_v / 32u;
        const uint64_t grid32 = static_cast<uint64_t>(args.num_requests) * args.num_v_heads * vg32;
        shelf_gdn_recurrence_wmma_lossy_v32<<<dim3(static_cast<uint32_t>(grid32)),
                                              128u, 0, stream>>>(a);
        return hipGetLastError();
    }
    const dim3 grid(static_cast<uint32_t>(grid_x));
    if (gdn_recurrence_lossy_enabled())
        shelf_gdn_recurrence_wmma_lossy<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
    else
        shelf_gdn_recurrence_wmma_exact<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
    return hipGetLastError();
}

hipError_t launch_gdn_recurrence_f32_wmma_single_row_experimental(
    const GdnRecurrenceArgs& a, hipStream_t stream) {
    if (a.head_k != gdngfx12::kWk || a.head_v == 0u || a.head_v % gdngfx12::kWv ||
        a.key_heads == 0u || a.num_v_heads == 0u || a.num_v_heads % a.key_heads ||
        a.num_requests == 0u || a.actual_rows != a.num_requests ||
        !a.q || !a.k || !a.v || !a.a || !a.b || !a.dt_bias || !a.a_log ||
        !a.recurrent_state || !a.output || !a.requests || !a.max_sequences ||
        !gdn_recurrence_lossy_enabled()) return hipErrorInvalidValue;
    const dim3 grid(gdn_recurrence_wmma_grid_x(a.num_requests, a.num_v_heads, a.head_v));
    shelf_gdn_recurrence_wmma_single_row_lossy<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
    return hipGetLastError();
}

hipError_t launch_gdn_recurrence_f32_wmma_verify(
    const GdnRecurrenceArgs& args, hipStream_t stream) {
    if (args.head_k != gdngfx12::kWk) return hipErrorInvalidValue;
    if (args.head_v == 0u || args.head_v % gdngfx12::kWv != 0u) return hipErrorInvalidValue;
    if (args.key_heads == 0u || args.num_v_heads == 0u) return hipErrorInvalidValue;
    if (args.num_v_heads % args.key_heads != 0u) return hipErrorInvalidValue;
    if (args.num_requests == 0u || args.actual_rows == 0u) return hipErrorInvalidValue;
    if (args.execution_class_filter == 0u) {
        if (args.num_requests > kGdnRecurrenceVerifyLaunchMaxRequests) return hipErrorInvalidValue;
        if (args.actual_rows > kGdnRecurrenceVerifyLaunchMaxRows) return hipErrorInvalidValue;
    }
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr || args.a == nullptr ||
        args.b == nullptr)
        return hipErrorInvalidValue;
    if (args.dt_bias == nullptr || args.a_log == nullptr) return hipErrorInvalidValue;
    if (args.recurrent_state == nullptr || args.output == nullptr) return hipErrorInvalidValue;
    if (args.requests == nullptr || args.max_sequences == 0u) return hipErrorInvalidValue;
    const uint32_t vgroups = args.head_v / gdngfx12::kWv;
    const uint64_t grid_x = static_cast<uint64_t>(args.num_requests) * args.num_v_heads * vgroups;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const GdnRecurrenceArgs a = args;
    const dim3 grid(static_cast<uint32_t>(grid_x));
    const char* chunk_env = std::getenv("SHELF_GDN_VERIFY_CHUNKED");
    const bool chunk_enabled = chunk_env != nullptr
        ? chunk_env[0] != '\0' && chunk_env[0] != '0' : true;
    const bool chunk = chunk_enabled &&
        a.skip_state_store != 0u && a.recurrent_history == nullptr && a.row_parent == nullptr &&
        a.compact_delta != nullptr && a.compact_k != nullptr && a.compact_a != nullptr &&
        a.compact_delta_layer_stride != 0u && a.compact_k_layer_stride != 0u &&
        a.compact_a_layer_stride != 0u;
    const char* tree_env = std::getenv("SHELF_GDN_TREE_CHUNKED");
    const bool tree_chunk = chunk_enabled &&
        (a.force_tree_chunk != 0u ||
         (tree_env != nullptr && tree_env[0] != '\0' && tree_env[0] != '0')) &&
        (a.max_request_rows != 0u ? a.max_request_rows : a.actual_rows) <= gdngfx12::kWt &&
        a.row_parent != nullptr &&
        a.skip_state_store != 0u && a.recurrent_history == nullptr &&
        a.compact_delta != nullptr && a.compact_k != nullptr && a.compact_a != nullptr &&
        a.compact_delta_layer_stride != 0u && a.compact_k_layer_stride != 0u &&
        a.compact_a_layer_stride != 0u;
    if (tree_chunk) {
        const char* exact_env = std::getenv("SHELF_GDN_VERIFY_CHUNKED_EXACT");
        const bool exact = exact_env != nullptr && exact_env[0] != '\0' && exact_env[0] != '0';
        if (!exact && gdn_recurrence_lossy_enabled())
            shelf_gdn_recurrence_wmma_verify_tree_lossy<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
        else
            shelf_gdn_recurrence_wmma_verify_tree_exact<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
        return hipGetLastError();
    }
    if (chunk) {
        const char* exact_env = std::getenv("SHELF_GDN_VERIFY_CHUNKED_EXACT");
        const bool chunk_exact = exact_env != nullptr
            ? exact_env[0] != '\0' && exact_env[0] != '0' : false;
        if (!chunk_exact && gdn_recurrence_lossy_enabled())
            shelf_gdn_recurrence_wmma_verify_chunk_lossy<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
        else
            shelf_gdn_recurrence_wmma_verify_chunk_exact<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
        return hipGetLastError();
    }
    static const bool stage_verify = [] {
        const char* e = std::getenv("SHELF_GDN_VERIFY_STAGE");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    if (stage_verify && a.row_parent == nullptr && args.head_v % gdngfx12::kWv == 0u &&
        gdn_recurrence_lossy_enabled())
        shelf_gdn_recurrence_wmma_verify_lossy_stage<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
    else if (gdn_recurrence_lossy_enabled())
        shelf_gdn_recurrence_wmma_verify_lossy<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
    else
        shelf_gdn_recurrence_wmma_verify_exact<<<grid, gdngfx12::kWthreads, 0, stream>>>(a);
    return hipGetLastError();
}

bool gdn_recurrence_commit_supported(const GdnRecurrenceArgs& args) {
    return args.head_k == gdngfx12::kWk && args.head_v == 128u &&
           args.num_v_heads != 0u;
}

hipError_t launch_gdn_recurrence_f32_wmma_commit(
    const GdnRecurrenceArgs& args, hipStream_t stream, const GdnCommitBatch& batch) {
    if (!gdn_recurrence_commit_supported(args)) return hipErrorNotSupported;
    if (args.num_requests == 0u || args.compact_rows == 0u) return hipErrorInvalidValue;
    if (args.num_gdn_states == 0u) return hipErrorInvalidValue;
    if (args.recurrent_state == nullptr || (args.requests == nullptr && (args.num_requests != batch.count || batch.count > batch.capacity)))
        return hipErrorInvalidValue;
    if (args.compact_delta == nullptr || args.compact_k == nullptr || args.compact_a == nullptr)
        return hipErrorInvalidValue;
    if (args.compact_delta_layer_stride == 0u || args.compact_k_layer_stride == 0u ||
        args.compact_a_layer_stride == 0u)
        return hipErrorInvalidValue;
    const uint32_t vgroups = args.head_v / gdngfx12::kWv;
    const uint64_t grid_x = static_cast<uint64_t>(args.num_requests) * args.num_v_heads * vgroups;
    if (grid_x == 0u) return hipErrorInvalidValue;
    GdnRecurrenceArgs a = args;
    const dim3 grid(static_cast<uint32_t>(grid_x));
    static const bool verify_fp32 = [] {
        const char* e = std::getenv("SHELF_GDN_VERIFY_FP32");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    const bool state_aligned =
        (reinterpret_cast<uintptr_t>(args.recurrent_state) & 15u) == 0u &&
        (args.recurrent_slot_stride & 3u) == 0u &&
        (args.recurrent_layer_stride & 3u) == 0u;
    if (verify_fp32 && a.compact_exact_replay != 0u && state_aligned &&
        args.head_k == 128u && (args.head_v % 32u) == 0u) {
        return launch_gdn_recurrence_f32_decode_vec_commit(a, stream, batch);
    }
    a.compact_row_capacity = a.commit_row_limit();
    if (a.compact_exact_replay != 0u)
        shelf_gdn_recurrence_wmma_commit_exact<<<grid, gdngfx12::kWthreads, 0, stream>>>(a, batch);
    else
        shelf_gdn_recurrence_wmma_commit<<<grid, gdngfx12::kWthreads, 0, stream>>>(a, batch);
    return hipGetLastError();
}

}  // namespace shelf::kernel
