#include <shelf/kernels/optimized/gdn/recurrence.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>
#include <cstddef>
#include <type_traits>

namespace shelf::kernel {
namespace gdn_decode_impl {

static_assert(std::is_same_v<::shelf::state::GdnStateScalar, float>);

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

template <uint32_t kVTile, uint32_t kThreads>
struct DecodeLds {
    static constexpr uint32_t kWarps = kThreads / 32u;
    static constexpr uint32_t kV4 = kVTile / 4u;
    float4 kv[kWarps][kV4];
    float4 sq[kWarps][kV4];
    float kq[kWarps];
    float d_t;
    float beta;
};

template <uint32_t kVTile, uint32_t kThreads>
__device__ __forceinline__ void gdn_recurrence_decode_vec_body(const GdnRecurrenceArgs a) {
    constexpr uint32_t kWk = 128u;
    constexpr uint32_t kWarps = kThreads / 32u;
    constexpr uint32_t kV4 = kVTile / 4u;
    constexpr uint32_t kRowsPerWave = kWk / kWarps;
    constexpr uint32_t kKStride = 32u / kV4;
    constexpr uint32_t kReps = kRowsPerWave / kKStride;

    static_assert(kVTile % 4u == 0u);
    static_assert(32u % kV4 == 0u);
    static_assert(kWk % kWarps == 0u);
    static_assert(kRowsPerWave <= 32u);
    static_assert(kRowsPerWave % kKStride == 0u);

    const uint32_t hv = a.head_v;
    const uint32_t vgroups = hv / kVTile;
    const uint32_t vg = blockIdx.x % vgroups;
    const uint32_t v_head = (blockIdx.x / vgroups) % a.num_v_heads;
    const uint32_t request_index = blockIdx.x / (vgroups * a.num_v_heads);
    if (request_index >= a.num_requests) return;
    const ::shelf::runtime::DeviceRequestDescriptor req = a.requests[request_index];
    if (!gdn_request_selected(a, req)) return;
    const uint32_t slot = req.request_handle.slot;
    if (slot >= a.max_sequences) return;
    const uint32_t row = req.row_begin;
    if (req.row_count == 0u || row >= a.actual_rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane_v4 = lane & (kV4 - 1u);
    const uint32_t lane_k = lane / kV4;
    const uint32_t v0 = vg * kVTile;

    const uint32_t repeat = a.num_v_heads / a.key_heads;
    const uint32_t qk_head = v_head / repeat;

    __shared__ DecodeLds<kVTile, kThreads> lds;

    if (tid == 0u) {
        const float dt_bias = bf16f(a.dt_bias + v_head);
        const float neg_exp_a_log = -__expf(bf16f(a.a_log + v_head));
        const float b_val = bf16f(a.b + static_cast<size_t>(row) * a.b_row_stride + v_head);
        const float a_val = bf16f(a.a + static_cast<size_t>(row) * a.a_row_stride + v_head);
        lds.beta = 1.0f / (1.0f + __expf(-b_val));
        const float g = neg_exp_a_log * __logf(1.0f + __expf(a_val + dt_bias));
        lds.d_t = __expf(g);
    }

    const float* __restrict__ k_row = a.k + static_cast<size_t>(row) * a.k_row_stride + static_cast<size_t>(qk_head) * kWk;
    const float* __restrict__ q_row = a.q + static_cast<size_t>(row) * a.q_row_stride + static_cast<size_t>(qk_head) * kWk;
    const uint32_t k_wave_base = warp * kRowsPerWave;
    const float kl = (lane < kRowsPerWave) ? k_row[k_wave_base + lane] : 0.0f;
    const float ql = (lane < kRowsPerWave) ? q_row[k_wave_base + lane] : 0.0f;

    float kq_local = kl * ql;
    #pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1u) {
        kq_local += __shfl_xor(kq_local, off);
    }

    ::shelf::state::GdnStateScalar* const state_head = a.recurrent_state
        + static_cast<uint64_t>(slot) * a.recurrent_slot_stride
        + static_cast<uint64_t>(a.state_index) * a.recurrent_layer_stride
        + static_cast<uint64_t>(v_head) * kWk * hv
        + v0 + lane_v4 * 4u;

    float4 s_reg[kReps];
    float4 kv_acc{0.0f, 0.0f, 0.0f, 0.0f};
    float4 sq_acc{0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (uint32_t r = 0u; r < kReps; ++r) {
        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
        const float4 sv = *reinterpret_cast<const float4*>(state_head + static_cast<size_t>(kk) * hv);
        s_reg[r] = sv;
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
        kv_acc.x += __shfl_xor(kv_acc.x, off);
        kv_acc.y += __shfl_xor(kv_acc.y, off);
        kv_acc.z += __shfl_xor(kv_acc.z, off);
        kv_acc.w += __shfl_xor(kv_acc.w, off);
        sq_acc.x += __shfl_xor(sq_acc.x, off);
        sq_acc.y += __shfl_xor(sq_acc.y, off);
        sq_acc.z += __shfl_xor(sq_acc.z, off);
        sq_acc.w += __shfl_xor(sq_acc.w, off);
    }

    if (lane_k == 0u) {
        lds.kv[warp][lane_v4] = kv_acc;
        lds.sq[warp][lane_v4] = sq_acc;
    }
    if (lane == 0u) {
        lds.kq[warp] = kq_local;
    }
    detail::lds_barrier();

    float4 kv_sum = lds.kv[0][lane_v4];
    float4 sq_sum = lds.sq[0][lane_v4];
    float kq_dot = lds.kq[0];
    #pragma unroll
    for (uint32_t w = 1u; w < kWarps; ++w) {
        const float4 kvw = lds.kv[w][lane_v4];
        const float4 sqw = lds.sq[w][lane_v4];
        kv_sum.x += kvw.x;
        kv_sum.y += kvw.y;
        kv_sum.z += kvw.z;
        kv_sum.w += kvw.w;
        sq_sum.x += sqw.x;
        sq_sum.y += sqw.y;
        sq_sum.z += sqw.z;
        sq_sum.w += sqw.w;
        kq_dot += lds.kq[w];
    }

    const float d_t = lds.d_t;
    const float beta = lds.beta;

    const bf16_t* vp = a.v + static_cast<size_t>(row) * a.v_row_stride + static_cast<size_t>(v_head) * hv + v0 + lane_v4 * 4u;
    const float v0f = bf16f(vp + 0u);
    const float v1f = bf16f(vp + 1u);
    const float v2f = bf16f(vp + 2u);
    const float v3f = bf16f(vp + 3u);

    float4 delta;
    delta.x = (v0f - kv_sum.x * d_t) * beta;
    delta.y = (v1f - kv_sum.y * d_t) * beta;
    delta.z = (v2f - kv_sum.z * d_t) * beta;
    delta.w = (v3f - kv_sum.w * d_t) * beta;

    if (warp == 0u && lane_k == 0u) {
        float4 out4;
        out4.x = __fmaf_rn(sq_sum.x, d_t, delta.x * kq_dot);
        out4.y = __fmaf_rn(sq_sum.y, d_t, delta.y * kq_dot);
        out4.z = __fmaf_rn(sq_sum.z, d_t, delta.z * kq_dot);
        out4.w = __fmaf_rn(sq_sum.w, d_t, delta.w * kq_dot);
        float* op = a.output + static_cast<size_t>(row) * a.output_row_stride + static_cast<size_t>(v_head) * hv + v0 + lane_v4 * 4u;
        if ((reinterpret_cast<uintptr_t>(op) & 15u) == 0u) {
            *reinterpret_cast<float4*>(op) = out4;
        } else {
            op[0] = out4.x;
            op[1] = out4.y;
            op[2] = out4.z;
            op[3] = out4.w;
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < kReps; ++r) {
        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
        const float kr = __shfl(kl, r * kKStride + lane_k);
        float4 s_new;
        s_new.x = __fmaf_rn(s_reg[r].x, d_t, kr * delta.x);
        s_new.y = __fmaf_rn(s_reg[r].y, d_t, kr * delta.y);
        s_new.z = __fmaf_rn(s_reg[r].z, d_t, kr * delta.z);
        s_new.w = __fmaf_rn(s_reg[r].w, d_t, kr * delta.w);
        *reinterpret_cast<float4*>(state_head + static_cast<size_t>(kk) * hv) = s_new;
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(128)
void shelf_gdn_recurrence_decode_vec_v32_t128(GdnRecurrenceArgs a) {
    gdn_recurrence_decode_vec_body<32u, 128u>(a);
}

}  // namespace gdn_decode_impl

hipError_t launch_gdn_recurrence_f32_decode_vec(
    const GdnRecurrenceArgs& args, hipStream_t stream) {
    constexpr uint32_t kVTile = 32u;
    constexpr uint32_t kThreads = 128u;
    if (args.head_k != 128u) return hipErrorInvalidValue;
    if (args.head_v == 0u || (args.head_v % kVTile) != 0u) return hipErrorInvalidValue;
    if (args.key_heads == 0u || args.num_v_heads == 0u ||
        (args.num_v_heads % args.key_heads) != 0u)
        return hipErrorInvalidValue;
    if (args.num_requests == 0u || args.actual_rows == 0u || args.max_sequences == 0u)
        return hipErrorInvalidValue;
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr ||
        args.a == nullptr || args.b == nullptr || args.dt_bias == nullptr ||
        args.a_log == nullptr || args.recurrent_state == nullptr ||
        args.output == nullptr || args.requests == nullptr)
        return hipErrorInvalidValue;
    if ((reinterpret_cast<uintptr_t>(args.recurrent_state) & 15u) != 0u ||
        (args.recurrent_slot_stride & 3u) != 0u ||
        (args.recurrent_layer_stride & 3u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t vgroups = args.head_v / kVTile;
    const uint64_t grid_x = static_cast<uint64_t>(args.num_requests) * args.num_v_heads * vgroups;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const GdnRecurrenceArgs a = args;
    gdn_decode_impl::shelf_gdn_recurrence_decode_vec_v32_t128<<<
        dim3(static_cast<uint32_t>(grid_x)), kThreads, 0, stream>>>(a);
    return hipGetLastError();
}

}  // namespace shelf::kernel
