#include <shelf/core/gpu/cleanup.h>
#include <shelf/inference/execution/cpu_moe.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/inference/execution/exl3_dispatch_decision.h>
#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/workspace.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/detail/device_arch.h>
#include <shelf/kernels/arch/hyper_connection/hyper_connection.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/persistent_m1.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/group_plan.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/quantization/quantization_types.h>
#include <hip/hip_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <shelf/core/gpu/scoped_device.h>

namespace shelf::execution {

using ::shelf::runtime::Int8ActivationWorkspaceLayout;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::MoePlanScratch;
using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueRowDomain;
using ::shelf::runtime::grouped_row_capacity;
using ::shelf::runtime::WeightSlot;

namespace {

Status bad(const char* msg) {
    return Status::invalid_state(msg, __FILE__, __LINE__);
}

}

namespace moe_b1_gate_up {

namespace krn = ::shelf::kernel;

bool span_overlap(uintptr_t a0, uintptr_t a1, uintptr_t b0, uintptr_t b1) {
    return a0 < b1 && b0 < a1;
}

constexpr uint32_t kH = 2048u;
constexpr uint32_t kI = 512u;
constexpr uint32_t kRowTile = 16u;
constexpr uint32_t kOutBlock = 128u;

using f32x8_t = float __attribute__((ext_vector_type(8)));
using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using int32x8_t = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_value(const shelf::bf16_t* p) {
    return __uint_as_float(static_cast<uint32_t>(p->data) << 16u);
}

template <uint32_t BITS>
__device__ __forceinline__ void decode_biased(const uint32_t* tile, uint32_t lane,
                                               uint32_t (&biased)[8]) {
    constexpr uint32_t kWords = 8u * BITS;
    constexpr uint32_t kBitsTotal = 256u * BITS;
    constexpr bool kAligned = (BITS % 4u) == 0u;
    constexpr bool kNeedW2 = kAligned
        ? ((((BITS + 16u) % 32u) + 7u * BITS + 16u) > 64u)
        : true;
    const uint32_t base_bit = (lane * 8u * BITS + BITS + kBitsTotal - 16u) % kBitsTotal;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;
    const uint32_t w0 = tile[i0];
    const uint32_t w1 = tile[i1];
    const uint32_t w2 = kNeedW2 ? tile[i2] : 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t pos;
        if constexpr (kAligned) {
            constexpr uint32_t off_c = (BITS + 32u - 16u) % 32u;
            pos = off_c + i * BITS;
        } else {
            pos = off + i * BITS;
        }
        const uint32_t e = pos + 16u;
        const uint32_t wl = (e - 1u) >> 5u;
        const uint32_t r = 32u - (e - 32u * wl);
        const uint32_t lo = wl == 0u ? w0 : (wl == 1u ? w1 : w2);
        const uint32_t hi = wl == 0u ? 0u : (wl == 1u ? w0 : w1);
        const uint32_t state = __builtin_amdgcn_alignbit(hi, lo, r) & 0xFFFFu;
        biased[i] = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
    }
}

__global__ __launch_bounds__(512u)
void one_row_gate_up_swiglu_kernel(krn::Exl3GemmArgs gate, krn::Exl3GemmArgs up,
                                   shelf::bf16_t* act_out, uint32_t act_row_stride) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t kBits = 4u;
    constexpr uint32_t kXqPitch = 272u;
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    constexpr uint32_t kT = 512u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t half = warp >> 3u;
    const uint32_t w = warp & 7u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4;
    const uint32_t n0 = blockIdx.x * kOutBlock;
    uint32_t r0 = 0u;
    uint32_t active_rows = 0u;
    uint32_t group_base = 0u;
    if (!krn::exl3_detail::resolve_group_plan<1u>(gate, blockIdx.z, r0, active_rows, group_base))
        return;
    uint32_t u_r0 = 0u;
    uint32_t up_rows = 0u;
    uint32_t up_base = 0u;
    if (!krn::exl3_detail::resolve_group_plan<1u>(up, blockIdx.z, u_r0, up_rows, up_base))
        return;
    if (active_rows != 1u || up_rows != 1u || group_base != up_base) return;
    __shared__ __align__(16) uint8_t xbuf[2][kRowTile * kXqPitch];
    __shared__ __align__(16) float xs[2][16];
    __shared__ __align__(16) float accum[2][kOutBlock];
    __shared__ __align__(16) shelf::bf16_t gate_smem[kOutBlock];
    __shared__ __align__(16) shelf::bf16_t up_smem[kOutBlock];
    __shared__ __align__(16) shelf::bf16_t raw_x[2048];
    if (warp == 0u) {
        const uint32_t token = static_cast<uint32_t>(gate.row_token[blockIdx.z * kRowTile]);
        const shelf::bf16_t* xrow = static_cast<const shelf::bf16_t*>(gate.input) +
                                    static_cast<uint64_t>(token) * gate.input_row_stride;
#pragma unroll
        for (uint32_t i = 0u; i < 64u; ++i) raw_x[i * 32u + lane] = xrow[i * 32u + lane];
    }
    __syncthreads();
    krn::Exl3GemmArgs args = half == 0u ? gate : up;
    const uint32_t h = half;
    const uint16_t* suh = static_cast<const uint16_t*>(args.suh);
    const uint16_t* svh = static_cast<const uint16_t*>(args.svh);
    const uint32_t n_tiles_total = args.out_features / 16u;
    const uint32_t* trellis = static_cast<const uint32_t*>(args.trellis);
    const uint32_t k_chunks = args.k / 128u;
    const uint32_t n_tile = blockIdx.x * (kOutBlock / 16u) + w;
    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t c = 0u; c < k_chunks; ++c) {
        __syncthreads();
        const uint32_t k_base = c * 128u;
        float suh_v[4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i)
            suh_v[i] = __half2float(__ushort_as_half(suh[k_base + lane * 4u + i]));
        if (w == 0u) {
            const shelf::bf16_t* src = raw_x + k_base + lane * 4u;
            float v0 = bf16_value(src + 0u) * suh_v[0];
            float v1 = bf16_value(src + 1u) * suh_v[1];
            float v2 = bf16_value(src + 2u) * suh_v[2];
            float v3 = bf16_value(src + 3u) * suh_v[3];
            krn::exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u)
                peak = fmaxf(peak, __shfl_xor(peak, off, 32));
            const float scale = peak / 127.0f;
            const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
            auto quant = [&](float v) -> uint32_t {
                const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                return static_cast<uint32_t>(static_cast<int32_t>(q)) & 0xFFu;
            };
            const uint32_t packed = quant(v0) | (quant(v1) << 8u) |
                                    (quant(v2) << 16u) | (quant(v3) << 24u);
            *reinterpret_cast<uint32_t*>(xbuf[h] + lane * 4u) = packed;
            if (lane == 0u) xs[h][c] = scale;
        }
        __syncthreads();
        int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint32_t biased[8];
            const uint32_t* tile =
                trellis + static_cast<uint64_t>((c * 8u + ks) * n_tiles_total + n_tile) *
                              (8u * kBits);
            decode_biased<kBits>(tile, lane, biased);
            const int32x2_t b = *reinterpret_cast<const int32x2_t*>(xbuf[h] + ks * 16u + lane_high * 8u);
            int32x2_t a;
            a[0] = static_cast<int32_t>((biased[0] | (biased[1] << 8u) |
                                        (biased[2] << 16u) | (biased[3] << 24u)) ^
                                       0x80808080u);
            a[1] = static_cast<int32_t>((biased[4] | (biased[5] << 8u) |
                                        (biased[6] << 16u) | (biased[7] << 24u)) ^
                                       0x80808080u);
            acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acci, false);
        }
        const float row_scale = xs[h][c];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc[j] += static_cast<float>(acci[j]) * row_scale;
    }
    __syncthreads();
    if (lane16 == 0u)
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j)
            accum[h][w * 16u + lane_high * 8u + j] = acc[j];
    __syncthreads();
    if (w == 0u) {
        float v0 = accum[h][lane * 4u + 0u];
        float v1 = accum[h][lane * 4u + 1u];
        float v2 = accum[h][lane * 4u + 2u];
        float v3 = accum[h][lane * 4u + 3u];
        krn::exl3_detail::fwht128(v0, v1, v2, v3, lane);
        const float scale = kInvSqrt128 * shelf::quantization::exl3::kExl3Int8GridStep;
        const uint32_t col = n0 + lane * 4u;
        const float y0 = v0 * scale * __half2float(__ushort_as_half(svh[col + 0u]));
        const float y1 = v1 * scale * __half2float(__ushort_as_half(svh[col + 1u]));
        const float y2 = v2 * scale * __half2float(__ushort_as_half(svh[col + 2u]));
        const float y3 = v3 * scale * __half2float(__ushort_as_half(svh[col + 3u]));
        shelf::bf16_t* smem = h == 0u ? gate_smem : up_smem;
        smem[lane * 4u + 0u] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y0))};
        smem[lane * 4u + 1u] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y1))};
        smem[lane * 4u + 2u] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y2))};
        smem[lane * 4u + 3u] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(y3))};
    }
    __syncthreads();
    const uint32_t local = tid - h * 256u;
    shelf::bf16_t* dst = static_cast<shelf::bf16_t*>(args.output) + n0;
    for (uint32_t c = local; c < kOutBlock; c += 256u) dst[c] = (h == 0u ? gate_smem : up_smem)[c];
    __syncthreads();
    shelf::bf16_t* ybase = act_out + static_cast<uint64_t>(group_base) * kRowTile * act_row_stride + n0;
    for (uint32_t c = tid; c < kOutBlock; c += kT) {
        const float g = bf16_value(gate_smem + c);
        const float u = bf16_value(up_smem + c);
        const float a = g / (1.0f + expf(-g));
        ybase[c] = shelf::bf16_t{__bfloat16_as_ushort(__float2bfloat16(u * a))};
    }
#else
    (void)gate;
    (void)up;
    (void)act_out;
    (void)act_row_stride;
#endif
}

}

struct MoeSwigluProducer {
    bool found = false;
    const void* gate = nullptr;
    const void* up = nullptr;
    void* out = nullptr;
    uint32_t gate_row_stride = 0;
    uint32_t up_row_stride = 0;
    uint32_t out_row_stride = 0;
    uint32_t rows = 0;
    uint32_t features = 0;
    bool bf16_intermediate = false;
};

static bool byte_spans_disjoint(const void* a, uint64_t a_bytes,
                                const void* b, uint64_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0u || b_bytes == 0u) return true;
    const uint64_t pa = reinterpret_cast<uintptr_t>(a);
    const uint64_t pb = reinterpret_cast<uintptr_t>(b);
    return pa + a_bytes <= pb || pb + b_bytes <= pa;
}

static uint64_t row_span_bytes(uint32_t rows, uint32_t stride, uint32_t features,
                               uint32_t elem_bytes) noexcept {
    if (rows == 0u) return 0u;
    return (static_cast<uint64_t>(rows - 1u) * stride + features) * elem_bytes;
}

static __global__ void bf16_expert_gemv(const __hip_bfloat16* weight, const __hip_bfloat16* input,
                               __hip_bfloat16* output, const int32_t* expert, const int32_t* slot_row,
                               uint32_t n, uint32_t k, uint32_t sx, uint32_t sy,
                               uint32_t top_k, bool token_rows) {
    const uint32_t slot = blockIdx.y;
    const int32_t row = slot_row[slot];
    const uint32_t col = blockIdx.x * 8u + threadIdx.x / 32u;
    if (row < 0 || col >= n) return;
    const auto* w = weight + (static_cast<std::size_t>(expert[slot]) * n + col) * k;
    const auto* x = input + static_cast<std::size_t>(token_rows ? slot / top_k : row) * sx;
    const uint32_t lane = threadIdx.x % 32u;
    float sum = 0;
    for (uint32_t i = lane; i < k; i += 32u)
        sum = fmaf(static_cast<float>(w[i]), static_cast<float>(x[i]), sum);
    for (int delta = 16; delta; delta >>= 1) sum += __shfl_down(sum, delta, 32);
    if (!lane) output[static_cast<std::size_t>(row) * sy + col] = __hip_bfloat16(sum);
}

hipError_t make_gpu_weight_slot_for_launch(const WeightSlot& source, WeightSlot& destination) {
    destination = source;
    if (source.residency == ::shelf::weights::ResidencyKind::DeviceVram ||
        source.format != ::shelf::quantization::WeightFormat::Exl3Mul24)
        return hipSuccess;

    auto map_pointer = [](const void* src, const void** dst) -> hipError_t {
        if (src == nullptr) {
            *dst = nullptr;
            return hipSuccess;
        }
        void* device = nullptr;
        const hipError_t err = hipHostGetDevicePointer(&device, const_cast<void*>(src), 0u);
        if (err != hipSuccess || device == nullptr)
            return err == hipSuccess ? hipErrorInvalidValue : err;
        *dst = device;
        return hipSuccess;
    };

    hipError_t err = map_pointer(source.payload.exl3.codes, &destination.payload.exl3.codes);
    if (err != hipSuccess) return err;
    err = map_pointer(source.payload.exl3.suh, &destination.payload.exl3.suh);
    if (err != hipSuccess) return err;
    return map_pointer(source.payload.exl3.svh, &destination.payload.exl3.svh);
}
bool span_overlap(uintptr_t a0, uintptr_t a1, uintptr_t b0, uintptr_t b1) {
    return a0 < b1 && b0 < a1;
}

Status shutdown_moe_aux_streams(MoeAuxStream& aux) {
    if (aux.stream == nullptr) return Status::make_ok();
    auto scope = ::shelf::gpu::ScopedDevice::create(aux.device);
    if (!scope.ok()) return scope.status();
    hipError_t first = hipStreamSynchronize(aux.stream);
    auto check = [&](hipError_t err) {
        if (first == hipSuccess) first = err;
    };
    if (aux.ev_done != nullptr) check(hipEventDestroy(aux.ev_done));
    if (aux.ev_start != nullptr) check(hipEventDestroy(aux.ev_start));
    check(hipStreamDestroy(aux.stream));
    aux = {};
    if (first != hipSuccess) {
        return Status::hip_error("moe auxiliary stream shutdown", hipGetErrorString(first),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

namespace {

inline constexpr uint32_t kDirectMoePackedSlot = 0xFFFFFFFDu;

void clear_moe_down_packed(HostExecutionContext& ctx) noexcept {
    ctx.moe_down_packed_active = false;
    ctx.moe_down_packed_slot = UINT32_MAX;
    ctx.moe_down_packed_bf16 = nullptr;
    ctx.moe_down_packed_weight = nullptr;
    ctx.moe_down_packed_tok_count = nullptr;
    ctx.moe_down_packed_tokens = 0u;
    ctx.moe_down_packed_top_k = 0u;
    ctx.moe_down_packed_stride = 0u;
}

Status direct_launch_exl3_grouped_one(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    bool input_is_token_rows,
    const MoePlanView& plan,
    const WeightSlot& e,
    const WeightSlot* host_ptr,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint8_t* pre_codes,
    float* pre_scales,
    const MoeSwigluProducer* swiglu,
    bool cpu_active,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (e.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
        ::shelf::quantization::resolve_compute_policy(e.format, e.compute) !=
            ::shelf::quantization::ComputePolicy::Int8AccumI32 ||
        e.payload.exl3.codes == nullptr || e.payload.exl3.suh == nullptr ||
        e.payload.exl3.svh == nullptr || e.experts < 2u ||
        e.k_padded != e.cols || (e.cols & 127u) != 0u || (e.rows & 127u) != 0u) {
        return bad("direct moe grouped exl3: invalid weight");
    }
    ::shelf::kernel::Exl3GroupedArgs args;
    args.trellis = e.payload.exl3.codes;
    args.suh = e.payload.exl3.suh;
    args.svh = e.payload.exl3.svh;
    args.input = input;
    args.output = output;
    args.out_features = e.rows;
    args.k = e.cols;
    args.input_row_stride = input_stride;
    args.output_row_stride = output_stride;
    args.output_dtype = 0u;
    args.ka = e.payload.exl3.ka;
    args.expert_rates = e.exl3_rate_blocks();
    args.half = e.payload.exl3.half_rate;
    args.trellis_batch_stride = e.payload.exl3.codes_batch_stride_bytes;
    args.suh_batch_stride = e.payload.exl3.suh_batch_stride_bytes;
    args.svh_batch_stride = e.payload.exl3.svh_batch_stride_bytes;
    args.exl3_mod4_packed = e.payload.exl3.exl3_mod4_packed;
    args.group_expert = plan.arrays.group_expert;
    args.group_rows = plan.arrays.group_rows;
    args.group_count = plan.arrays.group_count;
    args.expert_group_begin = plan.arrays.expert_group_begin;
    args.row_token = input_is_token_rows ? plan.arrays.row_token : nullptr;
    args.group_capacity = plan.group_capacity;
    args.avg_expert_rows = moe_avg_expert_rows(plan.tokens, plan.top_k, plan.experts);

    const bool fused_swiglu =
        pre_codes != nullptr && pre_scales != nullptr && swiglu != nullptr && swiglu->found;
    auto launch_plane = [&](const WeightSlot& plane, const uint32_t* group_expert,
                            const uint32_t* group_rows, const uint32_t* group_count,
                            const uint32_t* group_row_base,
                            const uint32_t* expert_group_begin) -> hipError_t {
        WeightSlot gpu_plane;
        const hipError_t map_err = make_gpu_weight_slot_for_launch(plane, gpu_plane);
        if (map_err != hipSuccess) return map_err;
        ::shelf::kernel::Exl3GroupedArgs a = args;
        a.nmajor = gpu_plane.payload.exl3.cpu_nmajor;
        a.trellis = gpu_plane.payload.exl3.codes;
        a.suh = gpu_plane.payload.exl3.suh;
        a.svh = gpu_plane.payload.exl3.svh;
        a.exl3_mod4_packed = gpu_plane.payload.exl3.exl3_mod4_packed;
        a.group_expert = group_expert;
        a.group_rows = group_rows;
        a.group_count = group_count;
        a.group_row_base = group_row_base;
        a.expert_group_begin = expert_group_begin;
        if (pre_codes != nullptr && pre_scales != nullptr) {
            const hipError_t perr = fused_swiglu
                ? ::shelf::kernel::launch_exl3_grouped_swiglu_activate(
                      swiglu->gate, swiglu->up, gpu_plane.payload.exl3.suh, pre_codes,
                      pre_scales, group_expert, group_rows, group_count, group_row_base,
                      args.row_token, plan.row_capacity, e.cols,
                      swiglu->gate_row_stride, swiglu->up_row_stride,
                      swiglu->bf16_intermediate ? 1u : 0u,
                      gpu_plane.payload.exl3.suh_batch_stride_bytes, stream,
                      gpu_plane.payload.exl3.exl3_mod4_packed)
                : ::shelf::kernel::launch_exl3_grouped_activate(
                      input, gpu_plane.payload.exl3.suh, pre_codes, pre_scales, group_expert,
                      group_rows, group_count, group_row_base, args.row_token,
                      plan.row_capacity, e.cols, input_stride,
                      gpu_plane.payload.exl3.suh_batch_stride_bytes, stream,
                      gpu_plane.payload.exl3.exl3_mod4_packed);
            if (perr != hipSuccess) return perr;
            a.pre_rotated_codes = pre_codes;
            a.pre_rotated_scales = pre_scales;
        }
        return ::shelf::kernel::launch_gemm_exl3_int8_grouped(a, stream);
    };

    const bool single_group_per_expert = plan.tokens <= 16u;
    const uint32_t* hit_expert_group_begin =
        single_group_per_expert
            ? nullptr
            : (host_ptr == nullptr ? plan.arrays.expert_group_begin
                                   : plan.arrays.hit_expert_group_begin);
    hipError_t herr = launch_plane(
        e, plan.arrays.hit_slot, plan.arrays.hit_rows, plan.arrays.hit_count,
        plan.arrays.hit_base, hit_expert_group_begin);
    if (herr != hipSuccess) {
        return Status::hip_error("direct moe grouped exl3 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    if ((!cpu_active || ctx.cpu_split) && host_ptr != nullptr) {
        if (cpu_active && ctx.cpu_projection == 1u) {
            Status st = ctx.cpu_moe->split(
                plan.arrays.miss_slot, plan.arrays.miss_rows, plan.arrays.miss_count,
                ctx.cpu_expert_slots, plan.experts, stream);
            if (!st.ok()) return st;
        }
        herr = launch_plane(
            *host_ptr, plan.arrays.miss_slot, plan.arrays.miss_rows, plan.arrays.miss_count,
            plan.arrays.miss_base,
            single_group_per_expert ? nullptr : plan.arrays.miss_expert_group_begin);
        if (herr != hipSuccess) {
            return Status::hip_error("direct moe grouped exl3 host launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Result<bool> try_direct_moe_prefill_fused(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    const MoePlanView& plan,
    const WeightSlot& gw,
    const WeightSlot& uw,
    const WeightSlot& dw,
    ::shelf::bf16_t* expert_out,
    uint32_t expert_out_stride,
    uint64_t expert_out_bytes,
    DirectWorkspace& ws,
    bool allow_down_pack,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        (ctx.exl3_accum == nullptr && ctx.exl3_dense == nullptr) ||
        !::shelf::kernel::detail::device_supports_gfx12_wmma() ||
        plan.tokens <= 16u ||
        static_cast<uint64_t>(plan.tokens) * plan.top_k < 128ull ||
        plan.group_capacity == 0u || plan.group_capacity > 65535u) {
        return false;
    }
    auto weight_ok = [&](const WeightSlot& w) {
        return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
            ::shelf::quantization::resolve_compute_policy(w.format, w.compute) ==
                ::shelf::quantization::ComputePolicy::Int8AccumI32 &&
            w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
            w.payload.exl3.svh != nullptr &&
            w.experts == plan.experts && w.experts >= 2u &&
            !w.payload.exl3.cpu_nmajor && w.exl3_rate_blocks() == nullptr &&
            w.k_padded == w.cols && (w.cols & 127u) == 0u && (w.rows & 127u) == 0u;
    };
    if (!weight_ok(gw) || !weight_ok(uw) || !weight_ok(dw)) return false;
    if (gw.rows != uw.rows || gw.cols != uw.cols || dw.cols != gw.rows ||
        gw.payload.exl3.ka != uw.payload.exl3.ka ||
        gw.payload.exl3.half_rate != uw.payload.exl3.half_rate ||
        gw.payload.exl3.exl3_mod4_packed != uw.payload.exl3.exl3_mod4_packed ||
        (gw.payload.exl3.exl3_mod4_packed != 0u) != (dw.payload.exl3.exl3_mod4_packed != 0u) ||
        (gw.payload.exl3.exl3_mod4_packed >> 2u) != (dw.payload.exl3.exl3_mod4_packed >> 2u)) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(uw.payload.exl3.svh) |
          uw.payload.exl3.svh_batch_stride_bytes) & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(dw.payload.exl3.suh) |
          dw.payload.exl3.suh_batch_stride_bytes) & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(gw.payload.exl3.svh) |
          gw.payload.exl3.svh_batch_stride_bytes) & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(dw.payload.exl3.svh) |
          dw.payload.exl3.svh_batch_stride_bytes) & 7u) != 0u) {
        return false;
    }
    const uint32_t gu_rate_x2 = 2u * gw.payload.exl3.ka + gw.payload.exl3.half_rate;
    if (gu_rate_x2 != 6u && gu_rate_x2 != 8u && gu_rate_x2 != 10u && gu_rate_x2 != 12u) {
        return false;
    }
    const uint32_t avg_expert_rows = moe_avg_expert_rows(plan.tokens, plan.top_k, plan.experts);
    const bool down_can_nt2 =
        (dw.rows % (::shelf::kernel::kExl3W16A16OutBlock * 2u)) == 0u &&
        dw.rows >= ::shelf::kernel::kExl3W16A16OutBlock * 8u &&
        ::shelf::quantization::exl3::exl3_mod4_axis(dw.payload.exl3.exl3_mod4_packed) !=
            ::shelf::quantization::exl3::kExl3Mod4AxisColN;
    const bool prefer_nt2_down =
        avg_expert_rows <= 96u &&
        (avg_expert_rows >= 16u || (avg_expert_rows >= 8u && plan.tokens >= 256u));
    const uint32_t auto_fuse = avg_expert_rows >= 192u
        ? ::shelf::kernel::kExl3GroupedPrefillFuse
        : (prefer_nt2_down
               ? 4u
               : (avg_expert_rows >= 28u
                      ? 6u
                      : (avg_expert_rows >= 16u ? 4u : ::shelf::kernel::kExl3GroupedFuse)));
    if (auto_fuse < 4u) return false;
    const uint32_t actual_fuse = auto_fuse >= 8u ? 8u : (auto_fuse >= 6u ? 6u : 4u);
    const uint32_t down_n_tiles = (actual_fuse == 4u && down_can_nt2) ? 2u : 1u;

    DirectWorkspace::Scope scope(ws);
    const uint32_t act_rows = plan.row_capacity;
    const uint64_t gu_code_bytes = static_cast<uint64_t>(act_rows) * gw.cols;
    const uint64_t gu_scale_bytes = static_cast<uint64_t>(act_rows) * (gw.cols / 128u) * sizeof(float);
    const uint64_t gu_aligned = (gu_code_bytes + 255ull) & ~uint64_t{255ull};
    const uint64_t gu_total = gu_aligned + gu_scale_bytes;
    const uint64_t down_code_bytes = static_cast<uint64_t>(act_rows) * dw.cols;
    const uint64_t down_scale_bytes = static_cast<uint64_t>(act_rows) * (dw.cols / 128u) * sizeof(float);
    const uint64_t down_aligned = (down_code_bytes + 255ull) & ~uint64_t{255ull};
    const uint64_t down_total = down_aligned + down_scale_bytes;
    const uint64_t go_bytes = static_cast<uint64_t>(act_rows) * gw.rows * sizeof(::shelf::bf16_t);

    auto gate_plane_res = ws.alloc_bytes(gu_total, 256u);
    if (!gate_plane_res.ok()) return false;
    uint8_t* const gate_codes = gate_plane_res.value();
    float* const gate_scales = reinterpret_cast<float*>(gate_codes + gu_aligned);

    auto go_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(act_rows) * gw.rows, 256u);
    if (!go_res.ok()) return false;
    ::shelf::bf16_t* const go_ptr = go_res.value();

    void* up_scratch = nullptr;
    uint64_t up_scratch_cap = 0u;
    bool reuse_gate_for_up = false;
    if (ctx.exl3_accum != nullptr && (reinterpret_cast<uintptr_t>(ctx.exl3_accum) & 15u) == 0u &&
        ctx.exl3_accum_bytes >= gu_total) {
        up_scratch = ctx.exl3_accum;
        up_scratch_cap = ctx.exl3_accum_bytes;
    } else if (ctx.exl3_dense != nullptr &&
               (reinterpret_cast<uintptr_t>(ctx.exl3_dense) & 15u) == 0u &&
               ctx.exl3_dense_bytes >= gu_total) {
        up_scratch = ctx.exl3_dense;
        up_scratch_cap = ctx.exl3_dense_bytes;
    } else {
        reuse_gate_for_up = true;
    }
    uint8_t* const up_codes = reuse_gate_for_up ? gate_codes : static_cast<uint8_t*>(up_scratch);
    float* const up_scales =
        reuse_gate_for_up ? gate_scales : reinterpret_cast<float*>(up_codes + gu_aligned);

    const uint64_t total_slots = static_cast<uint64_t>(plan.tokens) * plan.top_k;
    const uint64_t chunk_bound =
        static_cast<uint64_t>(plan.experts) +
        total_slots / (static_cast<uint64_t>(::shelf::kernel::kExl3W16A16RowTile) * actual_fuse);
    const uint32_t chunk_cap = static_cast<uint32_t>(
        std::min<uint64_t>({plan.group_capacity, total_slots, chunk_bound}));
    const uint64_t chunk_off = (gu_total + 255ull) & ~uint64_t{255ull};
    const uint64_t chunk_map_bytes =
        (static_cast<uint64_t>(chunk_cap) * sizeof(uint2) + 15ull) & ~uint64_t{15ull};
    const uint64_t chunk_total_bytes = chunk_map_bytes + sizeof(uint32_t);
    const uint64_t out_bytes =
        static_cast<uint64_t>(plan.row_capacity) * expert_out_stride * sizeof(::shelf::bf16_t);
    const uint64_t in_bytes =
        static_cast<uint64_t>(plan.tokens) * input_stride * sizeof(::shelf::bf16_t);
    const uintptr_t gp0 = reinterpret_cast<uintptr_t>(gate_codes);
    const uintptr_t up0 = reinterpret_cast<uintptr_t>(up_codes);
    const uintptr_t i0 = reinterpret_cast<uintptr_t>(input);
    const uintptr_t g0 = reinterpret_cast<uintptr_t>(go_ptr);
    const uintptr_t o0 = reinterpret_cast<uintptr_t>(expert_out);

    uint8_t* chunk_buf = nullptr;
    bool chunk_in_up = false;
    bool chunk_in_accum = false;
    bool chunk_in_dense = false;
    if (plan.experts <= 65535u && chunk_cap > 0u && chunk_cap < plan.group_capacity) {
        auto try_chunk_buf = [&](void* ptr, uint64_t cap) -> bool {
            if (ptr == nullptr || cap < chunk_total_bytes) return false;
            const uintptr_t cp0 = reinterpret_cast<uintptr_t>(ptr);
            if ((cp0 & 15u) != 0u) return false;
            if (span_overlap(cp0, cp0 + chunk_total_bytes, o0, o0 + out_bytes) ||
                span_overlap(cp0, cp0 + chunk_total_bytes, gp0, gp0 + gu_total) ||
                span_overlap(cp0, cp0 + chunk_total_bytes, g0, g0 + go_bytes) ||
                span_overlap(cp0, cp0 + chunk_total_bytes, i0, i0 + in_bytes) ||
                (!reuse_gate_for_up && span_overlap(cp0, cp0 + chunk_total_bytes, up0, up0 + gu_total))) {
                return false;
            }
            chunk_buf = static_cast<uint8_t*>(ptr);
            return true;
        };
        if (!reuse_gate_for_up && up_scratch_cap >= chunk_off + chunk_total_bytes &&
            try_chunk_buf(up_codes + chunk_off, up_scratch_cap - chunk_off)) {
            chunk_in_up = true;
        } else if (try_chunk_buf(ctx.exl3_accum, ctx.exl3_accum_bytes)) {
            chunk_in_accum = true;
        } else if (try_chunk_buf(ctx.exl3_dense, ctx.exl3_dense_bytes)) {
            chunk_in_dense = true;
        }
    }
    const bool use_chunk_map = chunk_buf != nullptr;
    uint2* const chunk_map_ptr = use_chunk_map ? reinterpret_cast<uint2*>(chunk_buf) : nullptr;
    uint32_t* const chunk_count_ptr =
        use_chunk_map ? reinterpret_cast<uint32_t*>(chunk_buf + chunk_map_bytes) : nullptr;
    const uintptr_t cm0 = use_chunk_map ? reinterpret_cast<uintptr_t>(chunk_buf) : 0u;
    const uint64_t cm_aligned = (chunk_total_bytes + 255ull) & ~uint64_t{255ull};
    const uint64_t up_span_total =
        (use_chunk_map && chunk_in_up) ? (chunk_off + chunk_total_bytes) : gu_total;

    if ((!reuse_gate_for_up && span_overlap(gp0, gp0 + gu_total, up0, up0 + up_span_total)) ||
        span_overlap(gp0, gp0 + gu_total, g0, g0 + go_bytes) ||
        (!reuse_gate_for_up && span_overlap(up0, up0 + up_span_total, g0, g0 + go_bytes)) ||
        span_overlap(i0, i0 + in_bytes, gp0, gp0 + gu_total) ||
        (!reuse_gate_for_up && span_overlap(i0, i0 + in_bytes, up0, up0 + up_span_total)) ||
        span_overlap(i0, i0 + in_bytes, g0, g0 + go_bytes)) {
        return false;
    }

    const bool can_fused_gu =
        !reuse_gate_for_up && use_chunk_map && (actual_fuse == 4u || actual_fuse == 6u) &&
        gw.payload.exl3.ka == uw.payload.exl3.ka &&
        gw.payload.exl3.half_rate == uw.payload.exl3.half_rate &&
        gw.payload.exl3.exl3_mod4_packed == uw.payload.exl3.exl3_mod4_packed;

    uint8_t* down_codes = nullptr;
    float* down_scales = nullptr;
    auto try_down_buf = [&](void* ptr, uint64_t cap_bytes, bool allow_gate_alias,
                            bool allow_go_alias) -> bool {
        if (ptr == nullptr || cap_bytes < down_total) return false;
        const uintptr_t dp0 = reinterpret_cast<uintptr_t>(ptr);
        if ((dp0 & 15u) != 0u) return false;
        if (span_overlap(dp0, dp0 + down_total, up0,
                         up0 + (reuse_gate_for_up ? gu_total : up_span_total)) ||
            (!allow_gate_alias && span_overlap(dp0, dp0 + down_total, gp0, gp0 + gu_total)) ||
            (!allow_go_alias && span_overlap(dp0, dp0 + down_total, g0, g0 + go_bytes)) ||
            span_overlap(dp0, dp0 + down_total, i0, i0 + in_bytes) ||
            span_overlap(dp0, dp0 + down_total, o0, o0 + out_bytes) ||
            (use_chunk_map && span_overlap(dp0, dp0 + down_total, cm0, cm0 + chunk_total_bytes))) {
            return false;
        }
        down_codes = static_cast<uint8_t*>(ptr);
        down_scales = reinterpret_cast<float*>(down_codes + down_aligned);
        return true;
    };

    bool have_down_buf = false;
    bool use_fused_gu = false;
    auto down_ws_res = ws.alloc_bytes(down_total, 256u);
    void* ws_down_ptr = down_ws_res.ok() ? down_ws_res.value() : nullptr;
    if (can_fused_gu) {
        if (ws_down_ptr != nullptr) have_down_buf = try_down_buf(ws_down_ptr, down_total, false, true);
        if (!have_down_buf) have_down_buf = try_down_buf(go_ptr, go_bytes, false, true);
        if (!have_down_buf && ctx.exl3_accum != nullptr) {
            const uint64_t off = chunk_in_accum ? cm_aligned : 0ull;
            if (ctx.exl3_accum_bytes > off) {
                have_down_buf = try_down_buf(
                    static_cast<uint8_t*>(ctx.exl3_accum) + off,
                    ctx.exl3_accum_bytes - off, false, true);
            }
        }
        if (!have_down_buf && ctx.exl3_dense != nullptr) {
            const uint64_t off = chunk_in_dense ? cm_aligned : 0ull;
            if (ctx.exl3_dense_bytes > off) {
                have_down_buf = try_down_buf(
                    static_cast<uint8_t*>(ctx.exl3_dense) + off,
                    ctx.exl3_dense_bytes - off, false, true);
            }
        }
        use_fused_gu = have_down_buf;
    }
    if (!have_down_buf) {
        if (ws_down_ptr != nullptr) have_down_buf = try_down_buf(ws_down_ptr, down_total, true, false);
        if (!have_down_buf && !reuse_gate_for_up) {
            have_down_buf = try_down_buf(gate_codes, gu_total, true, false);
        }
        if (!have_down_buf && ctx.exl3_accum != nullptr) {
            const uint64_t off = chunk_in_accum ? cm_aligned : 0ull;
            if (ctx.exl3_accum_bytes > off) {
                have_down_buf = try_down_buf(
                    static_cast<uint8_t*>(ctx.exl3_accum) + off,
                    ctx.exl3_accum_bytes - off, true, false);
            }
        }
        if (!have_down_buf && ctx.exl3_dense != nullptr) {
            const uint64_t off = chunk_in_dense ? cm_aligned : 0ull;
            if (ctx.exl3_dense_bytes > off) {
                have_down_buf = try_down_buf(
                    static_cast<uint8_t*>(ctx.exl3_dense) + off,
                    ctx.exl3_dense_bytes - off, true, false);
            }
        }
    }
    if (!have_down_buf) return false;

    const uint32_t* const g_expert = plan.arrays.hit_slot;
    const uint32_t* const g_rows = plan.arrays.hit_rows;
    const uint32_t* const g_count = plan.arrays.hit_count;
    const uint32_t* const g_base = plan.arrays.hit_base;
    const uint32_t* const e_begin = plan.arrays.hit_expert_group_begin;

    hipError_t herr = ::shelf::kernel::launch_exl3_grouped_activate_pair(
        input, gw.payload.exl3.suh, reuse_gate_for_up ? nullptr : uw.payload.exl3.suh,
        gate_codes, gate_scales,
        reuse_gate_for_up ? nullptr : up_codes,
        reuse_gate_for_up ? nullptr : up_scales,
        g_expert, g_rows, g_count, g_base, plan.arrays.row_token,
        act_rows, gw.cols, input_stride,
        gw.payload.exl3.suh_batch_stride_bytes,
        reuse_gate_for_up ? 0u : uw.payload.exl3.suh_batch_stride_bytes,
        stream, e_begin, chunk_map_ptr, chunk_count_ptr,
        use_chunk_map ? actual_fuse : 0u, use_chunk_map ? chunk_cap : 0u,
        nullptr, nullptr, 0u, 0u);
    if (herr != hipSuccess) {
        return Status::hip_error("direct moe prefill activate pair launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    }

    const ::shelf::kernel::Exl3GroupedChunkMap chunk_view{
        chunk_map_ptr, chunk_count_ptr, use_chunk_map ? actual_fuse : 0u};
    const uint32_t gemm_grid_z = use_chunk_map ? chunk_cap : plan.group_capacity;

    ::shelf::kernel::Exl3GemmArgs gate_args{};
    gate_args.trellis = gw.payload.exl3.codes;
    gate_args.suh = gw.payload.exl3.suh;
    gate_args.svh = gw.payload.exl3.svh;
    gate_args.input = input;
    gate_args.output = go_ptr;
    gate_args.rows = ::shelf::kernel::kExl3W16A16RowTile;
    gate_args.out_features = gw.rows;
    gate_args.k = gw.cols;
    gate_args.input_row_stride = input_stride;
    gate_args.output_row_stride = gw.rows;
    gate_args.output_dtype = 0u;
    gate_args.ka = gw.payload.exl3.ka;
    gate_args.half = gw.payload.exl3.half_rate;
    gate_args.groups = actual_fuse;
    gate_args.group_expert = g_expert;
    gate_args.group_rows = g_rows;
    gate_args.group_count = g_count;
    gate_args.expert_group_begin = e_begin;
    gate_args.row_token = plan.arrays.row_token;
    gate_args.group_row_base = g_base;
    gate_args.pre_rotated_codes = gate_codes;
    gate_args.pre_rotated_scales = gate_scales;
    gate_args.trellis_batch_stride = gw.payload.exl3.codes_batch_stride_bytes;
    gate_args.suh_batch_stride = gw.payload.exl3.suh_batch_stride_bytes;
    gate_args.svh_batch_stride = gw.payload.exl3.svh_batch_stride_bytes;
    gate_args.exl3_mod4_packed = gw.payload.exl3.exl3_mod4_packed;

    ::shelf::kernel::Exl3GemmArgs up_args = gate_args;
    up_args.trellis = uw.payload.exl3.codes;
    up_args.suh = uw.payload.exl3.suh;
    up_args.svh = uw.payload.exl3.svh;
    up_args.out_features = uw.rows;
    up_args.k = uw.cols;
    up_args.ka = uw.payload.exl3.ka;
    up_args.half = uw.payload.exl3.half_rate;
    up_args.pre_rotated_codes = up_codes;
    up_args.pre_rotated_scales = up_scales;
    up_args.trellis_batch_stride = uw.payload.exl3.codes_batch_stride_bytes;
    up_args.suh_batch_stride = uw.payload.exl3.suh_batch_stride_bytes;
    up_args.svh_batch_stride = uw.payload.exl3.svh_batch_stride_bytes;
    up_args.exl3_mod4_packed = uw.payload.exl3.exl3_mod4_packed;

    if (use_fused_gu) {
        herr = ::shelf::kernel::launch_exl3_mul24_grouped_prerot_gate_up_swiglu_activate(
            gate_args, up_args, dw.payload.exl3.suh, dw.payload.exl3.suh_batch_stride_bytes,
            down_codes, down_scales, 0u, 1u,
            gw.rows / ::shelf::kernel::kExl3W16A16OutBlock, gemm_grid_z, stream, chunk_view);
        if (herr != hipSuccess) {
            return Status::hip_error("direct moe prefill gu swiglu activate launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
    } else {
        herr = ::shelf::kernel::launch_exl3_mul24_grouped(
            gate_args, 1u, gw.rows / ::shelf::kernel::kExl3W16A16OutBlock,
            gemm_grid_z, stream, chunk_view);
        if (herr != hipSuccess) {
            return Status::hip_error("direct moe prefill gate launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
        if (reuse_gate_for_up) {
            herr = ::shelf::kernel::launch_exl3_grouped_activate_pair(
                input, uw.payload.exl3.suh, nullptr,
                up_codes, up_scales, nullptr, nullptr,
                g_expert, g_rows, g_count, g_base, plan.arrays.row_token,
                act_rows, uw.cols, input_stride,
                uw.payload.exl3.suh_batch_stride_bytes, 0u,
                stream, nullptr, nullptr, nullptr, 0u, 0u,
                nullptr, nullptr, 0u, 0u);
            if (herr != hipSuccess) {
                return Status::hip_error("direct moe prefill up activate launch",
                                         hipGetErrorString(herr), __FILE__, __LINE__);
            }
        }
        herr = ::shelf::kernel::launch_exl3_mul24_grouped_prerot_up_swiglu_activate(
            up_args, go_ptr, gw.rows, dw.payload.exl3.suh,
            dw.payload.exl3.suh_batch_stride_bytes, down_codes, down_scales, 0u,
            uw.rows / ::shelf::kernel::kExl3W16A16OutBlock, gemm_grid_z, stream, chunk_view);
        if (herr != hipSuccess) {
            return Status::hip_error("direct moe prefill up swiglu activate launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
    }

    const uint32_t down_rate_x2 = 2u * dw.payload.exl3.ka + dw.payload.exl3.half_rate;
    bool fuse_down_combine = false;
    void* packed_bf16_ptr = nullptr;
    int32_t* packed_row_dst_ptr = nullptr;
    float* packed_weight_ptr = nullptr;
    uint32_t* packed_tok_cnt_ptr = nullptr;
    if (allow_down_pack && ctx.cpu_projection == 0u && !ctx.moe_down_packed_active &&
        (reinterpret_cast<uintptr_t>(expert_out) & 15u) == 0u &&
        (dw.rows & 7u) == 0u && plan.top_k > 0u &&
        plan.top_k <= ::shelf::kernel::kMoeRouterMaxTopK &&
        plan.tokens <= INT32_MAX / plan.top_k &&
        (down_rate_x2 == 6u || down_rate_x2 == 8u || down_rate_x2 == 10u || down_rate_x2 == 12u) &&
        plan.arrays.sel_weight != nullptr && plan.arrays.slot_row_of != nullptr) {
        const uint64_t total_slots64 = static_cast<uint64_t>(plan.tokens) * plan.top_k;
        const uint64_t pk_bytes = total_slots64 * dw.rows * sizeof(::shelf::bf16_t);
        const uint64_t pk_aligned = (pk_bytes + 255ull) & ~uint64_t{255ull};
        const uint64_t dst_bytes =
            (static_cast<uint64_t>(plan.row_capacity) * sizeof(int32_t) + 255ull) & ~uint64_t{255ull};
        const uint64_t wt_bytes =
            (total_slots64 * sizeof(float) + 255ull) & ~uint64_t{255ull};
        const uint64_t cnt_bytes = static_cast<uint64_t>(plan.tokens) * sizeof(uint32_t);
        const uint64_t meta_total = dst_bytes + wt_bytes + cnt_bytes;
        const uint64_t avail_bytes = std::min<uint64_t>(expert_out_bytes, out_bytes);
        if (avail_bytes >= pk_aligned && meta_total <= avail_bytes - pk_aligned) {
            fuse_down_combine = true;
            auto* base_u8 = reinterpret_cast<uint8_t*>(expert_out);
            packed_bf16_ptr = base_u8;
            packed_row_dst_ptr = reinterpret_cast<int32_t*>(base_u8 + pk_aligned);
            packed_weight_ptr = reinterpret_cast<float*>(base_u8 + pk_aligned + dst_bytes);
            packed_tok_cnt_ptr =
                reinterpret_cast<uint32_t*>(base_u8 + pk_aligned + dst_bytes + wt_bytes);
        }
    }

    ::shelf::kernel::Exl3GemmArgs down_args{};
    down_args.trellis = dw.payload.exl3.codes;
    down_args.suh = dw.payload.exl3.suh;
    down_args.svh = dw.payload.exl3.svh;
    down_args.input = go_ptr;
    down_args.output = expert_out;
    down_args.rows = ::shelf::kernel::kExl3W16A16RowTile;
    down_args.out_features = dw.rows;
    down_args.k = dw.cols;
    down_args.input_row_stride = dw.cols;
    down_args.output_row_stride = expert_out_stride;
    down_args.output_dtype = 0u;
    down_args.ka = dw.payload.exl3.ka;
    down_args.half = dw.payload.exl3.half_rate;
    down_args.groups = actual_fuse;
    down_args.group_expert = g_expert;
    down_args.group_rows = g_rows;
    down_args.group_count = g_count;
    down_args.expert_group_begin = e_begin;
    down_args.row_token = nullptr;
    down_args.group_row_base = g_base;
    down_args.pre_rotated_codes = down_codes;
    down_args.pre_rotated_scales = down_scales;
    down_args.trellis_batch_stride = dw.payload.exl3.codes_batch_stride_bytes;
    down_args.suh_batch_stride = dw.payload.exl3.suh_batch_stride_bytes;
    down_args.svh_batch_stride = dw.payload.exl3.svh_batch_stride_bytes;
    down_args.exl3_mod4_packed = dw.payload.exl3.exl3_mod4_packed;

    if (fuse_down_combine) {
        herr = ::shelf::kernel::launch_exl3_grouped_combine_prep(
            packed_row_dst_ptr, packed_weight_ptr, packed_tok_cnt_ptr,
            plan.arrays.sel_weight, plan.arrays.slot_row_of,
            plan.tokens, plan.top_k, plan.row_capacity, stream);
        if (herr != hipSuccess) {
            return Status::hip_error("direct moe prefill down combine prep launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
        ::shelf::kernel::Exl3GroupedCombineEpilogue epilogue{};
        epilogue.packed_bf16 = packed_bf16_ptr;
        epilogue.row_dst_slot = packed_row_dst_ptr;
        epilogue.max_dst_slots = plan.tokens * plan.top_k;
        epilogue.row_stride = dw.rows;
        epilogue.row_capacity = plan.row_capacity;
        herr = ::shelf::kernel::launch_exl3_mul24_grouped_prerot_down_combine(
            down_args, epilogue, down_n_tiles,
            dw.rows / (::shelf::kernel::kExl3W16A16OutBlock * down_n_tiles),
            gemm_grid_z, stream, chunk_view);
        if (herr != hipSuccess) {
            return Status::hip_error("direct moe prefill down combine launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
        ctx.moe_down_packed_active = true;
        ctx.moe_down_packed_slot = kDirectMoePackedSlot;
        ctx.moe_down_packed_bf16 = packed_bf16_ptr;
        ctx.moe_down_packed_weight = packed_weight_ptr;
        ctx.moe_down_packed_tok_count = packed_tok_cnt_ptr;
        ctx.moe_down_packed_tokens = plan.tokens;
        ctx.moe_down_packed_top_k = plan.top_k;
        ctx.moe_down_packed_stride = dw.rows;
    } else {
        herr = ::shelf::kernel::launch_exl3_mul24_grouped(
            down_args, down_n_tiles,
            dw.rows / (::shelf::kernel::kExl3W16A16OutBlock * down_n_tiles),
            gemm_grid_z, stream, chunk_view);
        if (herr != hipSuccess) {
            return Status::hip_error("direct moe prefill down launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
    }
    const uint32_t routed_launches =
        (use_fused_gu ? 3u : (reuse_gate_for_up ? 5u : 4u)) + (fuse_down_combine ? 2u : 0u);
    record_physical_launch(routed_launches);
    for (uint32_t i = 0u; i < 4u; ++i) record_optimized_op();
    return true;
}

}  // namespace

Result<MoePlanView> make_direct_moe_plan(
    uint8_t* scratch_base,
    uint64_t scratch_bytes,
    uint32_t max_tokens,
    uint32_t actual_tokens,
    uint32_t experts,
    uint32_t top_k) {
    if (scratch_base == nullptr) return bad("direct moe plan: scratch base null");
    const uint32_t tokens = actual_tokens != 0u ? actual_tokens : 1u;
    const uint32_t cap_tokens = std::max(max_tokens, tokens);
    const MoePlanScratch capacity = MoePlanScratch::make(cap_tokens, experts, top_k);
    if (!capacity.valid()) return bad("direct moe plan: scratch layout invalid");
    if (scratch_bytes < capacity.bytes()) return bad("direct moe plan: scratch buffer too small");
    MoePlanView view;
    view.tokens = tokens;
    view.experts = experts;
    view.top_k = top_k;
    view.group_capacity = ::shelf::runtime::grouped_row_tile_count(tokens, {experts, top_k});
    view.row_capacity = ::shelf::runtime::grouped_row_capacity(tokens, {experts, top_k});
    uint32_t* base = reinterpret_cast<uint32_t*>(scratch_base);
    view.arrays.sel_expert = reinterpret_cast<int32_t*>(base + capacity.sel_expert_offset);
    view.arrays.sel_weight = reinterpret_cast<float*>(base + capacity.sel_weight_offset);
    view.arrays.tile_counts = base + capacity.tile_counts_offset;
    view.arrays.expert_row_begin = base + capacity.expert_row_begin_offset;
    view.arrays.tile_base = base + capacity.tile_base_offset;
    view.arrays.expert_group_begin = base + capacity.expert_group_begin_offset;
    view.arrays.group_expert = base + capacity.group_expert_offset;
    view.arrays.group_rows = base + capacity.group_rows_offset;
    view.arrays.group_count = base + capacity.group_count_offset;
    view.arrays.row_token = reinterpret_cast<int32_t*>(base + capacity.row_token_offset);
    view.arrays.slot_row_of = reinterpret_cast<int32_t*>(base + capacity.slot_row_of_offset);
    view.arrays.hit_slot = base + capacity.hit_slot_offset;
    view.arrays.hit_rows = base + capacity.hit_rows_offset;
    view.arrays.hit_base = base + capacity.hit_base_offset;
    view.arrays.hit_count = base + capacity.hit_count_offset;
    view.arrays.miss_slot = base + capacity.miss_slot_offset;
    view.arrays.miss_rows = base + capacity.miss_rows_offset;
    view.arrays.miss_base = base + capacity.miss_base_offset;
    view.arrays.miss_count = base + capacity.miss_count_offset;
    view.arrays.hit_expert_group_begin = base + capacity.hit_expert_group_begin_offset;
    view.arrays.miss_expert_group_begin = base + capacity.miss_expert_group_begin_offset;
    return view;
}

Status direct_moe_plan(
    const float* router_logits,
    uint32_t logits_row_stride,
    const MoePlanView& plan,
    const int32_t* expert_slot_map,
    uint32_t* route_freq,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (router_logits == nullptr || logits_row_stride < plan.experts) {
        return bad("direct moe plan: invalid router logits");
    }
    ctx.cpu_expert_slots = expert_slot_map;
    if (plan.tokens <= 16u && expert_slot_map == nullptr &&
        ctx.value_trace == nullptr && ctx.layer_override_count == 0u) {
        if (plan.experts == 256u && plan.top_k == 8u) {
            const hipError_t err = ::shelf::kernel::launch_moe_decode_plan(
                router_logits, logits_row_stride, plan.arrays, plan.tokens,
                ctx.error_word, route_freq, stream);
            if (err != hipSuccess) {
                return Status::hip_error("direct moe decode plan", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
            record_physical_launch(1u);
            for (unsigned i = 0u; i < 3u; ++i) record_optimized_op();
            return Status::make_ok();
        }
        if (plan.experts == 512u && plan.top_k <= 16u && plan.top_k > 0u) {
            const hipError_t err = ::shelf::kernel::launch_moe_decode_plan_512(
                router_logits, logits_row_stride, plan.arrays, plan.tokens,
                plan.top_k, ctx.error_word, route_freq, stream);
            if (err == hipSuccess) {
                record_physical_launch(1u);
                for (unsigned i = 0u; i < 3u; ++i) record_optimized_op();
                return Status::make_ok();
            }
            if (err != hipErrorNotSupported) {
                return Status::hip_error("direct moe decode plan 512", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
    }
    if (plan.tokens == 1u && expert_slot_map == nullptr && route_freq == nullptr &&
        ctx.value_trace == nullptr && ctx.layer_override_count == 0u &&
        ctx.num_prefill_requests == 0u && ctx.num_verify_requests == 0u &&
        plan.experts > 0u && plan.experts <= ::shelf::kernel::kMoeRouterMaxExperts &&
        plan.top_k > 0u && plan.top_k <= ::shelf::kernel::kMoeRouterMaxTopK &&
        plan.group_capacity >= std::min(plan.top_k, plan.experts) &&
        !(plan.experts == 512u && plan.top_k <= 16u)) {
        const auto& a = plan.arrays;
        const hipError_t herr = ::shelf::kernel::launch_moe_one_row_router_plan(
            router_logits, logits_row_stride, a.sel_expert, a.sel_weight,
            a.tile_counts, a.expert_row_begin, a.tile_base, a.expert_group_begin, a.group_expert,
            a.group_rows, a.group_count, a.row_token, a.slot_row_of, a.hit_slot, a.hit_rows,
            a.hit_base, a.hit_count, a.hit_expert_group_begin, a.miss_count,
            plan.experts, plan.top_k, plan.group_capacity, ctx.error_word, stream);
        if (herr == hipSuccess) {
            record_physical_launch(1u);
            for (unsigned i = 0u; i < 3u; ++i) record_optimized_op();
            return Status::make_ok();
        }
        if (herr != hipErrorNotSupported) {
            return Status::hip_error("direct moe one row router plan", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
    }

    const uint32_t tile_count_elems =
        plan.experts * ::shelf::kernel::moe_slot_tile_count(plan.tokens);
    hipError_t herr = hipMemsetAsync(
        plan.arrays.tile_counts, 0, static_cast<std::size_t>(tile_count_elems) * sizeof(uint32_t),
        stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct moe plan zero tile_counts", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    herr = ::shelf::kernel::launch_moe_router(
        router_logits, logits_row_stride, plan.arrays.sel_expert, plan.arrays.sel_weight,
        plan.arrays.tile_counts, plan.tokens, plan.experts, plan.top_k, ctx.error_word, stream,
        route_freq);
    if (herr != hipSuccess) {
        return Status::hip_error("direct moe router launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();

    const auto& a = plan.arrays;
    if (plan.tokens <= ::shelf::kernel::kMoeSlotTileTokens * 4u &&
        ctx.value_trace == nullptr && ctx.layer_override_count == 0u) {
        herr = ::shelf::kernel::launch_moe_slot_scan_scatter_split(
            a.tile_counts, a.expert_row_begin, a.tile_base, a.expert_group_begin, a.group_expert,
            a.group_rows, a.group_count, a.row_token, expert_slot_map, a.hit_slot, a.hit_rows,
            a.hit_base, a.hit_count, a.miss_slot, a.miss_rows, a.miss_base, a.miss_count,
            a.hit_expert_group_begin, a.miss_expert_group_begin, a.sel_expert, a.slot_row_of,
            plan.tokens, plan.experts, plan.top_k, stream);
        if (herr == hipSuccess) {
            record_physical_launch(1u);
            record_optimized_op();
            record_optimized_op();
            return Status::make_ok();
        }
        if (herr != hipErrorNotSupported) {
            return Status::hip_error("direct moe plan scan scatter", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
    }

    herr = ::shelf::kernel::launch_moe_slot_scan_split(
        a.tile_counts, a.expert_row_begin, a.tile_base, a.expert_group_begin, a.group_expert,
        a.group_rows, a.group_count, a.row_token, expert_slot_map, a.hit_slot, a.hit_rows,
        a.hit_base, a.hit_count, a.miss_slot, a.miss_rows, a.miss_base, a.miss_count,
        a.hit_expert_group_begin, a.miss_expert_group_begin,
        plan.tokens, plan.experts, plan.top_k, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct moe plan scan", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    herr = ::shelf::kernel::launch_moe_slot_scatter(
        a.sel_expert, a.tile_base, a.expert_row_begin, a.expert_group_begin, a.row_token,
        a.slot_row_of, plan.tokens, plan.experts, plan.top_k, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct moe plan scatter", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(2u);
    record_optimized_op();
    record_optimized_op();
    return Status::make_ok();
}

Status direct_moe_routed_ffn(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    const MoePlanView& plan,
    const WeightSlot& w_gate,
    const WeightSlot& w_up,
    const WeightSlot& w_down,
    const WeightSlot* w_gate_host,
    const WeightSlot* w_up_host,
    const WeightSlot* w_down_host,
    ::shelf::bf16_t* expert_out,
    uint32_t expert_out_row_stride,
    uint64_t expert_out_bytes,
    uint8_t* scratch_base,
    uint64_t scratch_bytes,
    bool allow_down_pack,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    DirectWorkspace ws(scratch_base, scratch_bytes);
    const uint32_t inter = w_gate.rows;
    const uint32_t hidden = w_gate.cols;
    const bool has_host = (w_gate_host != nullptr || w_up_host != nullptr || w_down_host != nullptr);

    if (w_gate.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
        w_up.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
        w_down.format == ::shelf::quantization::WeightFormat::Exl3Mul24) {
        if (!has_host) {
            auto pf = try_direct_moe_prefill_fused(
                input, input_row_stride, plan, w_gate, w_up, w_down,
                expert_out, expert_out_row_stride, expert_out_bytes,
                ws, allow_down_pack, ctx, stream);
            if (!pf.ok()) return pf.status();
            if (pf.value()) return Status::make_ok();

            const uint32_t max_fused_rows = ctx.num_prefill_requests == 0u ? 64u : 16u;
            const bool b1_ok =
                moe_b1_opt_enabled() && plan.tokens == 1u && plan.top_k == 8u &&
                ctx.num_prefill_requests == 0u && ctx.num_verify_requests == 0u &&
                ctx.value_trace == nullptr && ctx.layer_override_count == 0u &&
                hidden == moe_b1_gate_up::kH && inter == moe_b1_gate_up::kI &&
                w_gate.payload.exl3.ka == 4u && w_gate.payload.exl3.half_rate == 0u &&
                w_up.payload.exl3.ka == 4u && w_up.payload.exl3.half_rate == 0u &&
                !w_gate.payload.exl3.cpu_nmajor && !w_up.payload.exl3.cpu_nmajor &&
                w_gate.exl3_rate_blocks() == nullptr && w_up.exl3_rate_blocks() == nullptr &&
                ::shelf::kernel::detail::device_supports_gfx12_wmma();
            if (b1_ok) {
                DirectWorkspace::Scope scope(ws);
                auto go_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
                auto uo_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
                auto ao_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
                if (go_res.ok() && uo_res.ok() && ao_res.ok()) {
                    auto mk = [&](const WeightSlot& w, void* out_ptr) {
                        ::shelf::kernel::Exl3GemmArgs a{};
                        a.trellis = w.payload.exl3.codes;
                        a.suh = w.payload.exl3.suh;
                        a.svh = w.payload.exl3.svh;
                        a.input = input;
                        a.output = out_ptr;
                        a.rows = moe_b1_gate_up::kRowTile;
                        a.out_features = inter;
                        a.k = hidden;
                        a.input_row_stride = input_row_stride;
                        a.output_row_stride = inter;
                        a.output_dtype = 0u;
                        a.ka = w.payload.exl3.ka;
                        a.half = w.payload.exl3.half_rate;
                        a.groups = 1u;
                        a.group_expert = plan.arrays.hit_slot;
                        a.group_rows = plan.arrays.hit_rows;
                        a.group_count = plan.arrays.hit_count;
                        a.expert_group_begin = plan.arrays.expert_group_begin;
                        a.row_token = plan.arrays.row_token;
                        a.group_row_base = plan.arrays.hit_base;
                        a.trellis_batch_stride = w.payload.exl3.codes_batch_stride_bytes;
                        a.suh_batch_stride = w.payload.exl3.suh_batch_stride_bytes;
                        a.svh_batch_stride = w.payload.exl3.svh_batch_stride_bytes;
                        a.exl3_mod4_packed = w.payload.exl3.exl3_mod4_packed;
                        return a;
                    };
                    const dim3 grid(inter / moe_b1_gate_up::kOutBlock, 1u, plan.group_capacity);
                    moe_b1_gate_up::one_row_gate_up_swiglu_kernel<<<grid, 512u, 0, stream>>>(
                        mk(w_gate, go_res.value()), mk(w_up, uo_res.value()), ao_res.value(), inter);
                    const hipError_t herr = hipGetLastError();
                    if (herr != hipSuccess) {
                        return Status::hip_error("direct moe b1 gu swiglu", hipGetErrorString(herr),
                                                 __FILE__, __LINE__);
                    }
                    record_physical_launch(1u);
                    for (unsigned k = 0u; k < 3u; ++k) record_optimized_op();
                    return direct_launch_exl3_grouped_one(
                        ao_res.value(), inter, false, plan, w_down, nullptr,
                        expert_out, expert_out_row_stride, nullptr, nullptr, nullptr,
                        false, ctx, stream);
                }
            }

            const uint32_t rate_x2 = 2u * w_gate.payload.exl3.ka + w_gate.payload.exl3.half_rate;
            const bool grouped_gu_ok =
                plan.tokens >= 1u && plan.tokens <= max_fused_rows &&
                plan.group_capacity > 0u && plan.group_capacity <= 65535u &&
                ctx.value_trace == nullptr && ctx.layer_override_count == 0u &&
                !w_gate.payload.exl3.cpu_nmajor && !w_up.payload.exl3.cpu_nmajor &&
                w_gate.exl3_rate_blocks() == nullptr && w_up.exl3_rate_blocks() == nullptr &&
                w_gate.payload.exl3.ka == w_up.payload.exl3.ka &&
                w_gate.payload.exl3.half_rate == w_up.payload.exl3.half_rate &&
                w_gate.payload.exl3.exl3_mod4_packed == w_up.payload.exl3.exl3_mod4_packed &&
                (rate_x2 == 6u || rate_x2 == 8u || rate_x2 == 10u || rate_x2 == 12u);
            if (grouped_gu_ok) {
                DirectWorkspace::Scope scope(ws);
                auto ao_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
                if (ao_res.ok()) {
                    auto mk = [&](const WeightSlot& w) {
                        ::shelf::kernel::Exl3GemmArgs a{};
                        a.nmajor = w.payload.exl3.cpu_nmajor;
                        a.trellis = w.payload.exl3.codes;
                        a.suh = w.payload.exl3.suh;
                        a.svh = w.payload.exl3.svh;
                        a.input = input;
                        a.out_features = w.rows;
                        a.k = w.cols;
                        a.input_row_stride = input_row_stride;
                        a.ka = w.payload.exl3.ka;
                        a.half = w.payload.exl3.half_rate;
                        a.group_expert = plan.arrays.hit_slot;
                        a.group_rows = plan.arrays.hit_rows;
                        a.group_count = plan.arrays.hit_count;
                        a.row_token = plan.arrays.row_token;
                        a.group_row_base = plan.arrays.hit_base;
                        a.trellis_batch_stride = w.payload.exl3.codes_batch_stride_bytes;
                        a.suh_batch_stride = w.payload.exl3.suh_batch_stride_bytes;
                        a.svh_batch_stride = w.payload.exl3.svh_batch_stride_bytes;
                        a.exl3_mod4_packed = w.payload.exl3.exl3_mod4_packed;
                        return a;
                    };
                    float* split_partial = nullptr;
                    uint64_t split_partial_bytes = 0u;
                    if (ctx.exl3_accum != nullptr && ctx.exl3_accum_bytes != 0u) {
                        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ctx.exl3_accum);
                        const uintptr_t p1 = p0 + ctx.exl3_accum_bytes;
                        const uintptr_t i0 = reinterpret_cast<uintptr_t>(input);
                        const uint64_t ib = static_cast<uint64_t>(plan.tokens) * input_row_stride * 2ull;
                        const uintptr_t a0 = reinterpret_cast<uintptr_t>(ao_res.value());
                        const uint64_t ab = static_cast<uint64_t>(plan.row_capacity) * inter * 2ull;
                        if (!span_overlap(p0, p1, i0, i0 + ib) && !span_overlap(p0, p1, a0, a0 + ab)) {
                            split_partial = static_cast<float*>(ctx.exl3_accum);
                            split_partial_bytes = ctx.exl3_accum_bytes;
                        }
                    }
                    const hipError_t herr = ::shelf::kernel::launch_exl3_mul24_grouped_gate_up_swiglu(
                        mk(w_gate), mk(w_up), ao_res.value(), inter, 0u, plan.group_capacity, 1u,
                        stream, split_partial, split_partial_bytes, plan.tokens);
                    if (herr == hipSuccess) {
                        record_physical_launch(1u);
                        for (unsigned k = 0u; k < 3u; ++k) record_optimized_op();
                        uint8_t* down_pre_codes = nullptr;
                        float* down_pre_scales = nullptr;
                        if (static_cast<uint64_t>(plan.tokens) * plan.top_k >= 128u) {
                            const uint64_t cbytes = static_cast<uint64_t>(plan.row_capacity) * inter;
                            const uint64_t sbytes =
                                static_cast<uint64_t>(plan.row_capacity) * (inter / 128u) * sizeof(float);
                            const uint64_t aligned = (cbytes + 255ull) & ~255ull;
                            auto dp = ws.alloc_bytes(aligned + sbytes, 256u);
                            if (dp.ok()) {
                                down_pre_codes = dp.value();
                                down_pre_scales = reinterpret_cast<float*>(down_pre_codes + aligned);
                            }
                        }
                        return direct_launch_exl3_grouped_one(
                            ao_res.value(), inter, false, plan, w_down, nullptr,
                            expert_out, expert_out_row_stride, down_pre_codes, down_pre_scales,
                            nullptr, false, ctx, stream);
                    }
                    if (herr != hipErrorNotSupported) {
                        return Status::hip_error("direct moe grouped gu swiglu",
                                                 hipGetErrorString(herr), __FILE__, __LINE__);
                    }
                }
            }
        }

        const bool cpu =
            w_gate.payload.exl3.cpu_nmajor && ctx.cpu_moe != nullptr &&
            plan.tokens <= CpuMoe::max_rows &&
            ctx.value_trace == nullptr && ctx.layer_override_count == 0u;
        if (cpu) {
            if (ctx.cpu_expert_slots == nullptr || w_gate_host == nullptr ||
                w_up_host == nullptr || w_down_host == nullptr) {
                return bad("direct CPU MoE projection plan");
            }
            auto job = ctx.cpu_moe->job(*w_gate_host, *w_up_host, *w_down_host);
            if (!job.ok()) return job.status();
            ctx.cpu_split = plan.tokens > CpuMoe::decode_rows;
            Status st = ctx.cpu_moe->publish(
                job.value(), ctx.cpu_split, plan.tokens, plan.top_k, plan.experts, hidden,
                input, input_row_stride, plan.arrays.sel_expert, plan.arrays.sel_weight,
                ctx.cpu_expert_slots, stream);
            if (!st.ok()) return st;
        }

        DirectWorkspace::Scope scope(ws);
        auto go_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
        if (!go_res.ok()) return go_res.status();
        auto uo_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
        if (!uo_res.ok()) return uo_res.status();

        uint8_t* gu_pre_codes = nullptr;
        float* gu_pre_scales = nullptr;
        if (static_cast<uint64_t>(plan.tokens) * plan.top_k >= 128u) {
            const uint64_t cbytes = static_cast<uint64_t>(plan.row_capacity) * hidden;
            const uint64_t sbytes =
                static_cast<uint64_t>(plan.row_capacity) * (hidden / 128u) * sizeof(float);
            const uint64_t aligned = (cbytes + 255ull) & ~255ull;
            auto gp = ws.alloc_bytes(aligned + sbytes, 256u);
            if (gp.ok()) {
                gu_pre_codes = gp.value();
                gu_pre_scales = reinterpret_cast<float*>(gu_pre_codes + aligned);
            }
        }
        if (cpu) ctx.cpu_projection = 1u;
        Status st = direct_launch_exl3_grouped_one(
            input, input_row_stride, true, plan, w_gate, w_gate_host,
            go_res.value(), inter, gu_pre_codes, gu_pre_scales, nullptr, cpu, ctx, stream);
        if (!st.ok()) return st;
        if (cpu) ctx.cpu_projection = 2u;
        st = direct_launch_exl3_grouped_one(
            input, input_row_stride, true, plan, w_up, w_up_host,
            uo_res.value(), inter, gu_pre_codes, gu_pre_scales, nullptr, cpu, ctx, stream);
        if (!st.ok()) return st;

        uint8_t* down_pre_codes = nullptr;
        float* down_pre_scales = nullptr;
        if (static_cast<uint64_t>(plan.tokens) * plan.top_k >= 128u) {
            const uint64_t cbytes = static_cast<uint64_t>(plan.row_capacity) * inter;
            const uint64_t sbytes =
                static_cast<uint64_t>(plan.row_capacity) * (inter / 128u) * sizeof(float);
            const uint64_t aligned = (cbytes + 255ull) & ~255ull;
            if (gu_pre_codes != nullptr &&
                static_cast<uint64_t>(plan.row_capacity) * hidden >= cbytes) {
                down_pre_codes = gu_pre_codes;
                down_pre_scales = reinterpret_cast<float*>(down_pre_codes + aligned);
            } else {
                auto dp = ws.alloc_bytes(aligned + sbytes, 256u);
                if (dp.ok()) {
                    down_pre_codes = dp.value();
                    down_pre_scales = reinterpret_cast<float*>(down_pre_codes + aligned);
                }
            }
        }
        if (down_pre_codes != nullptr && ctx.value_trace == nullptr &&
            ctx.layer_override_count == 0u) {
            MoeSwigluProducer sw{};
            sw.found = true;
            sw.gate = go_res.value();
            sw.up = uo_res.value();
            sw.gate_row_stride = inter;
            sw.up_row_stride = inter;
            sw.rows = plan.row_capacity;
            sw.features = inter;
            sw.bf16_intermediate = false;
            if (cpu) ctx.cpu_projection = 3u;
            return direct_launch_exl3_grouped_one(
                go_res.value(), inter, false, plan, w_down, w_down_host,
                expert_out, expert_out_row_stride, down_pre_codes, down_pre_scales,
                &sw, cpu, ctx, stream);
        }
        auto ao_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
        if (!ao_res.ok()) return ao_res.status();
        st = direct_swiglu_bf16(go_res.value(), inter, uo_res.value(), inter,
                                ao_res.value(), inter, plan.row_capacity, inter, stream, false);
        if (!st.ok()) return st;
        if (cpu) ctx.cpu_projection = 3u;
        return direct_launch_exl3_grouped_one(
            ao_res.value(), inter, false, plan, w_down, w_down_host,
            expert_out, expert_out_row_stride, down_pre_codes, down_pre_scales,
            nullptr, cpu, ctx, stream);
    }

    if (w_gate.format == ::shelf::quantization::WeightFormat::Bf16) {
        DirectWorkspace::Scope scope(ws);
        auto go_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
        if (!go_res.ok()) return go_res.status();
        auto uo_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
        if (!uo_res.ok()) return uo_res.status();
        auto ao_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
        if (!ao_res.ok()) return ao_res.status();
        auto run_bf16 = [&](const WeightSlot& w, const ::shelf::bf16_t* x, uint32_t sx,
                            ::shelf::bf16_t* y, uint32_t sy, bool tok_rows) -> Status {
            bf16_expert_gemv<<<dim3((w.rows + 7u) / 8u, plan.tokens * plan.top_k), 256, 0, stream>>>(
                static_cast<const __hip_bfloat16*>(w.payload.bf16.data),
                reinterpret_cast<const __hip_bfloat16*>(x),
                reinterpret_cast<__hip_bfloat16*>(y),
                plan.arrays.sel_expert, plan.arrays.slot_row_of,
                w.rows, w.cols, sx, sy, plan.top_k, tok_rows);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) {
                return Status::hip_error("direct bf16 grouped linear", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
            record_physical_launch(1u);
            return Status::make_ok();
        };
        Status st = run_bf16(w_gate, input, input_row_stride, go_res.value(), inter, true);
        if (!st.ok()) return st;
        st = run_bf16(w_up, input, input_row_stride, uo_res.value(), inter, true);
        if (!st.ok()) return st;
        st = direct_swiglu_bf16(go_res.value(), inter, uo_res.value(), inter,
                                ao_res.value(), inter, plan.row_capacity, inter, stream, false);
        if (!st.ok()) return st;
        return run_bf16(w_down, ao_res.value(), inter, expert_out, expert_out_row_stride, false);
    }

    if (w_gate.format == ::shelf::quantization::WeightFormat::Mxfp4G32 ||
        w_gate.format == ::shelf::quantization::WeightFormat::Fp8Block128) {
        const bool is_mxfp4 = w_gate.format == ::shelf::quantization::WeightFormat::Mxfp4G32;
        DirectWorkspace::Scope scope(ws);
        auto go_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
        if (!go_res.ok()) return go_res.status();
        auto uo_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
        if (!uo_res.ok()) return uo_res.status();
        auto ao_res = ws.alloc<::shelf::bf16_t>(static_cast<uint64_t>(plan.row_capacity) * inter, 256u);
        if (!ao_res.ok()) return ao_res.status();

        const auto run_quant_grouped = [&](const ::shelf::bf16_t* x, uint32_t sx, bool tok_rows,
                                           uint32_t k, const WeightSlot& w, const WeightSlot* wh,
                                           ::shelf::bf16_t* y, uint32_t sy) -> Status {
            DirectWorkspace::Scope qscope(ws);
            const Int8ActivationWorkspaceLayout layout =
                Int8ActivationWorkspaceLayout::make(k, plan.row_capacity);
            auto qbuf = ws.alloc_bytes(layout.total_bytes, 256u);
            if (!qbuf.ok()) return qbuf.status();
            uint8_t* acodes = qbuf.value() + layout.codes_offset;
            float* ascales = reinterpret_cast<float*>(qbuf.value() + layout.scales_offset);
            const int32_t* ridx = tok_rows ? plan.arrays.row_token : nullptr;
            hipError_t qerr = hipSuccess;
            if (is_mxfp4) {
                qerr = ::shelf::kernel::launch_activation_quantize_mxfp4_rowref(
                    x, acodes, ascales, plan.row_capacity, k, layout.k_padded, sx,
                    layout.code_row_stride_bytes, layout.scale_row_stride_bytes, ridx, stream);
            } else {
                bool specialized = false;
                qerr = ::shelf::kernel::launch_activation_quantize_fp8_finegrained(
                    x, acodes, ascales, plan.row_capacity, k, layout.k_padded, sx,
                    layout.code_row_stride_bytes, layout.scale_row_stride_bytes, stream,
                    &specialized, ridx);
            }
            if (qerr != hipSuccess) {
                return Status::hip_error("direct moe grouped act quant", hipGetErrorString(qerr),
                                         __FILE__, __LINE__);
            }
            auto launch_plane = [&](const WeightSlot& plane, const uint32_t* slot,
                                    const uint32_t* rows_arr, const uint32_t* base_arr,
                                    const uint32_t* count_arr) -> hipError_t {
                if (is_mxfp4) {
                    return ::shelf::kernel::launch_gemm_mxfp4_w4a8_grouped_split(
                        static_cast<const uint8_t*>(plane.payload.block.codes),
                        static_cast<const uint8_t*>(plane.payload.block.scales),
                        plane.payload.block.row_ref_exact && plane.payload.block.row_ref != nullptr
                            ? static_cast<const uint8_t*>(plane.payload.block.row_ref)
                            : nullptr,
                        reinterpret_cast<const int8_t*>(acodes), ascales, y,
                        ::shelf::kernel::Mxfp4GemmOutputDType::BF16,
                        plane.rows, plane.k_padded, plane.rows,
                        plane.payload.block.codes_batch_stride_bytes,
                        plane.payload.block.scales_batch_stride_bytes,
                        plane.payload.block.scale_row_stride_bytes,
                        layout.code_row_stride_bytes, layout.scale_row_stride_bytes, sy,
                        slot, rows_arr, base_arr, count_arr, plan.group_capacity, stream);
                }
                return ::shelf::kernel::launch_gemm_fp8_finegrained_w8a8_grouped(
                    static_cast<const uint8_t*>(plane.payload.block.codes),
                    static_cast<const float*>(plane.payload.block.scales),
                    acodes, ascales, y,
                    ::shelf::kernel::Fp8FinegrainedGemmOutputDType::BF16,
                    plane.rows, plane.k_padded,
                    plane.payload.block.codes_batch_stride_bytes,
                    plane.payload.block.scales_batch_stride_bytes,
                    plane.payload.block.scale_row_stride_bytes,
                    layout.code_row_stride_bytes, layout.scale_row_stride_bytes, sy,
                    slot, rows_arr, base_arr, count_arr, plan.group_capacity, stream);
            };
            hipError_t herr = launch_plane(
                w, plan.arrays.hit_slot, plan.arrays.hit_rows, plan.arrays.hit_base,
                plan.arrays.hit_count);
            if (herr != hipSuccess) {
                return Status::hip_error("direct moe grouped quant gemm", hipGetErrorString(herr),
                                         __FILE__, __LINE__);
            }
            if (wh != nullptr) {
                herr = launch_plane(
                    *wh, plan.arrays.miss_slot, plan.arrays.miss_rows, plan.arrays.miss_base,
                    plan.arrays.miss_count);
                if (herr != hipSuccess) {
                    return Status::hip_error("direct moe grouped quant host gemm",
                                             hipGetErrorString(herr), __FILE__, __LINE__);
                }
            }
            record_physical_launch(2u);
            record_optimized_op();
            return Status::make_ok();
        };

        Status st = run_quant_grouped(input, input_row_stride, true, hidden, w_gate, w_gate_host,
                                      go_res.value(), inter);
        if (!st.ok()) return st;
        st = run_quant_grouped(input, input_row_stride, true, hidden, w_up, w_up_host,
                               uo_res.value(), inter);
        if (!st.ok()) return st;
        st = direct_swiglu_bf16(go_res.value(), inter, uo_res.value(), inter,
                                ao_res.value(), inter, plan.row_capacity, inter, stream, false);
        if (!st.ok()) return st;
        return run_quant_grouped(ao_res.value(), inter, false, inter, w_down, w_down_host,
                                 expert_out, expert_out_row_stride);
    }

    return Status::unsupported("direct moe routed ffn: unsupported expert format",
                               __FILE__, __LINE__);
}

Status direct_moe_combine(
    const MoePlanView& plan,
    const ::shelf::bf16_t* expert_out,
    uint32_t expert_out_stride,
    bool include_experts,
    const ::shelf::bf16_t* shared_out,
    uint32_t shared_out_stride,
    const void* gate_ptr,
    uint32_t gate_stride,
    bool include_shared,
    bool gate_sigmoid,
    bool gate_bf16,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t features,
    HostExecutionContext& ctx,
    hipStream_t stream,
    uint32_t output_slot) {
    if (output == nullptr || features == 0u) {
        return bad("direct moe combine: invalid output");
    }
    const float* cold = nullptr;
    const int32_t* cold_slots = ctx.cpu_expert_slots;
    if (ctx.cpu_projection != 0u) {
        if (ctx.cpu_projection != 3u || !include_experts) {
            return bad("direct CPU MoE combine plan");
        }
        Status st = ctx.cpu_moe->wait(stream);
        if (!st.ok()) return st;
        cold = ctx.cpu_moe->output();
        if (ctx.cpu_split) cold_slots = ctx.cpu_moe->split_slots();
        ctx.cpu_projection = 0u;
        ctx.cpu_split = false;
    }

    const bool pre_packed = include_experts && ctx.moe_down_packed_active &&
                            ctx.moe_down_packed_slot == kDirectMoePackedSlot;
    if (pre_packed) {
        if (cold != nullptr || ctx.moe_down_packed_bf16 == nullptr ||
            ctx.moe_down_packed_weight == nullptr || ctx.moe_down_packed_tok_count == nullptr ||
            ctx.moe_down_packed_tokens != plan.tokens ||
            ctx.moe_down_packed_top_k != plan.top_k ||
            ctx.moe_down_packed_stride < features) {
            clear_moe_down_packed(ctx);
            return bad("direct moe combine: pre-packed state mismatch");
        }
        const bool peer_write_packed =
            ctx.tp_peer_armed && ctx.tp_peer_out != nullptr &&
            output_slot != UINT32_MAX && output_slot == ctx.tp_peer_value &&
            plan.tokens == ctx.actual_rows &&
            output_stride == features && (features & 7u) == 0u &&
            (ctx.moe_down_packed_stride & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(ctx.moe_down_packed_bf16) & 15u) == 0u &&
            (!include_shared || ((shared_out_stride & 7u) == 0u &&
                                 (reinterpret_cast<uintptr_t>(shared_out) & 15u) == 0u)) &&
            (reinterpret_cast<uintptr_t>(output) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(ctx.tp_peer_out) & 15u) == 0u;
        const auto* pk_bf16 = static_cast<const ::shelf::bf16_t*>(ctx.moe_down_packed_bf16);
        const float* pk_w = ctx.moe_down_packed_weight;
        const uint32_t* pk_cnt = ctx.moe_down_packed_tok_count;
        const uint32_t pk_stride = ctx.moe_down_packed_stride;
        clear_moe_down_packed(ctx);
        const hipError_t herr = ::shelf::kernel::launch_moe_combine_from_packed(
            output, pk_bf16, pk_w, pk_cnt,
            include_shared ? shared_out : nullptr,
            include_shared ? gate_ptr : nullptr,
            plan.tokens, plan.top_k, features, output_stride, pk_stride,
            include_shared ? shared_out_stride : features,
            include_shared ? gate_stride : 0u, stream,
            gate_sigmoid, gate_sigmoid && gate_bf16,
            peer_write_packed ? static_cast<::shelf::bf16_t*>(ctx.tp_peer_out) : nullptr);
        if (herr != hipSuccess) {
            return Status::hip_error("direct moe combine from packed", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
        if (peer_write_packed) ctx.tp_peer_written = true;
        record_physical_launch(1u);
        record_optimized_op();
        return Status::make_ok();
    }

    const bool peer_write =
        ctx.tp_peer_armed && ctx.tp_peer_out != nullptr &&
        output_slot != UINT32_MAX && output_slot == ctx.tp_peer_value &&
        cold == nullptr && plan.tokens == ctx.actual_rows &&
        output_stride == features && (features & 7u) == 0u &&
        (!include_experts || ((expert_out_stride & 7u) == 0u &&
                              (reinterpret_cast<uintptr_t>(expert_out) & 15u) == 0u)) &&
        (!include_shared || ((shared_out_stride & 7u) == 0u &&
                             (reinterpret_cast<uintptr_t>(shared_out) & 15u) == 0u)) &&
        (reinterpret_cast<uintptr_t>(output) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(ctx.tp_peer_out) & 15u) == 0u;
    const hipError_t herr = ::shelf::kernel::launch_moe_combine(
        output,
        include_experts ? expert_out : nullptr,
        plan.arrays.sel_weight, plan.arrays.slot_row_of,
        include_shared ? shared_out : nullptr,
        include_shared ? static_cast<const float*>(gate_ptr) : nullptr,
        plan.tokens, plan.top_k, features,
        include_experts ? expert_out_stride : features,
        include_shared ? shared_out_stride : features,
        include_shared ? gate_stride : 0u, include_experts, stream,
        gate_sigmoid, cold, plan.arrays.sel_expert, cold_slots,
        gate_sigmoid && gate_bf16,
        peer_write ? static_cast<::shelf::bf16_t*>(ctx.tp_peer_out) : nullptr);
    if (herr != hipSuccess) {
        return Status::hip_error("direct moe combine launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    if (peer_write) ctx.tp_peer_written = true;
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Result<DirectHyperApplyMixStage> direct_moe_combine_hyper_apply_fused(
    const MoePlanView& plan,
    const ::shelf::bf16_t* expert_out,
    uint32_t expert_out_stride,
    bool include_experts,
    const ::shelf::bf16_t* shared_out,
    uint32_t shared_out_stride,
    const void* gate_ptr,
    uint32_t gate_stride,
    bool include_shared,
    bool gate_sigmoid,
    bool gate_bf16,
    const ::shelf::bf16_t* raw,
    uint32_t raw_stride,
    const ::shelf::bf16_t* prev_injection,
    uint32_t prev_injection_stride,
    ::shelf::bf16_t* apply_out,
    uint32_t apply_out_stride,
    ::shelf::bf16_t* norm_out,
    uint32_t norm_out_stride,
    ::shelf::bf16_t* down_scratch,
    uint32_t down_scratch_stride,
    ::shelf::bf16_t* inject_linear_scratch,
    uint32_t inject_linear_stride,
    ::shelf::bf16_t* next_mixed_out,
    uint32_t next_mixed_stride,
    ::shelf::bf16_t* next_inject_out,
    uint32_t next_inject_stride,
    uint32_t cvec_layer,
    const DirectHyperMixSiteParams* next_site,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.cpu_projection != 0u || ctx.tp_active || ctx.tp_peer_armed) {
        return DirectHyperApplyMixStage::None;
    }
    if (next_site == nullptr || next_site->hc == 0u || next_site->hidden == 0u) {
        return DirectHyperApplyMixStage::None;
    }
    const uint32_t hc = next_site->hc;
    const uint32_t hidden = next_site->hidden;
    if (cvec_layer != UINT32_MAX && ctx.cvec.covers(cvec_layer, hidden)) {
        return DirectHyperApplyMixStage::None;
    }
    const uint32_t width = hc * hidden;
    const uint32_t rows = plan.tokens;
    if (rows == 0u || raw == nullptr || prev_injection == nullptr || apply_out == nullptr ||
        raw_stride < width || prev_injection_stride < hc || apply_out_stride < width) {
        return DirectHyperApplyMixStage::None;
    }
    const uint64_t raw_bytes = row_span_bytes(rows, raw_stride, width, 2u);
    const uint64_t inj_bytes = row_span_bytes(rows, prev_injection_stride, hc, 2u);
    const uint64_t apply_bytes = row_span_bytes(rows, apply_out_stride, width, 2u);
    const uint64_t expert_bytes = include_experts
        ? static_cast<uint64_t>(plan.row_capacity) * expert_out_stride * 2u
        : 0u;
    const uint64_t shared_bytes = include_shared
        ? row_span_bytes(rows, shared_out_stride, hidden, 2u)
        : 0u;
    const uint64_t gate_bytes = include_shared
        ? row_span_bytes(rows, gate_stride, 1u, (gate_sigmoid && gate_bf16) ? 2u : 4u)
        : 0u;
    const bool raw_alias_ok =
        byte_spans_disjoint(apply_out, apply_bytes, raw, raw_bytes) ||
        (apply_out == raw && apply_out_stride == raw_stride);
    if (!raw_alias_ok ||
        !byte_spans_disjoint(apply_out, apply_bytes, prev_injection, inj_bytes) ||
        !byte_spans_disjoint(apply_out, apply_bytes, include_experts ? expert_out : nullptr, expert_bytes) ||
        !byte_spans_disjoint(apply_out, apply_bytes, include_shared ? shared_out : nullptr, shared_bytes) ||
        !byte_spans_disjoint(apply_out, apply_bytes, include_shared ? gate_ptr : nullptr, gate_bytes)) {
        return DirectHyperApplyMixStage::None;
    }

    bool with_rmsnorm = false;
    if (next_site->norm_weight != nullptr && norm_out != nullptr && norm_out_stride >= width) {
        const uint64_t norm_bytes = row_span_bytes(rows, norm_out_stride, width, 2u);
        if (byte_spans_disjoint(norm_out, norm_bytes, raw, raw_bytes) &&
            byte_spans_disjoint(norm_out, norm_bytes, prev_injection, inj_bytes) &&
            byte_spans_disjoint(norm_out, norm_bytes, apply_out, apply_bytes) &&
            byte_spans_disjoint(norm_out, norm_bytes, include_experts ? expert_out : nullptr, expert_bytes) &&
            byte_spans_disjoint(norm_out, norm_bytes, include_shared ? shared_out : nullptr, shared_bytes) &&
            byte_spans_disjoint(norm_out, norm_bytes, include_shared ? gate_ptr : nullptr, gate_bytes)) {
            with_rmsnorm = true;
        }
    }

    const bool pre_packed = include_experts && ctx.moe_down_packed_active &&
                            ctx.moe_down_packed_slot == kDirectMoePackedSlot;
    if (pre_packed &&
        (ctx.moe_down_packed_bf16 == nullptr || ctx.moe_down_packed_weight == nullptr ||
         ctx.moe_down_packed_tok_count == nullptr || ctx.moe_down_packed_tokens != rows ||
         ctx.moe_down_packed_top_k != plan.top_k || ctx.moe_down_packed_stride < hidden)) {
        return DirectHyperApplyMixStage::None;
    }

    ::shelf::kernel::MoeCombineHyperApplyArgs args{};
    args.expert_output = include_experts ? expert_out : nullptr;
    args.packed_bf16 = pre_packed ? static_cast<const ::shelf::bf16_t*>(ctx.moe_down_packed_bf16) : nullptr;
    args.packed_weight = pre_packed ? ctx.moe_down_packed_weight : nullptr;
    args.tok_count = pre_packed ? ctx.moe_down_packed_tok_count : nullptr;
    args.sel_weight = plan.arrays.sel_weight;
    args.slot_row_of = plan.arrays.slot_row_of;
    args.shared_output = include_shared ? shared_out : nullptr;
    args.shared_gate_weight = include_shared ? gate_ptr : nullptr;
    args.raw = raw;
    args.injection = prev_injection;
    args.norm_weight = with_rmsnorm ? next_site->norm_weight : nullptr;
    args.apply_output = apply_out;
    args.norm_output = with_rmsnorm ? norm_out : nullptr;
    args.rows = rows;
    args.top_k = plan.top_k;
    args.hc = hc;
    args.hidden = hidden;
    args.expert_row_stride = include_experts ? expert_out_stride : hidden;
    args.packed_row_stride = pre_packed ? ctx.moe_down_packed_stride : 0u;
    args.shared_row_stride = include_shared ? shared_out_stride : hidden;
    args.shared_gate_row_stride = include_shared ? gate_stride : 0u;
    args.raw_stride = raw_stride;
    args.injection_stride = prev_injection_stride;
    args.apply_output_stride = apply_out_stride;
    args.norm_output_stride = with_rmsnorm ? norm_out_stride : 0u;
    args.eps = with_rmsnorm ? next_site->eps : 1e-6f;
    args.include_experts = include_experts;
    args.gate_sigmoid = gate_sigmoid;
    args.gate_bf16 = gate_sigmoid && gate_bf16;
    args.with_rmsnorm = with_rmsnorm;

    if (!::shelf::kernel::moe_combine_hyper_apply_eligible(args)) {
        if (with_rmsnorm) {
            args.with_rmsnorm = false;
            args.norm_weight = nullptr;
            args.norm_output = nullptr;
            args.norm_output_stride = 0u;
            with_rmsnorm = false;
            if (!::shelf::kernel::moe_combine_hyper_apply_eligible(args)) {
                return DirectHyperApplyMixStage::None;
            }
        } else {
            return DirectHyperApplyMixStage::None;
        }
    }

    if (with_rmsnorm && ctx.num_prefill_requests != 0u &&
        rows > 16u && hc == 4u && hidden <= 2048u &&
        (hidden & 31u) == 0u && (width & 31u) == 0u &&
        ::shelf::kernel::detail::device_supports_gfx12_wmma() &&
        next_site->w_down != nullptr && down_scratch != nullptr) {
        const auto& e_down = *next_site->w_down;
        if (e_down.prefill_w8a8 &&
            e_down.format == ::shelf::quantization::WeightFormat::Int8W32 &&
            e_down.payload.block.codes != nullptr && e_down.payload.block.scales != nullptr &&
            e_down.rows > 0u && e_down.cols == width && e_down.k_padded == width &&
            down_scratch_stride >= e_down.rows &&
            (reinterpret_cast<uintptr_t>(e_down.payload.block.codes) & 15u) == 0u) {
            const uint64_t norm_bytes = row_span_bytes(rows, norm_out_stride, width, 2u);
            const uint64_t down_bytes = row_span_bytes(rows, down_scratch_stride, e_down.rows, 2u);
            const uint64_t codes_bytes = (static_cast<uint64_t>(rows) * width + 255ull) & ~255ull;
            const uint64_t scales_bytes = static_cast<uint64_t>(rows) * (width >> 5u) * sizeof(float);
            const uint64_t total_scratch = codes_bytes + scales_bytes;
            const uint64_t split_offset = (total_scratch + 255ull) & ~255ull;
            const uint64_t max_split_bytes =
                ::shelf::kernel::int8_w32_splitk_workspace_bytes(rows, e_down.rows, e_down.cols);
            const uint64_t full_scratch =
                max_split_bytes ? split_offset + max_split_bytes : total_scratch;
            const void* cands[3] = {ctx.exl3_accum, ctx.exl3_dense, ctx.exl3_xrot};
            const uint64_t caps[3] = {ctx.exl3_accum_bytes, ctx.exl3_dense_bytes,
                                      static_cast<uint64_t>(ctx.exl3_xrot_bytes)};
            uint8_t* scratch = nullptr;
            uint64_t scratch_cap = 0ull;
            for (uint64_t probe_bytes : {full_scratch, total_scratch}) {
                for (uint32_t ci = 0u; ci < 3u; ++ci) {
                    if (cands[ci] == nullptr || caps[ci] < probe_bytes) continue;
                    if ((reinterpret_cast<uintptr_t>(cands[ci]) & 15u) != 0u) continue;
                    if (byte_spans_disjoint(cands[ci], probe_bytes, raw, raw_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes, prev_injection, inj_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes, apply_out, apply_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes, norm_out, norm_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes, down_scratch, down_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes,
                                            include_experts ? expert_out : nullptr, expert_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes,
                                            include_shared ? shared_out : nullptr, shared_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes,
                                            include_shared ? gate_ptr : nullptr, gate_bytes)) {
                        scratch = static_cast<uint8_t*>(const_cast<void*>(cands[ci]));
                        scratch_cap = probe_bytes;
                        break;
                    }
                }
                if (scratch != nullptr || full_scratch == total_scratch) break;
            }
            if (scratch != nullptr &&
                byte_spans_disjoint(down_scratch, down_bytes, apply_out, apply_bytes) &&
                byte_spans_disjoint(down_scratch, down_bytes, norm_out, norm_bytes)) {
                args.quant_codes = scratch;
                args.quant_scales = reinterpret_cast<float*>(scratch + codes_bytes);
                args.quant_codes_stride = width;
                args.quant_scales_stride = width >> 5u;

                bool fused_inject = false;
                if (next_site->with_inject && next_site->w_inject != nullptr &&
                    inject_linear_scratch != nullptr && inject_linear_stride >= hc) {
                    const auto& e_inj = *next_site->w_inject;
                    if (e_inj.format == ::shelf::quantization::WeightFormat::Bf16 &&
                        e_inj.payload.bf16.data != nullptr &&
                        e_inj.rows == hc && e_inj.cols == width &&
                        e_inj.output_col_offset == 0u && e_inj.output_col_total == 0u &&
                        (reinterpret_cast<uintptr_t>(e_inj.payload.bf16.data) & 15u) == 0u) {
                        const uint64_t inj_out_bytes =
                            row_span_bytes(rows, inject_linear_stride, hc, 2u);
                        if (byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, raw, raw_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, prev_injection, inj_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, apply_out, apply_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, norm_out, norm_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, down_scratch, down_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, scratch, scratch_cap) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes,
                                                include_experts ? expert_out : nullptr, expert_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes,
                                                include_shared ? shared_out : nullptr, shared_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes,
                                                include_shared ? gate_ptr : nullptr, gate_bytes)) {
                            args.inject_weight =
                                static_cast<const ::shelf::bf16_t*>(e_inj.payload.bf16.data);
                            args.inject_output = inject_linear_scratch;
                            args.inject_output_stride = inject_linear_stride;
                            fused_inject = true;
                        }
                    }
                }

                if (::shelf::kernel::moe_combine_hyper_apply_eligible(args)) {
                    bool fused_up_mix = false;
                    bool fused_hyper_inject = false;
                    ::shelf::kernel::HyperUpMixArgs up_args{};
                    uint8_t* silu_codes_ptr = nullptr;
                    float* silu_scales_ptr = nullptr;
                    const float silu_scale_in = 1.0f / static_cast<float>(hc);
                    if (rows > 512u && hc == 4u &&
                        e_down.output_col_offset == 0u && e_down.output_col_total == 0u &&
                        (e_down.rows % 32u) == 0u &&
                        (reinterpret_cast<uintptr_t>(down_scratch) & 15u) == 0u &&
                        next_site->w_up != nullptr && next_mixed_out != nullptr &&
                        next_mixed_stride >= hidden) {
                        const auto& e_up = *next_site->w_up;
                        if (e_up.prefill_w8a8 &&
                            e_up.format == ::shelf::quantization::WeightFormat::Int8W32 &&
                            e_up.payload.block.codes != nullptr &&
                            e_up.payload.block.scales != nullptr &&
                            e_up.rows == width && e_up.cols == e_down.rows &&
                            e_up.k_padded == e_up.cols &&
                            e_up.output_col_offset == 0u && e_up.output_col_total == 0u) {
                            const uint64_t silu_codes_bytes =
                                (static_cast<uint64_t>(rows) * e_down.rows + 255ull) & ~255ull;
                            const uint64_t silu_scales_bytes =
                                static_cast<uint64_t>(rows) * (e_down.rows >> 5u) * sizeof(float);
                            const uint64_t mix_out_bytes =
                                row_span_bytes(rows, next_mixed_stride, hidden, 2u);
                            if (down_bytes >= silu_codes_bytes + silu_scales_bytes &&
                                byte_spans_disjoint(next_mixed_out, mix_out_bytes, norm_out, norm_bytes) &&
                                byte_spans_disjoint(next_mixed_out, mix_out_bytes, down_scratch, down_bytes) &&
                                byte_spans_disjoint(next_mixed_out, mix_out_bytes, scratch, scratch_cap)) {
                                silu_codes_ptr = reinterpret_cast<uint8_t*>(down_scratch);
                                silu_scales_ptr =
                                    reinterpret_cast<float*>(silu_codes_ptr + silu_codes_bytes);
                                up_args.up_weight = e_up.payload.block.codes;
                                up_args.input = silu_codes_ptr;
                                up_args.normed = norm_out;
                                up_args.output = next_mixed_out;
                                up_args.rows = rows;
                                up_args.hc = hc;
                                up_args.hidden = hidden;
                                up_args.k = e_up.cols;
                                up_args.input_stride = e_up.cols;
                                up_args.normed_stride = norm_out_stride;
                                up_args.output_stride = next_mixed_stride;
                                up_args.sigmoid_gate = next_site->sigmoid_gate ? 1u : 0u;
                                up_args.up_scales = e_up.payload.block.scales;
                                up_args.up_is_int8_w32 = 1u;
                                up_args.act_scales = silu_scales_ptr;
                                up_args.act_scales_stride = e_up.cols >> 5u;
                                up_args.act_is_int8_g32 = 1u;
                                if (::shelf::kernel::hyper_up_mix_wide_eligible(up_args)) {
                                    fused_up_mix = true;
                                    if (fused_inject && next_inject_out != nullptr &&
                                        next_inject_stride >= hc) {
                                        const uint64_t hinj_out_bytes =
                                            row_span_bytes(rows, next_inject_stride, hc, 2u);
                                        const uint64_t silu_total_bytes =
                                            silu_codes_bytes + silu_scales_bytes;
                                        const bool inj_alias_ok =
                                            byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                                prev_injection, inj_bytes) ||
                                            (next_inject_out == prev_injection &&
                                             next_inject_stride == prev_injection_stride);
                                        if (inj_alias_ok &&
                                            byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                                silu_codes_ptr, silu_total_bytes) &&
                                            byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                                raw, raw_bytes) &&
                                            byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                                apply_out, apply_bytes) &&
                                            byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                                norm_out, norm_bytes) &&
                                            byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                                next_mixed_out, mix_out_bytes) &&
                                            byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                                scratch, scratch_cap)) {
                                            up_args.inject_input = args.inject_output;
                                            up_args.inject_output = next_inject_out;
                                            up_args.inject_input_stride = args.inject_output_stride;
                                            up_args.inject_output_stride = next_inject_stride;
                                            up_args.inject_scale = 2.0f;
                                            up_args.inject_inv_hc = 1.0f / static_cast<float>(hc);
                                            fused_hyper_inject = true;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    const hipError_t herr =
                        ::shelf::kernel::launch_moe_combine_hyper_apply(args, stream);
                    if (herr != hipSuccess) {
                        return Status::hip_error("direct moe combine+hyper_apply+quant",
                                                 hipGetErrorString(herr), __FILE__, __LINE__);
                    }
                    if (fused_up_mix) {
                        const hipError_t derr =
                            ::shelf::kernel::launch_linear_int8_w32_w8a8_prequant_silu_quant(
                                scratch, width, args.quant_scales, width >> 5u,
                                static_cast<const uint8_t*>(e_down.payload.block.codes),
                                static_cast<const ::shelf::fp16_t*>(e_down.payload.block.scales),
                                silu_codes_ptr, e_down.rows, silu_scales_ptr,
                                e_down.rows >> 5u, silu_scale_in, rows, e_down.rows,
                                e_down.cols, stream);
                        if (derr != hipSuccess) {
                            return Status::hip_error("direct int8 w32 w8a8 silu quant",
                                                     hipGetErrorString(derr), __FILE__, __LINE__);
                        }
                        const hipError_t uerr =
                            ::shelf::kernel::launch_hyper_up_mix(up_args, stream);
                        if (uerr != hipSuccess) {
                            return Status::hip_error("direct hyper up+mix w8a8 pq",
                                                     hipGetErrorString(uerr), __FILE__, __LINE__);
                        }
                        if (pre_packed) clear_moe_down_packed(ctx);
                        record_physical_launch(3u);
                        record_optimized_op();
                        if (fused_hyper_inject || !next_site->with_inject) {
                            return DirectHyperApplyMixStage::Complete;
                        }
                        return fused_inject ? DirectHyperApplyMixStage::ApplyNormMixInject
                                            : DirectHyperApplyMixStage::ApplyNormMix;
                    }
                    void* down_ptr = reinterpret_cast<uint8_t*>(down_scratch) +
                                     static_cast<std::size_t>(e_down.output_col_offset) *
                                         sizeof(::shelf::bf16_t);
                    int32_t* split_ptr =
                        scratch_cap > split_offset
                            ? reinterpret_cast<int32_t*>(scratch + split_offset)
                            : nullptr;
                    const std::size_t split_bytes =
                        scratch_cap > split_offset
                            ? static_cast<std::size_t>(scratch_cap - split_offset)
                            : 0u;
                    const hipError_t derr = ::shelf::kernel::launch_linear_int8_w32_w8a8_prequant(
                        scratch, width, args.quant_scales, width >> 5u,
                        static_cast<const uint8_t*>(e_down.payload.block.codes),
                        static_cast<const ::shelf::fp16_t*>(e_down.payload.block.scales),
                        down_ptr, down_scratch_stride,
                        ::shelf::kernel::Int8W32GemmOutputDType::BF16,
                        rows, e_down.rows, e_down.cols, stream, split_ptr, split_bytes);
                    if (derr != hipSuccess) {
                        return Status::hip_error("direct int8 w32 w8a8 prequant",
                                                 hipGetErrorString(derr), __FILE__, __LINE__);
                    }
                    if (pre_packed) clear_moe_down_packed(ctx);
                    record_physical_launch(2u);
                    record_optimized_op();
                    return fused_inject ? DirectHyperApplyMixStage::ApplyNormDownInject
                                        : DirectHyperApplyMixStage::ApplyNormDown;
                }
                args.quant_codes = nullptr;
                args.quant_scales = nullptr;
                args.quant_codes_stride = 0u;
                args.quant_scales_stride = 0u;
                args.inject_weight = nullptr;
                args.inject_output = nullptr;
                args.inject_output_stride = 0u;
            }
        }
    }

    const hipError_t herr = ::shelf::kernel::launch_moe_combine_hyper_apply(args, stream);
    if (herr == hipErrorNotSupported) return DirectHyperApplyMixStage::None;
    if (herr != hipSuccess) {
        return Status::hip_error("direct moe combine+hyper_apply launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    if (pre_packed) clear_moe_down_packed(ctx);
    record_physical_launch(1u);
    record_optimized_op();
    return with_rmsnorm ? DirectHyperApplyMixStage::ApplyNorm
                        : DirectHyperApplyMixStage::ApplyOnly;
}

}
