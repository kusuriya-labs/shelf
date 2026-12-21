#include <shelf/core/gpu/cleanup.h>
#include <shelf/inference/execution/cpu_moe.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/inference/execution/exl3_dispatch_decision.h>
#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/program_executor.h>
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
#include <shelf/runtime/program/int8_activation_workspace.h>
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

using ::shelf::runtime::DispatchBinding;
using ::shelf::runtime::Int8ActivationWorkspaceLayout;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::MoePlanScratch;
using ::shelf::runtime::Program;
using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueId;
using ::shelf::runtime::ValueRowDomain;
using ::shelf::runtime::grouped_row_capacity;
using ::shelf::runtime::WeightSlot;

namespace {

constexpr OptimizedLaunchResult kNone{OptimizedLaunchKind::NotApplicable};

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
    shelf::bf16_t* dst = static_cast<shelf::bf16_t*>(args.output) +
                         static_cast<uint64_t>(group_base) * kRowTile * args.output_row_stride + n0;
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

struct Match {
    krn::Exl3GemmArgs gate{};
    krn::Exl3GemmArgs up{};
    void* act = nullptr;
    uint32_t act_stride = 0;
    uint32_t grid_z = 0;
};

bool match(const Program& program, size_t s, HostExecutionContext& ctx, Match& out) {
    if (s < 2u || s + 1u >= program.dispatches.size())
        return false;
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.num_prefill_requests != 0u || ctx.num_verify_requests != 0u ||
        ctx.actual_rows != 1u ||
        !::shelf::runtime::is_target_execution_class(program.execution_class) ||
        program.execution_class == ::shelf::runtime::ExecutionClass::PREFILL)
        return false;
    const auto& gd = program.dispatches[s - 2u];
    const auto& ud = program.dispatches[s - 1u];
    const auto& sd = program.dispatches[s];
    const auto& dd = program.dispatches[s + 1u];
    if (gd.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED ||
        ud.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED ||
        sd.kernel_id != KernelId::SWIGLU || sd.flags != 0u ||
        dd.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED)
        return false;
    if (gd.input_count != 1u || gd.output_count != 1u ||
        ud.input_count != 1u || ud.output_count != 1u ||
        sd.input_count != 2u || sd.output_count != 1u ||
        dd.input_count != 1u || dd.output_count != 1u)
        return false;
    if (sd.input_slots[0] != gd.output_slots[0] ||
        sd.input_slots[1] != ud.output_slots[0] ||
        dd.input_slots[0] != sd.output_slots[0] ||
        gd.input_slots[0] != ud.input_slots[0])
        return false;
    if (gd.output_slots[0] == ud.output_slots[0] ||
        gd.output_slots[0] == sd.output_slots[0] ||
        ud.output_slots[0] == sd.output_slots[0])
        return false;
    if (ctx.tp_peer_armed &&
        (gd.output_slots[0] == ctx.tp_peer_value ||
         ud.output_slots[0] == ctx.tp_peer_value ||
         sd.output_slots[0] == ctx.tp_peer_value))
        return false;
    if (gd.host_weight_index != ::shelf::runtime::kNoWeight ||
        ud.host_weight_index != ::shelf::runtime::kNoWeight ||
        dd.host_weight_index != ::shelf::runtime::kNoWeight)
        return false;
    if (ud.scratch_slot != gd.scratch_slot || dd.scratch_slot != gd.scratch_slot)
        return false;
    for (size_t j = s + 2u; j < program.dispatches.size(); ++j) {
        const auto& d = program.dispatches[j];
        for (uint32_t k = 0u; k < d.input_count; ++k)
            if (d.input_slots[k] == gd.output_slots[0] ||
                d.input_slots[k] == ud.output_slots[0] ||
                d.input_slots[k] == sd.output_slots[0])
                return false;
    }
    if (ctx.weights == nullptr || gd.weight_index >= ctx.weight_count ||
        ud.weight_index >= ctx.weight_count)
        return false;
    const WeightSlot gw = ctx.weights[gd.weight_index];
    const WeightSlot uw = ctx.weights[ud.weight_index];
    auto weight_ok = [](const WeightSlot& w) {
        return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
            ::shelf::quantization::resolve_compute_policy(w.format, w.compute) ==
                ::shelf::quantization::ComputePolicy::Int8AccumI32 &&
            w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
            w.payload.exl3.svh != nullptr &&
            !w.payload.exl3.cpu_nmajor && w.exl3_rate_blocks() == nullptr &&
            !w.output_col_total && !w.output_col_offset &&
            w.experts >= 2u && w.k_padded == kH && w.cols == kH && w.rows == kI &&
            w.payload.exl3.ka == 4u && w.payload.exl3.half_rate == 0u && (w.rows & 127u) == 0u;
    };
    if (!weight_ok(gw) || !weight_ok(uw)) return false;
    const Result<HostResolvedValue> in_res =
        resolve_host_value(program, ValueId{gd.input_slots[0]}, ctx);
    if (!in_res.ok()) return false;
    const HostResolvedValue in = in_res.value();
    if (in.dtype != ValueDType::BF16 ||
        in.row_domain != ValueRowDomain::TOKEN_ROWS ||
        in.feature_count != kH || in.row_stride < in.feature_count || in.ptr == nullptr)
        return false;
    auto out_ok = [&](uint32_t slot, HostResolvedValue& v) {
        const Result<HostResolvedValue> r = resolve_host_value(program, ValueId{slot}, ctx);
        if (!r.ok()) return false;
        v = r.value();
        return v.dtype == ValueDType::BF16 && v.row_domain == ValueRowDomain::GROUPED_ROWS &&
            v.feature_count == kI && v.row_stride >= kI && v.ptr != nullptr;
    };
    HostResolvedValue go{}, uo{}, ao{};
    if (!out_ok(gd.output_slots[0], go) || !out_ok(ud.output_slots[0], uo) ||
        !out_ok(sd.output_slots[0], ao))
        return false;
    const Result<MoePlanView> plan = resolve_moe_plan(program, gd, ctx);
    if (!plan.ok()) return false;
    if (plan.value().tokens != 1u || plan.value().top_k != 8u ||
        plan.value().group_capacity == 0u)
        return false;
    const uint64_t n = static_cast<uint64_t>(plan.value().row_capacity) * kI * 2u;
    const uintptr_t g0 = reinterpret_cast<uintptr_t>(go.ptr);
    const uintptr_t u0 = reinterpret_cast<uintptr_t>(uo.ptr);
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(ao.ptr);
    if (span_overlap(g0, g0 + n, u0, u0 + n) ||
        span_overlap(g0, g0 + n, a0, a0 + n) ||
        span_overlap(u0, u0 + n, a0, a0 + n))
        return false;
    const uint64_t in_bytes = static_cast<uint64_t>(plan.value().tokens) * in.row_stride * 2u;
    const uintptr_t i0 = reinterpret_cast<uintptr_t>(in.ptr);
    if (span_overlap(i0, i0 + in_bytes, g0, g0 + n) ||
        span_overlap(i0, i0 + in_bytes, u0, u0 + n) ||
        span_overlap(i0, i0 + in_bytes, a0, a0 + n))
        return false;
    auto make_args = [&](const WeightSlot& w, void* output, uint32_t out_stride) {
        krn::Exl3GemmArgs a{};
        a.trellis = w.payload.exl3.codes;
        a.suh = w.payload.exl3.suh;
        a.svh = w.payload.exl3.svh;
        a.input = in.ptr;
        a.output = output;
        a.rows = kRowTile;
        a.out_features = kI;
        a.k = kH;
        a.input_row_stride = in.row_stride;
        a.output_row_stride = out_stride;
        a.output_dtype = 0u;
        a.ka = w.payload.exl3.ka;
        a.half = w.payload.exl3.half_rate;
        a.groups = 1u;
        a.group_expert = plan.value().arrays.hit_slot;
        a.group_rows = plan.value().arrays.hit_rows;
        a.group_count = plan.value().arrays.hit_count;
        a.expert_group_begin = plan.value().arrays.expert_group_begin;
        a.row_token = plan.value().arrays.row_token;
        a.group_row_base = plan.value().arrays.hit_base;
        a.trellis_batch_stride = w.payload.exl3.codes_batch_stride_bytes;
        a.suh_batch_stride = w.payload.exl3.suh_batch_stride_bytes;
        a.svh_batch_stride = w.payload.exl3.svh_batch_stride_bytes;
        a.exl3_mod4_packed = w.payload.exl3.exl3_mod4_packed;
        return a;
    };
    if (!krn::detail::device_supports_gfx12_wmma()) return false;
    out.gate = make_args(gw, go.ptr, go.row_stride);
    out.up = make_args(uw, uo.ptr, uo.row_stride);
    out.act = ao.ptr;
    out.act_stride = ao.row_stride;
    out.grid_z = plan.value().group_capacity;
    return true;
}

}

namespace moe_grouped_gate_up_swiglu {

namespace krn = ::shelf::kernel;

struct Match {
    krn::Exl3GemmArgs gate{};
    krn::Exl3GemmArgs up{};
    void* act = nullptr;
    uint32_t act_stride = 0;
    uint32_t bf16_intermediate = 0;
    uint32_t group_capacity = 0;
    uint32_t tokens = 0;
    uint32_t n_tiles = 1;
    float* split_partial = nullptr;
    uint64_t split_partial_bytes = 0;
};

bool match(const Program& program, size_t s, HostExecutionContext& ctx, Match& out) {
    if (s < 2u || s >= program.dispatches.size())
        return false;
    const uint32_t max_fused_rows = ctx.num_prefill_requests == 0u ? 64u : 16u;
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.actual_rows == 0u || ctx.actual_rows > max_fused_rows || ctx.weights == nullptr)
        return false;
    const auto& gd = program.dispatches[s - 2u];
    const auto& ud = program.dispatches[s - 1u];
    const auto& sd = program.dispatches[s];
    if (gd.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED ||
        ud.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED ||
        sd.kernel_id != KernelId::SWIGLU)
        return false;
    if (gd.input_count != 1u || gd.output_count != 1u ||
        ud.input_count != 1u || ud.output_count != 1u ||
        sd.input_count != 2u || sd.output_count != 1u)
        return false;
    if (sd.input_slots[0] != gd.output_slots[0] ||
        sd.input_slots[1] != ud.output_slots[0] ||
        gd.input_slots[0] != ud.input_slots[0])
        return false;
    if (gd.output_slots[0] == ud.output_slots[0] ||
        gd.output_slots[0] == sd.output_slots[0] ||
        ud.output_slots[0] == sd.output_slots[0])
        return false;
    if (ctx.tp_peer_armed &&
        (gd.output_slots[0] == ctx.tp_peer_value ||
         ud.output_slots[0] == ctx.tp_peer_value ||
         sd.output_slots[0] == ctx.tp_peer_value))
        return false;
    if (gd.host_weight_index != ::shelf::runtime::kNoWeight ||
        ud.host_weight_index != ::shelf::runtime::kNoWeight)
        return false;
    if (ud.scratch_slot != gd.scratch_slot || ud.scratch_tokens != gd.scratch_tokens ||
        ud.scratch_experts != gd.scratch_experts || ud.scratch_top_k != gd.scratch_top_k ||
        sd.scratch_tokens != gd.scratch_tokens || sd.scratch_experts != gd.scratch_experts ||
        sd.scratch_top_k != gd.scratch_top_k)
        return false;
    auto is_ws = [&](uint32_t slot) {
        const auto* vb = program.find_value(ValueId{slot});
        return vb != nullptr &&
            (vb->storage == ::shelf::runtime::ValueStorage::WORKSPACE ||
             vb->storage == ::shelf::runtime::ValueStorage::WORKSPACE_VIEW);
    };
    if (!is_ws(gd.output_slots[0]) || !is_ws(ud.output_slots[0])) return false;
    for (size_t j = s + 1u; j < program.dispatches.size(); ++j) {
        const auto& d = program.dispatches[j];
        for (uint32_t k = 0u; k < d.input_count; ++k) {
            if (d.input_slots[k] == gd.output_slots[0] ||
                d.input_slots[k] == ud.output_slots[0])
                return false;
        }
    }
    if (gd.weight_index >= ctx.weight_count || ud.weight_index >= ctx.weight_count)
        return false;
    const WeightSlot gw = ctx.weights[gd.weight_index];
    const WeightSlot uw = ctx.weights[ud.weight_index];
    auto weight_ok = [](const WeightSlot& w) {
        return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
            ::shelf::quantization::resolve_compute_policy(w.format, w.compute) ==
                ::shelf::quantization::ComputePolicy::Int8AccumI32 &&
            w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
            w.payload.exl3.svh != nullptr &&
            w.experts >= 2u && !w.payload.exl3.cpu_nmajor && w.exl3_rate_blocks() == nullptr &&
            !w.output_col_total && !w.output_col_offset &&
            w.k_padded == w.cols && (w.cols & 127u) == 0u && (w.rows & 127u) == 0u;
    };
    if (!weight_ok(gw) || !weight_ok(uw)) return false;
    if (gw.rows != uw.rows || gw.cols != uw.cols ||
        gw.payload.exl3.ka != uw.payload.exl3.ka || gw.payload.exl3.half_rate != uw.payload.exl3.half_rate ||
        gw.payload.exl3.exl3_mod4_packed != uw.payload.exl3.exl3_mod4_packed)
        return false;
    const uint32_t rate_x2 = 2u * gw.payload.exl3.ka + gw.payload.exl3.half_rate;
    if (rate_x2 != 6u && rate_x2 != 8u && rate_x2 != 10u && rate_x2 != 12u) return false;
    const Result<HostResolvedValue> in_res =
        resolve_host_value(program, ValueId{gd.input_slots[0]}, ctx);
    if (!in_res.ok()) return false;
    const HostResolvedValue in = in_res.value();
    if (in.dtype != ValueDType::BF16 || in.row_domain != ValueRowDomain::TOKEN_ROWS ||
        in.feature_count != gw.cols || in.row_stride < in.feature_count || in.ptr == nullptr)
        return false;
    const Result<HostResolvedValue> ao_res =
        resolve_host_value(program, ValueId{sd.output_slots[0]}, ctx);
    if (!ao_res.ok()) return false;
    const HostResolvedValue ao = ao_res.value();
    if (ao.dtype != ValueDType::BF16 || ao.row_domain != ValueRowDomain::GROUPED_ROWS ||
        ao.feature_count != gw.rows || ao.row_stride < ao.feature_count || ao.ptr == nullptr)
        return false;
    const Result<MoePlanView> plan = resolve_moe_plan(program, gd, ctx);
    if (!plan.ok()) return false;
    const uint32_t max_fused_tokens = ctx.num_prefill_requests == 0u ? 64u : 16u;
    if (plan.value().tokens == 0u || plan.value().tokens > max_fused_tokens ||
        plan.value().group_capacity == 0u || plan.value().group_capacity > 65535u)
        return false;
    const auto* ao_vb = program.find_value(ValueId{sd.output_slots[0]});
    if (ao_vb == nullptr ||
        ao_vb->bytes < static_cast<uint64_t>(plan.value().row_capacity) * ao.row_stride * 2ull)
        return false;
    const uint64_t in_bytes = static_cast<uint64_t>(plan.value().tokens) * in.row_stride * 2ull;
    const uint64_t ao_bytes = static_cast<uint64_t>(plan.value().row_capacity) * ao.row_stride * 2ull;
    const uintptr_t i0 = reinterpret_cast<uintptr_t>(in.ptr);
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(ao.ptr);
    if (moe_b1_gate_up::span_overlap(i0, i0 + in_bytes, a0, a0 + ao_bytes))
        return false;
    auto make_args = [&](const WeightSlot& w) {
        krn::Exl3GemmArgs a{};
        a.nmajor = w.payload.exl3.cpu_nmajor;
        a.trellis = w.payload.exl3.codes;
        a.suh = w.payload.exl3.suh;
        a.svh = w.payload.exl3.svh;
        a.input = in.ptr;
        a.out_features = w.rows;
        a.k = w.cols;
        a.input_row_stride = in.row_stride;
        a.ka = w.payload.exl3.ka;
        a.half = w.payload.exl3.half_rate;
        a.group_expert = plan.value().arrays.hit_slot;
        a.group_rows = plan.value().arrays.hit_rows;
        a.group_count = plan.value().arrays.hit_count;
        a.row_token = plan.value().arrays.row_token;
        a.group_row_base = plan.value().arrays.hit_base;
        a.trellis_batch_stride = w.payload.exl3.codes_batch_stride_bytes;
        a.suh_batch_stride = w.payload.exl3.suh_batch_stride_bytes;
        a.svh_batch_stride = w.payload.exl3.svh_batch_stride_bytes;
        a.exl3_mod4_packed = w.payload.exl3.exl3_mod4_packed;
        return a;
    };
    out.gate = make_args(gw);
    out.up = make_args(uw);
    out.act = ao.ptr;
    out.act_stride = ao.row_stride;
    out.bf16_intermediate = sd.flags != 0u ? 1u : 0u;
    out.group_capacity = plan.value().group_capacity;
    out.tokens = plan.value().tokens;
    out.n_tiles = 1u;
    if (ctx.exl3_accum != nullptr && ctx.exl3_accum_bytes != 0u) {
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ctx.exl3_accum);
        const uintptr_t p1 = p0 + ctx.exl3_accum_bytes;
        if (!moe_b1_gate_up::span_overlap(p0, p1, i0, i0 + in_bytes) &&
            !moe_b1_gate_up::span_overlap(p0, p1, a0, a0 + ao_bytes)) {
            out.split_partial = static_cast<float*>(ctx.exl3_accum);
            out.split_partial_bytes = ctx.exl3_accum_bytes;
        }
    }
    return true;
}

}

uint32_t moe_group_rows(const DispatchBinding& b, const HostExecutionContext& ctx) noexcept {
    if (b.scratch_experts == 0u || b.scratch_top_k == 0u) return 0u;
    const uint32_t tokens = ctx.actual_rows != 0u ? ctx.actual_rows : 1u;
    return grouped_row_capacity(tokens, {b.scratch_experts, b.scratch_top_k});
}

Result<MoePlanView> resolve_moe_plan(const Program& program, const DispatchBinding& b,
                                     const HostExecutionContext& ctx) {
    if (b.scratch_slot == ::shelf::runtime::kNoWorkspace)
        return bad("moe plan: binding has no plan scratch");
    if (ctx.workspace == nullptr) return bad("moe plan: workspace not bound");
    if (b.scratch_slot >= program.workspace.ranges.size())
        return bad("moe plan: scratch slot out of range");
    const MoePlanScratch capacity =
        MoePlanScratch::make(b.scratch_tokens, b.scratch_experts, b.scratch_top_k);
    if (!capacity.valid()) return bad("moe plan: scratch layout invalid");
    const auto& range = program.workspace.ranges[b.scratch_slot];
    if (range.bytes < capacity.bytes()) return bad("moe plan: scratch range too small");

    const uint32_t tokens = ctx.actual_rows != 0u ? ctx.actual_rows : 1u;
    if (tokens > b.scratch_tokens) return bad("moe plan: tokens exceed the scratch capacity");

    MoePlanView view;
    view.tokens = tokens;
    view.experts = b.scratch_experts;
    view.top_k = b.scratch_top_k;
    view.group_capacity =
        ::shelf::runtime::grouped_row_tile_count(tokens, {b.scratch_experts, b.scratch_top_k});
    view.row_capacity =
        ::shelf::runtime::grouped_row_capacity(tokens, {b.scratch_experts, b.scratch_top_k});

    uint32_t* base = reinterpret_cast<uint32_t*>(ctx.workspace + range.offset);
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

Result<OptimizedLaunchResult> try_launch_moe_router(const Program& program,
                                                    size_t index, size_t end,
                                                    HostExecutionContext& ctx,
                                                    hipStream_t stream) {
    const auto& b = program.dispatches[index];
    const Result<MoePlanView> plan = resolve_moe_plan(program, b, ctx);
    if (!plan.ok()) return plan.status();
    if (b.input_count != 1u) return bad("moe router: input_count != 1");
    const Result<HostResolvedValue> in_res =
        resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!in_res.ok()) return in_res.status();
    const HostResolvedValue in = in_res.value();
    if (in.dtype != ValueDType::F32) return bad("moe router: logits are not f32");
    if (in.row_domain != ValueRowDomain::TOKEN_ROWS) return bad("moe router: logits row domain");
    if (in.feature_count != plan.value().experts)
        return bad("moe router: logits are not one column per expert");
    if (in.ptr == nullptr) return bad("moe router: logits unbound");
    if (in.row_stride < in.feature_count) return bad("moe router: logits row stride");

    uint32_t* route_freq = nullptr;
    if (b.parameter_index1 != ::shelf::runtime::kNoParameter) {
        if (ctx.host_parameters == nullptr ||
            b.parameter_index1 >= ctx.host_parameter_count) {
            return bad("moe router: route frequency parameter out of range");
        }
        route_freq = reinterpret_cast<uint32_t*>(
            const_cast<void*>(ctx.host_parameters[b.parameter_index1].device_ptr));
    }
    const auto& p = plan.value();
    if (p.tokens <= 16u && !ctx.value_trace && !ctx.layer_override_count &&
        index + 2u < end && index + 2u < program.dispatches.size()) {
        const auto& scan = program.dispatches[index + 1u];
        const auto& scatter = program.dispatches[index + 2u];
        const auto same_plan = [&](const DispatchBinding& other) {
            return other.input_count == 0u && other.scratch_slot == b.scratch_slot &&
                   other.scratch_tokens == b.scratch_tokens && other.scratch_experts == b.scratch_experts &&
                   other.scratch_top_k == b.scratch_top_k;
        };
        if (scan.kernel_id == KernelId::MOE_PLAN_SCAN && scatter.kernel_id == KernelId::MOE_PLAN_SCATTER &&
            scan.parameter_index0 == ::shelf::runtime::kNoParameter && same_plan(scan) && same_plan(scatter)) {
            if (p.experts == 256u && p.top_k == 8u) {
                const auto err = ::shelf::kernel::launch_moe_decode_plan(
                    static_cast<const float*>(in.ptr), in.row_stride, p.arrays, p.tokens,
                    ctx.error_word, route_freq, stream);
                if (err != hipSuccess)
                    return Status::hip_error("moe decode plan", hipGetErrorString(err), __FILE__, __LINE__);
                record_physical_launch(1u);
                for (unsigned i = 0; i < 3u; ++i) record_optimized_op();
                return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
            }
            if (p.experts == 512u && p.top_k <= 16u && p.top_k > 0u) {
                const auto err = ::shelf::kernel::launch_moe_decode_plan_512(
                    static_cast<const float*>(in.ptr), in.row_stride, p.arrays, p.tokens,
                    p.top_k, ctx.error_word, route_freq, stream);
                if (err != hipSuccess && err != hipErrorNotSupported)
                    return Status::hip_error("moe decode plan 512", hipGetErrorString(err), __FILE__, __LINE__);
                if (err == hipSuccess) {
                    record_physical_launch(1u);
                    for (unsigned i = 0; i < 3u; ++i) record_optimized_op();
                    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
                }
            }
        }
    }
    const hipError_t herr = ::shelf::kernel::launch_moe_router(
        static_cast<const float*>(in.ptr), in.row_stride, plan.value().arrays.sel_expert,
        plan.value().arrays.sel_weight, plan.value().arrays.tile_counts, plan.value().tokens,
        plan.value().experts, plan.value().top_k, ctx.error_word, stream, route_freq);
    if (herr != hipSuccess)
        return Status::hip_error("moe router launch", hipGetErrorString(herr), __FILE__,
                                 __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_moe_router_plan_fused(
    const Program& program, size_t index, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.value_trace != nullptr ||
        ctx.layer_override_count != 0u || ctx.num_prefill_requests != 0u ||
        ctx.num_verify_requests != 0u || ctx.actual_rows != 1u ||
        !::shelf::runtime::is_target_execution_class(program.execution_class) ||
        program.execution_class == ::shelf::runtime::ExecutionClass::PREFILL)
        return kNone;
    if (index + 2u >= end) return kNone;
    const auto& rb = program.dispatches[index];
    const auto& sb = program.dispatches[index + 1u];
    const auto& cb = program.dispatches[index + 2u];
    if (rb.kernel_id != KernelId::MOE_ROUTER || sb.kernel_id != KernelId::MOE_PLAN_SCAN ||
        cb.kernel_id != KernelId::MOE_PLAN_SCATTER)
        return kNone;
    if (rb.input_count != 1u || sb.input_count != 0u || cb.input_count != 0u) return kNone;
    if (rb.scratch_slot != sb.scratch_slot || rb.scratch_slot != cb.scratch_slot) return kNone;
    if (rb.scratch_tokens != sb.scratch_tokens || rb.scratch_tokens != cb.scratch_tokens ||
        rb.scratch_experts != sb.scratch_experts || rb.scratch_experts != cb.scratch_experts ||
        rb.scratch_top_k != sb.scratch_top_k || rb.scratch_top_k != cb.scratch_top_k)
        return kNone;
    if (sb.parameter_index0 != ::shelf::runtime::kNoParameter) return kNone;
    if (rb.parameter_index1 != ::shelf::runtime::kNoParameter) return kNone;
    const Result<MoePlanView> plan = resolve_moe_plan(program, rb, ctx);
    if (!plan.ok()) return plan.status();
    if (plan.value().tokens != 1u ||
        plan.value().experts > ::shelf::kernel::kMoeRouterMaxExperts ||
        plan.value().experts == 0u ||
        plan.value().top_k == 0u ||
        plan.value().top_k > ::shelf::kernel::kMoeRouterMaxTopK ||
        plan.value().group_capacity < std::min(plan.value().top_k, plan.value().experts))
        return kNone;
    if (plan.value().experts == 512u &&
        plan.value().top_k <= 16u)
        return kNone;
    const Result<HostResolvedValue> in_res =
        resolve_host_value(program, ValueId{rb.input_slots[0]}, ctx);
    if (!in_res.ok()) return in_res.status();
    const HostResolvedValue in = in_res.value();
    if (in.dtype != ValueDType::F32 || in.row_domain != ValueRowDomain::TOKEN_ROWS ||
        in.feature_count != plan.value().experts || in.ptr == nullptr ||
        in.row_stride < in.feature_count)
        return kNone;
    const auto& a = plan.value().arrays;
    const hipError_t herr = ::shelf::kernel::launch_moe_one_row_router_plan(
        static_cast<const float*>(in.ptr), in.row_stride, a.sel_expert, a.sel_weight,
        a.tile_counts, a.expert_row_begin, a.tile_base, a.expert_group_begin, a.group_expert,
        a.group_rows, a.group_count, a.row_token, a.slot_row_of, a.hit_slot, a.hit_rows,
        a.hit_base, a.hit_count, a.hit_expert_group_begin, a.miss_count,
        plan.value().experts, plan.value().top_k, plan.value().group_capacity, ctx.error_word, stream);
    if (herr == hipErrorNotSupported) return kNone;
    if (herr != hipSuccess)
        return Status::hip_error("moe one row router plan launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    record_optimized_op();
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
}

Result<OptimizedLaunchResult> try_launch_moe_plan_scan(const Program& program,
                                                       const DispatchBinding& b,
                                                       HostExecutionContext& ctx,
                                                       hipStream_t stream) {
    const Result<MoePlanView> plan = resolve_moe_plan(program, b, ctx);
    if (!plan.ok()) return plan.status();
    if (b.input_count != 0u) return bad("moe plan scan: input_count != 0");
    const auto& a = plan.value().arrays;
    const int32_t* expert_slot = nullptr;
    if (b.parameter_index0 != ::shelf::runtime::kNoParameter) {
        if (ctx.host_parameters == nullptr ||
            b.parameter_index0 >= ctx.host_parameter_count) {
            return bad("moe plan scan: slot map parameter out of range");
        }
        expert_slot = static_cast<const int32_t*>(
            ctx.host_parameters[b.parameter_index0].device_ptr);
        if (expert_slot == nullptr) return bad("moe plan scan: slot map is unbound");
    }
    ctx.cpu_expert_slots = expert_slot;
    const hipError_t herr = ::shelf::kernel::launch_moe_slot_scan_split(
        a.tile_counts, a.expert_row_begin, a.tile_base, a.expert_group_begin, a.group_expert,
        a.group_rows, a.group_count, a.row_token, expert_slot, a.hit_slot, a.hit_rows,
        a.hit_base, a.hit_count, a.miss_slot, a.miss_rows, a.miss_base, a.miss_count,
        a.hit_expert_group_begin, a.miss_expert_group_begin,
        plan.value().tokens, plan.value().experts, plan.value().top_k, stream);
    if (herr != hipSuccess)
        return Status::hip_error("moe plan scan launch", hipGetErrorString(herr), __FILE__,
                                 __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_moe_plan_scatter(const Program& program,
                                                          const DispatchBinding& b,
                                                          HostExecutionContext& ctx,
                                                          hipStream_t stream) {
    const Result<MoePlanView> plan = resolve_moe_plan(program, b, ctx);
    if (!plan.ok()) return plan.status();
    if (b.input_count != 0u) return bad("moe plan scatter: input_count != 0");
    const auto& a = plan.value().arrays;
    const hipError_t herr = ::shelf::kernel::launch_moe_slot_scatter(
        a.sel_expert, a.tile_base, a.expert_row_begin, a.expert_group_begin, a.row_token,
        a.slot_row_of, plan.value().tokens, plan.value().experts, plan.value().top_k, stream);
    if (herr != hipSuccess)
        return Status::hip_error("moe plan scatter launch", hipGetErrorString(herr), __FILE__,
                                 __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_moe_plan_scan_scatter(
    const Program& program, size_t index, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.value_trace || ctx.layer_override_count) return kNone;
    if (ctx.actual_rows > ::shelf::kernel::kMoeSlotTileTokens * 4u) return kNone;
    if (index + 1u >= end) return kNone;
    const auto& scan_b = program.dispatches[index];
    const auto& scatter_b = program.dispatches[index + 1u];
    if (scatter_b.kernel_id != ::shelf::runtime::KernelId::MOE_PLAN_SCATTER) return kNone;
    if (scan_b.input_count != 0u || scatter_b.input_count != 0u) return kNone;
    const Result<MoePlanView> scan_plan = resolve_moe_plan(program, scan_b, ctx);
    if (!scan_plan.ok()) return scan_plan.status();
    const Result<MoePlanView> scatter_plan = resolve_moe_plan(program, scatter_b, ctx);
    if (!scatter_plan.ok()) return scatter_plan.status();
    const int32_t* expert_slot = nullptr;
    if (scan_b.parameter_index0 != ::shelf::runtime::kNoParameter) {
        if (ctx.host_parameters == nullptr ||
            scan_b.parameter_index0 >= ctx.host_parameter_count)
            return bad("moe plan scan: slot map parameter out of range");
        expert_slot = static_cast<const int32_t*>(
            ctx.host_parameters[scan_b.parameter_index0].device_ptr);
        if (expert_slot == nullptr) return bad("moe plan scan: slot map is unbound");
    }
    const auto& s = scan_plan.value().arrays;
    const auto& o = scatter_plan.value().arrays;
    ctx.cpu_expert_slots = expert_slot;
    const hipError_t herr = ::shelf::kernel::launch_moe_slot_scan_scatter_split(
        s.tile_counts, s.expert_row_begin, s.tile_base, s.expert_group_begin, s.group_expert,
        s.group_rows, s.group_count, s.row_token, expert_slot, s.hit_slot, s.hit_rows,
        s.hit_base, s.hit_count, s.miss_slot, s.miss_rows, s.miss_base, s.miss_count,
        s.hit_expert_group_begin, s.miss_expert_group_begin, o.sel_expert, o.slot_row_of,
        scan_plan.value().tokens, scan_plan.value().experts, scan_plan.value().top_k, stream);
    if (herr == hipErrorNotSupported) return kNone;
    if (herr != hipSuccess)
        return Status::hip_error("moe plan scan scatter launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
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

Result<OptimizedLaunchResult> try_launch_moe_grouped_bf16(const Program& program,
    const DispatchBinding& b, HostExecutionContext& ctx, hipStream_t stream) {
    auto plan = resolve_moe_plan(program, b, ctx);
    if (!plan.ok()) return plan.status();
    if (b.input_count != 1u || b.output_count != 1u) return bad("BF16 expert io count");
    auto in = resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!in.ok()) return in.status();
    auto out = resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!out.ok()) return out.status();
    if (!ctx.weights || b.weight_index >= ctx.weight_count) return bad("BF16 expert index");
    const auto& w = ctx.weights[b.weight_index];
    const auto& x = in.value();
    const auto& y = out.value();
    const auto& p = plan.value();
    if (!w.payload.bf16.data || !x.ptr || !y.ptr ||
        w.format != ::shelf::quantization::WeightFormat::Bf16 ||
        w.k_padded != w.cols || w.experts != p.experts ||
        x.dtype != ValueDType::BF16 || y.dtype != ValueDType::BF16 ||
        (x.row_domain != ValueRowDomain::TOKEN_ROWS && x.row_domain != ValueRowDomain::GROUPED_ROWS) ||
        y.row_domain != ValueRowDomain::GROUPED_ROWS ||
        x.feature_count != w.cols || y.feature_count != w.rows ||
        x.row_stride < x.feature_count || y.row_stride < y.feature_count)
        return bad("BF16 expert geometry mismatch");
    bf16_expert_gemv<<<dim3((w.rows + 7u) / 8u, p.tokens * p.top_k), 256, 0, stream>>>(
        static_cast<const __hip_bfloat16*>(w.payload.bf16.data), static_cast<const __hip_bfloat16*>(x.ptr),
        static_cast<__hip_bfloat16*>(y.ptr), p.arrays.sel_expert, p.arrays.slot_row_of,
        w.rows, w.cols, x.row_stride, y.row_stride, p.top_k, x.row_domain == ValueRowDomain::TOKEN_ROWS);
    const auto err = hipGetLastError();
    if (err != hipSuccess) return Status::hip_error("BF16 grouped linear", hipGetErrorString(err), __FILE__, __LINE__);
    record_physical_launch(1u);
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 1u};
}

Result<OptimizedLaunchResult> try_launch_moe_grouped_linear(const Program& program,
                                                            const DispatchBinding& b,
                                                            HostExecutionContext& ctx,
                                                            hipStream_t stream) {
    const Result<MoePlanView> plan = resolve_moe_plan(program, b, ctx);
    if (!plan.ok()) return plan.status();
    if (b.output_count != 1u || b.input_count != 0u)
        return bad("moe grouped linear: bad io count");
    if (b.weight_index >= ctx.weight_count || ctx.weights == nullptr)
        return bad("moe grouped linear: weight_index invalid");
    if (b.workspace_slot == ::shelf::runtime::kNoWorkspace)
        return bad("moe grouped linear: no activation plane");
    if (b.workspace_slot >= program.workspace.ranges.size())
        return bad("moe grouped linear: workspace_slot invalid");

    const WeightSlot e = ctx.weights[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Mxfp4G32)
        return bad("moe grouped linear: encoding != Mxfp4");
    if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr)
        return bad("moe grouped linear: weight planes missing");
    if (e.experts < 2u) return bad("moe grouped linear: weight is not a rank-3 expert plane");
    if (!e.payload.block.preshuffled) return bad("moe grouped linear: weight not preshuffled");
    if (e.payload.block.weight_scale_group != 32u)
        return bad("moe grouped linear: weight_scale_group must be 32");
    const uint32_t wkp = e.k_padded;
    if (wkp == 0u || (wkp & 127u) != 0u) return bad("moe grouped linear: k_padded invalid");
    if (e.rows == 0u || (e.rows & 15u) != 0u)
        return bad("moe grouped linear: expert rows are not 16 aligned");
    const uint32_t nb = wkp >> 5;
    if (e.payload.block.codes_row_stride_bytes !=
            nb * ::shelf::quantization::mxfp4::mxfp4_native_block_bytes ||
        e.payload.block.scale_row_stride_bytes != nb ||
        e.payload.block.storage_scale_stride_bytes != nb)
        return bad("moe grouped linear: expert row strides are not the native layout");
    if (e.payload.block.codes_batch_stride_bytes !=
            ::shelf::quantization::mxfp4::mxfp4_native_codes_batch_stride_bytes(e.rows, wkp) ||
        e.payload.block.scales_batch_stride_bytes !=
            ::shelf::quantization::mxfp4::mxfp4_native_scale_batch_stride_bytes(e.rows, wkp))
        return bad("moe grouped linear: expert batch strides are not the native layout");

    const uint32_t akp = b.activation_kp;
    if (akp != wkp) return bad("moe grouped linear: activation_kp != weight k_padded");
    if (b.activation_max_rows == 0u) return bad("moe grouped linear: activation_max_rows == 0");
    const Int8ActivationWorkspaceLayout layout =
        Int8ActivationWorkspaceLayout::make(akp, b.activation_max_rows);
    if (layout.k_padded != akp || layout.code_row_stride_bytes != b.activation_code_stride ||
        layout.scale_row_stride_bytes != b.activation_scale_stride)
        return bad("moe grouped linear: activation plane layout mismatch");
    if (b.activation_max_rows < plan.value().row_capacity)
        return bad("moe grouped linear: activation plane smaller than the group rows");

    const Result<HostResolvedValue> out_res =
        resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!out_res.ok()) return out_res.status();
    const HostResolvedValue out = out_res.value();
    if (out.row_domain != ValueRowDomain::GROUPED_ROWS)
        return bad("moe grouped linear: output is not in group rows");
    if (out.feature_count != e.rows)
        return bad("moe grouped linear: output features != expert rows");
    if (out.row_stride < e.rows) return bad("moe grouped linear: output row stride too small");
    if (out.dtype != ValueDType::BF16 && out.dtype != ValueDType::F32)
        return bad("moe grouped linear: output dtype not BF16/F32");

    uint8_t* range_base = ctx.workspace + program.workspace.ranges[b.workspace_slot].offset;
    const uint8_t* acodes = reinterpret_cast<const uint8_t*>(range_base + layout.codes_offset);
    const float* ascales = reinterpret_cast<const float*>(range_base + layout.scales_offset);

    auto launch_plane = [&](const WeightSlot& plane, const uint32_t* slot,
                            const uint32_t* rows, const uint32_t* base,
                            const uint32_t* count) -> hipError_t {
        return ::shelf::kernel::launch_gemm_mxfp4_w4a8_grouped_split(
            static_cast<const uint8_t*>(plane.payload.block.codes),
            static_cast<const uint8_t*>(plane.payload.block.scales),
            plane.payload.block.row_ref_exact && plane.payload.block.row_ref != nullptr
                ? static_cast<const uint8_t*>(plane.payload.block.row_ref)
                : nullptr,
            reinterpret_cast<const int8_t*>(acodes), ascales, out.ptr,
            out.dtype == ValueDType::BF16 ? ::shelf::kernel::Mxfp4GemmOutputDType::BF16
                                         : ::shelf::kernel::Mxfp4GemmOutputDType::F32,
            plane.rows, wkp, plane.rows, plane.payload.block.codes_batch_stride_bytes,
            plane.payload.block.scales_batch_stride_bytes, plane.payload.block.scale_row_stride_bytes,
            b.activation_code_stride, b.activation_scale_stride, out.row_stride, slot, rows,
            base, count, plan.value().group_capacity, stream);
    };

    hipError_t herr = launch_plane(e, plan.value().arrays.hit_slot, plan.value().arrays.hit_rows,
                                   plan.value().arrays.hit_base,
                                   plan.value().arrays.hit_count);
    if (herr == hipErrorNotSupported) return kNone;
    if (herr != hipSuccess)
        return Status::hip_error("moe grouped gemm launch", hipGetErrorString(herr), __FILE__,
                                 __LINE__);

    if (b.host_weight_index != ::shelf::runtime::kNoWeight) {
        if (b.host_weight_index >= ctx.weight_count)
            return bad("moe grouped linear: host weight_index invalid");
        const WeightSlot host = ctx.weights[b.host_weight_index];
        if (host.format != ::shelf::quantization::WeightFormat::Mxfp4G32 ||
            host.payload.block.codes == nullptr || host.payload.block.scales == nullptr ||
            host.experts < 2u || !host.payload.block.preshuffled ||
            host.payload.block.weight_scale_group != 32u ||
            host.rows != e.rows || host.k_padded != wkp ||
            host.payload.block.codes_row_stride_bytes != e.payload.block.codes_row_stride_bytes ||
            host.payload.block.scale_row_stride_bytes != e.payload.block.scale_row_stride_bytes ||
            host.payload.block.storage_scale_stride_bytes != e.payload.block.storage_scale_stride_bytes ||
            host.payload.block.codes_batch_stride_bytes != e.payload.block.codes_batch_stride_bytes ||
            host.payload.block.scales_batch_stride_bytes != e.payload.block.scales_batch_stride_bytes)
            return bad("moe grouped linear: host expert plane mismatch");
        herr = launch_plane(host, plan.value().arrays.miss_slot,
                            plan.value().arrays.miss_rows, plan.value().arrays.miss_base,
                            plan.value().arrays.miss_count);
        if (herr == hipErrorNotSupported) return kNone;
        if (herr != hipSuccess)
            return Status::hip_error("moe grouped host gemm launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_moe_grouped_fp8(const Program& program,
                                                         const DispatchBinding& b,
                                                         HostExecutionContext& ctx,
                                                         hipStream_t stream) {
    const Result<MoePlanView> plan = resolve_moe_plan(program, b, ctx);
    if (!plan.ok()) return plan.status();
    if (b.output_count != 1u || b.input_count != 0u)
        return bad("fp8 grouped linear: bad io count");
    if (b.weight_index >= ctx.weight_count || ctx.weights == nullptr)
        return bad("fp8 grouped linear: weight_index invalid");
    if (b.workspace_slot == ::shelf::runtime::kNoWorkspace)
        return bad("fp8 grouped linear: no activation plane");
    if (b.workspace_slot >= program.workspace.ranges.size())
        return bad("fp8 grouped linear: workspace_slot invalid");

    const WeightSlot e = ctx.weights[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Fp8Block128)
        return bad("fp8 grouped linear: encoding != Fp8Finegrained");
    if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr)
        return bad("fp8 grouped linear: weight planes missing");
    if (e.experts < 2u) return bad("fp8 grouped linear: weight is not a rank-3 expert plane");
    if (!e.payload.block.preshuffled) return bad("fp8 grouped linear: weight not preshuffled");
    if (e.payload.block.weight_scale_group != 128u)
        return bad("fp8 grouped linear: weight_scale_group must be 128");
    const uint32_t wkp = e.k_padded;
    if (wkp == 0u || (wkp & 127u) != 0u) return bad("fp8 grouped linear: k_padded invalid");
    if (e.rows == 0u || (e.rows & 127u) != 0u)
        return bad("fp8 grouped linear: expert rows are not 128 aligned");
    if (e.payload.block.codes_row_stride_bytes != wkp * 16u ||
        e.payload.block.scale_row_stride_bytes != (wkp >> 7) * sizeof(float))
        return bad("fp8 grouped linear: expert tile strides are not the native layout");
    if (e.payload.block.codes_batch_stride_bytes !=
            static_cast<uint64_t>(e.rows) * wkp ||
        e.payload.block.scales_batch_stride_bytes !=
            static_cast<uint64_t>(e.rows >> 7) * e.payload.block.scale_row_stride_bytes)
        return bad("fp8 grouped linear: expert batch strides are not the native layout");

    const uint32_t akp = b.activation_kp;
    if (akp != wkp) return bad("fp8 grouped linear: activation_kp != weight k_padded");
    if (b.activation_max_rows == 0u) return bad("fp8 grouped linear: activation_max_rows == 0");
    const Int8ActivationWorkspaceLayout layout =
        Int8ActivationWorkspaceLayout::make(akp, b.activation_max_rows);
    if (layout.k_padded != akp || layout.code_row_stride_bytes != b.activation_code_stride ||
        layout.scale_row_stride_bytes != b.activation_scale_stride)
        return bad("fp8 grouped linear: activation plane layout mismatch");
    if (b.activation_max_rows < plan.value().row_capacity)
        return bad("fp8 grouped linear: activation plane smaller than the group rows");

    const Result<HostResolvedValue> out_res =
        resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!out_res.ok()) return out_res.status();
    const HostResolvedValue out = out_res.value();
    if (out.row_domain != ValueRowDomain::GROUPED_ROWS)
        return bad("fp8 grouped linear: output is not in group rows");
    if (out.feature_count != e.rows)
        return bad("fp8 grouped linear: output features != expert rows");
    if (out.row_stride < e.rows) return bad("fp8 grouped linear: output row stride too small");
    if (out.dtype != ValueDType::BF16 && out.dtype != ValueDType::F32)
        return bad("fp8 grouped linear: output dtype not BF16/F32");

    uint8_t* range_base = ctx.workspace + program.workspace.ranges[b.workspace_slot].offset;
    const uint8_t* acodes = reinterpret_cast<const uint8_t*>(range_base + layout.codes_offset);
    const float* ascales = reinterpret_cast<const float*>(range_base + layout.scales_offset);

    auto launch_plane = [&](const WeightSlot& plane, const uint32_t* slot,
                            const uint32_t* rows, const uint32_t* base,
                            const uint32_t* count) -> hipError_t {
        return ::shelf::kernel::launch_gemm_fp8_finegrained_w8a8_grouped(
            static_cast<const uint8_t*>(plane.payload.block.codes),
            static_cast<const float*>(plane.payload.block.scales), acodes, ascales, out.ptr,
            out.dtype == ValueDType::BF16
                ? ::shelf::kernel::Fp8FinegrainedGemmOutputDType::BF16
                : ::shelf::kernel::Fp8FinegrainedGemmOutputDType::F32,
            plane.rows, wkp, plane.payload.block.codes_batch_stride_bytes,
            plane.payload.block.scales_batch_stride_bytes, plane.payload.block.scale_row_stride_bytes,
            b.activation_code_stride, b.activation_scale_stride, out.row_stride, slot, rows,
            base, count, plan.value().group_capacity, stream);
    };

    hipError_t herr = launch_plane(e, plan.value().arrays.hit_slot, plan.value().arrays.hit_rows,
                                   plan.value().arrays.hit_base,
                                   plan.value().arrays.hit_count);
    if (herr == hipErrorNotSupported) return kNone;
    if (herr != hipSuccess)
        return Status::hip_error("fp8 grouped gemm launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);

    if (b.host_weight_index != ::shelf::runtime::kNoWeight) {
        if (b.host_weight_index >= ctx.weight_count)
            return bad("fp8 grouped linear: host weight_index invalid");
        const WeightSlot host = ctx.weights[b.host_weight_index];
        if (host.format != ::shelf::quantization::WeightFormat::Fp8Block128 ||
            host.payload.block.codes == nullptr || host.payload.block.scales == nullptr ||
            host.experts < 2u || !host.payload.block.preshuffled ||
            host.payload.block.weight_scale_group != 128u ||
            host.rows != e.rows || host.k_padded != wkp ||
            host.payload.block.codes_batch_stride_bytes != e.payload.block.codes_batch_stride_bytes ||
            host.payload.block.scales_batch_stride_bytes != e.payload.block.scales_batch_stride_bytes ||
            host.payload.block.scale_row_stride_bytes != e.payload.block.scale_row_stride_bytes)
            return bad("fp8 grouped linear: host expert plane mismatch");
        herr = launch_plane(host, plan.value().arrays.miss_slot,
                            plan.value().arrays.miss_rows, plan.value().arrays.miss_base,
                            plan.value().arrays.miss_count);
        if (herr == hipErrorNotSupported) return kNone;
        if (herr != hipSuccess)
            return Status::hip_error("fp8 grouped host gemm launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

namespace {
bool span_overlap(uintptr_t a0, uintptr_t a1, uintptr_t b0, uintptr_t b1) {
    return a0 < b1 && b0 < a1;
}
}

bool moe_swiglu_fusion_available(const ::shelf::runtime::Program& program,
                                 const ::shelf::runtime::DispatchBinding& b,
                                 HostExecutionContext& ctx) {
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u)
        return false;
    const MoeSwigluProducer producer = moe_find_swiglu_producer(program, b, ctx);
    if (!producer.found) return false;
    MoePreRotatePlane plane;
    if (!moe_pre_rotate_plane(program, b, ctx, plane)) return false;
    const uint64_t plane_elems = static_cast<uint64_t>(b.activation_max_rows);
    const uintptr_t c0 = reinterpret_cast<uintptr_t>(plane.codes);
    const uintptr_t c1 = c0 + plane_elems * b.activation_kp;
    const uintptr_t g0 = reinterpret_cast<uintptr_t>(producer.gate);
    const uintptr_t g1 = g0 + plane_elems * producer.gate_row_stride * 2u;
    const uintptr_t u0 = reinterpret_cast<uintptr_t>(producer.up);
    const uintptr_t u1 = u0 + plane_elems * producer.up_row_stride * 2u;
    return !span_overlap(c0, c1, g0, g1) && !span_overlap(c0, c1, u0, u1);
}

bool moe_pre_rotate_plane(const ::shelf::runtime::Program& program,
                          const ::shelf::runtime::DispatchBinding& b,
                          HostExecutionContext& ctx, MoePreRotatePlane& out) {
    out = MoePreRotatePlane{};
    if (ctx.workspace == nullptr || ctx.weights == nullptr) return false;
    if (b.weight_index >= ctx.weight_count) return false;
    const WeightSlot e = ctx.weights[b.weight_index];
    if (b.workspace_slot == ::shelf::runtime::kNoWorkspace ||
        b.workspace_slot >= program.workspace.ranges.size() ||
        b.activation_max_rows == 0u || b.activation_kp != e.cols)
        return false;
    const Result<MoePlanView> plan = resolve_moe_plan(program, b, ctx);
    if (!plan.ok()) return false;
    if (uint64_t{plan.value().tokens} * plan.value().top_k < 128u) return false;
    const uint64_t code_bytes =
        static_cast<uint64_t>(b.activation_max_rows) * b.activation_kp;
    const uint64_t scale_bytes = static_cast<uint64_t>(b.activation_max_rows) *
                                 (b.activation_kp / 128u) * sizeof(float);
    const uint64_t aligned = (code_bytes + 255ull) & ~std::uint64_t{255ull};
    const auto& range = program.workspace.ranges[b.workspace_slot];
    if (aligned > range.bytes || scale_bytes > range.bytes - aligned) return false;
    out.codes = ctx.workspace + range.offset;
    out.scales = reinterpret_cast<float*>(out.codes + aligned);
    return true;
}

MoeSwigluProducer moe_find_swiglu_producer(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx) {
    MoeSwigluProducer out;
    if (b.input_count != 1u) return out;
    const uint32_t slot = b.input_slots[0];
    const Result<HostResolvedValue> dst = resolve_host_value(program, ValueId{slot}, ctx);
    if (!dst.ok() || dst.value().ptr == nullptr) return out;
    size_t b_index = program.dispatches.size();
    for (size_t idx = 0; idx < program.dispatches.size(); ++idx)
        if (&program.dispatches[idx] == &b) { b_index = idx; break; }
    const DispatchBinding* src = nullptr;
    size_t src_index = 0;
    for (size_t idx = 0; idx < b_index; ++idx) {
        const auto& d = program.dispatches[idx];
        if (d.kernel_id == KernelId::SWIGLU && d.output_count == 1u &&
            d.output_slots[0] == slot) {
            src = &d;
            src_index = idx;
        }
    }
    if (src == nullptr) return out;
    moe_b1_gate_up::Match fused_match{};
    if (ctx.actual_rows == 1u && moe_b1_opt_enabled() &&
        moe_b1_gate_up::match(program, src_index, ctx, fused_match))
        return out;
    moe_grouped_gate_up_swiglu::Match grouped_match{};
    const uint32_t max_grouped_rows = ctx.num_prefill_requests == 0u ? 64u : 16u;
    if (ctx.actual_rows >= 1u && ctx.actual_rows <= max_grouped_rows &&
        moe_grouped_gate_up_swiglu::match(program, src_index, ctx, grouped_match))
        return out;
    for (size_t idx = src_index + 1u; idx < program.dispatches.size(); ++idx) {
        const auto& d = program.dispatches[idx];
        if (&d == &b) continue;
        for (uint32_t k = 0; k < d.input_count; ++k)
            if (d.input_slots[k] == slot) return out;
    }
    const ::shelf::runtime::ValueBinding* vb = program.find_value(ValueId{slot});
    if (vb == nullptr ||
        (vb->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
         vb->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW))
        return out;
    PhysicalElementwiseLaunch elem{};
    const auto resolved = resolve_elementwise_physical(program, *src, ctx, elem);
    if (!resolved.ok() || resolved.value() != PhysicalResolveStatus::Applicable ||
        elem.profile != ElementwiseProfile::SwigluBf16 || elem.rows == 0u ||
        elem.features == 0u || !elem.in0 || !elem.in1 || !elem.out0 ||
        elem.in0_stride < elem.features || elem.in1_stride < elem.features ||
        elem.out0_stride < elem.features)
        return out;
    if (reinterpret_cast<const void*>(elem.out0) != dst.value().ptr) return out;
    out.found = true;
    out.gate = reinterpret_cast<const void*>(elem.in0);
    out.up = reinterpret_cast<const void*>(elem.in1);
    out.out = reinterpret_cast<void*>(elem.out0);
    out.gate_row_stride = elem.in0_stride;
    out.up_row_stride = elem.in1_stride;
    out.out_row_stride = elem.out0_stride;
    out.rows = elem.rows;
    out.features = elem.features;
    out.bf16_intermediate = elem.aux != 0u;
    return out;
}

Result<OptimizedLaunchResult> try_launch_moe_grouped_exl3(const Program& program,
                                                          const DispatchBinding& b,
                                                          HostExecutionContext& ctx,
                                                          hipStream_t stream) {
    const MoeSwigluProducer swiglu = moe_find_swiglu_producer(program, b, ctx);
    const Result<MoePlanView> plan = resolve_moe_plan(program, b, ctx);
    if (!plan.ok()) return plan.status();
    if (b.output_count != 1u || b.input_count != 1u)
        return bad("moe grouped exl3: bad io count");
    if (b.weight_index >= ctx.weight_count || ctx.weights == nullptr)
        return bad("moe grouped exl3: weight_index invalid");

    const WeightSlot e = ctx.weights[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Exl3Mul24)
        return bad("moe grouped exl3: encoding != Exl3");
    if (::shelf::quantization::resolve_compute_policy(e.format, e.compute) !=
        ::shelf::quantization::ComputePolicy::Int8AccumI32)
        return Status::unsupported("moe grouped exl3 requires mul24 INT8", __FILE__, __LINE__);
    if (e.payload.exl3.codes == nullptr || e.payload.exl3.suh == nullptr ||
        e.payload.exl3.svh == nullptr)
        return bad("moe grouped exl3: weight planes missing");
    if (e.experts < 2u) return bad("moe grouped exl3: weight is not an expert plane");
    if (e.k_padded != e.cols || (e.cols & 127u) != 0u || (e.rows & 127u) != 0u)
        return bad("moe grouped exl3: shape is not 128-aligned");

    const Result<HostResolvedValue> in_res =
        resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!in_res.ok()) return in_res.status();
    const HostResolvedValue in = in_res.value();
    const bool token_rows = in.row_domain == ValueRowDomain::TOKEN_ROWS;
    if (in.dtype != ValueDType::BF16 ||
        (!token_rows && in.row_domain != ValueRowDomain::GROUPED_ROWS))
        return bad("moe grouped exl3: input is not BF16 token/group rows");
    if (in.feature_count != e.cols || in.row_stride < in.feature_count)
        return bad("moe grouped exl3: input features mismatch");
    if (in.ptr == nullptr) return bad("moe grouped exl3: input unbound");

    const Result<HostResolvedValue> out_res =
        resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!out_res.ok()) return out_res.status();
    const HostResolvedValue out = out_res.value();
    if (out.row_domain != ValueRowDomain::GROUPED_ROWS)
        return bad("moe grouped exl3: output is not in group rows");
    if (out.feature_count != e.rows || out.row_stride < out.feature_count)
        return bad("moe grouped exl3: output features mismatch");
    if (out.dtype != ValueDType::BF16 && out.dtype != ValueDType::F32)
        return bad("moe grouped exl3: output dtype not BF16/F32");
    if (out.ptr == nullptr) return bad("moe grouped exl3: output unbound");

    ::shelf::kernel::Exl3GroupedArgs args;
    args.trellis = e.payload.exl3.codes;
    args.suh = e.payload.exl3.suh;
    args.svh = e.payload.exl3.svh;
    args.input = in.ptr;
    args.output = out.ptr;
    args.out_features = e.rows;
    args.k = e.cols;
    args.input_row_stride = in.row_stride;
    args.output_row_stride = out.row_stride;
    args.output_dtype = out.dtype == ValueDType::BF16 ? 0u : 1u;
    args.ka = e.payload.exl3.ka;
    args.expert_rates = e.exl3_rate_blocks();
    args.half = e.payload.exl3.half_rate;
    args.trellis_batch_stride = e.payload.exl3.codes_batch_stride_bytes;
    args.suh_batch_stride = e.payload.exl3.suh_batch_stride_bytes;
    args.svh_batch_stride = e.payload.exl3.svh_batch_stride_bytes;
    args.exl3_mod4_packed = e.payload.exl3.exl3_mod4_packed;
    args.group_expert = plan.value().arrays.group_expert;
    args.group_rows = plan.value().arrays.group_rows;
    args.group_count = plan.value().arrays.group_count;
    args.expert_group_begin = plan.value().arrays.expert_group_begin;
    args.row_token = token_rows ? plan.value().arrays.row_token : nullptr;
    args.group_capacity = plan.value().group_capacity;
    args.avg_expert_rows = moe_avg_expert_rows(
        plan.value().tokens, plan.value().top_k, plan.value().experts);

    // One INT8 activation plane per projection: rotating once here replaces the rotation
    // every N-tile block would otherwise repeat. Decode-sized routing keeps the fused
    // rotation because a second launch costs more than it saves.
    MoePreRotatePlane pre_plane;
    (void)moe_pre_rotate_plane(program, b, ctx, pre_plane);
    uint8_t* const pre_codes = pre_plane.codes;
    float* const pre_scales = pre_plane.scales;

    const bool fused_swiglu =
        pre_codes != nullptr && moe_swiglu_fusion_available(program, b, ctx);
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
        if (pre_codes != nullptr) {
            const hipError_t perr = fused_swiglu
                ? ::shelf::kernel::launch_exl3_grouped_swiglu_activate(
                      swiglu.gate, swiglu.up, gpu_plane.payload.exl3.suh, pre_codes,
                      pre_scales, group_expert, group_rows, group_count, group_row_base,
                      args.row_token, b.activation_max_rows, e.cols,
                      swiglu.gate_row_stride, swiglu.up_row_stride,
                      swiglu.bf16_intermediate ? 1u : 0u,
                      gpu_plane.payload.exl3.suh_batch_stride_bytes, stream,
                      gpu_plane.payload.exl3.exl3_mod4_packed)
                : ::shelf::kernel::launch_exl3_grouped_activate(
                      in.ptr, gpu_plane.payload.exl3.suh, pre_codes, pre_scales, group_expert,
                      group_rows, group_count, group_row_base, args.row_token,
                      b.activation_max_rows, e.cols, in.row_stride,
                      gpu_plane.payload.exl3.suh_batch_stride_bytes, stream,
                      gpu_plane.payload.exl3.exl3_mod4_packed);
            if (perr != hipSuccess) return perr;
            a.pre_rotated_codes = pre_codes;
            a.pre_rotated_scales = pre_scales;
        }
        return ::shelf::kernel::launch_gemm_exl3_int8_grouped(a, stream);
    };

    bool cpu = e.payload.exl3.cpu_nmajor && ctx.cpu_moe &&
               plan.value().tokens <= CpuMoe::max_rows &&
               !ctx.value_trace && !ctx.layer_override_count;
    if (cpu) {
        if (!ctx.cpu_expert_slots || b.host_weight_index >= ctx.weight_count || ctx.cpu_projection >= 3u)
            return bad("CPU MoE projection plan");
        const auto& host = ctx.weights[b.host_weight_index];
        if (host.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
            !host.payload.exl3.cpu_nmajor || !host.payload.exl3.codes ||
            !host.payload.exl3.suh || !host.payload.exl3.svh ||
            (host.payload.exl3.ka != 3u && host.payload.exl3.ka != 4u) ||
            token_rows != (ctx.cpu_projection < 2u))
            return bad("CPU MoE host projection");
        if (ctx.cpu_projection == 0u) {
            const auto index = static_cast<size_t>(&b - program.dispatches.data());
            if (index + 3 >= program.dispatches.size()) return bad("CPU MoE missing FFN projections");
            const auto& up = program.dispatches[index+1];
            const auto& act = program.dispatches[index+2];
            const auto& down = program.dispatches[index+3];
            // act.flags carries bf16_intermediate, which the CPU SwiGLU does not implement.
            if (up.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || act.kernel_id != KernelId::SWIGLU ||
                act.flags != 0u ||
                down.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || up.input_slots[0] != b.input_slots[0] ||
                act.input_slots[0] != b.output_slots[0] || act.input_slots[1] != up.output_slots[0] ||
                down.input_slots[0] != act.output_slots[0] || up.host_weight_index >= ctx.weight_count ||
                down.host_weight_index >= ctx.weight_count)
                return bad("CPU MoE FFN wiring");
            const auto& up_host = ctx.weights[up.host_weight_index];
            const auto& down_host = ctx.weights[down.host_weight_index];
            if (up_host.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
                down_host.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
                !up_host.payload.exl3.cpu_nmajor || !down_host.payload.exl3.cpu_nmajor ||
                up_host.experts != host.experts || down_host.experts != host.experts)
                return bad("CPU MoE FFN residency");
            auto job = ctx.cpu_moe->job(host, up_host, down_host);
            if (!job.ok()) return job.status();
            ctx.cpu_split = plan.value().tokens > CpuMoe::decode_rows;
            auto st = ctx.cpu_moe->publish(job.value(), ctx.cpu_split, plan.value().tokens,
                plan.value().top_k, plan.value().experts, e.cols, in.ptr, in.row_stride,
                plan.value().arrays.sel_expert, plan.value().arrays.sel_weight, ctx.cpu_expert_slots,
                stream);
            if (!st.ok()) return st;
        }
        ++ctx.cpu_projection;
    }
    const bool single_group_per_expert = plan.value().tokens <= 16u;
    const uint32_t* hit_expert_group_begin =
        single_group_per_expert
            ? nullptr
            : (b.host_weight_index == ::shelf::runtime::kNoWeight
                   ? plan.value().arrays.expert_group_begin
                   : plan.value().arrays.hit_expert_group_begin);
    hipError_t herr = launch_plane(e, plan.value().arrays.hit_slot,
                                   plan.value().arrays.hit_rows,
                                   plan.value().arrays.hit_count,
                                   plan.value().arrays.hit_base,
                                   hit_expert_group_begin);
    if (herr != hipSuccess)
        return Status::hip_error("moe grouped exl3 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);

    if ((!cpu || ctx.cpu_split) && b.host_weight_index != ::shelf::runtime::kNoWeight) {
        if (b.host_weight_index >= ctx.weight_count)
            return bad("moe grouped exl3: host weight_index invalid");
        const WeightSlot host = ctx.weights[b.host_weight_index];
        if (host.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
            host.payload.exl3.codes == nullptr || host.payload.exl3.suh == nullptr ||
            host.payload.exl3.svh == nullptr || host.experts < 2u || host.rows != e.rows ||
            host.k_padded != e.k_padded || host.payload.exl3.ka != e.payload.exl3.ka ||
            host.payload.exl3.half_rate != e.payload.exl3.half_rate ||
            ::shelf::quantization::resolve_compute_policy(host.format, host.compute) !=
                ::shelf::quantization::resolve_compute_policy(e.format, e.compute) ||
            host.payload.exl3.codes_batch_stride_bytes != e.payload.exl3.codes_batch_stride_bytes ||
            host.payload.exl3.suh_batch_stride_bytes != e.payload.exl3.suh_batch_stride_bytes ||
            host.payload.exl3.svh_batch_stride_bytes != e.payload.exl3.svh_batch_stride_bytes)
            return bad("moe grouped exl3: host expert plane mismatch");
        if (cpu && ctx.cpu_projection == 1u) {
            auto st = ctx.cpu_moe->split(plan.value().arrays.miss_slot, plan.value().arrays.miss_rows,
                                         plan.value().arrays.miss_count, ctx.cpu_expert_slots,
                                         plan.value().experts, stream);
            if (!st.ok()) return st;
        }
        herr = launch_plane(host, plan.value().arrays.miss_slot,
                            plan.value().arrays.miss_rows,
                            plan.value().arrays.miss_count,
                            plan.value().arrays.miss_base,
                            single_group_per_expert
                                ? nullptr
                                : plan.value().arrays.miss_expert_group_begin);
        if (herr != hipSuccess)
            return Status::hip_error("moe grouped exl3 host launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

static Result<OptimizedLaunchResult> moe_combine_launch(
    const Program& program, const DispatchBinding& b, HostExecutionContext& ctx,
    hipStream_t stream, const void* gate_logits, uint32_t gate_logits_row_stride,
    bool gate_bf16) {
    const Result<MoePlanView> plan = resolve_moe_plan(program, b, ctx);
    if (!plan.ok()) return plan.status();
    if (b.input_count != 3u || b.output_count != 1u)
        return bad("moe combine: bad io count");

    const bool include_experts = (b.flags & 1u) != 0u;
    const bool include_shared = (b.flags & 2u) != 0u;
    const Result<HostResolvedValue> expert_res =
        resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!expert_res.ok()) return expert_res.status();
    const HostResolvedValue expert = expert_res.value();
    const Result<HostResolvedValue> shared_res =
        resolve_host_value(program, ValueId{b.input_slots[1]}, ctx);
    if (!shared_res.ok()) return shared_res.status();
    const HostResolvedValue shared = shared_res.value();
    HostResolvedValue gate;
    if (gate_logits != nullptr) {
        gate.ptr = const_cast<void*>(gate_logits);
        gate.row_stride = gate_logits_row_stride;
        gate.feature_count = 1u;
        gate.dtype = gate_bf16 ? ValueDType::BF16 : ValueDType::F32;
        gate.row_domain = ValueRowDomain::TOKEN_ROWS;
    } else {
        const Result<HostResolvedValue> gate_res =
            resolve_host_value(program, ValueId{b.input_slots[2]}, ctx);
        if (!gate_res.ok()) return gate_res.status();
        gate = gate_res.value();
    }
    const Result<HostResolvedValue> out_res =
        resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!out_res.ok()) return out_res.status();
    const HostResolvedValue out = out_res.value();

    if (out.dtype != ValueDType::BF16)
        return bad("moe combine: output must be bf16");
    if (include_experts && expert.dtype != ValueDType::BF16)
        return bad("moe combine: expert output must be bf16");
    const bool gate_dtype_ok =
        gate.dtype == ValueDType::F32 ||
        (gate_logits != nullptr && gate_bf16 && gate.dtype == ValueDType::BF16);
    if (include_shared && (shared.dtype != ValueDType::BF16 || !gate_dtype_ok))
        return bad("moe combine: shared value / gate dtype");
    if (expert.row_domain != ValueRowDomain::GROUPED_ROWS)
        return bad("moe combine: expert output is not in group rows");
    if (shared.row_domain != ValueRowDomain::TOKEN_ROWS ||
        out.row_domain != ValueRowDomain::TOKEN_ROWS)
        return bad("moe combine: shared or output is not one row per token");
    if (include_experts && expert.feature_count != out.feature_count)
        return bad("moe combine: expert feature count mismatch");
    if (include_shared && shared.feature_count != out.feature_count)
        return bad("moe combine: shared feature count mismatch");
    if (include_shared && gate.feature_count != 1u)
        return bad("moe combine: shared gate is not one column");
    if (include_shared && gate.row_stride == 0u)
        return bad("moe combine: shared gate row stride is zero");
    if (out.ptr == nullptr) return bad("moe combine: output unbound");
    if (include_experts && expert.ptr == nullptr) return bad("moe combine: expert unbound");
    if (include_shared && (shared.ptr == nullptr || gate.ptr == nullptr))
        return bad("moe combine: shared value unbound");
    if (include_experts && expert.row_stride < expert.feature_count)
        return bad("moe combine: expert row stride too small");
    if (include_shared && shared.row_stride < shared.feature_count)
        return bad("moe combine: shared row stride too small");
    if (include_experts) {
        const ::shelf::runtime::ValueBinding* expert_binding =
            program.find_value(ValueId{b.input_slots[0]});
        if (expert_binding == nullptr) return bad("moe combine: expert output unbound");
        const uint32_t elem = ::shelf::runtime::value_dtype_bytes(expert.dtype);
        if (elem == 0u ||
            expert_binding->bytes <
                static_cast<uint64_t>(plan.value().row_capacity) * expert.row_stride * elem)
            return bad("moe combine: group rows exceed the expert output plane");
    }

    const float* cold = nullptr;
    const int32_t* cold_slots = ctx.cpu_expert_slots;
    if (ctx.cpu_projection) {
        if (ctx.cpu_projection != 3 || !include_experts) return bad("CPU MoE combine plan");
        auto st = ctx.cpu_moe->wait(stream);
        if (!st.ok()) return st;
        cold = ctx.cpu_moe->output();
        if (ctx.cpu_split) cold_slots = ctx.cpu_moe->split_slots();
        ctx.cpu_projection = 0;
        ctx.cpu_split = false;
    }
    const bool pre_packed = include_experts && ctx.moe_down_packed_active &&
                            ctx.moe_down_packed_slot == b.input_slots[0];
    if (pre_packed) {
        if (cold != nullptr || ctx.moe_down_packed_bf16 == nullptr ||
            ctx.moe_down_packed_weight == nullptr || ctx.moe_down_packed_tok_count == nullptr ||
            ctx.moe_down_packed_tokens != plan.value().tokens ||
            ctx.moe_down_packed_top_k != plan.value().top_k ||
            ctx.moe_down_packed_stride < out.feature_count) {
            ctx.moe_down_packed_active = false;
            return bad("moe combine: pre-packed state mismatch");
        }
        const bool peer_write_packed =
            ctx.tp_peer_armed && ctx.tp_peer_out != nullptr &&
            b.output_slots[0] == ctx.tp_peer_value &&
            plan.value().tokens == ctx.actual_rows &&
            out.row_stride == out.feature_count && (out.feature_count & 7u) == 0u &&
            (ctx.moe_down_packed_stride & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(ctx.moe_down_packed_bf16) & 15u) == 0u &&
            (!include_shared || ((shared.row_stride & 7u) == 0u &&
                                 (reinterpret_cast<uintptr_t>(shared.ptr) & 15u) == 0u)) &&
            (reinterpret_cast<uintptr_t>(out.ptr) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(ctx.tp_peer_out) & 15u) == 0u;
        const auto* pk_bf16 = static_cast<const ::shelf::bf16_t*>(ctx.moe_down_packed_bf16);
        const float* pk_w = ctx.moe_down_packed_weight;
        const uint32_t* pk_cnt = ctx.moe_down_packed_tok_count;
        const uint32_t pk_stride = ctx.moe_down_packed_stride;
        ctx.moe_down_packed_active = false;
        ctx.moe_down_packed_slot = UINT32_MAX;
        ctx.moe_down_packed_bf16 = nullptr;
        ctx.moe_down_packed_weight = nullptr;
        ctx.moe_down_packed_tok_count = nullptr;
        ctx.moe_down_packed_tokens = 0u;
        ctx.moe_down_packed_top_k = 0u;
        ctx.moe_down_packed_stride = 0u;
        const hipError_t herr = ::shelf::kernel::launch_moe_combine_from_packed(
            static_cast<::shelf::bf16_t*>(out.ptr), pk_bf16, pk_w, pk_cnt,
            include_shared ? static_cast<const ::shelf::bf16_t*>(shared.ptr) : nullptr,
            include_shared ? gate.ptr : nullptr,
            plan.value().tokens, plan.value().top_k, out.feature_count,
            out.row_stride, pk_stride,
            include_shared ? shared.row_stride : out.feature_count,
            include_shared ? gate.row_stride : 0u, stream,
            gate_logits != nullptr, gate_logits != nullptr && gate_bf16,
            peer_write_packed ? static_cast<::shelf::bf16_t*>(ctx.tp_peer_out) : nullptr);
        if (herr != hipSuccess)
            return Status::hip_error("moe combine from packed launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        if (peer_write_packed) ctx.tp_peer_written = true;
        record_physical_launch(1u);
        record_optimized_op();
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
    }

    const bool peer_write =
        ctx.tp_peer_armed && ctx.tp_peer_out != nullptr &&
        b.output_slots[0] == ctx.tp_peer_value &&
        cold == nullptr && plan.value().tokens == ctx.actual_rows &&
        out.row_stride == out.feature_count && (out.feature_count & 7u) == 0u &&
        (!include_experts || ((expert.row_stride & 7u) == 0u &&
                              (reinterpret_cast<uintptr_t>(expert.ptr) & 15u) == 0u)) &&
        (!include_shared || ((shared.row_stride & 7u) == 0u &&
                             (reinterpret_cast<uintptr_t>(shared.ptr) & 15u) == 0u)) &&
        (reinterpret_cast<uintptr_t>(out.ptr) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(ctx.tp_peer_out) & 15u) == 0u;
    const hipError_t herr = ::shelf::kernel::launch_moe_combine(
        static_cast<::shelf::bf16_t*>(out.ptr),
        include_experts ? static_cast<const ::shelf::bf16_t*>(expert.ptr) : nullptr,
        plan.value().arrays.sel_weight, plan.value().arrays.slot_row_of,
        include_shared ? static_cast<const ::shelf::bf16_t*>(shared.ptr) : nullptr,
        include_shared ? static_cast<const float*>(gate.ptr) : nullptr,
        plan.value().tokens, plan.value().top_k, out.feature_count,
        include_experts ? expert.row_stride : out.feature_count,
        include_shared ? shared.row_stride : out.feature_count,
        include_shared ? gate.row_stride : 0u, include_experts, stream,
        gate_logits != nullptr, cold, plan.value().arrays.sel_expert, cold_slots,
        gate_logits != nullptr && gate_bf16,
        peer_write ? static_cast<::shelf::bf16_t*>(ctx.tp_peer_out) : nullptr);
    if (herr != hipSuccess)
        return Status::hip_error("moe combine launch", hipGetErrorString(herr), __FILE__,
                                 __LINE__);
    if (peer_write) ctx.tp_peer_written = true;
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_moe_combine(const Program& program,
                                                     const DispatchBinding& b,
                                                     HostExecutionContext& ctx,
                                                     hipStream_t stream) {
    return moe_combine_launch(program, b, ctx, stream, nullptr, 0u, false);
}

Result<OptimizedLaunchResult> try_launch_moe_combine_gate(
    const Program& program, const DispatchBinding& b, HostExecutionContext& ctx,
    hipStream_t stream, const void* gate_logits, uint32_t gate_logits_row_stride,
    bool gate_bf16) {
    return moe_combine_launch(program, b, ctx, stream, gate_logits,
                              gate_logits_row_stride, gate_bf16);
}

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

Result<OptimizedLaunchResult> try_launch_moe_combine_hyper_apply(
    const Program& program, size_t comb_index, size_t dispatch_end,
    HostExecutionContext& ctx, hipStream_t stream,
    const void* gate_logits, uint32_t gate_logits_row_stride, bool gate_bf16) {
    constexpr bool rmsnorm_enabled = true;
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.cpu_projection != 0) {
        return kNone;
    }
    if (comb_index + 1u >= dispatch_end || dispatch_end > program.dispatches.size()) {
        return kNone;
    }
    const auto& comb = program.dispatches[comb_index];
    const auto& apply = program.dispatches[comb_index + 1u];
    if (comb.kernel_id != KernelId::MOE_COMBINE || apply.kernel_id != KernelId::HYPER_APPLY) {
        return kNone;
    }
    if (apply.cvec_layer != UINT32_MAX && ctx.cvec.covers(apply.cvec_layer, apply.flags)) {
        return kNone;
    }
    if (comb.input_count != 3u || comb.output_count != 1u ||
        apply.input_count != 3u || apply.output_count != 1u) {
        return kNone;
    }
    if (apply.input_slots[1] != comb.output_slots[0]) return kNone;
    if (ctx.tp_peer_armed && comb.output_slots[0] == ctx.tp_peer_value) return kNone;

    if (!program.has_exclusive_workspace_input(comb_index + 1u, 1u)) return kNone;

    const Result<MoePlanView> plan = resolve_moe_plan(program, comb, ctx);
    if (!plan.ok()) return plan.status();

    const bool include_experts = (comb.flags & 1u) != 0u;
    const bool include_shared = (comb.flags & 2u) != 0u;

    const auto expert_res = resolve_host_value(program, ValueId{comb.input_slots[0]}, ctx);
    if (!expert_res.ok()) return expert_res.status();
    const auto shared_res = resolve_host_value(program, ValueId{comb.input_slots[1]}, ctx);
    if (!shared_res.ok()) return shared_res.status();
    const auto y_res = resolve_host_value(program, ValueId{comb.output_slots[0]}, ctx);
    if (!y_res.ok()) return y_res.status();

    HostResolvedValue gate{};
    if (gate_logits != nullptr) {
        gate.ptr = const_cast<void*>(gate_logits);
        gate.row_stride = gate_logits_row_stride;
        gate.feature_count = 1u;
        gate.dtype = gate_bf16 ? ValueDType::BF16 : ValueDType::F32;
        gate.row_domain = ValueRowDomain::TOKEN_ROWS;
    } else {
        const auto gate_res = resolve_host_value(program, ValueId{comb.input_slots[2]}, ctx);
        if (!gate_res.ok()) return gate_res.status();
        gate = gate_res.value();
    }

    const HostResolvedValue& expert = expert_res.value();
    const HostResolvedValue& shared = shared_res.value();
    const HostResolvedValue& y_val = y_res.value();

    const uint32_t hc = apply.group_size;
    const uint32_t hidden = apply.flags;
    if (hc == 0u || hidden == 0u) return kNone;
    const uint64_t width64 = static_cast<uint64_t>(hc) * hidden;
    if (width64 > UINT32_MAX) return kNone;
    const uint32_t width = static_cast<uint32_t>(width64);

    if (y_val.dtype != ValueDType::BF16 || y_val.feature_count != hidden ||
        y_val.row_domain != ValueRowDomain::TOKEN_ROWS) {
        return kNone;
    }
    if (include_experts &&
        (expert.dtype != ValueDType::BF16 || expert.row_domain != ValueRowDomain::GROUPED_ROWS ||
         expert.feature_count != hidden || expert.ptr == nullptr ||
         expert.row_stride < hidden)) {
        return kNone;
    }
    const bool gate_dtype_ok =
        gate.dtype == ValueDType::F32 ||
        (gate_logits != nullptr && gate_bf16 && gate.dtype == ValueDType::BF16);
    if (include_shared &&
        (shared.dtype != ValueDType::BF16 || shared.row_domain != ValueRowDomain::TOKEN_ROWS ||
         shared.feature_count != hidden || shared.ptr == nullptr ||
         shared.row_stride < hidden || !gate_dtype_ok ||
         gate.feature_count != 1u || gate.row_stride == 0u || gate.ptr == nullptr)) {
        return kNone;
    }
    if (include_experts) {
        const auto* expert_binding = program.find_value(ValueId{comb.input_slots[0]});
        if (expert_binding == nullptr) return kNone;
        if (expert_binding->bytes <
            static_cast<uint64_t>(plan.value().row_capacity) * expert.row_stride * 2u) {
            return kNone;
        }
    }

    const auto raw_res = resolve_host_value(program, ValueId{apply.input_slots[0]}, ctx);
    if (!raw_res.ok()) return raw_res.status();
    const auto inj_res = resolve_host_value(program, ValueId{apply.input_slots[2]}, ctx);
    if (!inj_res.ok()) return inj_res.status();
    const auto apply_res = resolve_host_value(program, ValueId{apply.output_slots[0]}, ctx);
    if (!apply_res.ok()) return apply_res.status();

    const HostResolvedValue& raw = raw_res.value();
    const HostResolvedValue& injection = inj_res.value();
    const HostResolvedValue& apply_out = apply_res.value();
    if (raw.dtype != ValueDType::BF16 || injection.dtype != ValueDType::BF16 ||
        apply_out.dtype != ValueDType::BF16) {
        return kNone;
    }
    if (raw.feature_count != width || injection.feature_count != hc ||
        apply_out.feature_count != width) {
        return kNone;
    }
    if (raw.row_domain != ValueRowDomain::TOKEN_ROWS ||
        injection.row_domain != ValueRowDomain::TOKEN_ROWS ||
        apply_out.row_domain != ValueRowDomain::TOKEN_ROWS) {
        return kNone;
    }
    if (raw.ptr == nullptr || injection.ptr == nullptr || apply_out.ptr == nullptr) {
        return kNone;
    }
    const uint32_t rows = plan.value().tokens;
    if (rows == 0u) return kNone;
    const uint32_t expected_rows = ctx.actual_rows != 0u ? ctx.actual_rows : 1u;
    if (rows != expected_rows) return kNone;
    if (raw.row_stride < width || injection.row_stride < hc || apply_out.row_stride < width) {
        return kNone;
    }

    const uint64_t raw_bytes = row_span_bytes(rows, raw.row_stride, width, 2u);
    const uint64_t inj_bytes = row_span_bytes(rows, injection.row_stride, hc, 2u);
    const uint64_t apply_bytes = row_span_bytes(rows, apply_out.row_stride, width, 2u);
    const uint64_t expert_bytes = include_experts
        ? static_cast<uint64_t>(plan.value().row_capacity) * expert.row_stride * 2u
        : 0u;
    const uint64_t shared_bytes = include_shared
        ? row_span_bytes(rows, shared.row_stride, hidden, 2u)
        : 0u;
    const uint64_t gate_bytes = include_shared
        ? row_span_bytes(rows, gate.row_stride, 1u, gate.dtype == ValueDType::BF16 ? 2u : 4u)
        : 0u;

    const bool raw_alias_ok =
        byte_spans_disjoint(apply_out.ptr, apply_bytes, raw.ptr, raw_bytes) ||
        (apply_out.ptr == raw.ptr && apply_out.row_stride == raw.row_stride);
    if (!raw_alias_ok) return kNone;
    if (!byte_spans_disjoint(apply_out.ptr, apply_bytes, injection.ptr, inj_bytes) ||
        !byte_spans_disjoint(apply_out.ptr, apply_bytes,
                             include_experts ? expert.ptr : nullptr, expert_bytes) ||
        !byte_spans_disjoint(apply_out.ptr, apply_bytes,
                             include_shared ? shared.ptr : nullptr, shared_bytes) ||
        !byte_spans_disjoint(apply_out.ptr, apply_bytes,
                             include_shared ? gate.ptr : nullptr, gate_bytes)) {
        return kNone;
    }

    bool with_rmsnorm = false;
    PhysicalRmsNormLaunch norm{};
    if (rmsnorm_enabled && comb_index + 2u < dispatch_end &&
        (!ctx.tp_peer_armed || ctx.tp_peer_value != apply.output_slots[0])) {
        const auto& b_norm = program.dispatches[comb_index + 2u];
        if (b_norm.kernel_id == KernelId::RMS_NORM &&
            b_norm.input_count == 1u && b_norm.output_count == 1u &&
            b_norm.input_slots[0] == apply.output_slots[0] &&
            b_norm.flags == static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::ONE_PLUS)) {
            const auto* norm_spec = program.find_value(ValueId{b_norm.output_slots[0]});
            if (norm_spec != nullptr && norm_spec->row_domain == ValueRowDomain::TOKEN_ROWS) {
                const auto resolved = resolve_rmsnorm_physical(program, b_norm, ctx, norm);
                if (!resolved.ok()) return resolved.status();
                if (resolved.value() == PhysicalResolveStatus::Applicable &&
                    norm.variant == PhysicalRmsNormVariant::Bf16PfOnePlus &&
                    norm.rows == rows && norm.features == width && norm.group_size == hidden &&
                    norm.input == reinterpret_cast<uint64_t>(apply_out.ptr) &&
                    norm.input_row_stride == apply_out.row_stride &&
                    norm.weight != 0u && norm.output != 0u && norm.output_row_stride >= width) {
                    const void* norm_ptr = reinterpret_cast<const void*>(norm.output);
                    const uint64_t norm_bytes =
                        row_span_bytes(rows, norm.output_row_stride, width, 2u);
                    if (byte_spans_disjoint(norm_ptr, norm_bytes, raw.ptr, raw_bytes) &&
                        byte_spans_disjoint(norm_ptr, norm_bytes, injection.ptr, inj_bytes) &&
                        byte_spans_disjoint(norm_ptr, norm_bytes, apply_out.ptr, apply_bytes) &&
                        byte_spans_disjoint(norm_ptr, norm_bytes,
                                            include_experts ? expert.ptr : nullptr, expert_bytes) &&
                        byte_spans_disjoint(norm_ptr, norm_bytes,
                                            include_shared ? shared.ptr : nullptr, shared_bytes) &&
                        byte_spans_disjoint(norm_ptr, norm_bytes,
                                            include_shared ? gate.ptr : nullptr, gate_bytes)) {
                        with_rmsnorm = true;
                    }
                }
            }
        }
    }

    const bool pre_packed = include_experts && ctx.moe_down_packed_active &&
                            ctx.moe_down_packed_slot == comb.input_slots[0];
    if (pre_packed &&
        (ctx.moe_down_packed_bf16 == nullptr || ctx.moe_down_packed_weight == nullptr ||
         ctx.moe_down_packed_tok_count == nullptr || ctx.moe_down_packed_tokens != rows ||
         ctx.moe_down_packed_top_k != plan.value().top_k || ctx.moe_down_packed_stride < hidden)) {
        return kNone;
    }

    ::shelf::kernel::MoeCombineHyperApplyArgs args{};
    args.expert_output = include_experts ? static_cast<const ::shelf::bf16_t*>(expert.ptr) : nullptr;
    args.packed_bf16 = pre_packed ? static_cast<const ::shelf::bf16_t*>(ctx.moe_down_packed_bf16) : nullptr;
    args.packed_weight = pre_packed ? ctx.moe_down_packed_weight : nullptr;
    args.tok_count = pre_packed ? ctx.moe_down_packed_tok_count : nullptr;
    args.sel_weight = plan.value().arrays.sel_weight;
    args.slot_row_of = plan.value().arrays.slot_row_of;
    args.shared_output = include_shared ? static_cast<const ::shelf::bf16_t*>(shared.ptr) : nullptr;
    args.shared_gate_weight = include_shared ? gate.ptr : nullptr;
    args.raw = static_cast<const ::shelf::bf16_t*>(raw.ptr);
    args.injection = static_cast<const ::shelf::bf16_t*>(injection.ptr);
    args.norm_weight =
        with_rmsnorm ? reinterpret_cast<const ::shelf::bf16_t*>(norm.weight) : nullptr;
    args.apply_output = static_cast<::shelf::bf16_t*>(apply_out.ptr);
    args.norm_output =
        with_rmsnorm ? reinterpret_cast<::shelf::bf16_t*>(norm.output) : nullptr;
    args.rows = rows;
    args.top_k = plan.value().top_k;
    args.hc = hc;
    args.hidden = hidden;
    args.expert_row_stride = include_experts ? expert.row_stride : hidden;
    args.packed_row_stride = pre_packed ? ctx.moe_down_packed_stride : 0u;
    args.shared_row_stride = include_shared ? shared.row_stride : hidden;
    args.shared_gate_row_stride = include_shared ? gate.row_stride : 0u;
    args.raw_stride = raw.row_stride;
    args.injection_stride = injection.row_stride;
    args.apply_output_stride = apply_out.row_stride;
    args.norm_output_stride = with_rmsnorm ? norm.output_row_stride : 0u;
    args.eps = with_rmsnorm ? norm.eps : 1e-6f;
    args.include_experts = include_experts;
    args.gate_sigmoid = gate_logits != nullptr;
    args.gate_bf16 = gate_logits != nullptr && gate_bf16;
    args.with_rmsnorm = with_rmsnorm;

    if (!::shelf::kernel::moe_combine_hyper_apply_eligible(args)) {
        if (with_rmsnorm) {
            args.with_rmsnorm = false;
            args.norm_weight = nullptr;
            args.norm_output = nullptr;
            args.norm_output_stride = 0u;
            with_rmsnorm = false;
            if (!::shelf::kernel::moe_combine_hyper_apply_eligible(args)) return kNone;
        } else {
            return kNone;
        }
    }

    if (with_rmsnorm && !ctx.tp_active && !ctx.tp_peer_armed &&
        (program.execution_class == ::shelf::runtime::ExecutionClass::PREFILL ||
         ctx.num_prefill_requests != 0u) &&
        comb_index + 3u < dispatch_end && rows > 16u && hc == 4u &&
        hidden <= 2048u && (hidden & 31u) == 0u && (width & 31u) == 0u &&
        ::shelf::kernel::detail::device_supports_gfx12_wmma()) {
        const auto& b_norm = program.dispatches[comb_index + 2u];
        const auto& b_down = program.dispatches[comb_index + 3u];
        const bool tp_ok = !ctx.tp_peer_armed ||
                           (ctx.tp_peer_value != b_norm.output_slots[0] &&
                            ctx.tp_peer_value != b_down.output_slots[0]);
        if (tp_ok && b_down.kernel_id == KernelId::LINEAR_INT8_W32 &&
            b_down.input_count == 1u && b_down.output_count == 1u &&
            b_down.input_slots[0] == b_norm.output_slots[0] &&
            b_down.weight_index < ctx.weight_count && ctx.weights != nullptr) {
            const auto& e_down = ctx.weights[b_down.weight_index];
            if (e_down.prefill_w8a8 &&
                e_down.format == ::shelf::quantization::WeightFormat::Int8W32 &&
                e_down.payload.block.codes != nullptr &&
                e_down.payload.block.scales != nullptr &&
                e_down.rows > 0u && e_down.cols == width && e_down.k_padded == width &&
                (reinterpret_cast<uintptr_t>(e_down.payload.block.codes) & 15u) == 0u) {
                const auto down_res =
                    resolve_host_value(program, ValueId{b_down.output_slots[0]}, ctx);
                if (!down_res.ok()) return down_res.status();
                const HostResolvedValue& down_out = down_res.value();
                if (down_out.ptr != nullptr && down_out.dtype == ValueDType::BF16 &&
                    down_out.row_domain == ValueRowDomain::TOKEN_ROWS &&
                    down_out.feature_count >= e_down.rows &&
                    down_out.row_stride >= down_out.feature_count &&
                    static_cast<uint64_t>(e_down.output_col_offset) + e_down.rows <=
                        down_out.feature_count) {
                    const void* norm_ptr = reinterpret_cast<const void*>(norm.output);
                    const uint64_t norm_bytes =
                        row_span_bytes(rows, norm.output_row_stride, width, 2u);
                    const uint64_t down_bytes =
                        row_span_bytes(rows, down_out.row_stride, down_out.feature_count, 2u);
                    const uint64_t codes_bytes =
                        (static_cast<uint64_t>(rows) * width + 255ull) & ~255ull;
                    const uint64_t scales_bytes =
                        static_cast<uint64_t>(rows) * (width >> 5u) * sizeof(float);
                    const uint64_t total_scratch = codes_bytes + scales_bytes;
                    const uint64_t split_offset = (total_scratch + 255ull) & ~255ull;
                    const uint64_t max_split_bytes =
                        ::shelf::kernel::int8_w32_splitk_workspace_bytes(
                            rows, e_down.rows, e_down.cols);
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
                            if (byte_spans_disjoint(cands[ci], probe_bytes, raw.ptr, raw_bytes) &&
                                byte_spans_disjoint(cands[ci], probe_bytes, injection.ptr, inj_bytes) &&
                                byte_spans_disjoint(cands[ci], probe_bytes, apply_out.ptr, apply_bytes) &&
                                byte_spans_disjoint(cands[ci], probe_bytes, norm_ptr, norm_bytes) &&
                                byte_spans_disjoint(cands[ci], probe_bytes, down_out.ptr, down_bytes) &&
                                byte_spans_disjoint(cands[ci], probe_bytes,
                                                    include_experts ? expert.ptr : nullptr, expert_bytes) &&
                                byte_spans_disjoint(cands[ci], probe_bytes,
                                                    include_shared ? shared.ptr : nullptr, shared_bytes) &&
                                byte_spans_disjoint(cands[ci], probe_bytes,
                                                    include_shared ? gate.ptr : nullptr, gate_bytes)) {
                                scratch = static_cast<uint8_t*>(const_cast<void*>(cands[ci]));
                                scratch_cap = probe_bytes;
                                break;
                            }
                        }
                        if (scratch != nullptr || full_scratch == total_scratch) break;
                    }
                    if (scratch != nullptr &&
                        byte_spans_disjoint(down_out.ptr, down_bytes, apply_out.ptr, apply_bytes) &&
                        byte_spans_disjoint(down_out.ptr, down_bytes, norm_ptr, norm_bytes)) {
                        args.quant_codes = scratch;
                        args.quant_scales = reinterpret_cast<float*>(scratch + codes_bytes);
                        args.quant_codes_stride = width;
                        args.quant_scales_stride = width >> 5u;

                        bool fused_inject = false;
                        if (comb_index + 4u < dispatch_end) {
                            const auto& b_inj = program.dispatches[comb_index + 4u];
                            if (b_inj.kernel_id == KernelId::LINEAR_BF16 &&
                                b_inj.input_count == 1u && b_inj.output_count == 1u &&
                                b_inj.input_slots[0] == b_norm.output_slots[0] &&
                                b_inj.weight_index < ctx.weight_count &&
                                (!ctx.tp_peer_armed || ctx.tp_peer_value != b_inj.output_slots[0])) {
                                const auto& e_inj = ctx.weights[b_inj.weight_index];
                                if (e_inj.format == ::shelf::quantization::WeightFormat::Bf16 &&
                                    e_inj.payload.bf16.data != nullptr &&
                                    e_inj.rows == hc && e_inj.cols == width &&
                                    e_inj.output_col_offset == 0u && e_inj.output_col_total == 0u &&
                                    (reinterpret_cast<uintptr_t>(e_inj.payload.bf16.data) & 15u) == 0u) {
                                    const auto inj_out_res = resolve_host_value(
                                        program, ValueId{b_inj.output_slots[0]}, ctx);
                                    if (!inj_out_res.ok()) return inj_out_res.status();
                                    const HostResolvedValue& inj_out = inj_out_res.value();
                                    if (inj_out.ptr != nullptr &&
                                        inj_out.dtype == ValueDType::BF16 &&
                                        inj_out.row_domain == ValueRowDomain::TOKEN_ROWS &&
                                        inj_out.feature_count == hc &&
                                        inj_out.row_stride >= hc) {
                                        const uint64_t inj_out_bytes =
                                            row_span_bytes(rows, inj_out.row_stride, hc, 2u);
                                        if (byte_spans_disjoint(inj_out.ptr, inj_out_bytes, raw.ptr, raw_bytes) &&
                                            byte_spans_disjoint(inj_out.ptr, inj_out_bytes, injection.ptr, inj_bytes) &&
                                            byte_spans_disjoint(inj_out.ptr, inj_out_bytes, apply_out.ptr, apply_bytes) &&
                                            byte_spans_disjoint(inj_out.ptr, inj_out_bytes, norm_ptr, norm_bytes) &&
                                            byte_spans_disjoint(inj_out.ptr, inj_out_bytes, down_out.ptr, down_bytes) &&
                                            byte_spans_disjoint(inj_out.ptr, inj_out_bytes, scratch, scratch_cap) &&
                                            byte_spans_disjoint(inj_out.ptr, inj_out_bytes,
                                                                include_experts ? expert.ptr : nullptr, expert_bytes) &&
                                            byte_spans_disjoint(inj_out.ptr, inj_out_bytes,
                                                                include_shared ? shared.ptr : nullptr, shared_bytes) &&
                                            byte_spans_disjoint(inj_out.ptr, inj_out_bytes,
                                                                include_shared ? gate.ptr : nullptr, gate_bytes)) {
                                            args.inject_weight =
                                                static_cast<const ::shelf::bf16_t*>(e_inj.payload.bf16.data);
                                            args.inject_output =
                                                static_cast<::shelf::bf16_t*>(inj_out.ptr);
                                            args.inject_output_stride = inj_out.row_stride;
                                            fused_inject = true;
                                        }
                                    }
                                }
                            }
                        }

                        if (::shelf::kernel::moe_combine_hyper_apply_eligible(args)) {
                            const uint32_t base_consumed = fused_inject ? 5u : 4u;
                            bool fused_up_mix = false;
                            bool fused_hyper_inject = false;
                            ::shelf::kernel::HyperUpMixArgs up_args{};
                            uint8_t* silu_codes_ptr = nullptr;
                            float* silu_scales_ptr = nullptr;
                            float silu_scale_in = 1.0f;
                            if (
                                comb_index + base_consumed + 2u < dispatch_end &&
                                rows > 512u && hc == 4u &&
                                e_down.output_col_offset == 0u && e_down.output_col_total == 0u &&
                                (e_down.rows % 32u) == 0u &&
                                down_out.feature_count == e_down.rows &&
                                (reinterpret_cast<uintptr_t>(down_out.ptr) & 15u) == 0u) {
                                const size_t idx_silu = comb_index + base_consumed;
                                const auto& d_silu = program.dispatches[idx_silu];
                                const auto& d_up = program.dispatches[idx_silu + 1u];
                                const auto& d_mix = program.dispatches[idx_silu + 2u];
                                const bool chain_ok =
                                    d_silu.kernel_id == KernelId::SILU &&
                                    d_silu.input_count == 1u && d_silu.output_count == 1u &&
                                    d_silu.flags == 0u && d_silu.scalar_b == 0.0f &&
                                    d_silu.input_slots[0] == b_down.output_slots[0] &&
                                    d_up.kernel_id == KernelId::LINEAR_INT8_W32 &&
                                    d_up.input_count == 1u && d_up.output_count == 1u &&
                                    d_up.input_slots[0] == d_silu.output_slots[0] &&
                                    d_up.weight_index < ctx.weight_count &&
                                    d_mix.kernel_id == KernelId::HYPER_MIX &&
                                    d_mix.input_count == 2u && d_mix.output_count == 1u &&
                                    d_mix.input_slots[0] == d_up.output_slots[0] &&
                                    d_mix.input_slots[1] == b_norm.output_slots[0] &&
                                    d_mix.group_size == hc && d_mix.flags == hidden &&
                                    (!ctx.tp_peer_armed ||
                                     (ctx.tp_peer_value != b_down.output_slots[0] &&
                                      ctx.tp_peer_value != d_silu.output_slots[0] &&
                                      ctx.tp_peer_value != d_up.output_slots[0])) &&
                                    program.has_exclusive_workspace_input(idx_silu, 0u) &&
                                    program.has_exclusive_workspace_input(idx_silu + 1u, 0u) &&
                                    program.has_exclusive_workspace_input(idx_silu + 2u, 0u);
                                if (chain_ok) {
                                    const auto& e_up = ctx.weights[d_up.weight_index];
                                    if (e_up.prefill_w8a8 &&
                                        e_up.format == ::shelf::quantization::WeightFormat::Int8W32 &&
                                        e_up.payload.block.codes != nullptr &&
                                        e_up.payload.block.scales != nullptr &&
                                        e_up.rows == width && e_up.cols == e_down.rows &&
                                        e_up.k_padded == e_up.cols &&
                                        e_up.output_col_offset == 0u &&
                                        e_up.output_col_total == 0u) {
                                        auto mix_out_res = resolve_host_value(
                                            program, ValueId{d_mix.output_slots[0]}, ctx);
                                        if (!mix_out_res.ok()) return mix_out_res.status();
                                        const HostResolvedValue& mix_out = mix_out_res.value();
                                        const uint64_t silu_codes_bytes =
                                            (static_cast<uint64_t>(rows) * e_down.rows + 255ull) &
                                            ~255ull;
                                        const uint64_t silu_scales_bytes =
                                            static_cast<uint64_t>(rows) * (e_down.rows >> 5u) *
                                            sizeof(float);
                                        if (mix_out.ptr != nullptr &&
                                            mix_out.dtype == ValueDType::BF16 &&
                                            mix_out.row_domain == ValueRowDomain::TOKEN_ROWS &&
                                            mix_out.feature_count == hidden &&
                                            mix_out.row_stride >= hidden &&
                                            down_bytes >= silu_codes_bytes + silu_scales_bytes) {
                                            const uint64_t mix_out_bytes =
                                                row_span_bytes(rows, mix_out.row_stride, hidden, 2u);
                                            if (byte_spans_disjoint(mix_out.ptr, mix_out_bytes,
                                                                    norm_ptr, norm_bytes) &&
                                                byte_spans_disjoint(mix_out.ptr, mix_out_bytes,
                                                                    down_out.ptr, down_bytes) &&
                                                byte_spans_disjoint(mix_out.ptr, mix_out_bytes,
                                                                    scratch, scratch_cap)) {
                                                silu_codes_ptr =
                                                    static_cast<uint8_t*>(down_out.ptr);
                                                silu_scales_ptr = reinterpret_cast<float*>(
                                                    silu_codes_ptr + silu_codes_bytes);
                                                silu_scale_in = d_silu.scalar_a;
                                                up_args.up_weight = e_up.payload.block.codes;
                                                up_args.input = silu_codes_ptr;
                                                up_args.normed = norm_ptr;
                                                up_args.output = mix_out.ptr;
                                                up_args.rows = rows;
                                                up_args.hc = hc;
                                                up_args.hidden = hidden;
                                                up_args.k = e_up.cols;
                                                up_args.input_stride = e_up.cols;
                                                up_args.normed_stride = norm.output_row_stride;
                                                up_args.output_stride = mix_out.row_stride;
                                                up_args.sigmoid_gate =
                                                    d_mix.compute_spec != 0u ? 1u : 0u;
                                                up_args.up_scales = e_up.payload.block.scales;
                                                up_args.up_is_int8_w32 = 1u;
                                                up_args.act_scales = silu_scales_ptr;
                                                up_args.act_scales_stride = e_up.cols >> 5u;
                                                up_args.act_is_int8_g32 = 1u;
                                                if (::shelf::kernel::hyper_up_mix_wide_eligible(
                                                        up_args)) {
                                                    fused_up_mix = true;
                                                    if (fused_inject &&
                                                        idx_silu + 3u < dispatch_end) {
                                                        const auto& b_inj =
                                                            program.dispatches[comb_index + 4u];
                                                        const auto& d_hinj =
                                                            program.dispatches[idx_silu + 3u];
                                                        if (d_hinj.kernel_id ==
                                                                KernelId::HYPER_INJECT &&
                                                            d_hinj.input_count == 1u &&
                                                            d_hinj.output_count == 1u &&
                                                            d_hinj.group_size == hc &&
                                                            d_hinj.input_slots[0] ==
                                                                b_inj.output_slots[0] &&
                                                            (!ctx.tp_peer_armed ||
                                                             ctx.tp_peer_value !=
                                                                 d_hinj.output_slots[0]) &&
                                                            program.has_exclusive_workspace_input(
                                                                idx_silu + 3u, 0u)) {
                                                            const auto hinj_out_res =
                                                                resolve_host_value(
                                                                    program,
                                                                    ValueId{d_hinj.output_slots[0]},
                                                                    ctx);
                                                            if (!hinj_out_res.ok()) {
                                                                return hinj_out_res.status();
                                                            }
                                                            const HostResolvedValue& hinj_out =
                                                                hinj_out_res.value();
                                                            if (hinj_out.ptr != nullptr &&
                                                                hinj_out.dtype ==
                                                                    ValueDType::BF16 &&
                                                                hinj_out.row_domain ==
                                                                    ValueRowDomain::TOKEN_ROWS &&
                                                                hinj_out.feature_count == hc &&
                                                                hinj_out.row_stride >= hc) {
                                                                const uint64_t hinj_out_bytes =
                                                                    row_span_bytes(
                                                                        rows, hinj_out.row_stride,
                                                                        hc, 2u);
                                                                const uint64_t silu_total_bytes =
                                                                    silu_codes_bytes +
                                                                    silu_scales_bytes;
                                                                uint8_t* eff_silu_codes =
                                                                    silu_codes_ptr;
                                                                float* eff_silu_scales =
                                                                    silu_scales_ptr;
                                                                if (!byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes,
                                                                        eff_silu_codes,
                                                                        silu_total_bytes)) {
                                                                    const uint64_t tail_off =
                                                                        (down_bytes -
                                                                         silu_total_bytes) &
                                                                        ~255ull;
                                                                    uint8_t* cand_codes =
                                                                        static_cast<uint8_t*>(
                                                                            down_out.ptr) +
                                                                        tail_off;
                                                                    if (tail_off +
                                                                                silu_total_bytes <=
                                                                            down_bytes &&
                                                                        byte_spans_disjoint(
                                                                            hinj_out.ptr,
                                                                            hinj_out_bytes,
                                                                            cand_codes,
                                                                            silu_total_bytes)) {
                                                                        eff_silu_codes = cand_codes;
                                                                        eff_silu_scales =
                                                                            reinterpret_cast<
                                                                                float*>(
                                                                                cand_codes +
                                                                                silu_codes_bytes);
                                                                    }
                                                                }
                                                                const bool silu_disjoint =
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes,
                                                                        eff_silu_codes,
                                                                        silu_total_bytes);
                                                                const bool inj_alias_ok =
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes,
                                                                        injection.ptr, inj_bytes) ||
                                                                    (hinj_out.ptr ==
                                                                         injection.ptr &&
                                                                     hinj_out.row_stride ==
                                                                         injection.row_stride);
                                                                if (silu_disjoint && inj_alias_ok &&
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes, raw.ptr,
                                                                        raw_bytes) &&
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes,
                                                                        apply_out.ptr,
                                                                        apply_bytes) &&
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes, norm_ptr,
                                                                        norm_bytes) &&
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes, mix_out.ptr,
                                                                        mix_out_bytes) &&
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes, scratch,
                                                                        scratch_cap) &&
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes,
                                                                        include_experts ? expert.ptr
                                                                                        : nullptr,
                                                                        expert_bytes) &&
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes,
                                                                        include_shared ? shared.ptr
                                                                                       : nullptr,
                                                                        shared_bytes) &&
                                                                    byte_spans_disjoint(
                                                                        hinj_out.ptr,
                                                                        hinj_out_bytes,
                                                                        include_shared ? gate.ptr
                                                                                       : nullptr,
                                                                        gate_bytes)) {
                                                                    silu_codes_ptr = eff_silu_codes;
                                                                    silu_scales_ptr =
                                                                        eff_silu_scales;
                                                                    up_args.input = eff_silu_codes;
                                                                    up_args.act_scales =
                                                                        eff_silu_scales;
                                                                    args.inject_output =
                                                                        static_cast<
                                                                            ::shelf::bf16_t*>(
                                                                            hinj_out.ptr);
                                                                    args.inject_output_stride =
                                                                        hinj_out.row_stride;
                                                                    args.inject_apply_sigmoid = 1u;
                                                                    args.inject_scale =
                                                                        d_hinj.scalar_a;
                                                                    args.inject_inv_hc =
                                                                        1.0f /
                                                                        static_cast<float>(hc);
                                                                    fused_hyper_inject = true;
                                                                } else if (silu_disjoint) {
                                                                    const uint64_t inj_out_bytes =
                                                                        row_span_bytes(
                                                                            rows,
                                                                            args.inject_output_stride,
                                                                            hc, 2u);
                                                                    const bool up_inj_alias_ok =
                                                                        byte_spans_disjoint(
                                                                            hinj_out.ptr,
                                                                            hinj_out_bytes,
                                                                            args.inject_output,
                                                                            inj_out_bytes) ||
                                                                        (hinj_out.ptr ==
                                                                             args.inject_output &&
                                                                         hinj_out.row_stride ==
                                                                             args.inject_output_stride);
                                                                    if (up_inj_alias_ok &&
                                                                        byte_spans_disjoint(
                                                                            hinj_out.ptr,
                                                                            hinj_out_bytes,
                                                                            norm_ptr, norm_bytes) &&
                                                                        byte_spans_disjoint(
                                                                            hinj_out.ptr,
                                                                            hinj_out_bytes,
                                                                            mix_out.ptr,
                                                                            mix_out_bytes)) {
                                                                        silu_codes_ptr =
                                                                            eff_silu_codes;
                                                                        silu_scales_ptr =
                                                                            eff_silu_scales;
                                                                        up_args.input =
                                                                            eff_silu_codes;
                                                                        up_args.act_scales =
                                                                            eff_silu_scales;
                                                                        up_args.inject_input =
                                                                            args.inject_output;
                                                                        up_args.inject_output =
                                                                            hinj_out.ptr;
                                                                        up_args.inject_input_stride =
                                                                            args.inject_output_stride;
                                                                        up_args.inject_output_stride =
                                                                            hinj_out.row_stride;
                                                                        up_args.inject_scale =
                                                                            d_hinj.scalar_a;
                                                                        up_args.inject_inv_hc =
                                                                            1.0f /
                                                                            static_cast<float>(hc);
                                                                        fused_hyper_inject = true;
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            const hipError_t herr =
                                ::shelf::kernel::launch_moe_combine_hyper_apply(args, stream);
                            if (herr != hipSuccess) {
                                return Status::hip_error(
                                    "moe combine+hyper_apply+quant launch",
                                    hipGetErrorString(herr), __FILE__, __LINE__);
                            }
                            if (fused_up_mix) {
                                const hipError_t derr =
                                    ::shelf::kernel::launch_linear_int8_w32_w8a8_prequant_silu_quant(
                                        scratch, width, args.quant_scales, width >> 5u,
                                        static_cast<const uint8_t*>(e_down.payload.block.codes),
                                        static_cast<const ::shelf::fp16_t*>(
                                            e_down.payload.block.scales),
                                        silu_codes_ptr, e_down.rows, silu_scales_ptr,
                                        e_down.rows >> 5u, silu_scale_in, rows, e_down.rows,
                                        e_down.cols, stream);
                                if (derr != hipSuccess) {
                                    return Status::hip_error(
                                        "int8 w32 w8a8 prequant silu quant launch",
                                        hipGetErrorString(derr), __FILE__, __LINE__);
                                }
                                const hipError_t uerr =
                                    ::shelf::kernel::launch_hyper_up_mix(up_args, stream);
                                if (uerr != hipSuccess) {
                                    return Status::hip_error(
                                        "hyper up+mix w8a8 pq launch",
                                        hipGetErrorString(uerr), __FILE__, __LINE__);
                                }
                                if (pre_packed) {
                                    ctx.moe_down_packed_active = false;
                                    ctx.moe_down_packed_slot = UINT32_MAX;
                                    ctx.moe_down_packed_bf16 = nullptr;
                                    ctx.moe_down_packed_weight = nullptr;
                                    ctx.moe_down_packed_tok_count = nullptr;
                                    ctx.moe_down_packed_tokens = 0u;
                                    ctx.moe_down_packed_top_k = 0u;
                                    ctx.moe_down_packed_stride = 0u;
                                }
                                record_physical_launch(3u);
                                record_optimized_op();
                                return OptimizedLaunchResult{
                                    OptimizedLaunchKind::Launched,
                                    base_consumed + (fused_hyper_inject ? 4u : 3u)};
                            }
                            void* down_ptr =
                                static_cast<uint8_t*>(down_out.ptr) +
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
                            const hipError_t derr =
                                ::shelf::kernel::launch_linear_int8_w32_w8a8_prequant(
                                    scratch, width, args.quant_scales, width >> 5u,
                                    static_cast<const uint8_t*>(e_down.payload.block.codes),
                                    static_cast<const ::shelf::fp16_t*>(e_down.payload.block.scales),
                                    down_ptr, down_out.row_stride,
                                    ::shelf::kernel::Int8W32GemmOutputDType::BF16,
                                    rows, e_down.rows, e_down.cols, stream,
                                    split_ptr, split_bytes);
                            if (derr != hipSuccess) {
                                return Status::hip_error(
                                    "int8 w32 w8a8 prequant launch",
                                    hipGetErrorString(derr), __FILE__, __LINE__);
                            }
                            if (pre_packed) {
                                ctx.moe_down_packed_active = false;
                                ctx.moe_down_packed_slot = UINT32_MAX;
                                ctx.moe_down_packed_bf16 = nullptr;
                                ctx.moe_down_packed_weight = nullptr;
                                ctx.moe_down_packed_tok_count = nullptr;
                                ctx.moe_down_packed_tokens = 0u;
                                ctx.moe_down_packed_top_k = 0u;
                                ctx.moe_down_packed_stride = 0u;
                            }
                            record_physical_launch(2u);
                            record_optimized_op();
                            return OptimizedLaunchResult{
                                OptimizedLaunchKind::Launched, base_consumed};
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
        }
    }

    const hipError_t herr = ::shelf::kernel::launch_moe_combine_hyper_apply(args, stream);
    if (herr == hipErrorNotSupported) return kNone;
    if (herr != hipSuccess) {
        return Status::hip_error("moe combine+hyper_apply launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    if (pre_packed) {
        ctx.moe_down_packed_active = false;
        ctx.moe_down_packed_slot = UINT32_MAX;
        ctx.moe_down_packed_bf16 = nullptr;
        ctx.moe_down_packed_weight = nullptr;
        ctx.moe_down_packed_tok_count = nullptr;
        ctx.moe_down_packed_tokens = 0u;
        ctx.moe_down_packed_top_k = 0u;
        ctx.moe_down_packed_stride = 0u;
    }
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, with_rmsnorm ? 3u : 2u};
}

Result<OptimizedLaunchResult> try_launch_moe_gate_up_swiglu(
    const Program& program, size_t index, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    if (index + 3u >= end) return kNone;
    moe_b1_gate_up::Match m{};
    if (!moe_b1_gate_up::match(program, index + 2u, ctx, m)) return kNone;
    const dim3 grid(moe_b1_gate_up::kI / moe_b1_gate_up::kOutBlock, 1u, m.grid_z);
    moe_b1_gate_up::one_row_gate_up_swiglu_kernel<<<grid, 512u, 0, stream>>>(
        m.gate, m.up, static_cast<shelf::bf16_t*>(m.act), m.act_stride);
    const hipError_t herr = hipGetLastError();
    if (herr != hipSuccess)
        return Status::hip_error("moe b1 gate up swiglu launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    record_optimized_op();
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
}

Result<OptimizedLaunchResult> try_launch_moe_grouped_gate_up_swiglu(
    const Program& program, size_t index, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    if (index + 2u >= end) return kNone;
    moe_grouped_gate_up_swiglu::Match m{};
    if (!moe_grouped_gate_up_swiglu::match(program, index + 2u, ctx, m)) return kNone;
    const hipError_t herr = ::shelf::kernel::launch_exl3_mul24_grouped_gate_up_swiglu(
        m.gate, m.up, m.act, m.act_stride, m.bf16_intermediate, m.group_capacity, m.n_tiles,
        stream, m.split_partial, m.split_partial_bytes, m.tokens);
    if (herr == hipErrorNotSupported) return kNone;
    if (herr != hipSuccess)
        return Status::hip_error("moe grouped gate up swiglu launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    record_optimized_op();
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
}

namespace {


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

Result<OptimizedLaunchResult> try_launch_moe_grouped_prefill_fused(
    const Program& program, size_t index, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    if (index + 3u >= end || end > program.dispatches.size() ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.weights == nullptr || ctx.workspace == nullptr ||
        (ctx.exl3_accum == nullptr && ctx.exl3_dense == nullptr) ||
        !::shelf::kernel::detail::device_supports_gfx12_wmma()) {
        return kNone;
    }
    const auto& gd = program.dispatches[index + 0u];
    const auto& ud = program.dispatches[index + 1u];
    const auto& sd = program.dispatches[index + 2u];
    const auto& dd = program.dispatches[index + 3u];
    if (gd.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED ||
        ud.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED ||
        sd.kernel_id != KernelId::SWIGLU ||
        dd.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED) {
        return kNone;
    }
    if (gd.input_count != 1u || gd.output_count != 1u ||
        ud.input_count != 1u || ud.output_count != 1u ||
        sd.input_count != 2u || sd.output_count != 1u ||
        dd.input_count != 1u || dd.output_count != 1u) {
        return kNone;
    }
    if (gd.input_slots[0] != ud.input_slots[0] ||
        sd.input_slots[0] != gd.output_slots[0] ||
        sd.input_slots[1] != ud.output_slots[0] ||
        dd.input_slots[0] != sd.output_slots[0]) {
        return kNone;
    }
    if (gd.output_slots[0] == ud.output_slots[0] ||
        gd.output_slots[0] == sd.output_slots[0] ||
        ud.output_slots[0] == sd.output_slots[0] ||
        gd.output_slots[0] == dd.output_slots[0]) {
        return kNone;
    }
    if (ctx.tp_peer_armed &&
        (gd.output_slots[0] == ctx.tp_peer_value ||
         ud.output_slots[0] == ctx.tp_peer_value ||
         sd.output_slots[0] == ctx.tp_peer_value)) {
        return kNone;
    }
    if (gd.host_weight_index != ::shelf::runtime::kNoWeight ||
        ud.host_weight_index != ::shelf::runtime::kNoWeight ||
        dd.host_weight_index != ::shelf::runtime::kNoWeight) {
        return kNone;
    }
    if (ud.scratch_slot != gd.scratch_slot || ud.scratch_tokens != gd.scratch_tokens ||
        ud.scratch_experts != gd.scratch_experts || ud.scratch_top_k != gd.scratch_top_k ||
        dd.scratch_slot != gd.scratch_slot || dd.scratch_tokens != gd.scratch_tokens ||
        dd.scratch_experts != gd.scratch_experts || dd.scratch_top_k != gd.scratch_top_k) {
        return kNone;
    }
    if (!program.has_exclusive_workspace_input(index + 2u, 0u) ||
        !program.has_exclusive_workspace_input(index + 2u, 1u) ||
        !program.has_exclusive_workspace_input(index + 3u, 0u)) {
        return kNone;
    }
    if (gd.weight_index >= ctx.weight_count || ud.weight_index >= ctx.weight_count ||
        dd.weight_index >= ctx.weight_count) {
        return kNone;
    }
    const WeightSlot& gw = ctx.weights[gd.weight_index];
    const WeightSlot& uw = ctx.weights[ud.weight_index];
    const WeightSlot& dw = ctx.weights[dd.weight_index];
    auto weight_ok = [](const WeightSlot& w) {
        return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
            ::shelf::quantization::resolve_compute_policy(w.format, w.compute) ==
                ::shelf::quantization::ComputePolicy::Int8AccumI32 &&
            w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
            w.payload.exl3.svh != nullptr &&
            w.experts >= 2u && !w.payload.exl3.cpu_nmajor && w.exl3_rate_blocks() == nullptr &&
            w.k_padded == w.cols && (w.cols & 127u) == 0u && (w.rows & 127u) == 0u;
    };
    if (!weight_ok(gw) || !weight_ok(uw) || !weight_ok(dw)) return kNone;
    if (gw.rows != uw.rows || gw.cols != uw.cols || dw.cols != gw.rows ||
        gw.payload.exl3.ka != uw.payload.exl3.ka ||
        gw.payload.exl3.half_rate != uw.payload.exl3.half_rate ||
        gw.payload.exl3.exl3_mod4_packed != uw.payload.exl3.exl3_mod4_packed ||
        (gw.payload.exl3.exl3_mod4_packed != 0u) != (dw.payload.exl3.exl3_mod4_packed != 0u) ||
        (gw.payload.exl3.exl3_mod4_packed >> 2u) != (dw.payload.exl3.exl3_mod4_packed >> 2u)) {
        return kNone;
    }
    if (((reinterpret_cast<uintptr_t>(uw.payload.exl3.svh) |
          uw.payload.exl3.svh_batch_stride_bytes) & 7u) != 0u ||
        ((reinterpret_cast<uintptr_t>(dw.payload.exl3.suh) |
          dw.payload.exl3.suh_batch_stride_bytes) & 7u) != 0u) {
        return kNone;
    }
    const uint32_t gu_rate_x2 = 2u * gw.payload.exl3.ka + gw.payload.exl3.half_rate;
    if (gu_rate_x2 != 6u && gu_rate_x2 != 8u && gu_rate_x2 != 10u && gu_rate_x2 != 12u) return kNone;
    const Result<MoePlanView> plan_res = resolve_moe_plan(program, gd, ctx);
    if (!plan_res.ok()) return plan_res.status();
    const MoePlanView& plan = plan_res.value();
    if (plan.tokens <= 16u || plan.experts != gw.experts || plan.experts != uw.experts ||
        plan.experts != dw.experts || gd.activation_max_rows < plan.row_capacity ||
        (dd.activation_max_rows != 0u && dd.activation_max_rows < plan.row_capacity) ||
        static_cast<uint64_t>(plan.tokens) * plan.top_k < 128ull ||
        plan.group_capacity == 0u || plan.group_capacity > 65535u) {
        return kNone;
    }
    const uint32_t avg_expert_rows = moe_avg_expert_rows(
        plan.tokens, plan.top_k, plan.experts);
    constexpr uint32_t fuse_override = 0u;
    const bool down_can_nt2 =
        (dw.rows % (::shelf::kernel::kExl3W16A16OutBlock * 2u)) == 0u &&
        dw.rows >= ::shelf::kernel::kExl3W16A16OutBlock * 8u &&
        ::shelf::quantization::exl3::exl3_mod4_axis(dw.payload.exl3.exl3_mod4_packed) !=
            ::shelf::quantization::exl3::kExl3Mod4AxisColN;
    constexpr bool gu_fuse_enabled = true;
    const bool prefer_nt2_down =
        (down_can_nt2 || gu_fuse_enabled) &&
        avg_expert_rows <= 96u &&
        (avg_expert_rows >= 16u || (avg_expert_rows >= 8u && plan.tokens >= 256u));
    const uint32_t auto_fuse = avg_expert_rows >= 192u
        ? ::shelf::kernel::kExl3GroupedPrefillFuse
        : (prefer_nt2_down
               ? 4u
               : (avg_expert_rows >= 28u
                      ? 6u
                      : (avg_expert_rows >= 16u ? 4u : ::shelf::kernel::kExl3GroupedFuse)));
    const uint32_t target_fuse = fuse_override != 0u ? fuse_override : auto_fuse;
    if (target_fuse < 4u) return kNone;
    const uint32_t actual_fuse = target_fuse >= 8u ? 8u : (target_fuse >= 6u ? 6u : 4u);
    const uint32_t down_n_tiles = (actual_fuse == 4u && down_can_nt2) ? 2u : 1u;

    const auto in_res = resolve_host_value(program, ValueId{gd.input_slots[0]}, ctx);
    const auto go_res = resolve_host_value(program, ValueId{gd.output_slots[0]}, ctx);
    const auto uo_res = resolve_host_value(program, ValueId{ud.output_slots[0]}, ctx);
    const auto so_res = resolve_host_value(program, ValueId{sd.output_slots[0]}, ctx);
    const auto do_res = resolve_host_value(program, ValueId{dd.output_slots[0]}, ctx);
    if (!in_res.ok() || !go_res.ok() || !uo_res.ok() || !so_res.ok() || !do_res.ok()) return kNone;
    const HostResolvedValue& in = in_res.value();
    const HostResolvedValue& go = go_res.value();
    const HostResolvedValue& uo = uo_res.value();
    const HostResolvedValue& so = so_res.value();
    const HostResolvedValue& out = do_res.value();
    if (in.dtype != ValueDType::BF16 || in.row_domain != ValueRowDomain::TOKEN_ROWS ||
        in.feature_count != gw.cols || in.row_stride < in.feature_count || in.ptr == nullptr) {
        return kNone;
    }
    if (go.dtype != ValueDType::BF16 || go.row_domain != ValueRowDomain::GROUPED_ROWS ||
        go.feature_count != gw.rows || go.row_stride < go.feature_count ||
        (go.row_stride & 3u) != 0u || go.ptr == nullptr ||
        (reinterpret_cast<uintptr_t>(go.ptr) & 7u) != 0u) {
        return kNone;
    }
    if ((out.dtype != ValueDType::BF16 && out.dtype != ValueDType::F32) ||
        out.row_domain != ValueRowDomain::GROUPED_ROWS ||
        out.feature_count != dw.rows || out.row_stride < out.feature_count || out.ptr == nullptr) {
        return kNone;
    }

    MoePreRotatePlane gate_plane{}, down_plane{};
    if (!moe_pre_rotate_plane(program, gd, ctx, gate_plane)) {
        return kNone;
    }
    if ((reinterpret_cast<uintptr_t>(gate_plane.codes) & 15u) != 0u) {
        return kNone;
    }
    const uint32_t act_rows = plan.row_capacity;
    const uint64_t gu_code_bytes =
        static_cast<uint64_t>(act_rows) * gw.cols;
    const uint64_t gu_scale_bytes =
        static_cast<uint64_t>(act_rows) * (gw.cols / 128u) * sizeof(float);
    const uint64_t gu_aligned = (gu_code_bytes + 255ull) & ~uint64_t{255ull};
    const uint64_t gu_total = gu_aligned + gu_scale_bytes;
    const uint64_t out_bytes =
        static_cast<uint64_t>(plan.row_capacity) * out.row_stride *
        (out.dtype == ValueDType::BF16 ? 2ull : 4ull);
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
    uint8_t* const up_codes = reuse_gate_for_up
        ? gate_plane.codes
        : static_cast<uint8_t*>(up_scratch);
    float* const up_scales = reuse_gate_for_up
        ? gate_plane.scales
        : reinterpret_cast<float*>(up_codes + gu_aligned);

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
    const bool svh_aligned =
        ((reinterpret_cast<uintptr_t>(gw.payload.exl3.svh) | gw.payload.exl3.svh_batch_stride_bytes) & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(dw.payload.exl3.svh) | dw.payload.exl3.svh_batch_stride_bytes) & 7u) == 0u;
    if (!svh_aligned) return kNone;

    const uint64_t in_bytes =
        static_cast<uint64_t>(plan.tokens) * in.row_stride * 2ull;
    const uint64_t go_bytes =
        static_cast<uint64_t>(plan.row_capacity) * go.row_stride * 2ull;
    const uint64_t gate_code_bytes =
        static_cast<uint64_t>(gd.activation_max_rows) * gw.cols;
    const uint64_t gate_scale_bytes =
        static_cast<uint64_t>(gd.activation_max_rows) * (gw.cols / 128u) * sizeof(float);
    const uint64_t gate_total =
        ((gate_code_bytes + 255ull) & ~uint64_t{255ull}) + gate_scale_bytes;
    const uintptr_t gp0 = reinterpret_cast<uintptr_t>(gate_plane.codes);
    const uintptr_t up0 = reinterpret_cast<uintptr_t>(up_codes);
    const uintptr_t i0 = reinterpret_cast<uintptr_t>(in.ptr);
    const uintptr_t g0 = reinterpret_cast<uintptr_t>(go.ptr);
    const uintptr_t o0 = reinterpret_cast<uintptr_t>(out.ptr);

    uint8_t* chunk_buf = nullptr;
    bool chunk_in_up = false;
    bool chunk_in_accum = false;
    bool chunk_in_dense = false;
    if (svh_aligned && plan.experts <= 65535u && chunk_cap > 0u &&
        chunk_cap < plan.group_capacity) {
        auto try_chunk_buf = [&](void* ptr, uint64_t cap) -> bool {
            if (ptr == nullptr || cap < chunk_total_bytes) return false;
            const uintptr_t cp0 = reinterpret_cast<uintptr_t>(ptr);
            if ((cp0 & 15u) != 0u) return false;
            if (span_overlap(cp0, cp0 + chunk_total_bytes, o0, o0 + out_bytes) ||
                span_overlap(cp0, cp0 + chunk_total_bytes, gp0, gp0 + gate_total) ||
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
    uint2* const chunk_map_ptr = use_chunk_map
        ? reinterpret_cast<uint2*>(chunk_buf)
        : nullptr;
    uint32_t* const chunk_count_ptr = use_chunk_map
        ? reinterpret_cast<uint32_t*>(chunk_buf + chunk_map_bytes)
        : nullptr;
    const uintptr_t cm0 = use_chunk_map ? reinterpret_cast<uintptr_t>(chunk_buf) : 0u;
    const uint64_t cm_aligned = (chunk_total_bytes + 255ull) & ~uint64_t{255ull};
    const uint64_t up_span_total = (use_chunk_map && chunk_in_up) ? (chunk_off + chunk_total_bytes) : gu_total;

    const uint64_t down_rows_cap =
        dd.activation_max_rows != 0u ? dd.activation_max_rows : plan.row_capacity;
    const uint64_t down_code_bytes = down_rows_cap * dw.cols;
    const uint64_t down_scale_bytes = down_rows_cap * (dw.cols / 128u) * sizeof(float);
    const uint64_t down_aligned = (down_code_bytes + 255ull) & ~uint64_t{255ull};
    if (down_scale_bytes > UINT64_MAX - down_aligned) return kNone;
    const uint64_t down_total = down_aligned + down_scale_bytes;
    if ((!reuse_gate_for_up && span_overlap(gp0, gp0 + gate_total, up0, up0 + up_span_total)) ||
        span_overlap(gp0, gp0 + gate_total, g0, g0 + go_bytes) ||
        (!reuse_gate_for_up && span_overlap(up0, up0 + up_span_total, g0, g0 + go_bytes)) ||
        span_overlap(i0, i0 + in_bytes, gp0, gp0 + gate_total) ||
        (!reuse_gate_for_up && span_overlap(i0, i0 + in_bytes, up0, up0 + up_span_total)) ||
        span_overlap(i0, i0 + in_bytes, g0, g0 + go_bytes)) {
        return kNone;
    }

    const bool can_fused_gu =
        gu_fuse_enabled && !reuse_gate_for_up && use_chunk_map &&
        (actual_fuse == 4u || actual_fuse == 6u) &&
        gw.payload.exl3.ka == uw.payload.exl3.ka &&
        gw.payload.exl3.half_rate == uw.payload.exl3.half_rate &&
        gw.payload.exl3.exl3_mod4_packed == uw.payload.exl3.exl3_mod4_packed;

    auto try_down_buf = [&](void* ptr, uint64_t cap_bytes, bool allow_gate_alias, bool allow_go_alias) -> bool {
        if (ptr == nullptr || cap_bytes < down_total) return false;
        const uintptr_t dp0 = reinterpret_cast<uintptr_t>(ptr);
        if ((dp0 & 15u) != 0u) return false;
        if (span_overlap(dp0, dp0 + down_total, up0, up0 + (reuse_gate_for_up ? gate_total : up_span_total)) ||
            (!allow_gate_alias && span_overlap(dp0, dp0 + down_total, gp0, gp0 + gate_total)) ||
            (!allow_go_alias && span_overlap(dp0, dp0 + down_total, g0, g0 + go_bytes)) ||
            span_overlap(dp0, dp0 + down_total, i0, i0 + in_bytes) ||
            span_overlap(dp0, dp0 + down_total, o0, o0 + out_bytes) ||
            (use_chunk_map && span_overlap(dp0, dp0 + down_total, cm0, cm0 + chunk_total_bytes))) {
            return false;
        }
        down_plane.codes = static_cast<uint8_t*>(ptr);
        down_plane.scales = reinterpret_cast<float*>(down_plane.codes + down_aligned);
        return true;
    };
    const bool has_dd_plane = moe_pre_rotate_plane(program, dd, ctx, down_plane);
    void* const dd_plane_codes = has_dd_plane ? down_plane.codes : nullptr;
    const auto* const svb = program.find_value(ValueId{sd.output_slots[0]});
    const auto* const uvb = program.find_value(ValueId{ud.output_slots[0]});
    const auto* const gvb = program.find_value(ValueId{gd.output_slots[0]});

    bool have_down_buf = false;
    bool use_fused_gu = false;
    if (can_fused_gu) {
        if (dd_plane_codes != nullptr) {
            have_down_buf = try_down_buf(dd_plane_codes, down_total, false, true);
        }
        if (!have_down_buf && gvb != nullptr) {
            have_down_buf = try_down_buf(go.ptr, gvb->bytes, false, true);
        }
        if (!have_down_buf && svb != nullptr) {
            have_down_buf = try_down_buf(so.ptr, svb->bytes, false, true);
        }
        if (!have_down_buf && uvb != nullptr) {
            have_down_buf = try_down_buf(uo.ptr, uvb->bytes, false, true);
        }
        if (!have_down_buf && ctx.exl3_accum != nullptr) {
            const uint64_t off = chunk_in_accum ? cm_aligned : 0ull;
            if (ctx.exl3_accum_bytes > off) {
                have_down_buf = try_down_buf(
                    static_cast<uint8_t*>(ctx.exl3_accum) + off, ctx.exl3_accum_bytes - off, false, true);
            }
        }
        if (!have_down_buf && ctx.exl3_dense != nullptr) {
            const uint64_t off = chunk_in_dense ? cm_aligned : 0ull;
            if (ctx.exl3_dense_bytes > off) {
                have_down_buf = try_down_buf(
                    static_cast<uint8_t*>(ctx.exl3_dense) + off, ctx.exl3_dense_bytes - off, false, true);
            }
        }
        use_fused_gu = have_down_buf;
    }
    if (!have_down_buf) {
        if (dd_plane_codes != nullptr) {
            have_down_buf = try_down_buf(dd_plane_codes, down_total, true, false);
        }
        if (!have_down_buf && svb != nullptr) {
            have_down_buf = try_down_buf(so.ptr, svb->bytes, true, false);
        }
        if (!have_down_buf && uvb != nullptr) {
            have_down_buf = try_down_buf(uo.ptr, uvb->bytes, true, false);
        }
        if (!have_down_buf && !reuse_gate_for_up) {
            have_down_buf = try_down_buf(gate_plane.codes, gate_total, true, false);
        }
        if (!have_down_buf && ctx.exl3_accum != nullptr) {
            const uint64_t off = chunk_in_accum ? cm_aligned : 0ull;
            if (ctx.exl3_accum_bytes > off) {
                have_down_buf = try_down_buf(
                    static_cast<uint8_t*>(ctx.exl3_accum) + off, ctx.exl3_accum_bytes - off, true, false);
            }
        }
        if (!have_down_buf && ctx.exl3_dense != nullptr) {
            const uint64_t off = chunk_in_dense ? cm_aligned : 0ull;
            if (ctx.exl3_dense_bytes > off) {
                have_down_buf = try_down_buf(
                    static_cast<uint8_t*>(ctx.exl3_dense) + off, ctx.exl3_dense_bytes - off, true, false);
            }
        }
    }
    if (!have_down_buf) return kNone;

    const uint32_t* const g_expert = plan.arrays.hit_slot;
    const uint32_t* const g_rows = plan.arrays.hit_rows;
    const uint32_t* const g_count = plan.arrays.hit_count;
    const uint32_t* const g_base = plan.arrays.hit_base;
    const uint32_t* const e_begin = plan.arrays.hit_expert_group_begin;

    hipError_t herr = hipSuccess;
    herr = ::shelf::kernel::launch_exl3_grouped_activate_pair(
        in.ptr, gw.payload.exl3.suh, reuse_gate_for_up ? nullptr : uw.payload.exl3.suh,
        gate_plane.codes, gate_plane.scales,
        reuse_gate_for_up ? nullptr : up_codes,
        reuse_gate_for_up ? nullptr : up_scales,
        g_expert, g_rows, g_count, g_base, plan.arrays.row_token,
        act_rows, gw.cols, in.row_stride,
        gw.payload.exl3.suh_batch_stride_bytes,
        reuse_gate_for_up ? 0u : uw.payload.exl3.suh_batch_stride_bytes,
        stream, e_begin, chunk_map_ptr, chunk_count_ptr,
        use_chunk_map ? actual_fuse : 0u, use_chunk_map ? chunk_cap : 0u,
        nullptr, nullptr, 0u, 0u);
    if (herr != hipSuccess) {
        return Status::hip_error("moe prefill activate pair launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }

    const ::shelf::kernel::Exl3GroupedChunkMap chunk_view{chunk_map_ptr, chunk_count_ptr, use_chunk_map ? actual_fuse : 0u};
    const uint32_t gemm_grid_z = use_chunk_map ? chunk_cap : plan.group_capacity;

    ::shelf::kernel::Exl3GemmArgs gate_args{};
    gate_args.trellis = gw.payload.exl3.codes;
    gate_args.suh = gw.payload.exl3.suh;
    gate_args.svh = gw.payload.exl3.svh;
    gate_args.input = in.ptr;
    gate_args.output = go.ptr;
    gate_args.rows = ::shelf::kernel::kExl3W16A16RowTile;
    gate_args.out_features = gw.rows;
    gate_args.k = gw.cols;
    gate_args.input_row_stride = in.row_stride;
    gate_args.output_row_stride = go.row_stride;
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
    gate_args.pre_rotated_codes = gate_plane.codes;
    gate_args.pre_rotated_scales = gate_plane.scales;
    gate_args.trellis_batch_stride = gw.payload.exl3.codes_batch_stride_bytes;
    gate_args.suh_batch_stride = gw.payload.exl3.suh_batch_stride_bytes;
    gate_args.svh_batch_stride = gw.payload.exl3.svh_batch_stride_bytes;
    gate_args.exl3_mod4_packed = gw.payload.exl3.exl3_mod4_packed;
    ::shelf::kernel::Exl3GemmArgs up_args{};
    up_args.trellis = uw.payload.exl3.codes;
    up_args.suh = uw.payload.exl3.suh;
    up_args.svh = uw.payload.exl3.svh;
    up_args.input = in.ptr;
    up_args.output = go.ptr;
    up_args.rows = ::shelf::kernel::kExl3W16A16RowTile;
    up_args.out_features = uw.rows;
    up_args.k = uw.cols;
    up_args.input_row_stride = in.row_stride;
    up_args.output_row_stride = go.row_stride;
    up_args.output_dtype = 0u;
    up_args.ka = uw.payload.exl3.ka;
    up_args.half = uw.payload.exl3.half_rate;
    up_args.groups = actual_fuse;
    up_args.group_expert = g_expert;
    up_args.group_rows = g_rows;
    up_args.group_count = g_count;
    up_args.expert_group_begin = e_begin;
    up_args.row_token = plan.arrays.row_token;
    up_args.group_row_base = g_base;
    up_args.pre_rotated_codes = up_codes;
    up_args.pre_rotated_scales = up_scales;
    up_args.trellis_batch_stride = uw.payload.exl3.codes_batch_stride_bytes;
    up_args.suh_batch_stride = uw.payload.exl3.suh_batch_stride_bytes;
    up_args.svh_batch_stride = uw.payload.exl3.svh_batch_stride_bytes;
    up_args.exl3_mod4_packed = uw.payload.exl3.exl3_mod4_packed;

    if (use_fused_gu) {
        herr = ::shelf::kernel::launch_exl3_mul24_grouped_prerot_gate_up_swiglu_activate(
            gate_args, up_args, dw.payload.exl3.suh, dw.payload.exl3.suh_batch_stride_bytes,
            down_plane.codes, down_plane.scales, sd.flags != 0u ? 1u : 0u,
            1u, gw.rows / ::shelf::kernel::kExl3W16A16OutBlock,
            gemm_grid_z, stream, chunk_view);
        if (herr != hipSuccess) {
            return Status::hip_error("moe prefill gate up swiglu activate launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
    } else {
        herr = ::shelf::kernel::launch_exl3_mul24_grouped(
            gate_args, 1u, gw.rows / ::shelf::kernel::kExl3W16A16OutBlock,
            gemm_grid_z, stream, chunk_view);
        if (herr != hipSuccess) {
            return Status::hip_error("moe prefill gate launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }

        if (reuse_gate_for_up) {
            herr = ::shelf::kernel::launch_exl3_grouped_activate_pair(
                in.ptr, uw.payload.exl3.suh, nullptr,
                up_codes, up_scales, nullptr, nullptr,
                g_expert, g_rows, g_count, g_base, plan.arrays.row_token,
                act_rows, uw.cols, in.row_stride,
                uw.payload.exl3.suh_batch_stride_bytes, 0u,
                stream, nullptr, nullptr, nullptr, 0u, 0u,
                nullptr, nullptr, 0u, 0u);
            if (herr != hipSuccess) {
                return Status::hip_error("moe prefill up activate launch", hipGetErrorString(herr),
                                         __FILE__, __LINE__);
            }
        }

        herr = ::shelf::kernel::launch_exl3_mul24_grouped_prerot_up_swiglu_activate(
            up_args, go.ptr, go.row_stride, dw.payload.exl3.suh,
            dw.payload.exl3.suh_batch_stride_bytes, down_plane.codes, down_plane.scales,
            sd.flags != 0u ? 1u : 0u, uw.rows / ::shelf::kernel::kExl3W16A16OutBlock,
            gemm_grid_z, stream, chunk_view);
        if (herr != hipSuccess) {
            return Status::hip_error("moe prefill up swiglu activate launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
    }

    const uint32_t down_rate_x2 = 2u * dw.payload.exl3.ka + dw.payload.exl3.half_rate;
    constexpr bool fuse_dc_enabled = true;
    bool fuse_down_combine = false;
    void* packed_bf16_ptr = nullptr;
    int32_t* packed_row_dst_ptr = nullptr;
    float* packed_weight_ptr = nullptr;
    uint32_t* packed_tok_cnt_ptr = nullptr;
    if (fuse_dc_enabled && ctx.cpu_projection == 0u && !ctx.moe_down_packed_active &&
        out.dtype == ValueDType::BF16 && (reinterpret_cast<uintptr_t>(out.ptr) & 15u) == 0u &&
        (dw.rows & 7u) == 0u && plan.top_k > 0u &&
        plan.top_k <= ::shelf::kernel::kMoeRouterMaxTopK &&
        plan.tokens <= INT32_MAX / plan.top_k &&
        ((reinterpret_cast<uintptr_t>(dw.payload.exl3.svh) |
          dw.payload.exl3.svh_batch_stride_bytes) & 7u) == 0u &&
        (down_rate_x2 == 6u || down_rate_x2 == 8u || down_rate_x2 == 10u || down_rate_x2 == 12u) &&
        plan.arrays.sel_weight != nullptr && plan.arrays.slot_row_of != nullptr &&
        (!ctx.tp_peer_armed || dd.output_slots[0] != ctx.tp_peer_value)) {
        const ::shelf::runtime::ValueBinding* out_vb =
            program.find_value(ValueId{dd.output_slots[0]});
        const uint64_t total_slots64 = static_cast<uint64_t>(plan.tokens) * plan.top_k;
        const uint64_t pk_bytes = total_slots64 * dw.rows * sizeof(::shelf::bf16_t);
        const uint64_t pk_aligned = (pk_bytes + 255ull) & ~uint64_t{255ull};
        const uint64_t dst_bytes =
            (static_cast<uint64_t>(plan.row_capacity) * sizeof(int32_t) + 255ull) & ~uint64_t{255ull};
        const uint64_t wt_bytes =
            (total_slots64 * sizeof(float) + 255ull) & ~uint64_t{255ull};
        const uint64_t cnt_bytes = static_cast<uint64_t>(plan.tokens) * sizeof(uint32_t);
        const uint64_t meta_total = dst_bytes + wt_bytes + cnt_bytes;
        const uint64_t avail_bytes =
            out_vb != nullptr ? std::min<uint64_t>(out_vb->bytes, out_bytes) : 0ull;
        if (out_vb != nullptr && out_vb->storage == ::shelf::runtime::ValueStorage::WORKSPACE &&
            avail_bytes >= pk_aligned && meta_total <= avail_bytes - pk_aligned) {
            size_t comb_idx = end;
            bool slot_clean = true;
            for (size_t j = index + 4u; j < end; ++j) {
                const auto& dj = program.dispatches[j];
                if (dj.kernel_id == KernelId::MOE_COMBINE && dj.input_count == 3u &&
                    dj.output_count == 1u && dj.input_slots[0] == dd.output_slots[0] &&
                    (dj.flags & 1u) != 0u &&
                    dj.scratch_slot == gd.scratch_slot && dj.scratch_tokens == gd.scratch_tokens &&
                    dj.scratch_experts == gd.scratch_experts && dj.scratch_top_k == gd.scratch_top_k) {
                    comb_idx = j;
                    break;
                }
                for (uint32_t k = 0u; k < dj.input_count; ++k) {
                    if (dj.input_slots[k] == dd.output_slots[0]) slot_clean = false;
                }
                for (uint32_t k = 0u; k < dj.output_count; ++k) {
                    if (dj.output_slots[k] == dd.output_slots[0]) slot_clean = false;
                }
                if (!slot_clean) break;
            }
            if (slot_clean && comb_idx < end &&
                program.has_exclusive_workspace_input(comb_idx, 0u)) {
                fuse_down_combine = true;
                auto* base_u8 = static_cast<uint8_t*>(out.ptr);
                packed_bf16_ptr = base_u8;
                packed_row_dst_ptr = reinterpret_cast<int32_t*>(base_u8 + pk_aligned);
                packed_weight_ptr = reinterpret_cast<float*>(base_u8 + pk_aligned + dst_bytes);
                packed_tok_cnt_ptr = reinterpret_cast<uint32_t*>(
                    base_u8 + pk_aligned + dst_bytes + wt_bytes);
            }
        }
    }

    ::shelf::kernel::Exl3GemmArgs down_args{};
    down_args.trellis = dw.payload.exl3.codes;
    down_args.suh = dw.payload.exl3.suh;
    down_args.svh = dw.payload.exl3.svh;
    down_args.input = go.ptr;
    down_args.output = out.ptr;
    down_args.rows = ::shelf::kernel::kExl3W16A16RowTile;
    down_args.out_features = dw.rows;
    down_args.k = dw.cols;
    down_args.input_row_stride = dw.cols;
    down_args.output_row_stride = out.row_stride;
    down_args.output_dtype = out.dtype == ValueDType::BF16 ? 0u : 1u;
    down_args.ka = dw.payload.exl3.ka;
    down_args.half = dw.payload.exl3.half_rate;
    down_args.groups = actual_fuse;
    down_args.group_expert = g_expert;
    down_args.group_rows = g_rows;
    down_args.group_count = g_count;
    down_args.expert_group_begin = e_begin;
    down_args.row_token = nullptr;
    down_args.group_row_base = g_base;
    down_args.pre_rotated_codes = down_plane.codes;
    down_args.pre_rotated_scales = down_plane.scales;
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
            return Status::hip_error("moe prefill down combine prep launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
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
            return Status::hip_error("moe prefill down combine launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
        ctx.moe_down_packed_active = true;
        ctx.moe_down_packed_slot = dd.output_slots[0];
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
            return Status::hip_error("moe prefill down launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
    }

    const uint32_t routed_launches =
        (use_fused_gu ? 3u : (reuse_gate_for_up ? 5u : 4u)) + (fuse_down_combine ? 2u : 0u);
    record_physical_launch(routed_launches);
    for (uint32_t i = 0u; i < 4u; ++i) record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 4u};
}

Result<OptimizedLaunchResult> try_launch_moe_b1_persistent(
    const Program& program, size_t index, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    if (
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.num_prefill_requests != 0u || ctx.num_verify_requests != 0u ||
        ctx.actual_rows != 1u || ctx.weights == nullptr ||
        ctx.moe_persistent_ctrl == nullptr ||
        ctx.moe_persistent_ctrl_bytes < sizeof(::shelf::kernel::MoePersistentCtrl) ||
        !::shelf::runtime::is_target_execution_class(program.execution_class) ||
        program.execution_class == ::shelf::runtime::ExecutionClass::PREFILL)
        return kNone;
    if (ctx.tp_active) return kNone;
    if (index + 16u > end) return kNone;
    if (!::shelf::kernel::moe_b1_persistent_m1_supported()) return kNone;

    const auto& d0 = program.dispatches[index + 0u];
    const auto& d1 = program.dispatches[index + 1u];
    const auto& d2 = program.dispatches[index + 2u];
    const auto& d3 = program.dispatches[index + 3u];
    const auto& d4 = program.dispatches[index + 4u];
    const auto& d5 = program.dispatches[index + 5u];
    const auto& d6 = program.dispatches[index + 6u];
    const auto& d7 = program.dispatches[index + 7u];
    const auto& d8 = program.dispatches[index + 8u];
    const auto& d9 = program.dispatches[index + 9u];
    const auto& d10 = program.dispatches[index + 10u];
    const auto& d11 = program.dispatches[index + 11u];
    const auto& d12 = program.dispatches[index + 12u];
    const auto& d13 = program.dispatches[index + 13u];
    const auto& d14 = program.dispatches[index + 14u];
    const auto& d15 = program.dispatches[index + 15u];

    if (d0.kernel_id != KernelId::LINEAR_BF16 || d0.input_count != 1u || d0.output_count != 1u ||
        d1.kernel_id != KernelId::MOE_ROUTER || d1.input_count != 1u ||
        d1.input_slots[0] != d0.output_slots[0] || d1.parameter_index1 != ::shelf::runtime::kNoParameter ||
        d2.kernel_id != KernelId::MOE_PLAN_SCAN || d2.input_count != 0u ||
        d2.parameter_index0 != ::shelf::runtime::kNoParameter ||
        d3.kernel_id != KernelId::MOE_PLAN_SCATTER || d3.input_count != 0u ||
        d4.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || d4.input_count != 1u ||
        d4.output_count != 1u || d4.input_slots[0] != d0.input_slots[0] ||
        d4.host_weight_index != ::shelf::runtime::kNoWeight ||
        d5.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || d5.input_count != 1u ||
        d5.output_count != 1u || d5.input_slots[0] != d0.input_slots[0] ||
        d5.host_weight_index != ::shelf::runtime::kNoWeight ||
        d6.kernel_id != KernelId::SWIGLU || d6.input_count != 2u || d6.output_count != 1u ||
        d6.flags != 0u || d6.input_slots[0] != d4.output_slots[0] ||
        d6.input_slots[1] != d5.output_slots[0] ||
        d7.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || d7.input_count != 1u ||
        d7.output_count != 1u || d7.input_slots[0] != d6.output_slots[0] ||
        d7.host_weight_index != ::shelf::runtime::kNoWeight ||
        d8.kernel_id != KernelId::LINEAR_EXL3_INT8 || d8.input_count != 1u ||
        d8.output_count != 1u || d8.input_slots[0] != d0.input_slots[0] ||
        d9.kernel_id != KernelId::LINEAR_EXL3_INT8 || d9.input_count != 1u ||
        d9.output_count != 1u || d9.input_slots[0] != d0.input_slots[0] ||
        d10.kernel_id != KernelId::SWIGLU || d10.input_count != 2u || d10.output_count != 1u ||
        d10.flags != 0u || d10.input_slots[0] != d8.output_slots[0] ||
        d10.input_slots[1] != d9.output_slots[0] ||
        d11.kernel_id != KernelId::LINEAR_EXL3_INT8 || d11.input_count != 1u ||
        d11.output_count != 1u || d11.input_slots[0] != d10.output_slots[0] ||
        d12.kernel_id != KernelId::LINEAR_BF16 || d12.input_count != 1u ||
        d12.output_count != 1u || d12.input_slots[0] != d0.input_slots[0] ||
        d13.kernel_id != KernelId::SIGMOID || d13.input_count != 1u || d13.output_count != 1u ||
        d13.input_slots[0] != d12.output_slots[0] ||
        d14.kernel_id != KernelId::MOE_COMBINE || d14.input_count != 3u ||
        d14.output_count != 1u || d14.flags != 3u ||
        d14.input_slots[0] != d7.output_slots[0] || d14.input_slots[1] != d11.output_slots[0] ||
        d14.input_slots[2] != d13.output_slots[0] ||
        d15.kernel_id != KernelId::RESIDUAL_ADD || d15.input_count != 2u || d15.output_count != 1u)
        return kNone;

    uint32_t res_slot = 0u;
    if (d15.input_slots[0] == d14.output_slots[0])
        res_slot = d15.input_slots[1];
    else if (d15.input_slots[1] == d14.output_slots[0])
        res_slot = d15.input_slots[0];
    else
        return kNone;

    auto same_scratch = [&](const DispatchBinding& d) {
        return d.scratch_slot == d1.scratch_slot && d.scratch_tokens == d1.scratch_tokens &&
            d.scratch_experts == d1.scratch_experts && d.scratch_top_k == d1.scratch_top_k;
    };
    auto shared_or_same_scratch = [&](const DispatchBinding& d) {
        if (d.scratch_slot == ::shelf::runtime::kNoWorkspace &&
            d.scratch_tokens == 0u && d.scratch_experts == 0u && d.scratch_top_k == 0u)
            return true;
        return same_scratch(d);
    };
    if (!same_scratch(d2) || !same_scratch(d3) || !same_scratch(d4) ||
        !same_scratch(d5) || !shared_or_same_scratch(d6) || !same_scratch(d7) ||
        !shared_or_same_scratch(d8) || !shared_or_same_scratch(d9) ||
        !shared_or_same_scratch(d10) || !shared_or_same_scratch(d11) ||
        !shared_or_same_scratch(d12) || !shared_or_same_scratch(d13) ||
        !same_scratch(d14))
        return kNone;

    const uint32_t dead_slots[12] = {
        d0.output_slots[0], d4.output_slots[0], d5.output_slots[0], d6.output_slots[0],
        d7.output_slots[0], d8.output_slots[0], d9.output_slots[0], d10.output_slots[0],
        d11.output_slots[0], d12.output_slots[0], d13.output_slots[0], d14.output_slots[0]
    };
    for (size_t j = index + 16u; j < program.dispatches.size(); ++j) {
        const auto& dj = program.dispatches[j];
        for (uint32_t k = 0u; k < dj.input_count; ++k) {
            for (uint32_t s = 0u; s < 12u; ++s) {
                if (dj.input_slots[k] == dead_slots[s]) return kNone;
            }
        }
    }

    if (d0.weight_index >= ctx.weight_count || d4.weight_index >= ctx.weight_count ||
        d5.weight_index >= ctx.weight_count || d7.weight_index >= ctx.weight_count ||
        d8.weight_index >= ctx.weight_count || d9.weight_index >= ctx.weight_count ||
        d11.weight_index >= ctx.weight_count || d12.weight_index >= ctx.weight_count)
        return kNone;

    const WeightSlot& rw = ctx.weights[d0.weight_index];
    const WeightSlot& rgw = ctx.weights[d4.weight_index];
    const WeightSlot& ruw = ctx.weights[d5.weight_index];
    const WeightSlot& rdw = ctx.weights[d7.weight_index];
    const WeightSlot& sgw = ctx.weights[d8.weight_index];
    const WeightSlot& suw = ctx.weights[d9.weight_index];
    const WeightSlot& sdw = ctx.weights[d11.weight_index];
    const WeightSlot& scw = ctx.weights[d12.weight_index];

    auto bf16_w_ok = [](const WeightSlot& w, uint32_t rows, uint32_t cols) {
        return w.format == ::shelf::quantization::WeightFormat::Bf16 &&
            w.payload.bf16.data != nullptr && w.experts == 1u && w.rows == rows && w.cols == cols &&
            w.output_col_total == 0u;
    };
    auto exl3_w_ok = [&](const WeightSlot& w, uint32_t experts, uint32_t rows, uint32_t cols) {
        return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
            ::shelf::quantization::resolve_compute_policy(w.format, w.compute) ==
                ::shelf::quantization::ComputePolicy::Int8AccumI32 &&
            w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
            w.payload.exl3.svh != nullptr &&
            w.experts == experts && w.rows == rows && w.cols == cols && w.k_padded == cols &&
            w.payload.exl3.ka == 4u && w.payload.exl3.half_rate == 0u && w.output_col_total == 0u;
    };
    if (!bf16_w_ok(rw, 256u, 2048u) || !bf16_w_ok(scw, 1u, 2048u) ||
        !exl3_w_ok(rgw, 256u, 512u, 2048u) || !exl3_w_ok(ruw, 256u, 512u, 2048u) ||
        !exl3_w_ok(rdw, 256u, 2048u, 512u) || !exl3_w_ok(sgw, 1u, 512u, 2048u) ||
        !exl3_w_ok(suw, 1u, 512u, 2048u) || !exl3_w_ok(sdw, 1u, 2048u, 512u))
        return kNone;

    const Result<MoePlanView> plan_res = resolve_moe_plan(program, d1, ctx);
    if (!plan_res.ok()) return plan_res.status();
    const MoePlanView& plan = plan_res.value();
    if (plan.tokens != 1u || plan.experts != 256u ||
        plan.top_k != 8u || plan.group_capacity < 8u)
        return kNone;

    auto get_val = [&](uint32_t slot, ValueDType dt, ValueRowDomain dom, uint32_t feat,
                       HostResolvedValue& v) {
        const Result<HostResolvedValue> r = resolve_host_value(program, ValueId{slot}, ctx);
        if (!r.ok()) return false;
        v = r.value();
        return v.dtype == dt && v.row_domain == dom && v.feature_count == feat &&
            v.row_stride >= feat && v.ptr != nullptr;
    };

    HostResolvedValue v_post{}, v_res{}, v_out{};
    HostResolvedValue v_rg{}, v_ru{}, v_rd{}, v_sg{}, v_su{}, v_sd{};
    auto val_shape_ok = [&](uint32_t slot, ValueDType dt, ValueRowDomain dom, uint32_t feat) {
        HostResolvedValue tmp{};
        return get_val(slot, dt, dom, feat, tmp);
    };
    if (!get_val(d0.input_slots[0], ValueDType::BF16, ValueRowDomain::TOKEN_ROWS, 2048u, v_post) ||
        !get_val(res_slot, ValueDType::BF16, ValueRowDomain::TOKEN_ROWS, 2048u, v_res) ||
        !get_val(d15.output_slots[0], ValueDType::BF16, ValueRowDomain::TOKEN_ROWS, 2048u, v_out) ||
        !val_shape_ok(d0.output_slots[0], ValueDType::F32, ValueRowDomain::TOKEN_ROWS, 256u) ||
        !get_val(d4.output_slots[0], ValueDType::BF16, ValueRowDomain::GROUPED_ROWS, 512u, v_rg) ||
        !get_val(d5.output_slots[0], ValueDType::BF16, ValueRowDomain::GROUPED_ROWS, 512u, v_ru) ||
        !get_val(d7.output_slots[0], ValueDType::BF16, ValueRowDomain::GROUPED_ROWS, 2048u, v_rd) ||
        !get_val(d8.output_slots[0], ValueDType::BF16, ValueRowDomain::TOKEN_ROWS, 512u, v_sg) ||
        !get_val(d9.output_slots[0], ValueDType::BF16, ValueRowDomain::TOKEN_ROWS, 512u, v_su) ||
        !get_val(d11.output_slots[0], ValueDType::BF16, ValueRowDomain::TOKEN_ROWS, 2048u, v_sd))
        return kNone;
    const Result<HostResolvedValue> v_slogit_res =
        resolve_host_value(program, ValueId{d12.output_slots[0]}, ctx);
    const Result<HostResolvedValue> v_sweight_res =
        resolve_host_value(program, ValueId{d13.output_slots[0]}, ctx);
    if (!v_slogit_res.ok() || !v_sweight_res.ok()) return kNone;
    const HostResolvedValue v_slogit = v_slogit_res.value();
    const HostResolvedValue v_sweight = v_sweight_res.value();
    if ((v_slogit.dtype != ValueDType::BF16 && v_slogit.dtype != ValueDType::F32) ||
        v_slogit.row_domain != ValueRowDomain::TOKEN_ROWS || v_slogit.feature_count != 1u ||
        v_sweight.dtype != ValueDType::F32 ||
        v_sweight.row_domain != ValueRowDomain::TOKEN_ROWS || v_sweight.feature_count != 1u)
        return kNone;

    auto grouped_bytes_ok = [&](uint32_t slot, const HostResolvedValue& v) {
        const ::shelf::runtime::ValueBinding* vb = program.find_value(ValueId{slot});
        return vb != nullptr &&
            vb->bytes >= static_cast<uint64_t>(plan.row_capacity) * v.row_stride * 2ull;
    };
    if (!grouped_bytes_ok(d4.output_slots[0], v_rg) ||
        !grouped_bytes_ok(d5.output_slots[0], v_ru) ||
        !grouped_bytes_ok(d7.output_slots[0], v_rd))
        return kNone;

    struct Span { uintptr_t lo; uintptr_t hi; };
    auto span_of = [](const HostResolvedValue& v, uint64_t rows, uint64_t elem) -> Span {
        const uintptr_t p = reinterpret_cast<uintptr_t>(v.ptr);
        return {p, p + rows * v.row_stride * elem};
    };
    const Span s_post = span_of(v_post, 1u, 2u);
    const Span s_res = span_of(v_res, 1u, 2u);
    const Span s_out = span_of(v_out, 1u, 2u);
    const Span s_rg = span_of(v_rg, plan.row_capacity, 2u);
    const Span s_ru = span_of(v_ru, plan.row_capacity, 2u);
    const Span s_rd = span_of(v_rd, plan.row_capacity, 2u);
    const Span s_sg = span_of(v_sg, 1u, 2u);
    const Span s_su = span_of(v_su, 1u, 2u);
    const Span s_sd = span_of(v_sd, 1u, 2u);
    const Span scratch_spans[6] = {s_rg, s_ru, s_rd, s_sg, s_su, s_sd};
    for (uint32_t a = 0u; a < 6u; ++a) {
        for (uint32_t b = a + 1u; b < 6u; ++b) {
            if (moe_b1_gate_up::span_overlap(scratch_spans[a].lo, scratch_spans[a].hi,
                                             scratch_spans[b].lo, scratch_spans[b].hi))
                return kNone;
        }
        if (moe_b1_gate_up::span_overlap(scratch_spans[a].lo, scratch_spans[a].hi, s_post.lo, s_post.hi) ||
            moe_b1_gate_up::span_overlap(scratch_spans[a].lo, scratch_spans[a].hi, s_res.lo, s_res.hi))
            return kNone;
    }
    if (moe_b1_gate_up::span_overlap(s_rd.lo, s_rd.hi, s_out.lo, s_out.hi) ||
        moe_b1_gate_up::span_overlap(s_sd.lo, s_sd.hi, s_out.lo, s_out.hi))
        return kNone;
    if (moe_b1_gate_up::span_overlap(s_out.lo, s_out.hi, s_res.lo, s_res.hi) &&
        s_out.lo != s_res.lo)
        return kNone;
    const auto& plan_range = program.workspace.ranges[d1.scratch_slot];
    const uintptr_t plan_lo = reinterpret_cast<uintptr_t>(ctx.workspace + plan_range.offset);
    const uintptr_t plan_hi = plan_lo + plan_range.bytes;
    if (moe_b1_gate_up::span_overlap(plan_lo, plan_hi, s_post.lo, s_post.hi) ||
        moe_b1_gate_up::span_overlap(plan_lo, plan_hi, s_res.lo, s_res.hi) ||
        moe_b1_gate_up::span_overlap(plan_lo, plan_hi, s_out.lo, s_out.hi))
        return kNone;
    for (uint32_t a = 0u; a < 6u; ++a) {
        if (moe_b1_gate_up::span_overlap(plan_lo, plan_hi, scratch_spans[a].lo, scratch_spans[a].hi))
            return kNone;
    }
    const uintptr_t ctrl_lo = reinterpret_cast<uintptr_t>(ctx.moe_persistent_ctrl);
    const uintptr_t ctrl_hi = ctrl_lo + ctx.moe_persistent_ctrl_bytes;
    if (moe_b1_gate_up::span_overlap(ctrl_lo, ctrl_hi, s_post.lo, s_post.hi) ||
        moe_b1_gate_up::span_overlap(ctrl_lo, ctrl_hi, s_res.lo, s_res.hi) ||
        moe_b1_gate_up::span_overlap(ctrl_lo, ctrl_hi, s_out.lo, s_out.hi) ||
        moe_b1_gate_up::span_overlap(ctrl_lo, ctrl_hi, plan_lo, plan_hi))
        return kNone;
    for (uint32_t a = 0u; a < 6u; ++a) {
        if (moe_b1_gate_up::span_overlap(ctrl_lo, ctrl_hi, scratch_spans[a].lo, scratch_spans[a].hi))
            return kNone;
    }

    const uint32_t shared_gu_scratch_rows = ctx.exl3_accum_bytes != 0ull
        ? static_cast<uint32_t>(std::min<uint64_t>(ctx.exl3_accum_bytes / (512ull * 4ull), UINT32_MAX))
        : 1u;
    const uint32_t split_rows = ctx.splitk_tuning_rows != 0u ? ctx.splitk_tuning_rows : 1u;
    const uint32_t shared_gu_splits = ::shelf::kernel::exl3_mul24_gemm_splits(
        split_rows, 512u, 2048u, shared_gu_scratch_rows, 4u);
    if (shared_gu_splits != 1u && shared_gu_splits != 2u) return kNone;

    ::shelf::kernel::MoePersistentB1Args args{};
    args.post_norm = static_cast<const ::shelf::bf16_t*>(v_post.ptr);
    args.attention_residual = static_cast<const ::shelf::bf16_t*>(v_res.ptr);
    args.layer_output = static_cast<::shelf::bf16_t*>(v_out.ptr);
    args.router_weight = static_cast<const ::shelf::bf16_t*>(rw.payload.bf16.data);
    args.shared_scale_weight = static_cast<const ::shelf::bf16_t*>(scw.payload.bf16.data);
    args.routed_gate_trellis = static_cast<const uint8_t*>(rgw.payload.exl3.codes);
    args.routed_gate_suh = static_cast<const uint8_t*>(rgw.payload.exl3.suh);
    args.routed_gate_svh = static_cast<const uint8_t*>(rgw.payload.exl3.svh);
    args.routed_gate_trellis_stride = rgw.payload.exl3.codes_batch_stride_bytes;
    args.routed_gate_suh_stride = rgw.payload.exl3.suh_batch_stride_bytes;
    args.routed_gate_svh_stride = rgw.payload.exl3.svh_batch_stride_bytes;
    args.routed_up_trellis = static_cast<const uint8_t*>(ruw.payload.exl3.codes);
    args.routed_up_suh = static_cast<const uint8_t*>(ruw.payload.exl3.suh);
    args.routed_up_svh = static_cast<const uint8_t*>(ruw.payload.exl3.svh);
    args.routed_up_trellis_stride = ruw.payload.exl3.codes_batch_stride_bytes;
    args.routed_up_suh_stride = ruw.payload.exl3.suh_batch_stride_bytes;
    args.routed_up_svh_stride = ruw.payload.exl3.svh_batch_stride_bytes;
    args.routed_down_trellis = static_cast<const uint8_t*>(rdw.payload.exl3.codes);
    args.routed_down_suh = static_cast<const uint8_t*>(rdw.payload.exl3.suh);
    args.routed_down_svh = static_cast<const uint8_t*>(rdw.payload.exl3.svh);
    args.routed_down_trellis_stride = rdw.payload.exl3.codes_batch_stride_bytes;
    args.routed_down_suh_stride = rdw.payload.exl3.suh_batch_stride_bytes;
    args.routed_down_svh_stride = rdw.payload.exl3.svh_batch_stride_bytes;
    args.shared_gate_trellis = static_cast<const uint32_t*>(sgw.payload.exl3.codes);
    args.shared_gate_suh = static_cast<const uint16_t*>(sgw.payload.exl3.suh);
    args.shared_gate_svh = static_cast<const uint16_t*>(sgw.payload.exl3.svh);
    args.shared_up_trellis = static_cast<const uint32_t*>(suw.payload.exl3.codes);
    args.shared_up_suh = static_cast<const uint16_t*>(suw.payload.exl3.suh);
    args.shared_up_svh = static_cast<const uint16_t*>(suw.payload.exl3.svh);
    args.shared_down_trellis = static_cast<const uint32_t*>(sdw.payload.exl3.codes);
    args.shared_down_suh = static_cast<const uint16_t*>(sdw.payload.exl3.suh);
    args.shared_down_svh = static_cast<const uint16_t*>(sdw.payload.exl3.svh);
    args.gate_rows = static_cast<::shelf::bf16_t*>(v_rg.ptr);
    args.up_rows = static_cast<::shelf::bf16_t*>(v_ru.ptr);
    args.expert_out = static_cast<::shelf::bf16_t*>(v_rd.ptr);
    args.shared_gate_out = static_cast<::shelf::bf16_t*>(v_sg.ptr);
    args.shared_up_out = static_cast<::shelf::bf16_t*>(v_su.ptr);
    args.shared_out = static_cast<::shelf::bf16_t*>(v_sd.ptr);
    args.gate_row_stride = v_rg.row_stride;
    args.up_row_stride = v_ru.row_stride;
    args.expert_out_stride = v_rd.row_stride;
    args.sel_expert = plan.arrays.sel_expert;
    args.sel_weight = plan.arrays.sel_weight;
    args.tile_counts = plan.arrays.tile_counts;
    args.expert_row_begin = plan.arrays.expert_row_begin;
    args.tile_base = plan.arrays.tile_base;
    args.expert_group_begin = plan.arrays.expert_group_begin;
    args.group_expert = plan.arrays.group_expert;
    args.group_rows = plan.arrays.group_rows;
    args.group_count = plan.arrays.group_count;
    args.row_token = plan.arrays.row_token;
    args.slot_row_of = plan.arrays.slot_row_of;
    args.hit_slot = plan.arrays.hit_slot;
    args.hit_rows = plan.arrays.hit_rows;
    args.hit_base = plan.arrays.hit_base;
    args.hit_count = plan.arrays.hit_count;
    args.hit_expert_group_begin = plan.arrays.hit_expert_group_begin;
    args.miss_count = plan.arrays.miss_count;
    args.group_capacity = plan.group_capacity;
    args.shared_logit_bf16 = v_slogit.dtype == ValueDType::BF16 ? 1u : 0u;
    args.shared_gate_up_splits = shared_gu_splits;
    args.error_word = ctx.error_word;
    args.ctrl = static_cast<::shelf::kernel::MoePersistentCtrl*>(ctx.moe_persistent_ctrl);

    bool launched = false;
    const hipError_t herr = ::shelf::kernel::try_launch_moe_b1_persistent_m1(args, stream, launched);
    if (herr != hipSuccess)
        return Status::hip_error("moe b1 persistent m1 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    if (!launched) return kNone;
    record_physical_launch(1u);
    for (uint32_t k = 0u; k < 16u; ++k) record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 16u};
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
