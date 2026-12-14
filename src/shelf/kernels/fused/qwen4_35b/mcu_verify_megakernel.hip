#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include <hip/hip_fp8.h>
#include "detail/common_device.h"
#include "detail/mcu_exl3_dotm.h"
#include "detail/mcu_qsa_batch.h"

namespace shelf::kernel {
namespace {

using McuShort2 = short __attribute__((ext_vector_type(2)));
using McuU32x4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 mcu_load_nt_u4(ConstGlobalPtr<uint8_t> p) {
    const McuU32x4 v = __builtin_nontemporal_load(reinterpret_cast<ConstGlobalPtr<McuU32x4>>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void mcu_store_normed_i8_4(
    const float (&y)[4],
    uint8_t* out_i8,
    float* out_sc,
    uint32_t base_col,
    uint32_t lane) {
    float pk = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    pk = fmaxf(pk, __shfl_xor(pk, 4, 32));
    pk = fmaxf(pk, __shfl_xor(pk, 2, 32));
    pk = fmaxf(pk, __shfl_xor(pk, 1, 32));
    const float sc = pk * (1.0f / 127.0f);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    const int32_t q0 = static_cast<int32_t>(fminf(fmaxf(rintf(y[0] * inv), -127.0f), 127.0f));
    const int32_t q1 = static_cast<int32_t>(fminf(fmaxf(rintf(y[1] * inv), -127.0f), 127.0f));
    const int32_t q2 = static_cast<int32_t>(fminf(fmaxf(rintf(y[2] * inv), -127.0f), 127.0f));
    const int32_t q3 = static_cast<int32_t>(fminf(fmaxf(rintf(y[3] * inv), -127.0f), 127.0f));
    const uint32_t packed =
        (static_cast<uint32_t>(q0) & 0xFFu) |
        ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
        ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
        ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
    *reinterpret_cast<uint32_t*>(out_i8 + base_col) = packed;
    if ((lane & 7u) == 0u) out_sc[base_col >> 5u] = sc;
}

template <typename SharedT>
__device__ __forceinline__ void mcu_rmsnorm_2048_from_regs_i8(
    const float (&xv0)[4],
    const float (&xv1)[4],
    const short4_t& wv0,
    const short4_t& wv1,
    bf16_t* normed,
    uint8_t* out_i8,
    float* out_sc,
    bool emit_i8,
    uint32_t b0,
    uint32_t b1,
    float eps,
    SharedT& s,
    uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const float sum0 = xv0[0] * xv0[0] + xv0[2] * xv0[2] + xv1[0] * xv1[0] + xv1[2] * xv1[2];
    const float sum1 = xv0[1] * xv0[1] + xv0[3] * xv0[3] + xv1[1] * xv1[1] + xv1[3] * xv1[3];
    float wave_sum = sum0 + sum1;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
    if (lane == 0u) s.red[wave] = wave_sum;
    lds_barrier();
    if (wave == 0u) {
        float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
        if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(kH) + eps);
    }
    lds_barrier();
    const float inv = s.red[0];
    short4_t ov0, ov1;
    float y0[4], y1[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const bf16_t a0 = to_bf16((xv0[j] * inv) * (1.0f + bf16_short(wv0[j])));
        const bf16_t a1 = to_bf16((xv1[j] * inv) * (1.0f + bf16_short(wv1[j])));
        ov0[j] = static_cast<short>(a0.data);
        ov1[j] = static_cast<short>(a1.data);
        y0[j] = bf16_ptr(&a0);
        y1[j] = bf16_ptr(&a1);
    }
    *reinterpret_cast<short4_t*>(normed + b0) = ov0;
    *reinterpret_cast<short4_t*>(normed + b1) = ov1;
    if (emit_i8) {
        mcu_store_normed_i8_4(y0, out_i8, out_sc, b0, lane);
        mcu_store_normed_i8_4(y1, out_i8, out_sc, b1, lane);
    }
}

__device__ __forceinline__ float mcu_fdot2_bf16(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(
        __builtin_bit_cast(McuShort2, a), __builtin_bit_cast(McuShort2, b), acc, false);
}

__device__ __forceinline__ uint32_t i8x2_to_bf16x2(uint32_t w, uint32_t shift) {
    const float f0 = static_cast<float>(static_cast<int8_t>((w >> shift) & 0xFFu));
    const float f1 = static_cast<float>(static_cast<int8_t>((w >> (shift + 8u)) & 0xFFu));
    return (__float_as_uint(f0) >> 16u) | (__float_as_uint(f1) & 0xFFFF0000u);
}

__device__ __forceinline__ void rotate_out_128_bf16_m(
    const float* yprime_m,
    uint32_t yprime_m_stride,
    const uint16_t* svh128,
    bf16_t* out_m,
    uint32_t out_m_stride,
    uint32_t m_count,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    for (uint32_t w = warp; w < m_count; w += 8u) {
        const float* yp = yprime_m + static_cast<size_t>(w) * yprime_m_stride;
        float v0 = yp[lane * 4u + 0u];
        float v1 = yp[lane * 4u + 1u];
        float v2 = yp[lane * 4u + 2u];
        float v3 = yp[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        bf16_t* dst = out_m + static_cast<size_t>(w) * out_m_stride;
        dst[lane * 4u + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 0u]));
        dst[lane * 4u + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 1u]));
        dst[lane * 4u + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 2u]));
        dst[lane * 4u + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 3u]));
    }
    lds_barrier();
}

__device__ __forceinline__ void rotate_out_128_bf16_scatter(
    const float* yprime_m,
    uint32_t yprime_m_stride,
    const uint16_t* svh128,
    bf16_t* out_base,
    uint32_t nb_col_off,
    uint32_t m_base,
    uint32_t m_count,
    const Qwen4VerifySharedMem& s,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    for (uint32_t w = warp; w < m_count; w += 8u) {
        const float* yp = yprime_m + static_cast<size_t>(w) * yprime_m_stride;
        float v0 = yp[lane * 4u + 0u];
        float v1 = yp[lane * 4u + 1u];
        float v2 = yp[lane * 4u + 2u];
        float v3 = yp[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        bf16_t* dst = out_base + s.u.exl3.out_off_lds[m_base + w] + nb_col_off;
        dst[lane * 4u + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 0u]));
        dst[lane * 4u + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 1u]));
        dst[lane * 4u + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 2u]));
        dst[lane * 4u + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 3u]));
    }
    lds_barrier();
}

__device__ __forceinline__ void rmsnorm_strided_groups_m(
    const bf16_t* input_base,
    uint32_t m_in_stride,
    const bf16_t* weight,
    bf16_t* output_base,
    uint32_t m_out_stride,
    uint32_t m_count,
    uint32_t num_groups,
    uint32_t group_size,
    float eps,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint8_t* out_i8 = nullptr,
    float* out_sc = nullptr) {
    const uint32_t total = m_count * num_groups;
    for (uint32_t idx = cta; idx < total; idx += kGrid) {
        const uint32_t m = idx / num_groups;
        const uint32_t g = idx % num_groups;
        const bf16_t* xi = input_base + static_cast<size_t>(m) * m_in_stride + g * group_size;
        const bf16_t* wi = weight + g * group_size;
        bf16_t* oi = output_base + static_cast<size_t>(m) * m_out_stride + g * group_size;
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5u;
        if (group_size == kThreads * 8u) {
            const uint32_t b0 = tid * 4u;
            const uint32_t b1 = b0 + kThreads * 4u;
            const short4_t xv0_raw = *reinterpret_cast<const short4_t*>(xi + b0);
            const short4_t xv1_raw = *reinterpret_cast<const short4_t*>(xi + b1);
            const short4_t wv0_raw = *reinterpret_cast<const short4_t*>(wi + b0);
            const short4_t wv1_raw = *reinterpret_cast<const short4_t*>(wi + b1);
            float xv0[4], xv1[4];
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                xv0[j] = bf16_short(xv0_raw[j]);
                xv1[j] = bf16_short(xv1_raw[j]);
            }
            sum0 += xv0[0] * xv0[0] + xv0[2] * xv0[2] + xv1[0] * xv1[0] + xv1[2] * xv1[2];
            sum1 += xv0[1] * xv0[1] + xv0[3] * xv0[3] + xv1[1] * xv1[1] + xv1[3] * xv1[3];
            float wave_sum = sum0 + sum1;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
            if (lane == 0u) s.red[wave] = wave_sum;
            lds_barrier();
            if (wave == 0u) {
                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(group_size) + eps);
            }
            lds_barrier();
            const float inv = s.red[0];
            short4_t ov0, ov1;
            float y0[4], y1[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const bf16_t a0 = to_bf16((xv0[j] * inv) * (1.0f + bf16_short(wv0_raw[j])));
                const bf16_t a1 = to_bf16((xv1[j] * inv) * (1.0f + bf16_short(wv1_raw[j])));
                ov0[j] = static_cast<short>(a0.data);
                ov1[j] = static_cast<short>(a1.data);
                y0[j] = bf16_ptr(&a0);
                y1[j] = bf16_ptr(&a1);
            }
            *reinterpret_cast<short4_t*>(oi + b0) = ov0;
            *reinterpret_cast<short4_t*>(oi + b1) = ov1;
            if (out_i8 != nullptr && m < 4u) {
                const uint32_t base = m * kW + g * kH;
                mcu_store_normed_i8_4(y0, out_i8 + base, out_sc + (base >> 5u), b0, lane);
                mcu_store_normed_i8_4(y1, out_i8 + base, out_sc + (base >> 5u), b1, lane);
            }
        }
        lds_barrier();
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void hc_inject_partials_m(
    const runtime::WeightSlot& inject_w,
    const bf16_t* normed_m,
    float* q_scales,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (m_count <= 4u) {
        if (cta < 64u) {
            const uint32_t row = cta >> 4u;
            const uint32_t kblk = cta & 15u;
            const uint32_t c = kblk * 512u + tid * 2u;
            const bf16_t* wrow = static_cast<const bf16_t*>(inject_w.payload.bf16.data) + static_cast<uint64_t>(row) * kW;
            const uint32_t w2 = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(wrow + c));
            float a0 = mcu_fdot2_bf16(w2, *reinterpret_cast<const uint32_t*>(normed_m + c), 0.0f);
            float a1 = (m_count > 1u) ? mcu_fdot2_bf16(w2, *reinterpret_cast<const uint32_t*>(normed_m + kW + c), 0.0f) : 0.0f;
            float a2 = (m_count > 2u) ? mcu_fdot2_bf16(w2, *reinterpret_cast<const uint32_t*>(normed_m + 2u * kW + c), 0.0f) : 0.0f;
            float a3 = (m_count > 3u) ? mcu_fdot2_bf16(w2, *reinterpret_cast<const uint32_t*>(normed_m + 3u * kW + c), 0.0f) : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                a0 += __shfl_down(a0, off, 32);
                if (m_count > 1u) a1 += __shfl_down(a1, off, 32);
                if (m_count > 2u) a2 += __shfl_down(a2, off, 32);
                if (m_count > 3u) a3 += __shfl_down(a3, off, 32);
            }
            if (lane == 0u) {
                s.red[warp] = a0;
                if (m_count > 1u) s.red[8u + warp] = a1;
                if (m_count > 2u) s.red[16u + warp] = a2;
                if (m_count > 3u) s.red[24u + warp] = a3;
            }
            lds_barrier();
            if (warp < m_count) {
                float bsum = (lane < 8u) ? s.red[warp * 8u + lane] : 0.0f;
#pragma unroll
                for (uint32_t off = 4u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                if (lane == 0u) q_scales[kQwen4_35bVerifyInjectScaleOff + warp * 64u + cta] = bsum;
            }
            lds_barrier();
        }
        return;
    }
    const uint32_t total = m_count * 64u;
    for (uint32_t idx = cta; idx < total; idx += kGrid) {
        const uint32_t m = idx >> 6u;
        const uint32_t u = idx & 63u;
        const uint32_t row = u >> 4u;
        const uint32_t kblk = u & 15u;
        const uint32_t c = kblk * 512u + tid * 2u;
        const bf16_t* wrow = static_cast<const bf16_t*>(inject_w.payload.bf16.data) + static_cast<uint64_t>(row) * kW;
        const bf16_t* nm = normed_m + m * kW;
        const uint32_t w2 = *reinterpret_cast<const uint32_t*>(wrow + c);
        const uint32_t x2 = *reinterpret_cast<const uint32_t*>(nm + c);
        float acc = mcu_fdot2_bf16(w2, x2, 0.0f);
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        lds_barrier();
        if (warp == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) q_scales[kQwen4_35bVerifyInjectScaleOff + m * 64u + u] = bsum;
        }
        lds_barrier();
    }
}

__device__ __forceinline__ void hc_inject_finish_warp_m(
    const float* q_scales,
    bf16_t* inject_out,
    uint32_t m,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (warp < kHc && lane < 16u) {
        float acc = q_scales[kQwen4_35bVerifyInjectScaleOff + m * 64u + warp * 16u + lane];
#pragma unroll
        for (uint32_t off = 8u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) {
            const float inj_bf = __bfloat162float(__float2bfloat16(acc)) * (1.0f / static_cast<float>(kHc));
            inject_out[m * 256u + warp] = to_bf16(2.0f / (1.0f + __expf(-inj_bf)));
        }
    }
}

__device__ __forceinline__ void hc_inject_finish_and_silu_m(
    bool with_inject,
    bool already_silu,
    const runtime::WeightSlot& hc_up_w,
    bf16_t* hc_low_m,
    bf16_t* inject_out_m,
    uint32_t* q_codes_u32,
    float* q_scales,
    uint32_t m_count,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    if (cta < m_count) {
        const uint32_t m = cta;
        bf16_t* hcl = hc_low_m + m * 256u;
        if (!already_silu) {
            const float v = bf16_ptr(hcl + tid) * (1.0f / static_cast<float>(kHc));
            hcl[tid] = to_bf16(v / (1.0f + __expf(-v)));
            __syncthreads();
        }
        if (!is_hc_fast_enc(hc_up_w.format)) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            if (warp < 2u) {
                const uint16_t* suh = static_cast<const uint16_t*>(hc_up_w.payload.exl3.suh);
                const uint32_t slot = m * 2u + warp;
                quantize_128_chunk_suh(hcl, nullptr, suh, warp, lane, true,
                                       q_codes_u32 + slot * 32u, q_scales + slot);
            }
        }
    }
    if (with_inject && cta >= m_count && cta < m_count * 2u) {
        hc_inject_finish_warp_m(q_scales, inject_out_m, cta - m_count, tid);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void hc_mix_reduce_m(
    bool finish_inject,
    const float* q_scales,
    bf16_t* inject_out_m,
    const bf16_t* hc_up_m,
    const bf16_t* normed_m,
    bf16_t* mixed_out_m,
    uint32_t m_count,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t mix_tasks = m_count * 8u;
    const uint32_t total_tasks = mix_tasks + (finish_inject ? m_count : 0u);
    for (uint32_t idx = cta; idx < total_tasks; idx += kGrid) {
        if (idx < mix_tasks) {
            const uint32_t m = idx >> 3u;
            const uint32_t i = (idx & 7u) * kThreads + tid;
            if (i < kH) {
                const bf16_t* up = hc_up_m + m * kW;
                const bf16_t* nm = normed_m + m * kW;
                float acc = 0.0f;
#pragma unroll
                for (uint32_t h = 0u; h < kHc; ++h) {
                    const uint32_t off = h * kH + i;
                    const float g = 1.0f / (1.0f + __expf(-bf16_ptr(up + off)));
                    acc += g * bf16_ptr(nm + off);
                }
                mixed_out_m[m * kH + i] = to_bf16(acc / static_cast<float>(kHc));
            }
        } else {
            hc_inject_finish_warp_m(q_scales, inject_out_m, idx - mix_tasks, tid);
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void run_ple_tail_verify(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    bf16_t* hyper_cur,
    bf16_t* hyper_nxt,
    uint32_t m_count,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    uint8_t* ple_base = args.scratch + kQwen4_35bVerifyOffUnion;
    auto ple_m = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(ple_base + m * kQwen4_35bVerifyPleTokStride + off);
    };
    const bf16_t* nk_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_key].device_ptr);
    const bf16_t* nq_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_query].device_ptr);

    rmsnorm_strided_groups_m(
        ple_m(0u, kQwen4_35bVerifyPleOffKey), kQwen4_35bVerifyPleTokStride / 2u, nk_w,
        ple_m(0u, kQwen4_35bVerifyPleOffKeyNorm), kQwen4_35bVerifyPleTokStride / 2u,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);
    rmsnorm_strided_groups_m(
        hyper_cur, kW, nq_w,
        ple_m(0u, kQwen4_35bVerifyPleOffQueryNorm), kQwen4_35bVerifyPleTokStride / 2u,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);

    for (uint32_t idx = cta; idx < m_count * kHc; idx += kGrid) {
        const uint32_t m = idx >> 2u;
        const uint32_t h = idx & 3u;
        const bf16_t* kp = ple_m(m, kQwen4_35bVerifyPleOffKeyNorm) + h * kH;
        const bf16_t* qp = ple_m(m, kQwen4_35bVerifyPleOffQueryNorm) + h * kH;
        float acc = 0.0f;
        for (uint32_t i = tid; i < kH; i += kThreads) acc += bf16_ptr(kp + i) * bf16_ptr(qp + i);
        const float dot = block_reduce_sum_256(acc, s, tid);
        if (tid == 0u) {
            const float dot_bf = __bfloat162float(__float2bfloat16(dot));
            const float scaled = __bfloat162float(__float2bfloat16(dot_bf * (1.0f / sqrtf(2048.0f))));
            const float mag = fabsf(scaled);
            const float root = sqrtf(mag > 1.0e-6f ? mag : 1.0e-6f);
            const float sign = scaled < 0.0f ? -1.0f : (scaled > 0.0f ? 1.0f : 0.0f);
            ple_m(m, kQwen4_35bVerifyPleOffDotGate)[h] = to_bf16(sign * root);
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    for (uint32_t idx = cta; idx < m_count * 8u; idx += kGrid) {
        const uint32_t m = idx >> 3u;
        const uint32_t i = (idx & 7u) * kThreads + tid;
        const bf16_t* ple_val = ple_m(m, kQwen4_35bVerifyPleOffVal);
        const bf16_t* ple_dot = ple_m(m, kQwen4_35bVerifyPleOffDotGate);
        bf16_t* ple_bcast = ple_m(m, kQwen4_35bVerifyPleOffBcast);
        const float v = bf16_ptr(ple_val + i);
#pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            const float sig = 1.0f / (1.0f + expf(-bf16_ptr(ple_dot + h)));
            ple_bcast[h * kH + i] = to_bf16(v * sig);
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    const bf16_t* nc_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_conv].device_ptr);
    rmsnorm_strided_groups_m(
        ple_m(0u, kQwen4_35bVerifyPleOffBcast), kQwen4_35bVerifyPleTokStride / 2u, nc_w,
        ple_m(0u, kQwen4_35bVerifyPleOffConvNorm), kQwen4_35bVerifyPleTokStride / 2u,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);

    const uint32_t run_count = args.verify_ctrl->run_count;
    for (uint32_t tc = cta; tc < run_count * 32u; tc += kGrid) {
        const uint32_t r_idx = tc >> 5u;
        const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
        if (run_slot >= args.ple_conv_max_sequences || args.ple_conv_state_base == nullptr) continue;
        const uint32_t ch = (tc & 31u) * kThreads + tid;
        bf16_t* state = args.ple_conv_state_base +
            static_cast<uint64_t>(run_slot) * args.ple_conv_slot_stride +
            static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_layer_stride;
        float hist[kQwen4_35bPleConvHist];
#pragma unroll
        for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
            hist[i] = bf16_ptr(state + static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch);
        const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_ple_conv].device_ptr) +
                           static_cast<uint64_t>(ch) * 4u;
        const float w0 = bf16_ptr(cw + 0u);
        const float w1 = bf16_ptr(cw + 1u);
        const float w2 = bf16_ptr(cw + 2u);
        const float w3 = bf16_ptr(cw + 3u);
        const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
        const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
        for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
            const uint32_t m = m_beg + k_i;
            if (args.ple_conv_history_store != nullptr && m < args.ple_conv_history_rows) {
                bf16_t* hp = args.ple_conv_history_store +
                    static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_history_state_stride +
                    static_cast<uint64_t>(m) * args.ple_conv_history_stride * kQwen4_35bPleConvHist;
#pragma unroll
                for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i) {
                    hp[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i]);
                }
            }
            const float x = bf16_ptr(ple_m(m, kQwen4_35bVerifyPleOffConvNorm) + ch);
            const float y = w0 * hist[0] + w1 * hist[3] + w2 * hist[6] + w3 * x;
            ple_m(m, kQwen4_35bVerifyPleOffShortConv)[ch] = to_bf16(y / (1.0f + expf(-y)));
#pragma unroll
            for (uint32_t i = 0u; i + 1u < kQwen4_35bPleConvHist; ++i) hist[i] = hist[i + 1u];
            hist[kQwen4_35bPleConvHist - 1u] = x;
        }
#pragma unroll
        for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
            state[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i]);
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    for (uint32_t mc = cta; mc < m_count * 32u; mc += kGrid) {
        const uint32_t m = mc >> 5u;
        const uint32_t ch = (mc & 31u) * kThreads + tid;
        const float out_val = __bfloat162float(__float2bfloat16(
            bf16_ptr(ple_m(m, kQwen4_35bVerifyPleOffBcast) + ch) +
            bf16_ptr(ple_m(m, kQwen4_35bVerifyPleOffShortConv) + ch)));
        hyper_nxt[m * kW + ch] = to_bf16(bf16_ptr(hyper_cur + m * kW + ch) + out_val);
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

template <uint32_t kTpSize = 1u>
__device__ __forceinline__ void run_gdn_conv_verify(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    uint32_t m_count,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    uint8_t* gdn_base = args.scratch + kQwen4_35bVerifyOffUnion;
    constexpr bool is_tp2 = (kTpSize == 2u);
    constexpr uint32_t gdn_val_heads = is_tp2 ? 16u : kQwen4_35bGdnValHeads;
    constexpr uint32_t gdn_key_feat = (is_tp2 ? 8u : kQwen4_35bGdnKeyHeads) * 128u;
    constexpr uint32_t qk_ctas = (2u * gdn_key_feat) >> 8u;
    constexpr uint32_t k_cta_start = qk_ctas >> 1u;
    constexpr uint32_t conv_ctas = (2u * gdn_key_feat + gdn_val_heads * 128u) >> 8u;
    auto gdn_bf16 = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(gdn_base + m * kQwen4_35bVerifyGdnTokStride + off);
    };
    auto gdn_f32 = [&](uint32_t m, size_t off) -> float* {
        return reinterpret_cast<float*>(gdn_base + m * kQwen4_35bVerifyGdnTokStride + off);
    };

    const uint32_t run_count = args.verify_ctrl->run_count;
    const uint32_t conv_tasks = run_count * conv_ctas;
    const uint32_t z_tasks =
        (kGrid >= 128u &&
         args.weights[ld.w_attn1].format != kEncBf16 &&
         args.weights[ld.w_attn1].rows == kQwen4_35bGdnValFeat)
            ? 32u
            : 0u;
    for (uint32_t tc = cta; tc < conv_tasks + z_tasks; tc += kGrid) {
        if (tc < conv_tasks) {
            const uint32_t r_idx = tc >> (is_tp2 ? 4u : 5u);
            const uint32_t sub_cta = tc & (conv_ctas - 1u);
            const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
            if (run_slot >= args.gdn_state.max_sequences) continue;
            const uint32_t ch = sub_cta * kThreads + tid;
            bf16_t* cstate = args.gdn_state.conv_base +
                static_cast<uint64_t>(run_slot) * args.gdn_state.conv_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
            float s0 = bf16_ptr(cstate + ch);
            float s1 = bf16_ptr(cstate + args.gdn_state.conv_history_stride + ch);
            float s2 = bf16_ptr(cstate + 2ull * args.gdn_state.conv_history_stride + ch);
            const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_attn0].device_ptr) +
                               static_cast<uint64_t>(ch) * 4u;
            const float w0 = bf16_ptr(cw + 0u);
            const float w1 = bf16_ptr(cw + 1u);
            const float w2 = bf16_ptr(cw + 2u);
            const float w3 = bf16_ptr(cw + 3u);
            const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
            const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
            for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
                const uint32_t m = m_beg + k_i;
                const bf16_t x_b = gdn_bf16(m, kQwen4_35bVerifyGdnOffQkv)[ch];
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
                if (sub_cta >= qk_ctas) {
                    gdn_bf16(m, kQwen4_35bVerifyGdnOffAct)[ch] = act_bf;
                } else {
                    const bool is_k = (sub_cta >= k_cta_start);
                    const uint32_t half = tid >> 7u;
                    const uint32_t head = (sub_cta & (k_cta_start - 1u)) * 2u + half;
                    const uint32_t d = tid & 127u;
                    const uint32_t warp = tid >> 5u;
                    const uint32_t lane = tid & 31u;
                    const float xf = bf16_ptr(&act_bf);
                    float ss = xf * xf;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
                    if (lane == 0u) s.red[warp] = ss;
                    lds_barrier();
                    const uint32_t hbase = half * 4u;
                    const float hss =
                        s.red[hbase] + s.red[hbase + 1u] + s.red[hbase + 2u] + s.red[hbase + 3u];
                    const float inv = rsqrtf(hss + 1e-6f);
                    const float post = is_k ? 1.0f : kInvSqrt128;
                    float* dst = gdn_f32(m, is_k ? kQwen4_35bVerifyGdnOffNk : kQwen4_35bVerifyGdnOffNq) +
                                 head * kQwen4_35bGdnHeadDim;
                    dst[d] = (xf * inv) * post;
                    lds_barrier();
                }
            }
            cstate[ch] = to_bf16(s0);
            cstate[args.gdn_state.conv_history_stride + ch] = to_bf16(s1);
            cstate[2ull * args.gdn_state.conv_history_stride + ch] = to_bf16(s2);
        } else {
            const uint32_t nb = tc - conv_tasks;
            const float* yprime_split = reinterpret_cast<const float*>(args.scratch + kQwen4_35bVerifyOffYprime);
            const uint16_t* svh = static_cast<const uint16_t*>(args.weights[ld.w_attn1].payload.exl3.svh);
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            for (uint32_t m0 = 0u; m0 < m_count; m0 += kQwen4_35bVerifyTileM) {
                const uint32_t tile_m = (m_count - m0) > kQwen4_35bVerifyTileM
                    ? kQwen4_35bVerifyTileM : (m_count - m0);
                for (uint32_t w = warp; w < tile_m; w += 8u) {
                    const float* yp0 = yprime_split + (m0 + w) * 8192u + nb * 128u;
                    const float* yp1 = yprime_split + (m0 + w) * 8192u + (32u + nb) * 128u;
                    float* acc = s.u.exl3.accum + w * 128u;
                    for (uint32_t i = lane; i < 128u; i += 32u) acc[i] = yp0[i] + yp1[i];
                }
                lds_barrier();
                rotate_out_128_bf16_m(
                    s.u.exl3.accum, 128u, svh + nb * 128u,
                    gdn_bf16(m0, kQwen4_35bVerifyGdnOffZ) + nb * 128u,
                    kQwen4_35bVerifyGdnTokStride / 2u, tile_m, tid);

            }
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

}

template <uint32_t kTpSize = 1u>
__device__ __forceinline__ void run_gdn_rec_verify(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    uint32_t m_count,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    (void)m_count;
    uint8_t* gdn_base = args.scratch + kQwen4_35bVerifyOffUnion;
    constexpr bool is_tp2 = (kTpSize == 2u);
    constexpr uint32_t gdn_val_heads = is_tp2 ? 16u : kQwen4_35bGdnValHeads;
    constexpr uint32_t gdn_key_feat = (is_tp2 ? 8u : kQwen4_35bGdnKeyHeads) * 128u;
    auto gdn_bf16 = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(gdn_base + m * kQwen4_35bVerifyGdnTokStride + off);
    };
    auto gdn_f32 = [&](uint32_t m, size_t off) -> float* {
        return reinterpret_cast<float*>(gdn_base + m * kQwen4_35bVerifyGdnTokStride + off);
    };
    const uint32_t run_count = args.verify_ctrl->run_count;
    const uint32_t gdn_rec_ctas = gdn_val_heads * 4u;
    for (uint32_t gr = cta; gr < run_count * gdn_rec_ctas; gr += kGrid) {
        const uint32_t r_idx = gr >> (is_tp2 ? 6u : 7u);
        const uint32_t g_cta = gr & (gdn_rec_ctas - 1u);
        const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
        if (run_slot >= args.gdn_state.max_sequences) continue;
        constexpr uint32_t kVTile = 32u;
        constexpr uint32_t kV4 = kVTile / 4u;
        constexpr uint32_t kWk = 128u;
        constexpr uint32_t kWarps = 8u;
        constexpr uint32_t kRowsPerWave = kWk / kWarps;
        constexpr uint32_t kKStride = 32u / kV4;
        constexpr uint32_t kReps = kRowsPerWave / kKStride;

        const uint32_t v_head = g_cta >> 2u;
        const uint32_t vg = g_cta & 3u;
        const uint32_t v0 = vg * kVTile;
        const uint32_t qk_head = v_head >> 1u;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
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
        const uint32_t defer_raw = uniform_u32(args.gdn_defer_state_store);
        const uint32_t defer_mode = defer_raw & 1u;
        const uint32_t cur_bank = (defer_raw >> 4u) & 1u;
        const uint32_t prev_committed = (defer_raw >> 8u) & 0xFu;
        const uint32_t cur_row_base = cur_bank * 4u;
        if (prev_committed > 0u &&
            args.gdn_compact_delta != nullptr &&
            args.gdn_compact_k != nullptr &&
            args.gdn_compact_a != nullptr) {
            const uint32_t prev_row_base = (1u - cur_bank) * 4u;
            const uint64_t d_layer_off =
                static_cast<uint64_t>(ld.state_index) * args.gdn_compact_delta_layer_stride;
            const uint64_t k_layer_off =
                static_cast<uint64_t>(ld.state_index) * args.gdn_compact_k_layer_stride;
            const uint64_t a_layer_off =
                static_cast<uint64_t>(ld.state_index) * args.gdn_compact_a_layer_stride;
            for (uint32_t pm = 0u; pm < prev_committed; ++pm) {
                const uint64_t row_idx = static_cast<uint64_t>(prev_row_base + pm);
                const float4 pdelta = *reinterpret_cast<const float4*>(
                    args.gdn_compact_delta + d_layer_off +
                    row_idx * (gdn_val_heads * 128u) +
                    static_cast<uint64_t>(v_head) * 128u + v0 + lane_v4 * 4u);
                const float pa = args.gdn_compact_a[
                    a_layer_off + row_idx * gdn_val_heads + v_head];
                const float* pk_row = args.gdn_compact_k + k_layer_off +
                    row_idx * (gdn_val_heads * 128u) +
                    static_cast<uint64_t>(v_head) * 128u;
#pragma unroll
                for (uint32_t r = 0u; r < kReps; ++r) {
                    const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                    const float pkr = pk_row[kk];
                    s_reg[r].x = __fmaf_rn(s_reg[r].x, pa, pkr * pdelta.x);
                    s_reg[r].y = __fmaf_rn(s_reg[r].y, pa, pkr * pdelta.y);
                    s_reg[r].z = __fmaf_rn(s_reg[r].z, pa, pkr * pdelta.z);
                    s_reg[r].w = __fmaf_rn(s_reg[r].w, pa, pkr * pdelta.w);
                }
            }
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                    state_head_g + static_cast<size_t>(kk) * 128u), s_reg[r]);
            }
        }

        const float dt_b = bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn1].device_ptr) + v_head);
        const float neg_exp_a = -__expf(
            bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr) + v_head));

        const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
        const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
        for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
            const uint32_t m = m_beg + k_i;
            const bf16_t* b_buf = gdn_bf16(m, kQwen4_35bVerifyGdnOffAB);
            const bf16_t* a_buf = b_buf + gdn_val_heads;
            if (tid == 0u) {
                const float bv = bf16_ptr(b_buf + v_head);
                const float av = bf16_ptr(a_buf + v_head);
                s.u.gdn.beta = 1.0f / (1.0f + __expf(-bv));
                s.u.gdn.d_t = __expf(neg_exp_a * __logf(1.0f + __expf(av + dt_b)));
            }
            const float* __restrict__ k_row = gdn_f32(m, kQwen4_35bVerifyGdnOffNk) + qk_head * kWk;
            const float* __restrict__ q_row = gdn_f32(m, kQwen4_35bVerifyGdnOffNq) + qk_head * kWk;
            float kq_local = 0.0f;
            float kl = 0.0f, ql = 0.0f;
            if (lane < kRowsPerWave) {
                kl = k_row[k_wave_base + lane];
                ql = q_row[k_wave_base + lane];
                kq_local = kl * ql;
            }
#pragma unroll
            for (uint32_t off = 8u; off >= 1u; off >>= 1u)
                kq_local += __shfl_xor(kq_local, off);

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
            const bf16_t* vp = gdn_bf16(m, kQwen4_35bVerifyGdnOffAct) +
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
                    gdn_f32(m, kQwen4_35bVerifyGdnOffRec) + v_head * 128u + v0 + lane_v4 * 4u) = out4;
                if (args.gdn_compact_delta != nullptr) {
                    const uint64_t off =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_delta_layer_stride +
                        static_cast<uint64_t>(cur_row_base + m) * (gdn_val_heads * 128u) +
                        static_cast<uint64_t>(v_head) * 128u + v0 + lane_v4 * 4u;
                    *reinterpret_cast<float4*>(args.gdn_compact_delta + off) = delta;
                }
            }
            if (vg == 0u) {
                if (tid == 0u && args.gdn_compact_a != nullptr) {
                    const uint64_t aoff =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_a_layer_stride +
                        static_cast<uint64_t>(cur_row_base + m) * gdn_val_heads + v_head;
                    args.gdn_compact_a[aoff] = d_t;
                }
                if (tid < 128u && args.gdn_compact_k != nullptr) {
                    const uint64_t koff =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_k_layer_stride +
                        static_cast<uint64_t>(cur_row_base + m) * (gdn_val_heads * 128u) +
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
            }
            lds_barrier();
        }
        if (defer_mode == 0u) {
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                    state_head_g + static_cast<size_t>(kk) * 128u), s_reg[r]);
            }
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

}

template <uint32_t kTpSize = 1u>
__device__ __forceinline__ void run_gdn_gate_verify(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    uint32_t m_count,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    (void)s;
    uint8_t* gdn_base = args.scratch + kQwen4_35bVerifyOffUnion;
    constexpr bool is_tp2 = (kTpSize == 2u);
    constexpr uint32_t gdn_val_heads = is_tp2 ? 16u : kQwen4_35bGdnValHeads;
    constexpr uint32_t gdn_key_feat = (is_tp2 ? 8u : kQwen4_35bGdnKeyHeads) * 128u;
    auto gdn_bf16 = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(gdn_base + m * kQwen4_35bVerifyGdnTokStride + off);
    };
    auto gdn_f32 = [&](uint32_t m, size_t off) -> float* {
        return reinterpret_cast<float*>(gdn_base + m * kQwen4_35bVerifyGdnTokStride + off);
    };
    const uint32_t run_count = args.verify_ctrl->run_count;
    const uint32_t total_g = m_count * gdn_val_heads;
    const uint32_t warp_g = tid >> 5u;
    const uint32_t lane_g = tid & 31u;
    for (uint32_t g_cta = cta * 8u + warp_g; g_cta < total_g; g_cta += kGrid * 8u) {
        const uint32_t m = g_cta >> (is_tp2 ? 4u : 5u);
        const uint32_t v_head = g_cta & (gdn_val_heads - 1u);
        const float* rv = gdn_f32(m, kQwen4_35bVerifyGdnOffRec) + v_head * 128u;
        const bf16_t* zv = gdn_bf16(m, kQwen4_35bVerifyGdnOffZ) + v_head * 128u;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
        bf16_t* dst = gdn_bf16(m, kQwen4_35bVerifyGdnOffGated) + v_head * 128u;
        float x0 = rv[lane_g * 4u + 0u], x1 = rv[lane_g * 4u + 1u];
        float x2 = rv[lane_g * 4u + 2u], x3 = rv[lane_g * 4u + 3u];
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
        const float inv = rsqrtf(ss / 128.0f + args.eps);
        auto apply = [&](uint32_t k, float x) -> bf16_t {
            const float x_norm = __bfloat162float(__float2bfloat16(x * inv));
            const float rn = x_norm * bf16_ptr(nw + k);
            const float gz = 1.0f / (1.0f + __expf(-bf16_ptr(zv + k)));
            return to_bf16(rn * gz);
        };
        const bf16_t b0 = apply(lane_g * 4u + 0u, x0);
        const bf16_t b1 = apply(lane_g * 4u + 1u, x1);
        const bf16_t b2 = apply(lane_g * 4u + 2u, x2);
        const bf16_t b3 = apply(lane_g * 4u + 3u, x3);
        dst[lane_g * 4u + 0u] = b0;
        dst[lane_g * 4u + 1u] = b1;
        dst[lane_g * 4u + 2u] = b2;
        dst[lane_g * 4u + 3u] = b3;
        const auto& w_out = args.weights[ld.w_attn4];
        if (w_out.format != kEncBf16) {
            const uint16_t* suh =
                static_cast<const uint16_t*>(w_out.payload.exl3.suh) + v_head * 128u + lane_g * 4u;
            float qsc = 0.0f;
            const uint32_t packed = quantize_128_chunk(
                bf16_ptr(&b0) * f16_bits_to_f32(suh[0]),
                bf16_ptr(&b1) * f16_bits_to_f32(suh[1]),
                bf16_ptr(&b2) * f16_bits_to_f32(suh[2]),
                bf16_ptr(&b3) * f16_bits_to_f32(suh[3]),
                lane_g, qsc, true);
            uint32_t* q_codes = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffQCodes);
            float* q_scales = reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffQScales);
            q_codes[g_cta * 32u + lane_g] = packed;
            if (lane_g == 0u) q_scales[g_cta] = qsc;
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

template <uint32_t kTpSize = 1u>
__device__ __forceinline__ void run_gdn_core_verify(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    uint32_t m_count,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    run_gdn_conv_verify<kTpSize>(args, ld, m_count, next_epoch, s, cta, tid);
    run_gdn_rec_verify<kTpSize>(args, ld, m_count, next_epoch, s, cta, tid);
    run_gdn_gate_verify<kTpSize>(args, ld, m_count, next_epoch, s, cta, tid);
}

__device__ __forceinline__ void top8_select_one_warp(
    const Qwen4_35bMegakernelArgs& args,
    const float* router_logits,
    int32_t* sel_expert,
    float* sel_weight,
    uint32_t lane) {
    float v[8];
    uint32_t non_finite = 0u;
    float best = -INFINITY;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t e = lane + i * 32u;
        const float raw = router_logits[e];
        if (!isfinite(raw)) ++non_finite;
        const float x = isfinite(raw) ? raw : -INFINITY;
        v[i] = x;
        if (x > best) best = x;
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        non_finite += __shfl_xor(non_finite, off, 32);
        best = fmaxf(best, __shfl_xor(best, off, 32));
    }
    if (non_finite != 0u && lane == 0u && args.error_word != nullptr) {
        uint32_t expected = static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE);
        __scoped_atomic_compare_exchange_n(
            as_global(args.error_word), &expected,
            static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR),
            false, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    if (!isfinite(best)) best = 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        v[i] = expf(v[i] - best);
        sum += v[i];
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) sum += __shfl_xor(sum, off, 32);
    const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) v[i] *= inv_sum;

    int32_t win_idx[kTopK];
    float win_val[kTopK];
#pragma unroll
    for (uint32_t j = 0u; j < kTopK; ++j) {
        float lv = -1.0f;
        int32_t li = static_cast<int32_t>(kE);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const int32_t e = static_cast<int32_t>(lane + i * 32u);
            if (better_router(v[i], e, lv, li)) {
                lv = v[i];
                li = e;
            }
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor(lv, off, 32);
            const int32_t oi = __shfl_xor(li, off, 32);
            if (better_router(ov, oi, lv, li)) {
                lv = ov;
                li = oi;
            }
        }
        if (lane == 0u) {
            win_idx[j] = li;
            win_val[j] = lv;
        }
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i)
            if (static_cast<int32_t>(lane + i * 32u) == li) v[i] = -1.0f;
    }
    if (lane == 0u) {
        float sel_sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) sel_sum += win_val[j];
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) {
            sel_expert[j] = win_idx[j];
            sel_weight[j] = sel_sum > 0.0f ? (win_val[j] / sel_sum) : 0.0f;
        }
        for (uint32_t i = 1u; i < kTopK; ++i) {
            const int32_t key_e = sel_expert[i];
            const float key_w = sel_weight[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && sel_expert[j] > key_e) {
                sel_expert[j + 1] = sel_expert[j];
                sel_weight[j + 1] = sel_weight[j];
                --j;
            }
            sel_expert[j + 1] = key_e;
            sel_weight[j + 1] = key_w;
        }
    }
}

__device__ __forceinline__ void bf16_linear_all_ctas_m_sub8(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    uint32_t in_m_stride,
    bf16_t* out_base,
    uint32_t out_m_stride,
    uint32_t m_count,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t n = lw.rows;
    const uint32_t k = lw.cols;
    const bool is_i8 = uniform_bool(lw.format == kEncInt8W32);
    const bf16_t* wmat = is_i8 ? nullptr : static_cast<const bf16_t*>(lw.payload.bf16.data);
    const uint8_t* wc_mat = is_i8 ? static_cast<const uint8_t*>(lw.payload.block.codes) : nullptr;
    const __half* ws_mat = is_i8 ? static_cast<const __half*>(lw.payload.block.scales) : nullptr;
    const uint32_t scale_stride = k >> 5u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t global_warp = cta * 8u + warp;
    for (uint32_t r = global_warp; r < n; r += kGrid * 8u) {
        const bf16_t* wrow = is_i8 ? nullptr : (wmat + static_cast<uint64_t>(r) * k);
        const uint8_t* wc_row = is_i8 ? (wc_mat + static_cast<uint64_t>(r) * k) : nullptr;
        const __half* ws_row = is_i8 ? (ws_mat + static_cast<uint64_t>(r) * scale_stride) : nullptr;
#pragma clang loop unroll(disable)
        for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
            float am = 0.0f;
            const bf16_t* xin = in_base + m_i * in_m_stride;
#pragma clang loop unroll(disable)
            for (uint32_t c = lane * 8u; c < k; c += 256u) {
                if (is_i8) {
                    const uint2 wi = *reinterpret_cast<const uint2*>(wc_row + c);
                    const float sw = __half2float(ws_row[c >> 5u]);
                    const short8_t xv = *reinterpret_cast<const short8_t*>(xin + c);
                    float local_sum = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        local_sum += static_cast<float>(static_cast<int8_t>((wi.x >> (j * 8u)) & 0xFFu)) *
                                     bf16_short(xv[j]);
                        local_sum += static_cast<float>(static_cast<int8_t>((wi.y >> (j * 8u)) & 0xFFu)) *
                                     bf16_short(xv[j + 4u]);
                    }
                    am += local_sum * sw;
                } else if (c + 8u <= k) {
                    const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                    const short8_t xv = *reinterpret_cast<const short8_t*>(xin + c);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) am += bf16_short(wv[j]) * bf16_short(xv[j]);
                } else {
                    for (uint32_t j = 0u; c + j < k; ++j) am += bf16_ptr(wrow + c + j) * bf16_ptr(xin + c + j);
                }
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
            if (lane == 0u) out_base[m_i * out_m_stride + r] = to_bf16(am);
        }
    }
}

__device__ __forceinline__ void bf16_linear_all_ctas_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    uint32_t in_m_stride,
    bf16_t* out_base,
    uint32_t out_m_stride,
    uint32_t m_count,
    uint32_t cta,
    uint32_t tid) {
    for (uint32_t m_off = 0u; m_off < m_count; m_off += 8u) {
        const uint32_t m_sub = (m_count - m_off) > 8u ? 8u : (m_count - m_off);
        bf16_linear_all_ctas_m_sub8(
            lw, in_base + m_off * in_m_stride, in_m_stride,
            out_base + m_off * out_m_stride, out_m_stride, m_sub, cta, tid);
    }
}

__device__ __forceinline__ void hc_down_fast_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    const uint8_t* in_i8,
    const float* in_sc,
    bf16_t* out_base,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sp = warp & 3u;
    if (uniform_bool(lw.format == kEncInt8W32 && m_count <= 4u)) {
        const uint32_t c0 = sp * 2048u + lane * 16u;
        ConstGlobalPtr<uint8_t> xi8_g = as_global(in_i8);
        ConstGlobalPtr<float> xsc_g = as_global(in_sc);
        for (uint32_t rc = cta; rc < 128u; rc += kGrid) {
            const uint32_t r = rc * 2u + (warp >> 2u);
            ConstGlobalPtr<uint8_t> wcodes = as_global(
                static_cast<const uint8_t*>(lw.payload.block.codes) + static_cast<uint64_t>(r) * kW);
            ConstGlobalPtr<uint16_t> wscales = as_global(
                static_cast<const uint16_t*>(lw.payload.block.scales) + static_cast<uint64_t>(r) * 256u);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint4 w_cur = mcu_load_nt_u4(wcodes + c0);
            float s_cur = f16_bits_to_f32(__builtin_nontemporal_load(wscales + (c0 >> 5u)));
#pragma unroll
            for (uint32_t iter = 0u; iter < 4u; ++iter) {
                const uint32_t c = c0 + iter * 512u;
                uint4 w_nxt{};
                float s_nxt = 0.0f;
                if (iter + 1u < 4u) {
                    const uint32_t cn = c + 512u;
                    w_nxt = mcu_load_nt_u4(wcodes + cn);
                    s_nxt = f16_bits_to_f32(__builtin_nontemporal_load(wscales + (cn >> 5u)));
                }
                const uint32_t g = c >> 5u;
                {
                    const uint4 x0 = *reinterpret_cast<ConstGlobalPtr<uint4>>(xi8_g + c);
                    int32_t d0 = signed_dot4(static_cast<int32_t>(w_cur.x), static_cast<int32_t>(x0.x), 0);
                    d0 = signed_dot4(static_cast<int32_t>(w_cur.y), static_cast<int32_t>(x0.y), d0);
                    d0 = signed_dot4(static_cast<int32_t>(w_cur.z), static_cast<int32_t>(x0.z), d0);
                    d0 = signed_dot4(static_cast<int32_t>(w_cur.w), static_cast<int32_t>(x0.w), d0);
                    a0 = __fmaf_rn(static_cast<float>(d0), s_cur * xsc_g[g], a0);
                }
                if (m_count > 1u) {
                    const uint4 x1 = *reinterpret_cast<ConstGlobalPtr<uint4>>(xi8_g + kW + c);
                    int32_t d1 = signed_dot4(static_cast<int32_t>(w_cur.x), static_cast<int32_t>(x1.x), 0);
                    d1 = signed_dot4(static_cast<int32_t>(w_cur.y), static_cast<int32_t>(x1.y), d1);
                    d1 = signed_dot4(static_cast<int32_t>(w_cur.z), static_cast<int32_t>(x1.z), d1);
                    d1 = signed_dot4(static_cast<int32_t>(w_cur.w), static_cast<int32_t>(x1.w), d1);
                    a1 = __fmaf_rn(static_cast<float>(d1), s_cur * xsc_g[256u + g], a1);
                }
                if (m_count > 2u) {
                    const uint4 x2 = *reinterpret_cast<ConstGlobalPtr<uint4>>(xi8_g + 2u * kW + c);
                    int32_t d2 = signed_dot4(static_cast<int32_t>(w_cur.x), static_cast<int32_t>(x2.x), 0);
                    d2 = signed_dot4(static_cast<int32_t>(w_cur.y), static_cast<int32_t>(x2.y), d2);
                    d2 = signed_dot4(static_cast<int32_t>(w_cur.z), static_cast<int32_t>(x2.z), d2);
                    d2 = signed_dot4(static_cast<int32_t>(w_cur.w), static_cast<int32_t>(x2.w), d2);
                    a2 = __fmaf_rn(static_cast<float>(d2), s_cur * xsc_g[512u + g], a2);
                }
                if (m_count > 3u) {
                    const uint4 x3 = *reinterpret_cast<ConstGlobalPtr<uint4>>(xi8_g + 3u * kW + c);
                    int32_t d3 = signed_dot4(static_cast<int32_t>(w_cur.x), static_cast<int32_t>(x3.x), 0);
                    d3 = signed_dot4(static_cast<int32_t>(w_cur.y), static_cast<int32_t>(x3.y), d3);
                    d3 = signed_dot4(static_cast<int32_t>(w_cur.z), static_cast<int32_t>(x3.z), d3);
                    d3 = signed_dot4(static_cast<int32_t>(w_cur.w), static_cast<int32_t>(x3.w), d3);
                    a3 = __fmaf_rn(static_cast<float>(d3), s_cur * xsc_g[768u + g], a3);
                }
                w_cur = w_nxt;
                s_cur = s_nxt;
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                a0 += __shfl_down(a0, off, 32);
                if (m_count > 1u) a1 += __shfl_down(a1, off, 32);
                if (m_count > 2u) a2 += __shfl_down(a2, off, 32);
                if (m_count > 3u) a3 += __shfl_down(a3, off, 32);
            }
            if (lane == 0u) {
                s.red[0u * 8u + warp] = a0;
                if (m_count > 1u) s.red[1u * 8u + warp] = a1;
                if (m_count > 2u) s.red[2u * 8u + warp] = a2;
                if (m_count > 3u) s.red[3u * 8u + warp] = a3;
            }
            lds_barrier();
            if (tid < m_count * 2u) {
                const uint32_t m_i = tid >> 1u;
                const uint32_t sub = tid & 1u;
                const uint32_t base = m_i * 8u + sub * 4u;
                const float raw = __bfloat162float(__float2bfloat16(
                    s.red[base + 0u] + s.red[base + 1u] +
                    s.red[base + 2u] + s.red[base + 3u]));
                const float v = raw * (1.0f / static_cast<float>(kHc));
                out_base[m_i * 256u + rc * 2u + sub] = to_bf16(v / (1.0f + __expf(-v)));
            }
            if (rc + kGrid < 128u) lds_barrier();
        }
        return;
    }
    ConstGlobalPtr<bf16_t> in_g = as_global(in_base);
    const uint32_t c0 = sp * 2048u + lane * 8u;
    for (uint32_t rc = cta; rc < 128u; rc += kGrid) {
    const uint32_t r = rc * 2u + (warp >> 2u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (lw.format == kEncInt8W32) {
        ConstGlobalPtr<uint8_t> wcodes = as_global(
            static_cast<const uint8_t*>(lw.payload.block.codes) + static_cast<uint64_t>(r) * kW);
        ConstGlobalPtr<uint16_t> wscales = as_global(
            static_cast<const uint16_t*>(lw.payload.block.scales) + static_cast<uint64_t>(r) * 256u);
#pragma clang loop unroll(disable)
        for (uint32_t iter = 0u; iter < 4u; ++iter) {
            const uint32_t ca = c0 + iter * 512u;
            const uint32_t cb = ca + 256u;
            const uint2 wa = load_nt_u2(wcodes + ca);
            const uint2 wb = load_nt_u2(wcodes + cb);
            const float sa = f16_bits_to_f32(wscales[ca >> 5u]);
            const float sb = f16_bits_to_f32(wscales[cb >> 5u]);
            auto do_half = [&](const uint2& w, uint32_t col, float sc) {
                const uint32_t wp0 = i8x2_to_bf16x2(w.x, 0u);
                const uint32_t wp1 = i8x2_to_bf16x2(w.x, 16u);
                const uint32_t wp2 = i8x2_to_bf16x2(w.y, 0u);
                const uint32_t wp3 = i8x2_to_bf16x2(w.y, 16u);
                auto acc_m = [&](uint32_t m_i, float& dst) {
                    if (m_i < m_count) {
                        const uint4 x = *reinterpret_cast<ConstGlobalPtr<uint4>>(in_g + m_i * kW + col);
                        float am = mcu_fdot2_bf16(wp0, x.x, 0.0f);
                        am = mcu_fdot2_bf16(wp1, x.y, am);
                        am = mcu_fdot2_bf16(wp2, x.z, am);
                        am = mcu_fdot2_bf16(wp3, x.w, am);
                        dst = __fmaf_rn(am, sc, dst);
                    }
                };
                acc_m(0u, a0);
                acc_m(1u, a1);
                acc_m(2u, a2);
                acc_m(3u, a3);
            };
            do_half(wa, ca, sa);
            do_half(wb, cb, sb);
        }
    } else {
        ConstGlobalPtr<bf16_t> wrow = as_global(
            static_cast<const bf16_t*>(lw.payload.bf16.data) + static_cast<uint64_t>(r) * kW);
#pragma clang loop unroll(disable)
        for (uint32_t iter = 0u; iter < 4u; ++iter) {
            const uint32_t ca = c0 + iter * 512u;
            const uint32_t cb = ca + 256u;
            const uint4 wa = __builtin_bit_cast(uint4, load_nt_s8(wrow + ca));
            const uint4 wb = __builtin_bit_cast(uint4, load_nt_s8(wrow + cb));
            auto acc_m = [&](uint32_t m_i, float& dst) {
                if (m_i < m_count) {
                    ConstGlobalPtr<bf16_t> in_m = in_g + m_i * kW;
                    const uint4 xa = *reinterpret_cast<ConstGlobalPtr<uint4>>(in_m + ca);
                    const uint4 xb = *reinterpret_cast<ConstGlobalPtr<uint4>>(in_m + cb);
                    dst = mcu_fdot2_bf16(wa.x, xa.x, dst);
                    dst = mcu_fdot2_bf16(wa.y, xa.y, dst);
                    dst = mcu_fdot2_bf16(wa.z, xa.z, dst);
                    dst = mcu_fdot2_bf16(wa.w, xa.w, dst);
                    dst = mcu_fdot2_bf16(wb.x, xb.x, dst);
                    dst = mcu_fdot2_bf16(wb.y, xb.y, dst);
                    dst = mcu_fdot2_bf16(wb.z, xb.z, dst);
                    dst = mcu_fdot2_bf16(wb.w, xb.w, dst);
                }
            };
            acc_m(0u, a0);
            acc_m(1u, a1);
            acc_m(2u, a2);
            acc_m(3u, a3);
        }
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        a0 += __shfl_down(a0, off, 32);
        if (m_count > 1u) a1 += __shfl_down(a1, off, 32);
        if (m_count > 2u) a2 += __shfl_down(a2, off, 32);
        if (m_count > 3u) a3 += __shfl_down(a3, off, 32);
    }
    if (lane == 0u) {
        s.red[0u * 8u + warp] = a0;
        if (m_count > 1u) s.red[1u * 8u + warp] = a1;
        if (m_count > 2u) s.red[2u * 8u + warp] = a2;
        if (m_count > 3u) s.red[3u * 8u + warp] = a3;
    }
    lds_barrier();
    if (tid < m_count * 2u) {
        const uint32_t m_i = tid >> 1u;
        const uint32_t sub = tid & 1u;
        const uint32_t base = m_i * 8u + sub * 4u;
        const float raw = __bfloat162float(__float2bfloat16(
            s.red[base + 0u] + s.red[base + 1u] +
            s.red[base + 2u] + s.red[base + 3u]));
        const float v = raw * (1.0f / static_cast<float>(kHc));
        out_base[m_i * 256u + rc * 2u + sub] = to_bf16(v / (1.0f + __expf(-v)));
    }
    if (rc + kGrid < 128u) lds_barrier();
    }
}

__device__ __forceinline__ void hc_up_mix_fast_m(
    const runtime::WeightSlot& up_w,
    const bf16_t* hc_low,
    const bf16_t* normed,
    const float* q_scales,
    bf16_t* inject_out,
    bf16_t* mixed_out,
    bool with_inject,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    short* hcl_lds = reinterpret_cast<short*>(s.u.exl3.accum);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t global_warp = cta * 8u + warp;
    const bool is_i8 = uniform_bool(up_w.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> wbf_base = is_i8 ? nullptr : as_global(
        static_cast<const bf16_t*>(up_w.payload.bf16.data) + lane * 8u);
    ConstGlobalPtr<uint8_t> wcodes_base = is_i8 ? as_global(
        static_cast<const uint8_t*>(up_w.payload.block.codes) + lane * 8u) : nullptr;
    ConstGlobalPtr<uint16_t> wscales_base = is_i8 ? as_global(
        static_cast<const uint16_t*>(up_w.payload.block.scales) + (lane >> 2u)) : nullptr;
    if (is_i8 && m_count <= 4u) {
        if (with_inject && cta < m_count) {
            hc_inject_finish_warp_m(q_scales, inject_out, cta, tid);
        }
        {
            const uint32_t sub = lane >> 4u;
            const uint32_t sl = lane & 15u;
            const uint32_t g = sl >> 1u;
            ConstGlobalPtr<uint8_t> wc16_base = as_global(
                static_cast<const uint8_t*>(up_w.payload.block.codes) + sl * 16u);
            ConstGlobalPtr<uint16_t> ws16_base = as_global(
                static_cast<const uint16_t*>(up_w.payload.block.scales) + g);
            const uint32_t i0 = global_warp * 2u + sub;
            const uint4 wi0 = mcu_load_nt_u4(wc16_base + static_cast<uint64_t>(0u * kH + i0) * 256u);
            const uint4 wi1 = mcu_load_nt_u4(wc16_base + static_cast<uint64_t>(1u * kH + i0) * 256u);
            const float sw0 = f16_bits_to_f32(__builtin_nontemporal_load(ws16_base + static_cast<uint64_t>(0u * kH + i0) * 8u));
            const float sw1 = f16_bits_to_f32(__builtin_nontemporal_load(ws16_base + static_cast<uint64_t>(1u * kH + i0) * 8u));
            const uint32_t nm_m = sl >> 2u;
            const uint32_t nm_h = sl & 3u;
            const float nm_pre = (nm_m < m_count)
                ? bf16_ptr(normed + nm_m * kW + nm_h * kH + i0)
                : 0.0f;

            uint8_t* hcl_q = reinterpret_cast<uint8_t*>(s.u.exl3.accum);
            float* hcl_sc = reinterpret_cast<float*>(hcl_q + 1024u);
            for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
                const float x = bf16_ptr(hc_low + m_i * 256u + tid);
                float pk = fabsf(x);
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) pk = fmaxf(pk, __shfl_xor(pk, off, 32));
                const float sc = pk * (1.0f / 127.0f);
                const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
                hcl_q[m_i * 256u + tid] = static_cast<uint8_t>(static_cast<int8_t>(rintf(x * inv)));
                if (lane == 0u) hcl_sc[m_i * 8u + warp] = sc;
            }
            lds_barrier();
            const uint4 xv0 = *reinterpret_cast<const uint4*>(hcl_q + 0u * 256u + sl * 16u);
            const uint4 xv1 = (m_count > 1u) ? *reinterpret_cast<const uint4*>(hcl_q + 1u * 256u + sl * 16u) : xv0;
            const uint4 xv2 = (m_count > 2u) ? *reinterpret_cast<const uint4*>(hcl_q + 2u * 256u + sl * 16u) : xv0;
            const float xs0 = hcl_sc[0u * 8u + g];
            const float xs1 = (m_count > 1u) ? hcl_sc[1u * 8u + g] : 0.0f;
            const float xs2 = (m_count > 2u) ? hcl_sc[2u * 8u + g] : 0.0f;

            const uint4 wi2 = mcu_load_nt_u4(wc16_base + static_cast<uint64_t>(2u * kH + i0) * 256u);
            const uint4 wi3 = mcu_load_nt_u4(wc16_base + static_cast<uint64_t>(3u * kH + i0) * 256u);
            const float sw2 = f16_bits_to_f32(__builtin_nontemporal_load(ws16_base + static_cast<uint64_t>(2u * kH + i0) * 8u));
            const float sw3 = f16_bits_to_f32(__builtin_nontemporal_load(ws16_base + static_cast<uint64_t>(3u * kH + i0) * 8u));

            float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;
            auto do_h = [&](const uint4& wi, float sw, uint32_t h) {
                int32_t d0 = signed_dot4(static_cast<int32_t>(wi.x), static_cast<int32_t>(xv0.x), 0);
                d0 = signed_dot4(static_cast<int32_t>(wi.y), static_cast<int32_t>(xv0.y), d0);
                d0 = signed_dot4(static_cast<int32_t>(wi.z), static_cast<int32_t>(xv0.z), d0);
                d0 = signed_dot4(static_cast<int32_t>(wi.w), static_cast<int32_t>(xv0.w), d0);
                float a0 = static_cast<float>(d0) * (sw * xs0);
                float a1 = 0.0f;
                float a2 = 0.0f;
                float a3 = 0.0f;
                if (m_count > 1u) {
                    int32_t d1 = signed_dot4(static_cast<int32_t>(wi.x), static_cast<int32_t>(xv1.x), 0);
                    d1 = signed_dot4(static_cast<int32_t>(wi.y), static_cast<int32_t>(xv1.y), d1);
                    d1 = signed_dot4(static_cast<int32_t>(wi.z), static_cast<int32_t>(xv1.z), d1);
                    d1 = signed_dot4(static_cast<int32_t>(wi.w), static_cast<int32_t>(xv1.w), d1);
                    a1 = static_cast<float>(d1) * (sw * xs1);
                }
                if (m_count > 2u) {
                    int32_t d2 = signed_dot4(static_cast<int32_t>(wi.x), static_cast<int32_t>(xv2.x), 0);
                    d2 = signed_dot4(static_cast<int32_t>(wi.y), static_cast<int32_t>(xv2.y), d2);
                    d2 = signed_dot4(static_cast<int32_t>(wi.z), static_cast<int32_t>(xv2.z), d2);
                    d2 = signed_dot4(static_cast<int32_t>(wi.w), static_cast<int32_t>(xv2.w), d2);
                    a2 = static_cast<float>(d2) * (sw * xs2);
                }
                if (m_count > 3u) {
                    const uint4 xv3 = *reinterpret_cast<const uint4*>(hcl_q + 3u * 256u + sl * 16u);
                    int32_t d3 = signed_dot4(static_cast<int32_t>(wi.x), static_cast<int32_t>(xv3.x), 0);
                    d3 = signed_dot4(static_cast<int32_t>(wi.y), static_cast<int32_t>(xv3.y), d3);
                    d3 = signed_dot4(static_cast<int32_t>(wi.z), static_cast<int32_t>(xv3.z), d3);
                    d3 = signed_dot4(static_cast<int32_t>(wi.w), static_cast<int32_t>(xv3.w), d3);
                    a3 = static_cast<float>(d3) * (sw * hcl_sc[3u * 8u + g]);
                }
#pragma unroll
                for (uint32_t off = 8u; off > 0u; off >>= 1u) {
                    a0 += __shfl_down(a0, off, 16);
                    if (m_count > 1u) a1 += __shfl_down(a1, off, 16);
                    if (m_count > 2u) a2 += __shfl_down(a2, off, 16);
                    if (m_count > 3u) a3 += __shfl_down(a3, off, 16);
                }
                const float n0 = __shfl(nm_pre, static_cast<int>(0u * 4u + h), 16);
                const float n1 = (m_count > 1u) ? __shfl(nm_pre, static_cast<int>(1u * 4u + h), 16) : 0.0f;
                const float n2 = (m_count > 2u) ? __shfl(nm_pre, static_cast<int>(2u * 4u + h), 16) : 0.0f;
                const float n3 = (m_count > 3u) ? __shfl(nm_pre, static_cast<int>(3u * 4u + h), 16) : 0.0f;
                if (sl == 0u) {
                    const bf16_t u0 = to_bf16(a0);
                    mix0 += (1.0f / (1.0f + __expf(-bf16_ptr(&u0)))) * n0;
                    if (m_count > 1u) {
                        const bf16_t u1 = to_bf16(a1);
                        mix1 += (1.0f / (1.0f + __expf(-bf16_ptr(&u1)))) * n1;
                    }
                    if (m_count > 2u) {
                        const bf16_t u2 = to_bf16(a2);
                        mix2 += (1.0f / (1.0f + __expf(-bf16_ptr(&u2)))) * n2;
                    }
                    if (m_count > 3u) {
                        const bf16_t u3 = to_bf16(a3);
                        mix3 += (1.0f / (1.0f + __expf(-bf16_ptr(&u3)))) * n3;
                    }
                }
            };
            do_h(wi0, sw0, 0u);
            do_h(wi1, sw1, 1u);
            do_h(wi2, sw2, 2u);
            do_h(wi3, sw3, 3u);
            if (sl == 0u) {
                mixed_out[0u * kH + i0] = to_bf16(mix0 * (1.0f / static_cast<float>(kHc)));
                if (m_count > 1u) mixed_out[1u * kH + i0] = to_bf16(mix1 * (1.0f / static_cast<float>(kHc)));
                if (m_count > 2u) mixed_out[2u * kH + i0] = to_bf16(mix2 * (1.0f / static_cast<float>(kHc)));
                if (m_count > 3u) mixed_out[3u * kH + i0] = to_bf16(mix3 * (1.0f / static_cast<float>(kHc)));
            }
            return;
        }
    } else if (m_count <= 3u) {
        if (with_inject && cta < m_count) {
            hc_inject_finish_warp_m(q_scales, inject_out, cta, tid);
        }
        for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
            hcl_lds[m_i * 256u + tid] = static_cast<short>(hc_low[m_i * 256u + tid].data);
        }
        lds_barrier();
        const uint4 xv0 = *reinterpret_cast<const uint4*>(hcl_lds + 0u * 256u + lane * 8u);
        const uint4 xv1 = (m_count > 1u) ? *reinterpret_cast<const uint4*>(hcl_lds + 1u * 256u + lane * 8u) : xv0;
        const uint4 xv2 = (m_count > 2u) ? *reinterpret_cast<const uint4*>(hcl_lds + 2u * 256u + lane * 8u) : xv0;
        for (uint32_t i = global_warp; i < kH; i += kGrid * 8u) {
            float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f;
            const uint4 wv0 = __builtin_bit_cast(uint4, load_nt_s8(wbf_base + static_cast<uint64_t>(0u * kH + i) * 256u));
            const uint4 wv1 = __builtin_bit_cast(uint4, load_nt_s8(wbf_base + static_cast<uint64_t>(1u * kH + i) * 256u));
            const uint4 wv2 = __builtin_bit_cast(uint4, load_nt_s8(wbf_base + static_cast<uint64_t>(2u * kH + i) * 256u));
            const uint4 wv3 = __builtin_bit_cast(uint4, load_nt_s8(wbf_base + static_cast<uint64_t>(3u * kH + i) * 256u));
            const uint4 wvs[4] = {wv0, wv1, wv2, wv3};
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint32_t r = h * kH + i;
                auto dot_bf = [&](const uint4& xv) -> float {
                    float am = mcu_fdot2_bf16(wvs[h].x, xv.x, 0.0f);
                    am = mcu_fdot2_bf16(wvs[h].y, xv.y, am);
                    am = mcu_fdot2_bf16(wvs[h].z, xv.z, am);
                    return mcu_fdot2_bf16(wvs[h].w, xv.w, am);
                };
                float a0 = dot_bf(xv0);
                float a1 = (m_count > 1u) ? dot_bf(xv1) : 0.0f;
                float a2 = (m_count > 2u) ? dot_bf(xv2) : 0.0f;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                    a0 += __shfl_down(a0, off, 32);
                    if (m_count > 1u) a1 += __shfl_down(a1, off, 32);
                    if (m_count > 2u) a2 += __shfl_down(a2, off, 32);
                }
                if (lane == 0u) {
                    auto apply_mix = [&](uint32_t m_i, float am, float& mix_acc) {
                        const bf16_t up_bf = to_bf16(am);
                        const float g_val = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                        mix_acc += g_val * bf16_ptr(normed + m_i * kW + r);
                    };
                    apply_mix(0u, a0, mix0);
                    if (m_count > 1u) apply_mix(1u, a1, mix1);
                    if (m_count > 2u) apply_mix(2u, a2, mix2);
                }
            }
            if (lane == 0u) {
                mixed_out[0u * kH + i] = to_bf16(mix0 * (1.0f / static_cast<float>(kHc)));
                if (m_count > 1u) mixed_out[1u * kH + i] = to_bf16(mix1 * (1.0f / static_cast<float>(kHc)));
                if (m_count > 2u) mixed_out[2u * kH + i] = to_bf16(mix2 * (1.0f / static_cast<float>(kHc)));
            }
        }
        return;
    } else {
        for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
            hcl_lds[m_i * 256u + tid] = static_cast<short>(hc_low[m_i * 256u + tid].data);
        }
        lds_barrier();
        for (uint32_t i = global_warp; i < kH; i += kGrid * 8u) {
#pragma clang loop unroll(disable)
            for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
                const uint4 xv = *reinterpret_cast<const uint4*>(hcl_lds + m_i * 256u + lane * 8u);
                float mix_acc = 0.0f;
#pragma clang loop unroll(disable)
                for (uint32_t h = 0u; h < kHc; ++h) {
                    const uint32_t r = h * kH + i;
                    float am = 0.0f;
                    if (is_i8) {
                        const uint2 wi = load_nt_u2(wcodes_base + static_cast<uint64_t>(r) * 256u);
                        const float sw = f16_bits_to_f32(wscales_base[static_cast<uint64_t>(r) * 8u]);
                        am = mcu_fdot2_bf16(i8x2_to_bf16x2(wi.x, 0u), xv.x, am);
                        am = mcu_fdot2_bf16(i8x2_to_bf16x2(wi.x, 16u), xv.y, am);
                        am = mcu_fdot2_bf16(i8x2_to_bf16x2(wi.y, 0u), xv.z, am);
                        am = mcu_fdot2_bf16(i8x2_to_bf16x2(wi.y, 16u), xv.w, am);
                        am *= sw;
                    } else {
                        const uint4 wv = __builtin_bit_cast(uint4, load_nt_s8(
                            wbf_base + static_cast<uint64_t>(r) * 256u));
                        am = mcu_fdot2_bf16(wv.x, xv.x, am);
                        am = mcu_fdot2_bf16(wv.y, xv.y, am);
                        am = mcu_fdot2_bf16(wv.z, xv.z, am);
                        am = mcu_fdot2_bf16(wv.w, xv.w, am);
                    }
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                    if (lane == 0u) {
                        const bf16_t up_bf = to_bf16(am);
                        const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                        mix_acc += g * bf16_ptr(normed + m_i * kW + r);
                    }
                }
                if (lane == 0u) mixed_out[m_i * kH + i] = to_bf16(mix_acc / static_cast<float>(kHc));
            }
        }
    }
    lds_barrier();
    if (with_inject && cta < m_count) {
        hc_inject_finish_warp_m(q_scales, inject_out, cta, tid);
    }
}


__device__ __forceinline__
void mcu_verify_exl3_gemm_m3(
    bool nmajor,
    const uint32_t* tbase,
    uint32_t rate_x2,
    uint32_t local_nt,
    uint32_t m0,
    uint32_t m_sub,
    const uint32_t* qc,
    const float* qs,
    uint32_t rows,
    uint32_t cols,
    uint32_t kc0,
    uint32_t kc1,
    bool do_rotate,
    const uint16_t* svh_nb,
    bf16_t* task_out,
    uint32_t task_nb,
    float* sub_partial,
    uint32_t partial_m_stride,
    Qwen4VerifySharedMem& s,
    uint32_t p_tid) {
    if (m_sub == 1u) {
        gemm_exl3_prequant_f32_dotM<1u, false>(
            nmajor, tbase, rate_x2, local_nt,
            qc, qs, s.u.exl3.q_base_lds + m0,
            rows, cols, kc0, kc1,
            sub_partial, partial_m_stride, p_tid);
    } else if (m_sub == 2u) {
        gemm_exl3_prequant_f32_dotM<2u, false>(
            nmajor, tbase, rate_x2, local_nt,
            qc, qs, s.u.exl3.q_base_lds + m0,
            rows, cols, kc0, kc1,
            sub_partial, partial_m_stride, p_tid,
            reinterpret_cast<uint32_t*>(s.u.exl3.accum));
    } else if (m_sub == 3u) {
        gemm_exl3_prequant_f32_dotM<3u, false>(
            nmajor, tbase, rate_x2, local_nt,
            qc, qs, s.u.exl3.q_base_lds + m0,
            rows, cols, kc0, kc1,
            sub_partial, partial_m_stride, p_tid,
            reinterpret_cast<uint32_t*>(s.u.exl3.accum));
    } else {
        gemm_exl3_prequant_f32_dotM<4u, false>(
            nmajor, tbase, rate_x2, local_nt,
            qc, qs, s.u.exl3.q_base_lds + m0,
            rows, cols, kc0, kc1,
            sub_partial, partial_m_stride, p_tid,
            reinterpret_cast<uint32_t*>(s.u.exl3.accum));
    }
    if (do_rotate) {
        rotate_out_128_bf16_scatter(
            s.u.exl3.accum, 128u, svh_nb,
            task_out, task_nb << 7u, m0, m_sub, s, p_tid);
    }
}

template <KVCacheDType kKvDType>
__device__ __forceinline__
void mcu_run_qsa_core_batch(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    Qwen4VerifySharedMem& s,
    uint64_t& base_epoch,
    uint32_t cta,
    uint32_t p_tid,
    uint32_t batch_n,
    uint64_t active_lo,
    bool same_slot_serial_partial) {
    mcu_run_qsa_core_batch_impl<kKvDType>(
        args, ld, s, base_epoch, cta, p_tid, batch_n, active_lo, same_slot_serial_partial);
}

__device__ __forceinline__ uint32_t scalar_live_u32(uint32_t v) {
    asm volatile("" : "+v"(v));
    return __builtin_amdgcn_readfirstlane(v);
}
__device__ __forceinline__ uint32_t vector_live_u32(uint32_t v) {
    asm volatile("" : "+v"(v));
    return v;
}

template <KVCacheDType kKvDType, uint32_t kTpSize, bool kEp2 = false>
__device__ __forceinline__ void qwen4_35b_verify_megakernel_body(
    const Qwen4_35bMegakernelArgs* in_args) {
    const uint32_t tid = threadIdx.x;
    constexpr bool kIsTp2 = (kTpSize == 2u);
    constexpr uint32_t kGdnValHeads = kIsTp2 ? 16u : kQwen4_35bGdnValHeads;
    constexpr uint32_t kGdnKeyHeads = kIsTp2 ? 8u : kQwen4_35bGdnKeyHeads;
    constexpr uint32_t kQsaQHeads = kIsTp2 ? 8u : kQwen4_35bQHeads;
    constexpr uint32_t kQsaKvHeads = kIsTp2 ? 1u : 2u;
    constexpr uint32_t kMoeInter = (kIsTp2 && !kEp2) ? 256u : kQwen4_35bMoeInter;
    constexpr uint32_t kMoeNb = kMoeInter >> 7u;
    constexpr uint32_t kP1TaskShift = (kMoeNb == 2u) ? 2u : 3u;
    constexpr uint32_t kP2ChunkShift = (kMoeNb == 2u) ? 1u : 2u;
    __shared__ Qwen4VerifySharedMem s;
    static_assert(sizeof(Qwen4_35bMegakernelArgs) % 4u == 0u, "args size multiple of 4");
    static_assert(sizeof(Qwen4_35bLayerDesc) % 4u == 0u, "ld size multiple of 4");
    static_assert(sizeof(Qwen4_35bLayerDesc) <= kThreads * 4u, "ld fits one warp copy pass");
    {
        const uint32_t* src_a = reinterpret_cast<const uint32_t*>(in_args);
        uint32_t* dst_a = reinterpret_cast<uint32_t*>(s.args_buf);
        for (uint32_t i = tid; i < sizeof(Qwen4_35bMegakernelArgs) / 4u; i += kThreads) {
            dst_a[i] = src_a[i];
        }
    }
    if (tid == 0u) {
        s.base_epoch = __scoped_atomic_load_n(&in_args->ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.cta_lds = blockIdx.x;
    }
    lds_barrier();

    const Qwen4_35bMegakernelArgs& args =
        *reinterpret_cast<const Qwen4_35bMegakernelArgs*>(s.args_buf);
    const Qwen4_35bLayerDesc& ld =
        *reinterpret_cast<const Qwen4_35bLayerDesc*>(s.ld_buf);
    const uint32_t m_count = args.rows;
    auto sc_bf16 = [&](uint32_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(args.scratch + off);
    };
    auto sc_qc = [&]() -> uint32_t* {
        return reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffQCodes);
    };
    auto sc_qs = [&]() -> float* {
        return reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffQScales);
    };

    {
        const auto& ew = args.weights[args.w_embed];
        const bool is_int8_w32 = (ew.format == kEncInt8W32);
        const bool has_table = is_int8_w32
            ? (ew.payload.block.codes != nullptr && ew.payload.block.scales != nullptr)
            : (ew.format == kEncBf16 && ew.payload.bf16.data != nullptr);
        bool all_valid = has_table && m_count >= 2u && m_count <= kQwen4_35bVerifyMaxM;
        if (all_valid) {
            for (uint32_t m = 0u; m < m_count; ++m) {
                const int32_t tok = args.token_ids[m];
                if (tok < 0 || static_cast<uint32_t>(tok) >= ew.rows) {
                    all_valid = false;
                    break;
                }
            }
        }
        if (__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(all_valid)) == 0u) {
            if (blockIdx.x == 0u && tid == 0u && args.error_word != nullptr) {
                uint32_t expected = static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE);
                __scoped_atomic_compare_exchange_n(
                    as_global(args.error_word), &expected,
                    static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING),
                    false, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            if (args.final_hidden_out != nullptr) {
                const uint32_t total = 8u * m_count;
                for (uint32_t b = blockIdx.x; b < total; b += kGrid) {
                    args.final_hidden_out[b * kThreads + tid] = bf16_t{0};
                }
            }
            if (args.wide_hidden_out != nullptr) {
                const uint32_t total = 32u * m_count;
                for (uint32_t b = blockIdx.x; b < total; b += kGrid) {
                    args.wide_hidden_out[b * kThreads + tid] = bf16_t{0};
                }
            }
            for (uint32_t t = 0u; t < kQwen4_35bMaxTaps; ++t) {
                if (args.tap_outputs[t] != nullptr) {
                    const uint32_t total = 8u * m_count;
                    for (uint32_t b = blockIdx.x; b < total; b += kGrid) {
                        args.tap_outputs[t][b * kThreads + tid] = bf16_t{0};
                    }
                }
            }
            return;
        }
        for (uint32_t eb = blockIdx.x; eb < 8u * m_count; eb += kGrid) {
            const uint32_t m = eb >> 3u;
            const uint32_t c = (eb & 7u) * kThreads + tid;
            const int32_t tok = args.token_ids[m];
            bf16_t val{};
            if (is_int8_w32) {
                const size_t codes_stride =
                    ew.payload.block.codes_row_stride_bytes != 0u ? ew.payload.block.codes_row_stride_bytes : kH;
                const size_t scale_stride_bytes =
                    ew.payload.block.scale_row_stride_bytes != 0u ? ew.payload.block.scale_row_stride_bytes : ((kH >> 5u) * 2u);
                const int8_t* row_codes =
                    static_cast<const int8_t*>(ew.payload.block.codes) + static_cast<size_t>(tok) * codes_stride;
                const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(ew.payload.block.scales) + static_cast<size_t>(tok) * scale_stride_bytes);
                val = to_bf16(static_cast<float>(row_codes[c]) * f16_bits_to_f32(row_scales[c >> 5u]));
            } else {
                const bf16_t* src = static_cast<const bf16_t*>(ew.payload.bf16.data) + static_cast<size_t>(tok) * kH;
                val = src[c];
            }
            bf16_t* hyper_a = sc_bf16(kQwen4_35bVerifyOffHyperA) + m * kW;
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) hyper_a[h * kH + c] = val;
        }
        if (blockIdx.x < m_count && tid < 32u) {
            const uint32_t m = blockIdx.x;
            const uint32_t pos_m = args.positions != nullptr ? args.positions[m] : m;
            const uint32_t rope_pos_m = args.rope_positions != nullptr ? args.rope_positions[m] : pos_m;
            const double freq = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                ? args.rope_inv_freq[tid]
                : 1.0 / pow(static_cast<double>(args.rope_theta), static_cast<double>(tid) / 32.0);
            double sn = 0.0, cs = 0.0;
            sincos(static_cast<double>(rope_pos_m) * freq, &sn, &cs);
            args.verify_ctrl->qsa_rope_cos[m][tid] = static_cast<float>(cs) * args.rope_attention_factor;
            args.verify_ctrl->qsa_rope_sin[m][tid] = static_cast<float>(sn) * args.rope_attention_factor;
        }
        if (blockIdx.x == 0u && tid == 0u) {
            uint32_t r_cnt = 0u;
            uint32_t cur_begin = 0u;
            uint32_t cur_slot = args.slots != nullptr ? args.slots[0] : 0u;
            for (uint32_t m = 1u; m < m_count; ++m) {
                const uint32_t sl = args.slots != nullptr ? args.slots[m] : 0u;
                if (sl != cur_slot) {
                    args.verify_ctrl->run_begin[r_cnt] = cur_begin;
                    args.verify_ctrl->run_len[r_cnt] = m - cur_begin;
                    args.verify_ctrl->run_slot[r_cnt] = cur_slot;
                    ++r_cnt;
                    cur_begin = m;
                    cur_slot = sl;
                }
            }
            args.verify_ctrl->run_begin[r_cnt] = cur_begin;
            args.verify_ctrl->run_len[r_cnt] = m_count - cur_begin;
            args.verify_ctrl->run_slot[r_cnt] = cur_slot;
            args.verify_ctrl->run_count = r_cnt + 1u;
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    uint32_t h_cur_off = kQwen4_35bVerifyOffHyperA;
    uint32_t h_nxt_off = kQwen4_35bVerifyOffHyperB;
    bool skip_next_hc_rmsnorm = false;
    constexpr uint32_t kExtPleIn = 0xFFFFFFFEu;
    constexpr uint32_t kExtFinalOut = 0xFFFFFFFDu;

    for (uint32_t li = 0u; li <= args.layer_count; ++li) {
        const bool is_final_mixer = (li == args.layer_count);
        const uint32_t layer_tid = vector_live_u32(tid);
        if (layer_tid < sizeof(Qwen4_35bLayerDesc) / 4u) {
            const uint32_t* src_ld = reinterpret_cast<const uint32_t*>(
                args.layers + (is_final_mixer ? 0u : li));
            reinterpret_cast<uint32_t*>(s.ld_buf)[layer_tid] = src_ld[layer_tid];
        }
        if (layer_tid == 0u) {
            s.cta_lds = blockIdx.x;
            s.fused_o_proj_splits = 0u;
            s.fused_o_proj_w = runtime::kNoWeight;
        }
        lds_barrier();
        uint32_t pc = is_final_mixer ? 11u : (ld.has_ple != 0u && args.ple_external != nullptr ? 0u : 3u);
        bool skip_hc_mix = false;
        bool skip_mlp_rmsnorm = false;

        for (;;) {
            const uint32_t cta = kKvDType == KVCacheDType::ROTG4
                ? vector_live_u32(s.cta_lds) : scalar_live_u32(s.cta_lds);
            const uint32_t m_p = scalar_live_u32(args.rows);
            const uint32_t p_tid = vector_live_u32(tid);
            GemmMode gemm_mode = kGemmNone;
            uint32_t w_idx = runtime::kNoWeight;
            uint32_t lin_in_off = 0u;
            uint32_t lin_out_off = 0u;
            uint32_t lin_in_m_stride = kH;
            uint32_t lin_out_m_stride = kH;
            uint32_t pq_count = 0u;

            switch (pc) {
                case 0u:
                    pq_count = 32u * m_p;
                    lin_in_off = kExtPleIn;
                    gemm_mode = kGemmLinearPack;
                    break;
                case 2u:
                    run_ple_tail_verify(
                        args, ld, sc_bf16(h_cur_off), sc_bf16(h_nxt_off),
                        m_p, s.base_epoch, s, cta, p_tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    pc = 3u;
                    continue;
                case 3u: {
                    if (!skip_next_hc_rmsnorm) {
                        rmsnorm_strided_groups_m(
                            sc_bf16(h_cur_off), kW,
                            static_cast<const bf16_t*>(args.params[ld.p_attn_hc_norm].device_ptr),
                            sc_bf16(kQwen4_35bVerifyOffNormed), kW,
                            m_p, kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, p_tid,
                            reinterpret_cast<uint8_t*>(sc_qc()), sc_qs());
                    }
                    skip_next_hc_rmsnorm = false;
                    hc_inject_partials_m(
                        args.weights[ld.w_attn_hc_inject], sc_bf16(kQwen4_35bVerifyOffNormed),
                        sc_qs(), m_p, s, cta, p_tid);
                    pq_count = (!is_hc_fast_enc(args.weights[ld.w_attn_hc_down].format)) ? (64u * m_p) : 0u;
                    w_idx = ld.w_attn_hc_down;
                    lin_in_off = kQwen4_35bVerifyOffNormed;
                    lin_out_off = kQwen4_35bVerifyOffHcLow;
                    lin_in_m_stride = kW;
                    lin_out_m_stride = 256u;
                    gemm_mode = kGemmLinear;
                    break;
                }
                case 4u:
                    w_idx = ld.w_attn_hc_up;
                    lin_in_off = kQwen4_35bVerifyOffHcLow;
                    lin_out_off = kQwen4_35bVerifyOffHcUp;
                    lin_in_m_stride = 256u;
                    lin_out_m_stride = kW;
                    gemm_mode = kGemmLinear;
                    break;
                case 5u: {
                    if (!skip_hc_mix) {
                        const bool inject_from_scales =
                            is_hc_fast_enc(args.weights[ld.w_attn_hc_down].format) &&
                            args.weights[ld.w_attn_hc_down].rows == 256u &&
                            args.weights[ld.w_attn_hc_down].cols == 8192u &&
                            is_hc_fast_enc(args.weights[ld.w_attn_hc_up].format);
                        hc_mix_reduce_m(
                            inject_from_scales, sc_qs(), sc_bf16(kQwen4_35bVerifyOffInject),
                            sc_bf16(kQwen4_35bVerifyOffHcUp), sc_bf16(kQwen4_35bVerifyOffNormed),
                            sc_bf16(kQwen4_35bVerifyOffMixed), m_p,
                            args.ctrl, s.base_epoch, cta, p_tid);
                    }
                    skip_hc_mix = false;
                    const bf16_t* mixed = sc_bf16(kQwen4_35bVerifyOffMixed);
                    lin_in_off = kQwen4_35bVerifyOffMixed;
                    lin_in_m_stride = kH;
                    if (ld.is_gdn) {
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        constexpr uint32_t gdn_vh = kGdnValHeads;
                        if (cta >= 16u && cta < 16u + 2u * gdn_vh) {
                            const uint32_t idx_ab = cta - 16u;
                            const bool is_a = (idx_ab >= gdn_vh);
                            const uint32_t row = is_a ? (idx_ab - gdn_vh) : idx_ab;
                            const auto& abw = args.weights[is_a ? ld.w_attn3 : ld.w_attn2];
                            ConstGlobalPtr<bf16_t> wrow = as_global(
                                static_cast<const bf16_t*>(abw.payload.bf16.data) +
                                static_cast<uint64_t>(row) * kH);
                            ConstGlobalPtr<bf16_t> mx = as_global(mixed);
                            const uint32_t c = warp * 256u + lane * 8u;
                            const uint4 wv = mcu_load_nt_u4(reinterpret_cast<ConstGlobalPtr<uint8_t>>(wrow + c));
                            for (uint32_t m_off = 0u; m_off < m_p; m_off += 8u) {
                                const uint32_t m_sub = (m_p - m_off) > 8u ? 8u : (m_p - m_off);
                                for (uint32_t m = 0u; m < m_sub; ++m) {
                                    const uint4 xv =
                                        *reinterpret_cast<ConstGlobalPtr<uint4>>(mx + (m_off + m) * kH + c);
                                    float am = mcu_fdot2_bf16(wv.x, xv.x, 0.0f);
                                    am = mcu_fdot2_bf16(wv.y, xv.y, am);
                                    am = mcu_fdot2_bf16(wv.z, xv.z, am);
                                    am = mcu_fdot2_bf16(wv.w, xv.w, am);
#pragma unroll
                                    for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                                    if (lane == 0u) s.red[m * 8u + warp] = am;
                                }
                                lds_barrier();
                                if (warp < m_sub) {
                                    float bsum = (lane < 8u) ? s.red[warp * 8u + lane] : 0.0f;
#pragma unroll
                                    for (uint32_t off = 4u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                                    if (lane == 0u) {
                                        bf16_t* ab_dst = reinterpret_cast<bf16_t*>(
                                            args.scratch + kQwen4_35bVerifyOffUnion +
                                            (m_off + warp) * kQwen4_35bVerifyGdnTokStride +
                                            kQwen4_35bVerifyGdnOffAB) +
                                            (is_a ? gdn_vh : 0u);
                                        ab_dst[row] = to_bf16(bsum);
                                    }
                                }
                                if (m_off + 8u < m_p) lds_barrier();
                            }
                        }
                        pq_count = 32u * m_p;
                        gemm_mode = kGemmLinearPack;
                    } else {
                        pq_count = 64u * m_p;
                        gemm_mode = kGemmLinearPack;
                    }
                    break;
                }
                case 9u:
                    if (ld.is_gdn) {
                        run_gdn_core_verify<kTpSize>(args, ld, m_p, s.base_epoch, s, cta, p_tid);
                        w_idx = ld.w_attn4;
                        lin_in_off = kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyGdnOffGated;
                        lin_in_m_stride = kQwen4_35bVerifyGdnTokStride / 2u;
                    } else {
                        const uint32_t pos0 = uniform_u32(args.positions != nullptr ? args.positions[0] : 0u);
                        const uint32_t posl = uniform_u32(args.positions != nullptr ? args.positions[m_p - 1u] : (m_p - 1u));
                        const uint32_t c0 = (pos0 + 1u) / args.qsa_compress_ratio;
                        const uint32_t cl = (posl + 1u) / args.qsa_compress_ratio;
                        const bool same_slot_batch = uniform_bool(
                            (args.verify_ctrl->run_count == 1u) && (m_p >= 2u) && (m_p <= 4u) &&
                            (cl <= args.qsa_top_k || c0 == cl));
                        const uint32_t q_iters = same_slot_batch ? 1u : m_p;
                        for (uint32_t m_q = 0u; m_q < q_iters; ++m_q) {
                            const uint32_t bn = same_slot_batch ? m_p : 1u;
                            const uint64_t alo = same_slot_batch ? 0x0003020100ull : static_cast<uint64_t>(m_q);
                            mcu_run_qsa_core_batch<kKvDType>(
                                args, ld, s, s.base_epoch, scalar_live_u32(cta),
                                vector_live_u32(p_tid), bn, alo, same_slot_batch);
                        }
                        w_idx = ld.w_attn3;
                        lin_in_off = kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyQsaTokOffAttnGated;
                        lin_in_m_stride = kQwen4_35bVerifyQsaTokStride / 2u;
                    }
                    lin_out_off = kQwen4_35bVerifyOffSublayer;
                    lin_out_m_stride = kH;
                    gemm_mode = kGemmLinear;
                    break;
                case 10u: {
                    float* const ar_f32_10 =
                        reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffYprime);
                    if constexpr (kTpSize > 1u) {
                        tp_allreduce_bf16_rows_f32(
                            args, sc_bf16(kQwen4_35bVerifyOffSublayer), ar_f32_10, m_p, s.base_epoch,
                            s, cta, p_tid);
                    }
                    for (uint32_t idx = cta; idx < m_p * kHc; idx += kGrid) {
                        const uint32_t m = idx >> 2u;
                        const uint32_t h = idx & 3u;
                        const bf16_t* raw = sc_bf16(h_cur_off) + m * kW + h * kH;
                        const bf16_t* sublayer = sc_bf16(kQwen4_35bVerifyOffSublayer) + m * kH;
                        const bf16_t* inj = sc_bf16(kQwen4_35bVerifyOffInject) + m * 256u;
                        bf16_t* nxt = sc_bf16(h_nxt_off) + m * kW + h * kH;
                        const bf16_t* nw =
                            static_cast<const bf16_t*>(args.params[ld.p_mlp_hc_norm].device_ptr) + h * kH;
                        bf16_t* normed = sc_bf16(kQwen4_35bVerifyOffNormed) + m * kW + h * kH;
                        const float inj_h = bf16_ptr(inj + h);
                        if constexpr (kTpSize == 1u) {
                            if (s.fused_o_proj_splits > 1u) {
                                const uint32_t warp = p_tid >> 5u;
                                const uint32_t lane = p_tid & 31u;
                                const uint32_t c0 = warp * 128u + lane * 4u;
                                const uint32_t c1 = c0 + kH / 2u;
                                const float* yps = ar_f32_10 + static_cast<size_t>(m) * 16384u;
                                float4 s0{0.0f, 0.0f, 0.0f, 0.0f};
                                float4 s1{0.0f, 0.0f, 0.0f, 0.0f};
                                const uint32_t nsp = s.fused_o_proj_splits;
                                for (uint32_t sp = 0u; sp < nsp; ++sp) {
                                    const float4 p0 = *reinterpret_cast<const float4*>(yps + sp * kH + c0);
                                    const float4 p1 = *reinterpret_cast<const float4*>(yps + sp * kH + c1);
                                    s0.x += p0.x; s0.y += p0.y; s0.z += p0.z; s0.w += p0.w;
                                    s1.x += p1.x; s1.y += p1.y; s1.z += p1.z; s1.w += p1.w;
                                }
                                exl3_detail::fwht128(s0.x, s0.y, s0.z, s0.w, lane);
                                exl3_detail::fwht128(s1.x, s1.y, s1.z, s1.w, lane);
                                const uint16_t* svh = static_cast<const uint16_t*>(
                                    args.weights[s.fused_o_proj_w].payload.exl3.svh);
                                const bf16_t sub0_b[4] = {
                                    to_bf16((s0.x * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 0u])),
                                    to_bf16((s0.y * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 1u])),
                                    to_bf16((s0.z * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 2u])),
                                    to_bf16((s0.w * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 3u])),
                                };
                                const bf16_t sub1_b[4] = {
                                    to_bf16((s1.x * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 0u])),
                                    to_bf16((s1.y * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 1u])),
                                    to_bf16((s1.z * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 2u])),
                                    to_bf16((s1.w * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 3u])),
                                };
                                const float sub0_f[4] = {
                                    bf16_ptr(&sub0_b[0]), bf16_ptr(&sub0_b[1]),
                                    bf16_ptr(&sub0_b[2]), bf16_ptr(&sub0_b[3]),
                                };
                                const float sub1_f[4] = {
                                    bf16_ptr(&sub1_b[0]), bf16_ptr(&sub1_b[1]),
                                    bf16_ptr(&sub1_b[2]), bf16_ptr(&sub1_b[3]),
                                };
                                const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + c0);
                                const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + c1);
                                const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + c0);
                                const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + c1);
                                float xv0[4], xv1[4];
                                short4_t n0, n1;
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                                    const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
                                    n0[j] = static_cast<short>(a0.data);
                                    n1[j] = static_cast<short>(a1.data);
                                    xv0[j] = bf16_ptr(&a0);
                                    xv1[j] = bf16_ptr(&a1);
                                }
                                *reinterpret_cast<short4_t*>(nxt + c0) = n0;
                                *reinterpret_cast<short4_t*>(nxt + c1) = n1;
                                const uint32_t ni_base = m * kW + h * kH;
                                mcu_rmsnorm_2048_from_regs_i8(
                                    xv0, xv1, wv0, wv1, normed,
                                    reinterpret_cast<uint8_t*>(sc_qc()) + ni_base,
                                    sc_qs() + (ni_base >> 5u),
                                    m < 4u, c0, c1, args.eps, s, p_tid);
                                lds_barrier();
                                continue;
                            }
                        }
                        const uint32_t b0 = p_tid * 4u;
                        const uint32_t b1 = b0 + kThreads * 4u;
                        const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
                        const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
                        float sub0_f[4], sub1_f[4];
                        if constexpr (kTpSize > 1u) {
                            const float4 sf0 = *reinterpret_cast<const float4*>(ar_f32_10 + m * kH + b0);
                            const float4 sf1 = *reinterpret_cast<const float4*>(ar_f32_10 + m * kH + b1);
                            sub0_f[0] = sf0.x; sub0_f[1] = sf0.y; sub0_f[2] = sf0.z; sub0_f[3] = sf0.w;
                            sub1_f[0] = sf1.x; sub1_f[1] = sf1.y; sub1_f[2] = sf1.z; sub1_f[3] = sf1.w;
                        } else {
                            const short4_t sub0 = *reinterpret_cast<const short4_t*>(sublayer + b0);
                            const short4_t sub1 = *reinterpret_cast<const short4_t*>(sublayer + b1);
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                sub0_f[j] = bf16_short(sub0[j]);
                                sub1_f[j] = bf16_short(sub1[j]);
                            }
                        }
                        const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                        const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                        float xv0[4], xv1[4];
                        short4_t n0, n1;
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                            const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
                            n0[j] = static_cast<short>(a0.data);
                            n1[j] = static_cast<short>(a1.data);
                            xv0[j] = bf16_ptr(&a0);
                            xv1[j] = bf16_ptr(&a1);
                        }
                        *reinterpret_cast<short4_t*>(nxt + b0) = n0;
                        *reinterpret_cast<short4_t*>(nxt + b1) = n1;
                        const uint32_t ni_base = m * kW + h * kH;
                        mcu_rmsnorm_2048_from_regs_i8(
                            xv0, xv1, wv0, wv1, normed,
                            reinterpret_cast<uint8_t*>(sc_qc()) + ni_base,
                            sc_qs() + (ni_base >> 5u),
                            m < 4u, b0, b1, args.eps, s, p_tid);
                        lds_barrier();
                    }
                    if constexpr (kTpSize == 1u) {
                        if (p_tid == 0u) s.fused_o_proj_splits = 0u;
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    skip_mlp_rmsnorm = true;
                    pc = 11u;
                    continue;
                }
                case 11u: {
                    if (is_final_mixer && args.wide_hidden_out != nullptr &&
                        !skip_next_hc_rmsnorm) {
                        for (uint32_t cb = cta; cb < 32u * m_p; cb += kGrid) {
                            args.wide_hidden_out[cb * kThreads + p_tid] =
                                sc_bf16(h_cur_off)[cb * kThreads + p_tid];
                        }
                    }
                    const uint32_t pn = is_final_mixer ? args.p_mixer_norm : ld.p_mlp_hc_norm;
                    if (!skip_mlp_rmsnorm && !skip_next_hc_rmsnorm) {
                        rmsnorm_strided_groups_m(
                            sc_bf16(h_cur_off), kW,
                            static_cast<const bf16_t*>(args.params[pn].device_ptr),
                            sc_bf16(kQwen4_35bVerifyOffNormed), kW,
                            m_p, kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, p_tid,
                            reinterpret_cast<uint8_t*>(sc_qc()), sc_qs());
                    }
                    skip_mlp_rmsnorm = false;
                    skip_next_hc_rmsnorm = false;
                    const uint32_t w_dn = is_final_mixer ? args.w_mixer_down : ld.w_mlp_hc_down;
                    if (!is_final_mixer) {
                        hc_inject_partials_m(
                            args.weights[ld.w_mlp_hc_inject], sc_bf16(kQwen4_35bVerifyOffNormed),
                            sc_qs(), m_p, s, cta, p_tid);
                    }
                    pq_count = (!is_hc_fast_enc(args.weights[w_dn].format)) ? (64u * m_p) : 0u;
                    w_idx = w_dn;
                    lin_in_off = kQwen4_35bVerifyOffNormed;
                    lin_out_off = kQwen4_35bVerifyOffHcLow;
                    lin_in_m_stride = kW;
                    lin_out_m_stride = 256u;
                    gemm_mode = kGemmLinear;
                    break;
                }
                case 12u:
                    w_idx = is_final_mixer ? args.w_mixer_up : ld.w_mlp_hc_up;
                    lin_in_off = kQwen4_35bVerifyOffHcLow;
                    lin_out_off = kQwen4_35bVerifyOffHcUp;
                    lin_in_m_stride = 256u;
                    lin_out_m_stride = kW;
                    gemm_mode = kGemmLinear;
                    break;
                case 13u: {
                    if (!skip_hc_mix) {
                        const bool inject_from_scales =
                            !is_final_mixer &&
                            is_hc_fast_enc(args.weights[ld.w_mlp_hc_down].format) &&
                            args.weights[ld.w_mlp_hc_down].rows == 256u &&
                            args.weights[ld.w_mlp_hc_down].cols == 8192u &&
                            is_hc_fast_enc(args.weights[ld.w_mlp_hc_up].format);
                        hc_mix_reduce_m(
                            inject_from_scales, sc_qs(), sc_bf16(kQwen4_35bVerifyOffInject),
                            sc_bf16(kQwen4_35bVerifyOffHcUp), sc_bf16(kQwen4_35bVerifyOffNormed),
                            is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bVerifyOffMixed),
                            m_p, args.ctrl, s.base_epoch, cta, p_tid);
                    }
                    skip_hc_mix = false;
                    if (is_final_mixer) {
                        pc = 99u;
                        break;
                    }
                    const bf16_t* post_norm = sc_bf16(kQwen4_35bVerifyOffMixed);
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
    const bf16_t* wr_base =
        static_cast<const bf16_t*>(args.weights[ld.w_router].payload.bf16.data);
    {
        const uint32_t sub = warp >> 2u;
        const uint32_t sub_w = warp & 3u;
        for (uint32_t r_cta = cta; r_cta < 128u; r_cta += kGrid) {
            const uint32_t e = r_cta * 2u + sub;
            const bf16_t* wr = wr_base + static_cast<uint64_t>(e) * kH;
            const uint32_t c0 = sub_w * 512u + lane * 8u;
            const uint32_t c1 = c0 + 256u;
            const uint4 wv0 = mcu_load_nt_u4(as_global(reinterpret_cast<const uint8_t*>(wr + c0)));
            const uint4 wv1 = mcu_load_nt_u4(as_global(reinterpret_cast<const uint8_t*>(wr + c1)));
            float acc[4]{0.f, 0.f, 0.f, 0.f};
            for (uint32_t m = 0u; m < m_p; ++m) {
                const bf16_t* pm = post_norm + m * kH;
                const uint4 xv0 = *reinterpret_cast<const uint4*>(pm + c0);
                const uint4 xv1 = *reinterpret_cast<const uint4*>(pm + c1);
                float am = mcu_fdot2_bf16(wv0.x, xv0.x, 0.0f);
                am = mcu_fdot2_bf16(wv0.y, xv0.y, am);
                am = mcu_fdot2_bf16(wv0.z, xv0.z, am);
                am = mcu_fdot2_bf16(wv0.w, xv0.w, am);
                am = mcu_fdot2_bf16(wv1.x, xv1.x, am);
                am = mcu_fdot2_bf16(wv1.y, xv1.y, am);
                am = mcu_fdot2_bf16(wv1.z, xv1.z, am);
                am = mcu_fdot2_bf16(wv1.w, xv1.w, am);
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                    am += __shfl_down(am, off, 32);
                acc[m] = am;
            }
            if (lane == 0u) {
                for (uint32_t m = 0u; m < m_p; ++m) s.red[m * 8u + warp] = acc[m];
            }
            lds_barrier();
            if (p_tid < m_p * 2u) {
                const uint32_t m = p_tid >> 1u;
                const uint32_t sub_o = p_tid & 1u;
                const uint32_t b = m * 8u + sub_o * 4u;
                args.verify_ctrl->router_logits[m][r_cta * 2u + sub_o] =
                    s.red[b] + s.red[b + 1u] + s.red[b + 2u] + s.red[b + 3u];
            }
            if (r_cta + kGrid < 128u) lds_barrier();
        }
    }
    if (cta < m_p && ld.w_shared_gate != runtime::kNoWeight) {
        const bf16_t* ws = static_cast<const bf16_t*>(args.weights[ld.w_shared_gate].payload.bf16.data);
        const bf16_t* pm = post_norm + cta * kH;
        const uint32_t c = warp * 256u + lane * 8u;
        const uint4 wv = *reinterpret_cast<const uint4*>(ws + c);
        const uint4 xv = *reinterpret_cast<const uint4*>(pm + c);
        float sg_acc = mcu_fdot2_bf16(wv.x, xv.x, 0.0f);
        sg_acc = mcu_fdot2_bf16(wv.y, xv.y, sg_acc);
        sg_acc = mcu_fdot2_bf16(wv.z, xv.z, sg_acc);
        sg_acc = mcu_fdot2_bf16(wv.w, xv.w, sg_acc);
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) sg_acc += __shfl_down(sg_acc, off, 32);
        lds_barrier();
        if (lane == 0u) s.red[warp] = sg_acc;
        lds_barrier();
        if (warp == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 4u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) args.verify_ctrl->shared_logit[cta] = bsum;
        }
    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    pc = 14u;
                    continue;
                }
                case 14u: {
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    if (cta == 0u) {
                        for (uint32_t m = warp; m < m_p; m += 8u) {
                            top8_select_one_warp(
                                args, args.verify_ctrl->router_logits[m],
                                args.verify_ctrl->sel_expert[m],
                                args.verify_ctrl->sel_weight[m], lane);
                        }
                        uint32_t tid_r = p_tid;
                        asm volatile("" : "+v"(tid_r));
                        group_verify_routes<kEp2>(*args.verify_ctrl, s.u.routes, m_p,
                                                  args.expert_begin, args.local_experts, tid_r);
                        if (p_tid == 0u && m_p <= 4u) {
                            const uint32_t uc = args.verify_ctrl->unique_count;
                            uint32_t wp = 0u;
                            for (uint32_t target = m_p; target > 1u; --target) {
                                for (uint32_t i = wp; i < uc; ++i) {
                                    if (args.verify_ctrl->unique_pair_count[i] == target) {
                                        if (i != wp) {
                                            const int32_t te = args.verify_ctrl->unique_expert_id[wp];
                                            const uint32_t tc = args.verify_ctrl->unique_pair_count[wp];
                                            args.verify_ctrl->unique_expert_id[wp] = args.verify_ctrl->unique_expert_id[i];
                                            args.verify_ctrl->unique_pair_count[wp] = target;
                                            args.verify_ctrl->unique_expert_id[i] = te;
                                            args.verify_ctrl->unique_pair_count[i] = tc;
                                            for (uint32_t j = 0u; j < 4u; ++j) {
                                                const uint8_t tm = args.verify_ctrl->unique_pair_m[wp][j];
                                                const uint8_t tk = args.verify_ctrl->unique_pair_k[wp][j];
                                                args.verify_ctrl->unique_pair_m[wp][j] = args.verify_ctrl->unique_pair_m[i][j];
                                                args.verify_ctrl->unique_pair_k[wp][j] = args.verify_ctrl->unique_pair_k[i][j];
                                                args.verify_ctrl->unique_pair_m[i][j] = tm;
                                                args.verify_ctrl->unique_pair_k[i][j] = tk;
                                            }
                                        }
                                        ++wp;
                                    }
                                }
                            }
                        }
                        if (p_tid == 0u) {
                            __scoped_atomic_store_n(&args.ctrl->queue_p1, kGrid, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                            __scoped_atomic_store_n(&args.ctrl->queue_p2, kGrid, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                        }
                    } else if (m_p <= 16u) {
                        int32_t* sel_lds = reinterpret_cast<int32_t*>(s.red);
                        float* w_lds_tmp = s.red + 128u;
                        for (uint32_t m = warp; m < m_p; m += 8u) {
                            top8_select_one_warp(
                                args, args.verify_ctrl->router_logits[m],
                                sel_lds + m * 8u, w_lds_tmp + m * 8u, lane);
                        }
                        lds_barrier();
                        const bf16_t* post_norm = sc_bf16(kQwen4_35bVerifyOffMixed);
                        const uint32_t total_routed_pq = m_p * kTopK * 2u * 16u;
                        const uint32_t total_shared_pq =
                            (ld.w_shared_gate_proj != runtime::kNoWeight) ? (m_p * 32u) : 0u;
                        const uint32_t total_all_pq = total_routed_pq + total_shared_pq;
                        for (uint32_t gw = (cta - 1u) * 8u + warp; gw < total_all_pq; gw += (kGrid - 1u) * 8u) {
                            if (gw < total_routed_pq) {
                                const uint32_t pair_slot = gw >> 5u;
                                const uint32_t rem = gw & 31u;
                                const bool is_up = (rem >= 16u);
                                const uint32_t kc = rem & 15u;
                                const uint32_t m = pair_slot >> 3u;
                                const uint32_t qw = is_up ? ld.w_up_experts : ld.w_gate_experts;
                                const auto& pw = args.weights[qw];
                                if (pw.format != kEncBf16) {
                                    const uint32_t raw_eid = static_cast<uint32_t>(sel_lds[pair_slot]);
                                    if constexpr (kEp2) {
                                        if (raw_eid < args.expert_begin ||
                                            raw_eid >= args.expert_begin + args.local_experts) {
                                            continue;
                                        }
                                    }
                                    const uint32_t exp_id = kEp2 ? (raw_eid - args.expert_begin) : raw_eid;
                                    const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                                        static_cast<const uint8_t*>(pw.payload.exl3.suh) +
                                        static_cast<uint64_t>(exp_id) * pw.payload.exl3.suh_batch_stride_bytes);
                                    quantize_128_chunk_suh(
                                        post_norm + m * kH, nullptr, suh, kc, lane, false,
                                        sc_qc() + gw * 32u, sc_qs() + gw);
                                }
                            } else {
                                const uint32_t rel = gw - total_routed_pq;
                                const bool is_up = (rel >= m_p * 16u);
                                const uint32_t rel2 = is_up ? (rel - m_p * 16u) : rel;
                                const uint32_t m = rel2 >> 4u;
                                const uint32_t kc = rel2 & 15u;
                                const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
                                if (sw.format != kEncBf16) {
                                    const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
                                    quantize_128_chunk_suh(
                                        post_norm + m * kH, nullptr, suh, kc, lane, true,
                                        sc_qc() + gw * 32u, sc_qs() + gw);
                                }
                            }
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    if (m_p > 16u) {
                        const bf16_t* post_norm = sc_bf16(kQwen4_35bVerifyOffMixed);
                        const uint32_t total_routed_pq = m_p * kTopK * 2u * 16u;
                        const uint32_t total_shared_pq =
                            (ld.w_shared_gate_proj != runtime::kNoWeight) ? (m_p * 32u) : 0u;
                        const uint32_t total_all_pq = total_routed_pq + total_shared_pq;
                        for (uint32_t gw = cta * 8u + warp; gw < total_all_pq; gw += kGrid * 8u) {
                            if (gw < total_routed_pq) {
                                const uint32_t pair_slot = gw >> 5u;
                                const uint32_t rem = gw & 31u;
                                const bool is_up = (rem >= 16u);
                                const uint32_t kc = rem & 15u;
                                const uint32_t m = pair_slot >> 3u;
                                const uint32_t k_i = pair_slot & 7u;
                                const uint32_t qw = is_up ? ld.w_up_experts : ld.w_gate_experts;
                                const auto& pw = args.weights[qw];
                                if (pw.format != kEncBf16) {
                                    const uint32_t raw_eid =
                                        static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][k_i]);
                                    const uint32_t exp_id = kEp2 ? (raw_eid - args.expert_begin) : raw_eid;
                                    const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                                        static_cast<const uint8_t*>(pw.payload.exl3.suh) +
                                        static_cast<uint64_t>(exp_id) * pw.payload.exl3.suh_batch_stride_bytes);
                                    quantize_128_chunk_suh(
                                        post_norm + m * kH, nullptr, suh, kc, lane, false,
                                        sc_qc() + gw * 32u, sc_qs() + gw);
                                }
                            } else {
                                const uint32_t rel = gw - total_routed_pq;
                                const bool is_up = (rel >= m_p * 16u);
                                const uint32_t rel2 = is_up ? (rel - m_p * 16u) : rel;
                                const uint32_t m = rel2 >> 4u;
                                const uint32_t kc = rel2 & 15u;
                                const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
                                if (sw.format != kEncBf16) {
                                    const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
                                    quantize_128_chunk_suh(
                                        post_norm + m * kH, nullptr, suh, kc, lane, true,
                                        sc_qc() + gw * 32u, sc_qs() + gw);
                                }
                            }
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    gemm_mode = kGemmMoeP1;
                    break;
                }
                case 15u: {
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    constexpr uint32_t p2_chunks = kMoeNb;
                    constexpr uint32_t p2_shift = kP2ChunkShift;
                    const uint32_t total_p2_pq =
                        (args.weights[ld.w_down_experts].format != kEncBf16) ? (m_p * kTopK * p2_chunks) : 0u;
                    const uint32_t total_sd_pq =
                        (ld.w_shared_down_proj != runtime::kNoWeight &&
                         args.weights[ld.w_shared_down_proj].format != kEncBf16) ? (m_p * 4u) : 0u;
                    const uint32_t total_pq15 = total_p2_pq + total_sd_pq;
                    if (total_pq15 > 0u) {
                        for (uint32_t gw = cta * 8u + warp; gw < total_pq15; gw += kGrid * 8u) {
                            if (gw < total_p2_pq) {
                                const uint32_t pair_slot = gw >> p2_shift;
                                const uint32_t kc = gw & (p2_chunks - 1u);
                                const uint32_t m = pair_slot >> 3u;
                                const uint32_t k_i = pair_slot & 7u;
                                const uint32_t raw_eid =
                                    static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][k_i]);
                                if constexpr (kEp2) {
                                    if (raw_eid < args.expert_begin ||
                                        raw_eid >= args.expert_begin + args.local_experts) {
                                        continue;
                                    }
                                }
                                const uint32_t exp_id = kEp2 ? (raw_eid - args.expert_begin) : raw_eid;
                                const auto& dw = args.weights[ld.w_down_experts];
                                const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                                    static_cast<const uint8_t*>(dw.payload.exl3.suh) +
                                    static_cast<uint64_t>(exp_id) * dw.payload.exl3.suh_batch_stride_bytes);
                                quantize_128_chunk_suh(
                                    sc_bf16(kQwen4_35bVerifyOffMoeRoutedGate) + pair_slot * kMoeInter,
                                    sc_bf16(kQwen4_35bVerifyOffMoeRoutedUp) + pair_slot * kMoeInter,
                                    suh, kc, lane, false,
                                    sc_qc() + gw * 32u, sc_qs() + gw);
                            } else {
                                const uint32_t sw_i = gw - total_p2_pq;
                                const uint32_t m = sw_i >> 2u;
                                const uint32_t kc = sw_i & 3u;
                                const auto& sdw = args.weights[ld.w_shared_down_proj];
                                if (kc < (sdw.cols >> 7u)) {
                                    const uint16_t* suh = static_cast<const uint16_t*>(sdw.payload.exl3.suh);
                                    quantize_128_chunk_suh(
                                        sc_bf16(kQwen4_35bVerifyOffMoeSharedGate) + m * kI,
                                        sc_bf16(kQwen4_35bVerifyOffMoeSharedUp) + m * kI,
                                        suh, kc, lane, true,
                                        sc_qc() + gw * 32u, sc_qs() + gw);
                                }
                            }
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    gemm_mode = kGemmMoeP2;
                    break;
                }
                case 16u: {
                    bf16_t* routed_out = sc_bf16(kQwen4_35bVerifyOffMoeRoutedOut);
                    bf16_t* shared_out = sc_bf16(kQwen4_35bVerifyOffMoeSharedOut);
                    bf16_t* h_cur = sc_bf16(h_cur_off);
                    bf16_t* h_nxt = sc_bf16(h_nxt_off);
                    const bf16_t* inj = sc_bf16(kQwen4_35bVerifyOffInject);
                    const bool next_is_final = (li + 1u == args.layer_count);
                    const bool next_has_ple =
                        !next_is_final &&
                        (args.layers[li + 1u].has_ple != 0u && args.ple_external != nullptr);
                    const bool has_shared = (ld.w_shared_gate_proj != runtime::kNoWeight);
                    bf16_t* const sublayer = sc_bf16(kQwen4_35bVerifyOffSublayer);
                    float* const ar_f32_16 =
                        reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffYprime);
                    if constexpr (kTpSize > 1u) {
                        for (uint32_t idx = cta; idx < m_p * 8u; idx += kGrid) {
                            const uint32_t m = idx >> 3u;
                            const uint32_t f = (idx & 7u) * kThreads + p_tid;
                            const bf16_t* ro_m = routed_out + m * kTopK * kH;
                            float acc = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < kTopK; ++j) {
                                if constexpr (kEp2) {
                                    const uint32_t raw_eid =
                                        static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][j]);
                                    if (raw_eid < args.expert_begin ||
                                        raw_eid >= args.expert_begin + args.local_experts) {
                                        continue;
                                    }
                                }
                                acc = __fmaf_rn(args.verify_ctrl->sel_weight[m][j],
                                                bf16_ptr(ro_m + j * kH + f), acc);
                            }
                            if (has_shared) {
                                const float sg = 1.0f / (1.0f + __expf(-args.verify_ctrl->shared_logit[m]));
                                acc = __fmaf_rn(sg, bf16_ptr(shared_out + m * kH + f), acc);
                            }
                            sublayer[m * kH + f] = to_bf16(acc);
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                        tp_allreduce_bf16_rows_f32(args, sublayer, ar_f32_16, m_p, s.base_epoch, s, cta, p_tid);
                    }
                    if (!next_has_ple) {
                        for (uint32_t idx = cta; idx < m_p * kHc; idx += kGrid) {
                            const uint32_t m = idx >> 2u;
                            const uint32_t h = idx & 3u;
                            const uint32_t b0 = p_tid * 4u;
                            const uint32_t b1 = b0 + kThreads * 4u;
                            float sub0_f[4], sub1_f[4];
                            if constexpr (kTpSize > 1u) {
                                const float4 sf0 = *reinterpret_cast<const float4*>(ar_f32_16 + m * kH + b0);
                                const float4 sf1 = *reinterpret_cast<const float4*>(ar_f32_16 + m * kH + b1);
                                sub0_f[0] = sf0.x; sub0_f[1] = sf0.y; sub0_f[2] = sf0.z; sub0_f[3] = sf0.w;
                                sub1_f[0] = sf1.x; sub1_f[1] = sf1.y; sub1_f[2] = sf1.z; sub1_f[3] = sf1.w;
                            } else {
                                float acc0[4]{0.f, 0.f, 0.f, 0.f};
                                float acc1[4]{0.f, 0.f, 0.f, 0.f};
                                const bf16_t* ro_m = routed_out + m * kTopK * kH;
                                for (uint32_t e = 0u; e < kTopK; ++e) {
                                    const float ew = args.verify_ctrl->sel_weight[m][e];
                                    const short4_t r0 = *reinterpret_cast<const short4_t*>(ro_m + e * kH + b0);
                                    const short4_t r1 = *reinterpret_cast<const short4_t*>(ro_m + e * kH + b1);
#pragma unroll
                                    for (uint32_t j = 0u; j < 4u; ++j) {
                                        acc0[j] = __fmaf_rn(ew, bf16_short(r0[j]), acc0[j]);
                                        acc1[j] = __fmaf_rn(ew, bf16_short(r1[j]), acc1[j]);
                                    }
                                }
                                const float sg = 1.0f / (1.0f + __expf(-args.verify_ctrl->shared_logit[m]));
                                const short4_t sh0 =
                                    *reinterpret_cast<const short4_t*>(shared_out + m * kH + b0);
                                const short4_t sh1 =
                                    *reinterpret_cast<const short4_t*>(shared_out + m * kH + b1);
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    const bf16_t s0_v =
                                        to_bf16(__fmaf_rn(sg, bf16_short(sh0[j]), acc0[j]));
                                    const bf16_t s1_v =
                                        to_bf16(__fmaf_rn(sg, bf16_short(sh1[j]), acc1[j]));
                                    sub0_f[j] = bf16_ptr(&s0_v);
                                    sub1_f[j] = bf16_ptr(&s1_v);
                                }
                            }
                            const short4_t raw0 =
                                *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b0);
                            const short4_t raw1 =
                                *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b1);
                            const uint32_t next_pn = next_is_final
                                ? args.p_mixer_norm
                                : args.layers[li + 1u].p_attn_hc_norm;
                            const bf16_t* nw =
                                static_cast<const bf16_t*>(args.params[next_pn].device_ptr) + h * kH;
                            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                            const float inj_h = bf16_ptr(inj + m * 256u + h);
                            float xv0[4], xv1[4];
                            short4_t n0, n1;
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t a0 =
                                    to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                                const bf16_t a1 =
                                    to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                xv0[j] = bf16_ptr(&a0);
                                xv1[j] = bf16_ptr(&a1);
                            }
                            *reinterpret_cast<short4_t*>(h_nxt + m * kW + h * kH + b0) = n0;
                            *reinterpret_cast<short4_t*>(h_nxt + m * kW + h * kH + b1) = n1;
                            if (next_is_final && args.wide_hidden_out != nullptr) {
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + m * kW + h * kH + b0) = n0;
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + m * kW + h * kH + b1) = n1;
                            }
                            bf16_t* normed = sc_bf16(kQwen4_35bVerifyOffNormed) + m * kW + h * kH;
                            const uint32_t ni_base = m * kW + h * kH;
                            mcu_rmsnorm_2048_from_regs_i8(
                                xv0, xv1, wv0, wv1, normed,
                                reinterpret_cast<uint8_t*>(sc_qc()) + ni_base,
                                sc_qs() + (ni_base >> 5u),
                                m < 4u, b0, b1, args.eps, s, p_tid);
                            lds_barrier();
                        }
                        skip_next_hc_rmsnorm = true;
                    } else {
                        for (uint32_t idx = cta; idx < m_p * 8u; idx += kGrid) {
                            const uint32_t m = idx >> 3u;
                            const uint32_t f = (idx & 7u) * kThreads + p_tid;
                            float sub_f;
                            if constexpr (kTpSize > 1u) {
                                sub_f = ar_f32_16[m * kH + f];
                            } else {
                                const bf16_t* ro_m = routed_out + m * kTopK * kH;
                                float acc = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < kTopK; ++j)
                                    acc = __fmaf_rn(args.verify_ctrl->sel_weight[m][j],
                                                    bf16_ptr(ro_m + j * kH + f), acc);
                                const float sg = 1.0f / (1.0f + __expf(-args.verify_ctrl->shared_logit[m]));
                                acc = __fmaf_rn(sg, bf16_ptr(shared_out + m * kH + f), acc);
                                const bf16_t sub_bf = to_bf16(acc);
                                sub_f = bf16_ptr(&sub_bf);
                            }
                            const bf16_t* inj_m = inj + m * 256u;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const uint32_t off = m * kW + h * kH + f;
                                h_nxt[off] = to_bf16(bf16_ptr(h_cur + off) + sub_f * bf16_ptr(inj_m + h));
                            }
                        }
                        skip_next_hc_rmsnorm = false;
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    if (ld.tap_index < kQwen4_35bMaxTaps &&
                        args.tap_outputs[ld.tap_index] != nullptr) {
                        for (uint32_t idx = cta; idx < m_p * 8u; idx += kGrid) {
                            const uint32_t m = idx >> 3u;
                            const uint32_t f = (idx & 7u) * kThreads + p_tid;
                            const bf16_t* h_layer = sc_bf16(h_cur_off) + m * kW + f;
                            const float sum =
                                bf16_ptr(h_layer) +
                                bf16_ptr(h_layer + kH) +
                                bf16_ptr(h_layer + 2u * kH) +
                                bf16_ptr(h_layer + 3u * kH);
                            args.tap_outputs[ld.tap_index][m * kH + f] = to_bf16(sum * 0.25f);
                        }
                    }
                    pc = 99u;
                    break;
                }
                default:
                    pc = 99u;
                    break;
            }

            if (pc == 99u) break;

            if (pq_count > 0u) {
                const uint32_t warp = p_tid >> 5u;
                const uint32_t lane = p_tid & 31u;
                for (uint32_t gw = cta * 8u + warp; gw < pq_count; gw += kGrid * 8u) {
                    uint32_t qw = runtime::kNoWeight, qkc = 0u, m = 0u;
                    const bf16_t* qin = nullptr;
                    if (pc == 0u) {
                        const uint32_t is_val = (gw >= 16u * m_p) ? 1u : 0u;
                        const uint32_t rel = is_val ? (gw - 16u * m_p) : gw;
                        m = rel >> 4u;
                        qkc = rel & 15u;
                        qw = is_val ? ld.w_ple_val : ld.w_ple_key;
                        qin = args.ple_external + m * kH;
                    } else if (pc == 3u || pc == 11u) {
                        m = gw >> 6u;
                        qkc = gw & 63u;
                        qw = is_final_mixer ? args.w_mixer_down
                            : (pc == 3u ? ld.w_attn_hc_down : ld.w_mlp_hc_down);
                        qin = sc_bf16(kQwen4_35bVerifyOffNormed) + m * kW;
                    } else {
                        const uint32_t slot_id = gw / (16u * m_p);
                        const uint32_t rel = gw % (16u * m_p);
                        m = rel >> 4u;
                        qkc = rel & 15u;
                        qw = ld.is_gdn
                            ? ((slot_id == 0u) ? ld.w_attn0 : ld.w_attn1)
                            : ((slot_id == 0u) ? ld.w_attn0
                                : ((slot_id == 1u) ? ld.w_attn1
                                    : ((slot_id == 2u) ? ld.w_attn2 : ld.w_attn4)));
                        qin = sc_bf16(kQwen4_35bVerifyOffMixed) + m * kH;
                    }
                    const auto& pw = args.weights[qw];
                    if (pw.format != kEncBf16) {
                        const uint16_t* suh = static_cast<const uint16_t*>(pw.payload.exl3.suh);
                        quantize_128_chunk_suh(
                            qin, nullptr, suh, qkc, lane, true,
                            sc_qc() + gw * 32u, sc_qs() + gw);
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, p_tid);
            }

            const uint32_t gm_u = uniform_u32(static_cast<uint32_t>(gemm_mode));
            const bool is_linear = (gm_u == static_cast<uint32_t>(kGemmLinear));
            const bool is_linear_pack = (gm_u == static_cast<uint32_t>(kGemmLinearPack));
            const bool is_moe_p1 = (gm_u == static_cast<uint32_t>(kGemmMoeP1));
            const bool is_moe_p2 = (gm_u == static_cast<uint32_t>(kGemmMoeP2));
            float* yprime_split = reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffYprime);

            const uint32_t w_idx_u = uniform_u32(w_idx);
            ConstGlobalPtr<runtime::WeightSlot> weights_g = as_global(args.weights);
            if (is_linear && uniform_bool(is_hc_fast_enc(weights_g[w_idx_u].format))) {
                const uint32_t lin_in_off_u = uniform_u32(lin_in_off);
                const uint32_t lin_out_off_u = uniform_u32(lin_out_off);
                const bool fast_hc_inj = uniform_bool(
                    (pc == 3u || pc == 11u) &&
                    weights_g[w_idx_u].rows == 256u && weights_g[w_idx_u].cols == 8192u);
                const uint32_t up_w_u = uniform_u32(is_final_mixer ? args.w_mixer_up
                    : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up));
                const bool up_fast_ok = fast_hc_inj && uniform_bool(is_hc_fast_enc(weights_g[up_w_u].format));
                if (up_fast_ok) {
                    const bf16_t* lin_in = (lin_in_off_u == kExtPleIn) ? args.ple_external : sc_bf16(lin_in_off_u);
                    bf16_t* lin_out = (lin_out_off_u == kExtFinalOut) ? args.final_hidden_out : sc_bf16(lin_out_off_u);
                    hc_down_fast_m(
                        weights_g[w_idx_u], lin_in,
                        reinterpret_cast<const uint8_t*>(sc_qc()), sc_qs(),
                        lin_out, m_p, s, cta, p_tid);
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    hc_up_mix_fast_m(
                        weights_g[up_w_u], lin_out, sc_bf16(kQwen4_35bVerifyOffNormed),
                        sc_qs(), sc_bf16(kQwen4_35bVerifyOffInject),
                        is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bVerifyOffMixed),
                        !is_final_mixer, m_p, s, cta, p_tid);
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    skip_hc_mix = true;
                    pc = (pc == 3u) ? 5u : 13u;
                    continue;
                }
                const bf16_t* lin_in = (lin_in_off_u == kExtPleIn) ? args.ple_external : sc_bf16(lin_in_off_u);
                bf16_t* lin_out = (lin_out_off_u == kExtFinalOut) ? args.final_hidden_out : sc_bf16(lin_out_off_u);
                bf16_linear_all_ctas_m(
                    weights_g[w_idx_u], lin_in, lin_in_m_stride, lin_out, lin_out_m_stride, m_p, cta, p_tid);
                grid_barrier(args.ctrl, s.base_epoch, p_tid);
                if (pc == 3u || pc == 11u) {
                    const uint32_t up_w = uniform_u32(is_final_mixer ? args.w_mixer_up
                        : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up));
                    hc_inject_finish_and_silu_m(
                        !is_final_mixer, false, args.weights[up_w],
                        sc_bf16(kQwen4_35bVerifyOffHcLow), sc_bf16(kQwen4_35bVerifyOffInject),
                        sc_qc(), sc_qs(), m_p, args.ctrl, s.base_epoch, cta, p_tid);
                    ++pc;
                    continue;
                }
            } else if (gm_u != static_cast<uint32_t>(kGemmNone)) {
                uint32_t lin_n = 0u, lin_k = 0u, lin_nblocks = 0u, lin_kchunks = 0u, lin_ksplits = 1u;
                uint32_t total_tasks = 0u;
                uint32_t moe_full = 0u, moe_rem = 0u, moe_routed_split = 1u;
                if (is_linear) {
                    lin_n = args.weights[w_idx].rows;
                    lin_k = args.weights[w_idx].cols;
                    lin_nblocks = lin_n >> 7u;
                    lin_kchunks = lin_k >> 7u;
                    if (lin_nblocks >= 8u && lin_nblocks <= 16u && lin_kchunks >= 8u) {
                        lin_ksplits = kGrid / lin_nblocks;
                        if (lin_ksplits > (lin_kchunks >> 1u)) lin_ksplits = (lin_kchunks >> 1u);
                        const uint32_t max_yprime_splits = 16384u / lin_n;
                        if (lin_ksplits > max_yprime_splits) lin_ksplits = max_yprime_splits;
                        if (lin_ksplits == 0u) lin_ksplits = 1u;
                    }
                    total_tasks = lin_nblocks * lin_ksplits;
                } else if (is_linear_pack) {
                    constexpr uint32_t gdn_qkv_nb = 2u * kGdnKeyHeads + kGdnValHeads;
                    constexpr uint32_t gdn_z_nb = kGdnValHeads;
                    constexpr uint32_t qsa_q_nb = kQsaQHeads * 4u;
                    constexpr uint32_t qsa_kv_nb = kQsaKvHeads * 2u;
                    const bool z_split2 =
                        (kGrid >= 128u) &&
                        ld.is_gdn &&
                        (args.weights[ld.w_attn1].format != kEncBf16) &&
                        (args.weights[ld.w_attn1].rows == kQwen4_35bGdnValFeat) &&
                        (args.weights[ld.w_attn1].cols == kH);
                    total_tasks = (pc == 0u)
                        ? 80u
                        : (ld.is_gdn ? (z_split2 ? 128u : (gdn_qkv_nb + gdn_z_nb))
                                     : (qsa_q_nb + 2u * qsa_kv_nb + 5u));
                } else if (is_moe_p1) {
                    constexpr uint32_t moe_nb = kMoeInter >> 7u;
                    const uint32_t routed_tasks = args.verify_ctrl->unique_count * (2u * moe_nb);
                    const uint32_t shared_tasks =
                        (ld.w_shared_gate_proj != runtime::kNoWeight) ? 8u : 0u;
                    moe_full = shared_tasks;
                    total_tasks = shared_tasks + routed_tasks;
                } else if (is_moe_p2) {
                    const uint32_t p2_routed = args.verify_ctrl->unique_count * 16u;
                    const uint32_t shared_tasks =
                        (ld.w_shared_down_proj != runtime::kNoWeight) ? 16u : 0u;
                    moe_full = shared_tasks;
                    total_tasks = shared_tasks + p2_routed;
                }

                if (p_tid == 0u) {
                    s.cfg_lin_n = lin_n;
                    s.cfg_lin_nblocks = lin_nblocks;
                    s.cfg_lin_kchunks = lin_kchunks;
                    s.cfg_lin_ksplits = lin_ksplits;
                    s.cfg_total_tasks = total_tasks;
                    s.cfg_moe_full = moe_full;
                    s.cfg_moe_rem = moe_rem;
                    s.cfg_moe_routed_split = moe_routed_split;
                    s.cfg_w_idx = w_idx;
                    s.cfg_lin_in_off = lin_in_off;
                    s.cfg_lin_in_m_stride = lin_in_m_stride;
                    s.cfg_lin_out_off = lin_out_off;
                    s.cfg_lin_out_m_stride = lin_out_m_stride;
                }
                lds_barrier();
                const uint32_t total_tasks_u = uniform_u32(s.cfg_total_tasks);
                const bool use_dyn_moe = uniform_bool((is_moe_p1 || is_moe_p2) && (total_tasks_u > kGrid));
                auto next_task = [&](uint32_t cur_task) -> uint32_t {
                    if (use_dyn_moe) {
                        if (p_tid == 0u) {
                            uint32_t* qptr = is_moe_p1 ? &args.ctrl->queue_p1 : &args.ctrl->queue_p2;
                            s.tile = __scoped_atomic_fetch_add(qptr, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                        }
                        lds_barrier();
                        return uniform_u32(s.tile);
                    }
                    return cur_task + kGrid;
                };
                for (uint32_t task = cta; task < total_tasks_u; task = next_task(task)) {
                    uint32_t task_w = runtime::kNoWeight;
                    uint32_t task_exp = 0u;
                    uint32_t task_nb = 0u;
                    uint32_t task_m_count = m_p;
                    uint32_t kc0 = 0u, kc1 = 0u;
                    const bf16_t* task_in = (s.cfg_lin_in_off == kExtPleIn) ? args.ple_external : sc_bf16(s.cfg_lin_in_off);
                    const bf16_t* task_up = nullptr;
                    bf16_t* task_out = (s.cfg_lin_out_off == kExtFinalOut) ? args.final_hidden_out : sc_bf16(s.cfg_lin_out_off);
                    float* task_partial = s.u.exl3.accum;
                    uint32_t partial_m_stride = 128u;
                    bool do_rotate = true;
                    bool active = true;

                    if (is_linear) {
                        const uint32_t c_n = s.cfg_lin_n;
                        const uint32_t c_nb = s.cfg_lin_nblocks;
                        const uint32_t c_kc = s.cfg_lin_kchunks;
                        const uint32_t c_ks = s.cfg_lin_ksplits;
                        const bool c_sp = (c_ks > 1u);
                        task_w = s.cfg_w_idx;
                        task_nb = task % c_nb;
                        const uint32_t sp = task / c_nb;
                        kc0 = c_sp ? ((sp * c_kc) / c_ks) : 0u;
                        kc1 = c_sp ? (((sp + 1u) * c_kc) / c_ks) : c_kc;
                        if (c_sp) {
                            task_partial = yprime_split + sp * c_n + task_nb * 128u;
                            partial_m_stride = 16384u;
                            do_rotate = false;
                        }
                        const uint32_t qbase_offset =
                            (pc == 4u || pc == 12u) ? 2u : c_kc;
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = p_tid * qbase_offset;
                            s.u.exl3.out_off_lds[p_tid] = p_tid * s.cfg_lin_out_m_stride;
                        }
                    } else if (is_linear_pack) {
                        uint32_t q_base_off = 0u;
                        uint32_t out_m_stride = kH;
                        if (pc == 0u) {
                            const bool is_v = (task >= 64u);
                            task_w = is_v ? ld.w_ple_val : ld.w_ple_key;
                            task_nb = is_v ? (task - 64u) : task;
                            task_out = reinterpret_cast<bf16_t*>(
                                args.scratch + kQwen4_35bVerifyOffUnion +
                                (is_v ? kQwen4_35bVerifyPleOffVal : kQwen4_35bVerifyPleOffKey));
                            out_m_stride = kQwen4_35bVerifyPleTokStride / 2u;
                            q_base_off = is_v ? (16u * m_p) : 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        } else if (ld.is_gdn) {
                            constexpr uint32_t gdn_qkv_nb = 2u * kGdnKeyHeads + kGdnValHeads;
                            const bool z_split2 =
                                (kGrid >= 128u) &&
                                (args.weights[ld.w_attn1].format != kEncBf16) &&
                                (args.weights[ld.w_attn1].rows == kQwen4_35bGdnValFeat) &&
                                (args.weights[ld.w_attn1].cols == kH);
                            if (task < gdn_qkv_nb) {
                                task_w = ld.w_attn0;
                                task_nb = task;
                                task_out = reinterpret_cast<bf16_t*>(
                                    args.scratch + kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyGdnOffQkv);
                                out_m_stride = kQwen4_35bVerifyGdnTokStride / 2u;
                                q_base_off = 0u;
                                kc1 = args.weights[task_w].cols >> 7u;
                            } else if (z_split2) {
                                const uint32_t u = task - 64u;
                                const uint32_t sp = u >> 5u;
                                task_w = ld.w_attn1;
                                task_nb = u & 31u;
                                q_base_off = 16u * m_p;
                                kc0 = sp * 8u;
                                kc1 = kc0 + 8u;
                                task_partial = yprime_split + u * 128u;
                                partial_m_stride = 8192u;
                                do_rotate = false;
                            } else {
                                task_w = ld.w_attn1;
                                task_nb = task - gdn_qkv_nb;
                                task_out = reinterpret_cast<bf16_t*>(
                                    args.scratch + kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyGdnOffZ);
                                out_m_stride = kQwen4_35bVerifyGdnTokStride / 2u;
                                q_base_off = 16u * m_p;
                                kc1 = args.weights[task_w].cols >> 7u;
                            }
                        } else {
                            constexpr uint32_t qsa_q_nb = kQsaQHeads * 4u;
                            constexpr uint32_t qsa_kv_nb = kQsaKvHeads * 2u;
                            constexpr uint32_t qsa_k_end = qsa_q_nb + qsa_kv_nb;
                            constexpr uint32_t qsa_v_end = qsa_k_end + qsa_kv_nb;
                            uint32_t slot_id = 0u;
                            uint32_t tok_off = 0u;
                            if (task < qsa_q_nb) {
                                task_w = ld.w_attn0;
                                task_nb = task;
                                tok_off = kQwen4_35bVerifyQsaTokOffQproj;
                                slot_id = 0u;
                            } else if (task < qsa_k_end) {
                                task_w = ld.w_attn1;
                                task_nb = task - qsa_q_nb;
                                tok_off = kQwen4_35bVerifyQsaTokOffKRaw;
                                slot_id = 1u;
                            } else if (task < qsa_v_end) {
                                task_w = ld.w_attn2;
                                task_nb = task - qsa_k_end;
                                tok_off = kQwen4_35bVerifyQsaTokOffVRaw;
                                slot_id = 2u;
                            } else {
                                task_w = ld.w_attn4;
                                task_nb = task - qsa_v_end;
                                tok_off = kQwen4_35bVerifyQsaTokOffIdxQk;
                                slot_id = 3u;
                            }
                            task_out = reinterpret_cast<bf16_t*>(
                                args.scratch + kQwen4_35bVerifyOffUnion + tok_off);
                            out_m_stride = kQwen4_35bVerifyQsaTokStride / 2u;
                            q_base_off = slot_id * 16u * m_p;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = q_base_off + p_tid * 16u;
                            s.u.exl3.in_off_lds[p_tid] = p_tid * s.cfg_lin_in_m_stride;
                            s.u.exl3.out_off_lds[p_tid] = p_tid * out_m_stride;
                        }
                    } else if (is_moe_p1) {
                        constexpr uint32_t moe_nb = kMoeInter >> 7u;
                        constexpr uint32_t tasks_per_u = 2u * moe_nb;
                        const uint32_t shared_tasks = s.cfg_moe_full;
                        const uint32_t total_routed_pq = m_p * kTopK * 2u * 16u;
                        if (task < shared_tasks) {
                            const bool is_up = (task >= 4u);
                            task_nb = task & 3u;
                            task_w = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                            if (task_nb >= (args.weights[task_w].rows >> 7u)) {
                                active = false;
                            }
                            task_in = sc_bf16(kQwen4_35bVerifyOffMixed);
                            task_out = sc_bf16(
                                is_up ? kQwen4_35bVerifyOffMoeSharedUp : kQwen4_35bVerifyOffMoeSharedGate);
                            kc1 = args.weights[task_w].cols >> 7u;
                            if (p_tid < m_p) {
                                s.u.exl3.q_base_lds[p_tid] =
                                    total_routed_pq + (is_up ? m_p * 16u : 0u) + p_tid * 16u;
                                s.u.exl3.in_off_lds[p_tid] = p_tid * kH;
                                s.u.exl3.out_off_lds[p_tid] = p_tid * kI;
                            }
                        } else {
                            const uint32_t rt = task - shared_tasks;
                            const uint32_t u = rt >> kP1TaskShift;
                            const uint32_t sub = rt & (tasks_per_u - 1u);
                            const bool is_up = (sub >= moe_nb);
                            task_nb = is_up ? (sub - moe_nb) : sub;
                            task_m_count = args.verify_ctrl->unique_pair_count[u];
                            task_exp = static_cast<uint32_t>(args.verify_ctrl->unique_expert_id[u]);
                            task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                            task_in = sc_bf16(kQwen4_35bVerifyOffMixed);
                            task_out = sc_bf16(
                                is_up ? kQwen4_35bVerifyOffMoeRoutedUp : kQwen4_35bVerifyOffMoeRoutedGate);
                            kc1 = args.weights[task_w].cols >> 7u;
                            if (p_tid < task_m_count) {
                                const uint32_t pm = args.verify_ctrl->unique_pair_m[u][p_tid];
                                const uint32_t pk = args.verify_ctrl->unique_pair_k[u][p_tid];
                                const uint32_t ps = pm * 8u + pk;
                                s.u.exl3.q_base_lds[p_tid] = (ps * 2u + (is_up ? 1u : 0u)) * 16u;
                                s.u.exl3.in_off_lds[p_tid] = pm * kH;
                                s.u.exl3.out_off_lds[p_tid] = ps * kMoeInter;
                            }
                        }
                    } else if (is_moe_p2) {
                        constexpr uint32_t p2_chunks = kMoeInter >> 7u;
                        const uint32_t shared_tasks = s.cfg_moe_full;
                        const uint32_t total_p2_pq =
                            (args.weights[ld.w_down_experts].format != kEncBf16) ? (m_p * kTopK * p2_chunks) : 0u;
                        if (task < shared_tasks) {
                            task_nb = task;
                            task_w = ld.w_shared_down_proj;
                            task_in = sc_bf16(kQwen4_35bVerifyOffMoeSharedGate);
                            task_up = sc_bf16(kQwen4_35bVerifyOffMoeSharedUp);
                            task_out = sc_bf16(kQwen4_35bVerifyOffMoeSharedOut);
                            kc1 = args.weights[task_w].cols >> 7u;
                            if (p_tid < m_p) {
                                s.u.exl3.q_base_lds[p_tid] = total_p2_pq + p_tid * 4u;
                                s.u.exl3.in_off_lds[p_tid] = p_tid * kI;
                                s.u.exl3.out_off_lds[p_tid] = p_tid * kH;
                            }
                        } else {
                            const uint32_t rt = task - shared_tasks;
                            const uint32_t u = rt >> 4u;
                            task_nb = rt & 15u;
                            task_m_count = args.verify_ctrl->unique_pair_count[u];
                            task_exp = static_cast<uint32_t>(args.verify_ctrl->unique_expert_id[u]);
                            task_w = ld.w_down_experts;
                            task_in = sc_bf16(kQwen4_35bVerifyOffMoeRoutedGate);
                            task_up = sc_bf16(kQwen4_35bVerifyOffMoeRoutedUp);
                            task_out = sc_bf16(kQwen4_35bVerifyOffMoeRoutedOut);
                            kc1 = args.weights[task_w].cols >> 7u;
                            if (p_tid < task_m_count) {
                                const uint32_t pm = args.verify_ctrl->unique_pair_m[u][p_tid];
                                const uint32_t pk = args.verify_ctrl->unique_pair_k[u][p_tid];
                                const uint32_t ps = pm * 8u + pk;
                                s.u.exl3.q_base_lds[p_tid] = ps * p2_chunks;
                                s.u.exl3.in_off_lds[p_tid] = ps * kMoeInter;
                                s.u.exl3.out_off_lds[p_tid] = ps * kH;
                            }
                        }
                    }

                    lds_barrier();
                    active = uniform_bool(active);
                    if (!active) continue;
                    task_m_count = uniform_u32(task_m_count);
                    do_rotate = uniform_bool(do_rotate);

                    const auto& tw = args.weights[task_w];
                    if (uniform_bool(tw.format == kEncBf16)) {
                        const uint32_t tn = tw.rows;
                        const uint32_t tk = tw.cols;
                        const bf16_t* wbase = static_cast<const bf16_t*>(tw.payload.bf16.data) +
                                              static_cast<uint64_t>(task_exp) * tn * tk;
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        const bool use_swiglu = (task_up != nullptr);
                        for (uint32_t r = task_nb * 128u + warp; r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
                            const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
#pragma clang loop unroll(disable)
                            for (uint32_t m_i = 0u; m_i < task_m_count; ++m_i) {
                                const uint32_t ioff = s.u.exl3.in_off_lds[m_i];
                                float am = 0.0f;
#pragma clang loop unroll(disable)
                                for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                                    const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                                    if (use_swiglu) {
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const float gv = bf16_ptr(task_in + ioff + c + j);
                                            const float xval = __bfloat162float(__float2bfloat16(
                                                bf16_ptr(task_up + ioff + c + j) *
                                                (gv / (1.0f + expf(-gv)))));
                                            am += bf16_short(wv[j]) * xval;
                                        }
                                    } else {
                                        const short8_t xv =
                                            *reinterpret_cast<const short8_t*>(task_in + ioff + c);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j)
                                            am += bf16_short(wv[j]) * bf16_short(xv[j]);
                                    }
                                }
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                                    am += __shfl_down(am, off, 32);
                                if (lane == 0u) {
                                    task_out[s.u.exl3.out_off_lds[m_i] + r] = to_bf16(am);
                                }
                            }
                        }
                        lds_barrier();
                    } else {
                        const uint32_t* tbase = nullptr;
                        uint32_t rate_x2 = 0u, local_nt = 0u;
                        resolve_exl3_expert_block(tw, task_exp, task_nb, tbase, rate_x2, local_nt);
                        rate_x2 = uniform_u32(rate_x2);
                        const bool nmajor = uniform_bool((tw.experts <= 1u) || tw.payload.exl3.cpu_nmajor);
                        const uint16_t* svh = do_rotate
                            ? reinterpret_cast<const uint16_t*>(
                                  static_cast<const uint8_t*>(tw.payload.exl3.svh) +
                                  static_cast<uint64_t>(task_exp) * tw.payload.exl3.svh_batch_stride_bytes)
                            : nullptr;
                        const uint16_t* svh_nb = do_rotate ? (svh + task_nb * 128u) : nullptr;
                        for (uint32_t m0 = 0u; m0 < task_m_count; m0 += 4u) {
                            const uint32_t m_sub = uniform_u32((task_m_count - m0) > 4u ? 4u : (task_m_count - m0));
                            float* sub_partial = do_rotate ? task_partial
                                                           : (task_partial + static_cast<size_t>(m0) * partial_m_stride);
                            mcu_verify_exl3_gemm_m3(
                                nmajor, tbase, rate_x2, local_nt, m0, m_sub,
                                sc_qc(), sc_qs(), tw.rows, tw.cols, kc0, kc1,
                                do_rotate, svh_nb, task_out, task_nb,
                                sub_partial, partial_m_stride, s, p_tid);
                        }
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, p_tid);

                const uint32_t r_lin_ksplits = s.cfg_lin_ksplits;
                if (is_linear && r_lin_ksplits > 1u) {
                    const uint32_t r_lin_n = s.cfg_lin_n;
                    const uint32_t r_lin_nblocks = s.cfg_lin_nblocks;
                    const uint32_t r_w_idx = s.cfg_w_idx;
                    const uint32_t r_out_off = s.cfg_lin_out_off;
                    const uint32_t r_out_stride = s.cfg_lin_out_m_stride;
                    bf16_t* r_lin_out = (r_out_off == kExtFinalOut) ? args.final_hidden_out : sc_bf16(r_out_off);
                    bool did_fuse = false;
                    if constexpr (kTpSize == 1u) {
                        if (pc == 9u && r_lin_n == kH) {
                            did_fuse = true;
                            if (p_tid == 0u) {
                                s.fused_o_proj_splits = r_lin_ksplits;
                                s.fused_o_proj_w = r_w_idx;
                            }
                            lds_barrier();
                        }
                    }
                    if (!did_fuse) {
                        if (cta < r_lin_nblocks) {
                            const uint32_t nb = cta;
                            const uint32_t warp = p_tid >> 5u;
                            const uint32_t lane = p_tid & 31u;
                            const uint16_t* svh = static_cast<const uint16_t*>(args.weights[r_w_idx].payload.exl3.svh);
                            for (uint32_t m0 = 0u; m0 < m_p; m0 += kQwen4_35bVerifyTileM) {
                                const uint32_t tile_m = (m_p - m0) > kQwen4_35bVerifyTileM
                                    ? kQwen4_35bVerifyTileM : (m_p - m0);
                                for (uint32_t w = warp; w < tile_m; w += 8u) {
                                    const float* yp = yprime_split + (m0 + w) * 16384u + nb * 128u;
                                    float* acc = s.u.exl3.accum + w * 128u;
                                    for (uint32_t i = lane; i < 128u; i += 32u) {
                                        float sum = 0.0f;
                                        for (uint32_t sp = 0u; sp < r_lin_ksplits; ++sp) sum += yp[sp * r_lin_n + i];
                                        acc[i] = sum;
                                    }
                                }
                                lds_barrier();
                                rotate_out_128_bf16_m(
                                    s.u.exl3.accum, 128u, svh + nb * 128u,
                                    r_lin_out + m0 * r_out_stride + nb * 128u,
                                    r_out_stride, tile_m, p_tid);
                            }
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                }

                if (is_linear && (pc == 3u || pc == 11u)) {
                    const uint32_t up_w = is_final_mixer ? args.w_mixer_up
                        : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up);
                    hc_inject_finish_and_silu_m(
                        !is_final_mixer, false, args.weights[up_w],
                        sc_bf16(kQwen4_35bVerifyOffHcLow), sc_bf16(kQwen4_35bVerifyOffInject),
                        sc_qc(), sc_qs(), m_p, args.ctrl, s.base_epoch, cta, p_tid);
                }
            }

            if (pc == 0u) pc = 2u;
            else if (pc == 5u) pc = 9u;
            else ++pc;
        }
    }
}



template <KVCacheDType DType>
__device__ __forceinline__ void mcu_verify_dispatch(const Qwen4_35bMegakernelArgs* in_args) {
    __shared__ uint64_t* counter;
    if (threadIdx.x == 0u) {
        const auto* record = ::shelf::runtime::gpu_mcu::mcu_chain_rec_ptr();
        counter = ::shelf::runtime::gpu_mcu::mcu_chain_valid(record) ? record->ctr : nullptr;
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qwen4_35b_verify_megakernel_body<DType, 1u, false>(in_args);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (vector_live_u32(threadIdx.x) == 0u && counter != nullptr) {
        __hip_atomic_fetch_add(counter, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_rotg4_g124(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_verify_dispatch<KVCacheDType::ROTG4>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_bf16_g124(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_verify_dispatch<KVCacheDType::BF16>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_fp8_g124(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_verify_dispatch<KVCacheDType::FP8_E4M3>(in_args);
}

}  // namespace
}  // namespace shelf::kernel
#endif
