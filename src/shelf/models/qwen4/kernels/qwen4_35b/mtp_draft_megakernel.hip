#include <shelf/models/qwen4/kernels/qwen4_35b/mtp_draft_megakernel.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#endif
#include "detail/common_device.h"
#include "detail/mcu_exl3_dotm.h"

#include <hip/hip_fp8.h>

namespace shelf::kernel {
namespace {

constexpr float kMtpFp8E4M3Max = 448.0f;
constexpr uint32_t kMtpQHeads = 16u;
constexpr uint32_t kMtpKvHeads = 2u;
constexpr uint32_t kMtpHeadDim = 256u;

__device__ __forceinline__ uint2 mtp_load_w_u2(ConstGlobalPtr<uint8_t> p) {
#if defined(SHELF_GPU_MCU_HSACO)
    const u32x2_t v = *reinterpret_cast<ConstGlobalPtr<u32x2_t>>(p);
    return make_uint2(v[0], v[1]);
#else
    return load_nt_u2(p);
#endif
}

__device__ __forceinline__ short8_t mtp_load_w_s8(ConstGlobalPtr<bf16_t> p) {
#if defined(SHELF_GPU_MCU_HSACO)
    return *reinterpret_cast<ConstGlobalPtr<short8_t>>(p);
#else
    return load_nt_s8(p);
#endif
}

__device__ __forceinline__ uint8_t mtp_cvt_fp8(float v) {
    return static_cast<uint8_t>(__hip_cvt_float_to_fp8(v, __HIP_SATFINITE, __HIP_E4M3));
}

__device__ __forceinline__ void mtp_unpack_fp8_4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const auto p0 = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    const auto p1 = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    f0 = p0[0];
    f1 = p0[1];
    f2 = p1[0];
    f3 = p1[1];
#else
    f0 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>(w & 0xFFu));
    f1 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 8u) & 0xFFu));
    f2 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 16u) & 0xFFu));
    f3 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 24u) & 0xFFu));
#endif
}

__device__ __forceinline__ void mtp_rmsnorm_groups_m(
    const bf16_t* in_base,
    uint32_t m_in_stride,
    const bf16_t* weight,
    bf16_t* out_base,
    uint32_t m_out_stride,
    uint32_t m_count,
    uint32_t num_groups,
    uint32_t group_size,
    float eps,
    Qwen4_35bCtrl* ctrl,
    uint64_t& base_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t total = m_count * num_groups;
    for (uint32_t idx = cta; idx < total; idx += active_grid()) {
        const uint32_t m = idx / num_groups;
        const uint32_t g = idx % num_groups;
        const bf16_t* src = in_base + static_cast<size_t>(m) * m_in_stride + static_cast<size_t>(g) * group_size;
        const bf16_t* w = weight + static_cast<size_t>(g) * group_size;
        bf16_t* dst = out_base + static_cast<size_t>(m) * m_out_stride + static_cast<size_t>(g) * group_size;
        float acc = 0.0f;
        for (uint32_t i = tid; i < group_size; i += kThreads) {
            const float x = bf16_ptr(src + i);
            acc += x * x;
        }
        const float sum_sq = block_reduce_sum_256(acc, s, tid);
        const float inv = rsqrtf(sum_sq / static_cast<float>(group_size) + eps);
        for (uint32_t i = tid; i < group_size; i += kThreads) {
            dst[i] = to_bf16((bf16_ptr(src + i) * inv) * (1.0f + bf16_ptr(w + i)));
        }
    }
    grid_barrier(ctrl, base_epoch, tid);
}

__device__ __forceinline__ void mtp_hc_inject_partials(
    const runtime::WeightSlot& iw,
    const bf16_t* normed_m,
    float* q_scales,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (cta >= 64u) {
        const uint32_t total = m_count * kHc * 4u;
        const bool is_i8 = (iw.format == kEncInt8W32);
        for (uint32_t idx = cta - 64u; idx < total; idx += (active_grid() - 64u)) {
            const uint32_t m = idx >> 4u;
            const uint32_t h = (idx >> 2u) & 3u;
            const uint32_t seg = idx & 3u;
            const uint32_t col = seg * 2048u + warp * 256u + lane * 8u;
            const bf16_t* xrow = normed_m + static_cast<size_t>(m) * kW + col;
            const short8_t xv = *reinterpret_cast<const short8_t*>(xrow);
            float am = 0.0f;
            if (is_i8) {
                const uint8_t* wcodes =
                    static_cast<const uint8_t*>(iw.payload.block.codes) + static_cast<uint64_t>(h) * kW + col;
                const uint16_t* wscales =
                    static_cast<const uint16_t*>(iw.payload.block.scales) + static_cast<uint64_t>(h) * 256u;
                const uint2 wv = mtp_load_w_u2(as_global(wcodes));
                const float sc = f16_bits_to_f32(wscales[col >> 5u]);
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    am += static_cast<float>(static_cast<int8_t>((wv.x >> (j * 8u)) & 0xFFu)) * bf16_short(xv[j]);
                    am += static_cast<float>(static_cast<int8_t>((wv.y >> (j * 8u)) & 0xFFu)) * bf16_short(xv[j + 4u]);
                }
                am *= sc;
            } else {
                const bf16_t* wrow =
                    static_cast<const bf16_t*>(iw.payload.bf16.data) + static_cast<uint64_t>(h) * kW + col;
                const short8_t wv = mtp_load_w_s8(as_global(wrow));
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) am += bf16_short(wv[j]) * bf16_short(xv[j]);
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
            if (lane == 0u) s.red[warp] = am;
            lds_barrier();
            if (warp == 0u) {
                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                if (lane == 0u) q_scales[kQwen4_35bMtpInjectScaleOff + m * 16u + h * 4u + seg] = bsum;
            }
            lds_barrier();
        }
    }
}

__device__ __forceinline__ void mtp_hc_down_fast_sub4(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    bf16_t* out_base,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sp = warp & 3u;
    const uint32_t c0 = sp * 2048u + lane * 8u;
    ConstGlobalPtr<bf16_t> in_g = as_global(in_base);
    for (uint32_t rc = cta; rc < 128u; rc += active_grid()) {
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
                const uint2 wa = mtp_load_w_u2(wcodes + ca);
                const uint2 wb = mtp_load_w_u2(wcodes + cb);
                const float sa = f16_bits_to_f32(wscales[ca >> 5u]);
                const float sb = f16_bits_to_f32(wscales[cb >> 5u]);
                float wfa[8], wfb[8];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    wfa[j] = static_cast<float>(static_cast<int8_t>((wa.x >> (j * 8u)) & 0xFFu));
                    wfa[j + 4u] = static_cast<float>(static_cast<int8_t>((wa.y >> (j * 8u)) & 0xFFu));
                    wfb[j] = static_cast<float>(static_cast<int8_t>((wb.x >> (j * 8u)) & 0xFFu));
                    wfb[j + 4u] = static_cast<float>(static_cast<int8_t>((wb.y >> (j * 8u)) & 0xFFu));
                }
                auto acc_m = [&](uint32_t m_i, float& dst) {
                    if (m_i < m_count) {
                        ConstGlobalPtr<bf16_t> in_m = in_g + m_i * kW;
                        const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + ca);
                        const short8_t xb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + cb);
                        float ama = 0.0f, amb = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            ama = __fmaf_rn(wfa[j], bf16_short(xa[j]), ama);
                            amb = __fmaf_rn(wfb[j], bf16_short(xb[j]), amb);
                        }
                        dst = __fmaf_rn(ama, sa, dst);
                        dst = __fmaf_rn(amb, sb, dst);
                    }
                };
                acc_m(0u, a0);
                acc_m(1u, a1);
                acc_m(2u, a2);
                acc_m(3u, a3);
            }
        } else {
            ConstGlobalPtr<bf16_t> wrow = as_global(
                static_cast<const bf16_t*>(lw.payload.bf16.data) + static_cast<uint64_t>(r) * kW);
#pragma clang loop unroll(disable)
            for (uint32_t iter = 0u; iter < 4u; ++iter) {
                const uint32_t ca = c0 + iter * 512u;
                const uint32_t cb = ca + 256u;
                const short8_t wa = mtp_load_w_s8(wrow + ca);
                const short8_t wb = mtp_load_w_s8(wrow + cb);
                auto acc_m = [&](uint32_t m_i, float& dst) {
                    if (m_i < m_count) {
                        ConstGlobalPtr<bf16_t> in_m = in_g + m_i * kW;
                        const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + ca);
                        const short8_t xb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + cb);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            dst += bf16_short(wa[j]) * bf16_short(xa[j]) +
                                   bf16_short(wb[j]) * bf16_short(xb[j]);
                        }
                    }
                };
                acc_m(0u, a0);
                acc_m(1u, a1);
                acc_m(2u, a2);
                acc_m(3u, a3);
            }
        }
        auto fin_m = [&](uint32_t m_i, float am) {
            if (m_i < m_count) {
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                if (lane == 0u) s.red[warp] = am;
                lds_barrier();
                if (tid < 2u) {
                    const float raw = __bfloat162float(__float2bfloat16(
                        s.red[tid * 4u + 0u] + s.red[tid * 4u + 1u] +
                        s.red[tid * 4u + 2u] + s.red[tid * 4u + 3u]));
                    const float v = raw * (1.0f / static_cast<float>(kHc));
                    out_base[m_i * 256u + rc * 2u + tid] = to_bf16(v / (1.0f + __expf(-v)));
                }
                lds_barrier();
            }
        };
        fin_m(0u, a0);
        fin_m(1u, a1);
        fin_m(2u, a2);
        fin_m(3u, a3);
    }
}

__device__ __forceinline__ void mtp_hc_down_fast(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    bf16_t* out_base,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    for (uint32_t m0 = 0u; m0 < m_count; m0 += 4u) {
        const uint32_t m_sub = (m_count - m0) > 4u ? 4u : (m_count - m0);
        mtp_hc_down_fast_sub4(lw, in_base + m0 * kW, out_base + m0 * 256u, m_sub, s, cta, tid);
    }
}

__device__ __forceinline__ void mtp_hc_up_mix_fast_sub4(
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
    for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
        hcl_lds[m_i * 256u + tid] = static_cast<short>(hc_low[m_i * 256u + tid].data);
    }
    lds_barrier();
    const short8_t xv0 = *reinterpret_cast<const short8_t*>(hcl_lds + 0u * 256u + lane * 8u);
    const short8_t xv1 = (m_count > 1u) ? *reinterpret_cast<const short8_t*>(hcl_lds + 1u * 256u + lane * 8u) : xv0;
    const short8_t xv2 = (m_count > 2u) ? *reinterpret_cast<const short8_t*>(hcl_lds + 2u * 256u + lane * 8u) : xv0;
    const short8_t xv3 = (m_count > 3u) ? *reinterpret_cast<const short8_t*>(hcl_lds + 3u * 256u + lane * 8u) : xv0;
    for (uint32_t i = global_warp; i < kH; i += active_grid() * 8u) {
        float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;
        if (is_i8) {
            const uint2 wis[4] = {
                mtp_load_w_u2(wcodes_base + static_cast<uint64_t>(0u * kH + i) * 256u),
                mtp_load_w_u2(wcodes_base + static_cast<uint64_t>(1u * kH + i) * 256u),
                mtp_load_w_u2(wcodes_base + static_cast<uint64_t>(2u * kH + i) * 256u),
                mtp_load_w_u2(wcodes_base + static_cast<uint64_t>(3u * kH + i) * 256u),
            };
            const float sws[4] = {
                f16_bits_to_f32(wscales_base[static_cast<uint64_t>(0u * kH + i) * 8u]),
                f16_bits_to_f32(wscales_base[static_cast<uint64_t>(1u * kH + i) * 8u]),
                f16_bits_to_f32(wscales_base[static_cast<uint64_t>(2u * kH + i) * 8u]),
                f16_bits_to_f32(wscales_base[static_cast<uint64_t>(3u * kH + i) * 8u]),
            };
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint32_t r = h * kH + i;
                float wf[8];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    wf[j] = static_cast<float>(static_cast<int8_t>((wis[h].x >> (j * 8u)) & 0xFFu));
                    wf[j + 4u] = static_cast<float>(static_cast<int8_t>((wis[h].y >> (j * 8u)) & 0xFFu));
                }
                auto dot_i8 = [&](const short8_t& xv) -> float {
                    float am = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) am = __fmaf_rn(wf[j], bf16_short(xv[j]), am);
                    return am * sws[h];
                };
                auto fin_up = [&](uint32_t m_i, float am, float& mix_acc) {
                    if (m_i < m_count) {
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                        if (lane == 0u) {
                            const bf16_t up_bf = to_bf16(am);
                            const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                            mix_acc += g * bf16_ptr(normed + m_i * kW + r);
                        }
                    }
                };
                fin_up(0u, dot_i8(xv0), mix0);
                fin_up(1u, m_count > 1u ? dot_i8(xv1) : 0.0f, mix1);
                fin_up(2u, m_count > 2u ? dot_i8(xv2) : 0.0f, mix2);
                fin_up(3u, m_count > 3u ? dot_i8(xv3) : 0.0f, mix3);
            }
        } else {
            const short8_t wvs[4] = {
                mtp_load_w_s8(wbf_base + static_cast<uint64_t>(0u * kH + i) * 256u),
                mtp_load_w_s8(wbf_base + static_cast<uint64_t>(1u * kH + i) * 256u),
                mtp_load_w_s8(wbf_base + static_cast<uint64_t>(2u * kH + i) * 256u),
                mtp_load_w_s8(wbf_base + static_cast<uint64_t>(3u * kH + i) * 256u),
            };
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint32_t r = h * kH + i;
                auto dot_bf = [&](const short8_t& xv) -> float {
                    float am = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) am += bf16_short(wvs[h][j]) * bf16_short(xv[j]);
                    return am;
                };
                auto fin_up = [&](uint32_t m_i, float am, float& mix_acc) {
                    if (m_i < m_count) {
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                        if (lane == 0u) {
                            const bf16_t up_bf = to_bf16(am);
                            const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                            mix_acc += g * bf16_ptr(normed + m_i * kW + r);
                        }
                    }
                };
                fin_up(0u, dot_bf(xv0), mix0);
                fin_up(1u, m_count > 1u ? dot_bf(xv1) : 0.0f, mix1);
                fin_up(2u, m_count > 2u ? dot_bf(xv2) : 0.0f, mix2);
                fin_up(3u, m_count > 3u ? dot_bf(xv3) : 0.0f, mix3);
            }
        }
        if (lane == 0u) {
            mixed_out[0u * kH + i] = to_bf16(mix0 / static_cast<float>(kHc));
            if (m_count > 1u) mixed_out[1u * kH + i] = to_bf16(mix1 / static_cast<float>(kHc));
            if (m_count > 2u) mixed_out[2u * kH + i] = to_bf16(mix2 / static_cast<float>(kHc));
            if (m_count > 3u) mixed_out[3u * kH + i] = to_bf16(mix3 / static_cast<float>(kHc));
        }
    }
    lds_barrier();
}

__device__ __forceinline__ void mtp_hc_up_mix_fast(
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
    for (uint32_t m0 = 0u; m0 < m_count; m0 += 4u) {
        const uint32_t m_sub = (m_count - m0) > 4u ? 4u : (m_count - m0);
        mtp_hc_up_mix_fast_sub4(
            up_w, hc_low + m0 * 256u, normed + m0 * kW, q_scales,
            inject_out + m0 * 256u, mixed_out + m0 * kH, false, m_sub, s, cta, tid);
    }
    if (with_inject && cta < m_count && tid < kHc) {
        const float raw =
            q_scales[kQwen4_35bMtpInjectScaleOff + cta * 16u + tid * 4u + 0u] +
            q_scales[kQwen4_35bMtpInjectScaleOff + cta * 16u + tid * 4u + 1u] +
            q_scales[kQwen4_35bMtpInjectScaleOff + cta * 16u + tid * 4u + 2u] +
            q_scales[kQwen4_35bMtpInjectScaleOff + cta * 16u + tid * 4u + 3u];
        const float v = __bfloat162float(__float2bfloat16(raw)) * (1.0f / static_cast<float>(kHc));
        inject_out[cta * 256u + tid] = to_bf16(1.0f / (1.0f + __expf(-v)));
    }
}

__device__ __forceinline__ void mtp_rotate_scatter(
    const float* yprime_m,
    uint32_t yprime_m_stride,
    const uint16_t* svh128,
    bf16_t* out_base,
    uint32_t nb_col_off,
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
        bf16_t* dst = out_base + s.u.exl3.out_off_lds[w] + nb_col_off;
        dst[lane * 4u + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 0u]));
        dst[lane * 4u + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 1u]));
        dst[lane * 4u + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 2u]));
        dst[lane * 4u + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 3u]));
    }
    lds_barrier();
}

__device__ __forceinline__ void mtp_exec_exl3_task(
    const runtime::WeightSlot& tw,
    uint32_t task_exp,
    uint32_t task_nb,
    uint32_t m_count,
    uint32_t kc0,
    uint32_t kc1,
    const uint32_t* qc,
    const float* qs,
    const bf16_t* bf_in,
    const bf16_t* bf_up,
    bool do_rotate,
    bf16_t* task_out,
    float* partial_out,
    uint32_t partial_m_stride,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    if (uniform_bool(tw.format == kEncBf16)) {
        const uint32_t tn = tw.rows;
        const uint32_t tk = tw.cols;
        const bf16_t* wbase = static_cast<const bf16_t*>(tw.payload.bf16.data) +
                              static_cast<uint64_t>(task_exp) * tn * tk;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const bool use_swiglu = (bf_up != nullptr);
        for (uint32_t r = task_nb * 128u + warp; r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
            const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
            for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
                const uint32_t ioff = s.u.exl3.in_off_lds[m_i];
                float am = 0.0f;
                for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                    const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                    if (use_swiglu) {
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const float gv = bf16_ptr(bf_in + ioff + c + j);
                            const float xval = __bfloat162float(__float2bfloat16(
                                bf16_ptr(bf_up + ioff + c + j) * (gv / (1.0f + expf(-gv)))));
                            am += bf16_short(wv[j]) * xval;
                        }
                    } else {
                        const short8_t xv = *reinterpret_cast<const short8_t*>(bf_in + ioff + c);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) am += bf16_short(wv[j]) * bf16_short(xv[j]);
                    }
                }
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                if (lane == 0u) task_out[s.u.exl3.out_off_lds[m_i] + r] = to_bf16(am);
            }
        }
        lds_barrier();
        return;
    }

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
    float* dst_p = do_rotate ? s.u.exl3.accum : partial_out;
    const uint32_t p_stride = do_rotate ? 128u : partial_m_stride;

#if defined(SHELF_GPU_MCU_HSACO)
    for (uint32_t m0 = 0u; m0 < m_count; ) {
        const uint32_t rem = m_count - m0;
        const uint32_t m_sub = (rem == 4u || rem == 2u) ? 2u : (rem >= 3u ? 3u : 1u);
        if (m_sub == 1u) {
            gemm_exl3_prequant_f32_dotM<1u, false, true>(
                nmajor, tbase, rate_x2, local_nt,
                qc, qs, s.u.exl3.q_base_lds + m0,
                tw.rows, tw.cols, kc0, kc1, dst_p + static_cast<size_t>(m0) * p_stride, p_stride, tid);
        } else if (m_sub == 2u) {
            gemm_exl3_prequant_f32_dotM<2u, false, true>(
                nmajor, tbase, rate_x2, local_nt,
                qc, qs, s.u.exl3.q_base_lds + m0,
                tw.rows, tw.cols, kc0, kc1, dst_p + static_cast<size_t>(m0) * p_stride, p_stride, tid);
        } else {
            gemm_exl3_prequant_f32_dotM<3u, false, true>(
                nmajor, tbase, rate_x2, local_nt,
                qc, qs, s.u.exl3.q_base_lds + m0,
                tw.rows, tw.cols, kc0, kc1, dst_p + static_cast<size_t>(m0) * p_stride, p_stride, tid);
        }
        m0 += m_sub;
    }
#else
    for (uint32_t m0 = 0u; m0 < m_count; ) {
        const uint32_t rem = m_count - m0;
        const uint32_t m_sub = (rem == 4u || rem == 2u) ? 2u : (rem >= 3u ? 3u : 1u);
        if (m_sub == 1u) {
            const uint32_t qb0 = s.u.exl3.q_base_lds[m0];
            gemm_exl3_prequant_f32<false>(
                nmajor, tbase, rate_x2, local_nt,
                qc + static_cast<size_t>(qb0) * 32u, qs + qb0,
                tw.rows, tw.cols, kc0, kc1, dst_p + static_cast<size_t>(m0) * p_stride, tid);
        } else if (m_sub == 2u) {
            gemm_exl3_prequant_f32_dot2<false>(
                nmajor, tbase, rate_x2, local_nt,
                qc, qs, s.u.exl3.q_base_lds + m0,
                tw.rows, tw.cols, kc0, kc1, dst_p + static_cast<size_t>(m0) * p_stride, p_stride, tid);
        } else {
            gemm_exl3_prequant_f32_dotM<3u, false>(
                nmajor, tbase, rate_x2, local_nt,
                qc, qs, s.u.exl3.q_base_lds + m0,
                tw.rows, tw.cols, kc0, kc1, dst_p + static_cast<size_t>(m0) * p_stride, p_stride, tid);
        }
        m0 += m_sub;
    }
#endif
    if (do_rotate) {
        mtp_rotate_scatter(s.u.exl3.accum, 128u, svh_nb, task_out, task_nb << 7u, m_count, s, tid);
    }
}

__device__ __forceinline__ void mtp_top8_one_warp(
    const float* router_logits,
    int32_t* sel_expert,
    float* sel_weight,
    uint32_t lane) {
    float v[8];
    float best = -INFINITY;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float raw = router_logits[lane + i * 32u];
        const float x = isfinite(raw) ? raw : -INFINITY;
        v[i] = x;
        if (x > best) best = x;
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) best = fmaxf(best, __shfl_xor(best, off, 32));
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
            if (v[i] > lv || (v[i] == lv && e < li)) {
                lv = v[i];
                li = e;
            }
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor(lv, off, 32);
            const int32_t oi = __shfl_xor(li, off, 32);
            if (ov > lv || (ov == lv && oi < li)) {
                lv = ov;
                li = oi;
            }
        }
        win_idx[j] = li;
        win_val[j] = lv;
        if ((static_cast<uint32_t>(li) & 31u) == lane) {
            v[static_cast<uint32_t>(li) >> 5u] = -1.0f;
        }
    }
    if (lane == 0u) {
        float wsum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) wsum += win_val[j];
        const float inv_w = wsum > 0.0f ? 1.0f / wsum : 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) {
            sel_expert[j] = win_idx[j];
            sel_weight[j] = win_val[j] * inv_w;
        }
    }
}

template <bool kTreeD2 = false>
__device__ __forceinline__ void qwen4_35b_mtp_draft_fp8_body(const Qwen4_35bMtpDraftArgs& in_args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t cta = blockIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ Qwen4VerifySharedMem s;
    if (tid == 0u) {
        s.base_epoch = __scoped_atomic_load_n(&in_args.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();

    const uint32_t m_count = uniform_u32(in_args.rows);
    if (m_count == 0u || m_count > kQwen4_35bMtpMaxM) return;

    auto sc_bf16 = [&](size_t off) -> bf16_t* { return reinterpret_cast<bf16_t*>(in_args.scratch + off); };
    auto sc_f32 = [&](size_t off) -> float* { return reinterpret_cast<float*>(in_args.scratch + off); };
    auto sc_qc = [&]() -> uint32_t* { return reinterpret_cast<uint32_t*>(in_args.scratch + kQwen4_35bMtpOffQCodes); };
    auto sc_qs = [&]() -> float* { return reinterpret_cast<float*>(in_args.scratch + kQwen4_35bMtpOffQScales); };

    // 1. Embedding lookup + RoPE sin/cos precompute + pre_fc_norm_embedding + pre_fc_norm_hidden
    {
        const auto& ew = in_args.weights[in_args.w_embed];
        const bool is_i8 = (ew.format == kEncInt8W32);
        const bf16_t* p_en = static_cast<const bf16_t*>(in_args.params[in_args.p_enorm].device_ptr);
        const bf16_t* p_hn = static_cast<const bf16_t*>(in_args.params[in_args.p_hnorm].device_ptr);
        for (uint32_t idx = cta; idx < m_count; idx += active_grid()) {
            const int32_t tok = in_args.token_ids[idx];
            bf16_t* dst = sc_bf16(kQwen4_35bMtpOffEmbedNorm) + idx * kH;
            float acc = 0.0f;
            float xv[8];
            if (is_i8) {
                const size_t cs = ew.payload.block.codes_row_stride_bytes != 0u
                    ? ew.payload.block.codes_row_stride_bytes : kH;
                const size_t ss = ew.payload.block.scale_row_stride_bytes != 0u
                    ? ew.payload.block.scale_row_stride_bytes : ((kH >> 5u) * 2u);
                const int8_t* rc = static_cast<const int8_t*>(ew.payload.block.codes) + static_cast<size_t>(tok) * cs;
                const uint16_t* rs = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(ew.payload.block.scales) + static_cast<size_t>(tok) * ss);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t c = tid + j * kThreads;
                    const bf16_t bv = to_bf16(static_cast<float>(rc[c]) * f16_bits_to_f32(rs[c >> 5u]));
                    xv[j] = bf16_ptr(&bv);
                    acc += xv[j] * xv[j];
                }
            } else {
                const bf16_t* src = static_cast<const bf16_t*>(ew.payload.bf16.data) + static_cast<size_t>(tok) * kH;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t c = tid + j * kThreads;
                    xv[j] = bf16_ptr(src + c);
                    acc += xv[j] * xv[j];
                }
            }
            const float sum_sq = block_reduce_sum_256(acc, s, tid);
            const float inv = rsqrtf(sum_sq / static_cast<float>(kH) + in_args.eps);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t c = tid + j * kThreads;
                dst[c] = to_bf16((xv[j] * inv) * (1.0f + bf16_ptr(p_en + c)));
            }
        }
        if (cta >= m_count && cta < m_count + m_count * kHc) {
            const uint32_t rel = cta - m_count;
            const uint32_t m = rel >> 2u;
            const uint32_t h = rel & 3u;
            const bf16_t* src = in_args.hidden_in + static_cast<size_t>(m) * kW + h * kH;
            const bf16_t* w = p_hn + h * kH;
            bf16_t* dst = sc_bf16(kQwen4_35bMtpOffNormed) + static_cast<size_t>(m) * kW + h * kH;
            float acc = 0.0f;
            for (uint32_t c = tid; c < kH; c += kThreads) {
                const float x = bf16_ptr(src + c);
                acc += x * x;
            }
            const float sum_sq = block_reduce_sum_256(acc, s, tid);
            const float inv = rsqrtf(sum_sq / static_cast<float>(kH) + in_args.eps);
            for (uint32_t c = tid; c < kH; c += kThreads) {
                dst[c] = to_bf16((bf16_ptr(src + c) * inv) * (1.0f + bf16_ptr(w + c)));
            }
        }
        if (cta >= m_count + m_count * kHc && cta < m_count + m_count * kHc + m_count && tid < 32u) {
            const uint32_t m = cta - (m_count + m_count * kHc);
            const uint32_t pos_m = in_args.positions[m];
            const double freq = in_args.rope_has_inv_freq && in_args.rope_inv_freq != nullptr
                ? in_args.rope_inv_freq[tid]
                : 1.0 / pow(static_cast<double>(in_args.rope_theta), static_cast<double>(tid) / 32.0);
            double sn = 0.0, cs = 0.0;
            sincos(static_cast<double>(pos_m) * freq, &sn, &cs);
            in_args.verify_ctrl->qsa_rope_cos[m][tid] = static_cast<float>(cs) * in_args.rope_attention_factor;
            in_args.verify_ctrl->qsa_rope_sin[m][tid] = static_cast<float>(sn) * in_args.rope_attention_factor;
        }
    }
    grid_barrier(in_args.ctrl, s.base_epoch, tid);

    // 2. fc_embedding + fc_hidden (4 streams fused, single weight read) + combine -> HyperA
    {
        const auto& w_fe = in_args.weights[in_args.w_fc_embed];
        const auto& w_fh = in_args.weights[in_args.w_fc_hidden];
        const bf16_t* e_norm = sc_bf16(kQwen4_35bMtpOffEmbedNorm);
        const bf16_t* h_norm = sc_bf16(kQwen4_35bMtpOffNormed);
        bf16_t* e_proj = sc_bf16(kQwen4_35bMtpOffEmbedProj);
        bf16_t* hyper_a = sc_bf16(kQwen4_35bMtpOffHyperA);
        if (w_fe.format == kEncBf16 && w_fh.format == kEncBf16) {
            const bf16_t* fe_base = static_cast<const bf16_t*>(w_fe.payload.bf16.data);
            const bf16_t* fh_base = static_cast<const bf16_t*>(w_fh.payload.bf16.data);
            const uint32_t global_warp = cta * 8u + warp;
            for (uint32_t r = global_warp; r < kH; r += active_grid() * 8u) {
                const bf16_t* fer = fe_base + static_cast<uint64_t>(r) * kH;
                const bf16_t* fhr = fh_base + static_cast<uint64_t>(r) * kH;
                for (uint32_t m0 = 0u; m0 < m_count; m0 += 4u) {
                    const uint32_t m_sub = (m_count - m0) > 4u ? 4u : (m_count - m0);
                    float ep[4]{0.f, 0.f, 0.f, 0.f};
                    float hp[4][4]{};
                    for (uint32_t c = lane * 8u; c < kH; c += 256u) {
                        const short8_t wfe = mtp_load_w_s8(as_global(fer + c));
                        const short8_t wfh = mtp_load_w_s8(as_global(fhr + c));
                        for (uint32_t mi = 0u; mi < m_sub; ++mi) {
                            const uint32_t m = m0 + mi;
                            const short8_t xe = *reinterpret_cast<const short8_t*>(e_norm + m * kH + c);
                            float ae = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) ae += bf16_short(wfe[j]) * bf16_short(xe[j]);
                            ep[mi] += ae;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const short8_t xh = *reinterpret_cast<const short8_t*>(h_norm + m * kW + h * kH + c);
                                float ah = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) ah += bf16_short(wfh[j]) * bf16_short(xh[j]);
                                hp[mi][h] += ah;
                            }
                        }
                    }
                    for (uint32_t mi = 0u; mi < m_sub; ++mi) {
                        const uint32_t m = m0 + mi;
                        float ae = ep[mi];
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) ae += __shfl_down(ae, off, 32);
                        const bf16_t ep_bf = to_bf16(ae);
                        const float ep_f = bf16_ptr(&ep_bf);
#pragma unroll
                        for (uint32_t h = 0u; h < kHc; ++h) {
                            float ah = hp[mi][h];
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) ah += __shfl_down(ah, off, 32);
                            if (lane == 0u) {
                                const bf16_t hp_bf = to_bf16(ah);
                                hyper_a[m * kW + h * kH + r] = to_bf16(ep_f + bf16_ptr(&hp_bf));
                            }
                        }
                    }
                }
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        } else {
            // EXL3 fallback for fc_embedding / fc_hidden
            for (uint32_t gw = cta * 8u + warp; gw < 16u * m_count * (1u + kHc); gw += active_grid() * 8u) {
                const bool is_h = (gw >= 16u * m_count);
                const uint32_t rel = is_h ? (gw - 16u * m_count) : gw;
                const uint32_t row_id = rel >> 4u;
                const uint32_t qkc = rel & 15u;
                const auto& pw = is_h ? w_fh : w_fe;
                if (pw.format != kEncBf16) {
                    const bf16_t* qin = is_h ? (h_norm + row_id * kH) : (e_norm + row_id * kH);
                    quantize_128_chunk_suh(
                        qin, nullptr, static_cast<const uint16_t*>(pw.payload.exl3.suh),
                        qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
                }
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
            for (uint32_t nb = cta; nb < 16u; nb += active_grid()) {
                if (tid < m_count) {
                    s.u.exl3.q_base_lds[tid] = tid * 16u;
                    s.u.exl3.in_off_lds[tid] = tid * kH;
                    s.u.exl3.out_off_lds[tid] = tid * kH;
                }
                lds_barrier();
                mtp_exec_exl3_task(w_fe, 0u, nb, m_count, 0u, 16u, sc_qc(), sc_qs(),
                                   e_norm, nullptr, true, e_proj, nullptr, 128u, s, tid);
            }
            for (uint32_t t = cta; t < 16u * kHc; t += active_grid()) {
                const uint32_t h = t >> 4u;
                const uint32_t nb = t & 15u;
                if (tid < m_count) {
                    s.u.exl3.q_base_lds[tid] = (m_count + tid * kHc + h) * 16u;
                    s.u.exl3.in_off_lds[tid] = tid * kW + h * kH;
                    s.u.exl3.out_off_lds[tid] = tid * kW + h * kH;
                }
                lds_barrier();
                mtp_exec_exl3_task(w_fh, 0u, nb, m_count, 0u, 16u, sc_qc(), sc_qs(),
                                   h_norm, nullptr, true, hyper_a, nullptr, 128u, s, tid);
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
            for (uint32_t idx = cta; idx < m_count * kHc; idx += active_grid()) {
                const uint32_t m = idx >> 2u;
                const uint32_t h = idx & 3u;
                const bf16_t* ep = e_proj + m * kH;
                bf16_t* dst = hyper_a + m * kW + h * kH;
                for (uint32_t c = tid; c < kH; c += kThreads) {
                    dst[c] = to_bf16(bf16_ptr(ep + c) + bf16_ptr(dst + c));
                }
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
    }

    // 3. Attn HyperConnection: norm -> inject partials + hc_down -> hc_up_mix
    mtp_rmsnorm_groups_m(
        sc_bf16(kQwen4_35bMtpOffHyperA), kW,
        static_cast<const bf16_t*>(in_args.params[in_args.p_attn_hc_norm].device_ptr),
        sc_bf16(kQwen4_35bMtpOffNormed), kW,
        m_count, kHc, kH, in_args.eps, in_args.ctrl, s.base_epoch, s, cta, tid);
    mtp_hc_inject_partials(
        in_args.weights[in_args.w_attn_hc_inject], sc_bf16(kQwen4_35bMtpOffNormed),
        sc_qs(), m_count, s, cta, tid);
    mtp_hc_down_fast(
        in_args.weights[in_args.w_attn_hc_down], sc_bf16(kQwen4_35bMtpOffNormed),
        sc_bf16(kQwen4_35bMtpOffHcLow), m_count, s, cta, tid);
    grid_barrier(in_args.ctrl, s.base_epoch, tid);
    mtp_hc_up_mix_fast(
        in_args.weights[in_args.w_attn_hc_up], sc_bf16(kQwen4_35bMtpOffHcLow),
        sc_bf16(kQwen4_35bMtpOffNormed), sc_qs(),
        sc_bf16(kQwen4_35bMtpOffInject), sc_bf16(kQwen4_35bMtpOffMixed),
        true, m_count, s, cta, tid);
    grid_barrier(in_args.ctrl, s.base_epoch, tid);

    // 4. Q / K / V projection pack (64 + 4 + 4 = 72 tasks <= 124 WG -> 1 wave!)
    {
        const uint32_t pq_count = 48u * m_count;
        for (uint32_t gw = cta * 8u + warp; gw < pq_count; gw += active_grid() * 8u) {
            const uint32_t slot_id = gw / (16u * m_count);
            const uint32_t rel = gw % (16u * m_count);
            const uint32_t m = rel >> 4u;
            const uint32_t qkc = rel & 15u;
            const uint32_t qw = (slot_id == 0u) ? in_args.w_q : ((slot_id == 1u) ? in_args.w_k : in_args.w_v);
            const auto& pw = in_args.weights[qw];
            if (pw.format != kEncBf16) {
                quantize_128_chunk_suh(
                    sc_bf16(kQwen4_35bMtpOffMixed) + m * kH, nullptr,
                    static_cast<const uint16_t*>(pw.payload.exl3.suh),
                    qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
        for (uint32_t task = cta; task < 72u; task += active_grid()) {
            uint32_t slot_id = 0u, nb = 0u, out_stride = 8192u;
            bf16_t* dst = sc_bf16(kQwen4_35bMtpAttnOffQproj);
            uint32_t tw_idx = in_args.w_q;
            if (task < 64u) {
                slot_id = 0u; nb = task; tw_idx = in_args.w_q;
                dst = sc_bf16(kQwen4_35bMtpAttnOffQproj); out_stride = 8192u;
            } else if (task < 68u) {
                slot_id = 1u; nb = task - 64u; tw_idx = in_args.w_k;
                dst = sc_bf16(kQwen4_35bMtpAttnOffKraw); out_stride = 512u;
            } else {
                slot_id = 2u; nb = task - 68u; tw_idx = in_args.w_v;
                dst = sc_bf16(kQwen4_35bMtpAttnOffVraw); out_stride = 512u;
            }
            if (tid < m_count) {
                s.u.exl3.q_base_lds[tid] = slot_id * (16u * m_count) + tid * 16u;
                s.u.exl3.in_off_lds[tid] = tid * kH;
                s.u.exl3.out_off_lds[tid] = tid * out_stride;
            }
            lds_barrier();
            mtp_exec_exl3_task(in_args.weights[tw_idx], 0u, nb, m_count, 0u, 16u,
                               sc_qc(), sc_qs(), sc_bf16(kQwen4_35bMtpOffMixed), nullptr,
                               true, dst, nullptr, 128u, s, tid);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    // 5. Q/K RMSNorm + Partial RoPE + FP8 E4M3 KV Append (18 * m_count <= 72 CTAs -> 1 wave!)
    {
        const uint32_t total_qk = m_count * (kMtpQHeads + kMtpKvHeads);
        const bf16_t* qnw = static_cast<const bf16_t*>(in_args.params[in_args.p_q_norm].device_ptr);
        const bf16_t* knw = static_cast<const bf16_t*>(in_args.params[in_args.p_k_norm].device_ptr);
        for (uint32_t idx = cta; idx < total_qk; idx += active_grid()) {
            const uint32_t m = idx / (kMtpQHeads + kMtpKvHeads);
            const uint32_t sub = idx % (kMtpQHeads + kMtpKvHeads);
            const bool is_k = (sub >= kMtpQHeads);
            const uint32_t head = is_k ? (sub - kMtpQHeads) : sub;
            const bf16_t* src = is_k
                ? (sc_bf16(kQwen4_35bMtpAttnOffKraw) + m * 512u + head * kMtpHeadDim)
                : (sc_bf16(kQwen4_35bMtpAttnOffQproj) + m * 8192u + head * 512u);
            const bf16_t* nw = is_k ? knw : qnw;
            const float x = bf16_ptr(src + tid);
            const float sum_sq = block_reduce_sum_256(x * x, s, tid);
            const float inv = rsqrtf(sum_sq / 256.0f + in_args.eps);
            const float normed = (x * inv) * (1.0f + bf16_ptr(nw + tid));
            s.red[tid] = normed;
            lds_barrier();
            float y = normed;
            if (tid < 64u) {
                const uint32_t pi = tid < 32u ? tid : (tid - 32u);
                const uint32_t partner = tid < 32u ? (tid + 32u) : (tid - 32u);
                const float c = in_args.verify_ctrl->qsa_rope_cos[m][pi];
                const float sn = in_args.verify_ctrl->qsa_rope_sin[m][pi];
                y = tid < 32u ? __fmaf_rn(normed, c, -__fmul_rn(s.red[partner], sn))
                              : __fmaf_rn(normed, c, __fmul_rn(s.red[partner], sn));
            }
            lds_barrier();
            const bf16_t y_bf = to_bf16(y);
            if (!is_k) {
                sc_bf16(kQwen4_35bMtpAttnOffQrot)[m * 4096u + head * kMtpHeadDim + tid] = y_bf;
            } else {
                const float kf = bf16_ptr(&y_bf);
                const bf16_t v_bf = sc_bf16(kQwen4_35bMtpAttnOffVraw)[m * 512u + head * kMtpHeadDim + tid];
                const float vf = bf16_ptr(&v_bf);
                float km = fabsf(kf);
                float vm = fabsf(vf);
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                    km = fmaxf(km, __shfl_xor(km, off, 32));
                    vm = fmaxf(vm, __shfl_xor(vm, off, 32));
                }
                if (lane == 0u) {
                    s.red[warp] = km;
                    s.red[8u + warp] = vm;
                }
                lds_barrier();
                if (warp == 0u) {
                    float bkm = (lane < 8u) ? s.red[lane] : 0.0f;
                    float bvm = (lane < 8u) ? s.red[8u + lane] : 0.0f;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                        bkm = fmaxf(bkm, __shfl_xor(bkm, off, 32));
                        bvm = fmaxf(bvm, __shfl_xor(bvm, off, 32));
                    }
                    if (lane == 0u) {
                        s.red[16u] = (bkm == 0.0f) ? 1.0f : (bkm / kMtpFp8E4M3Max);
                        s.red[17u] = (bvm == 0.0f) ? 1.0f : (bvm / kMtpFp8E4M3Max);
                    }
                }
                lds_barrier();
                const float k_sc = s.red[16u];
                const float v_sc = s.red[17u];
                if constexpr (kTreeD2) {
                    uint8_t* const self_kv = in_args.scratch + kQwen4_35bMtpAttnOffKrot + m * 1024u;
                    self_kv[head * kMtpHeadDim + tid] = mtp_cvt_fp8(kf / k_sc);
                    self_kv[512u + head * kMtpHeadDim + tid] = mtp_cvt_fp8(vf / v_sc);
                    if (tid == 0u) {
                        float* const self_sc = sc_f32(kQwen4_35bMtpOffYprime) + (m * kMtpKvHeads + head) * 2u;
                        self_sc[0] = k_sc;
                        self_sc[1] = v_sc;
                    }
                } else {
                    const uint32_t pos = in_args.positions[m];
                    const uint32_t lb = pos / in_args.page_tokens;
                    const uint32_t off = pos % in_args.page_tokens;
                    if (lb < in_args.block_table_stride) {
                        const uint32_t pg = in_args.block_table[lb];
                        if (pg < in_args.num_pages) {
                            const uint64_t elem = (static_cast<uint64_t>(pg) * in_args.page_tokens + off) *
                                                      (kMtpKvHeads * kMtpHeadDim) +
                                                  static_cast<uint64_t>(head) * kMtpHeadDim;
                            in_args.fp8_k_pool[elem + tid] = mtp_cvt_fp8(kf / k_sc);
                            in_args.fp8_v_pool[elem + tid] = mtp_cvt_fp8(vf / v_sc);
                            if (tid == 0u) {
                                const size_t si = (static_cast<size_t>(pg) * in_args.page_tokens + off) *
                                                      kMtpKvHeads + head;
                                in_args.fp8_k_scale_pool[si] = k_sc;
                                in_args.fp8_v_scale_pool[si] = v_sc;
                            }
                        }
                    }
                }
            }
            if (idx + active_grid() < total_qk) {
                lds_barrier();
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    // 6. Split-K FP8 Sliding-Window Paged Attention + Gate Sigmoid Multiply -> AttnGated
    {
        const uint32_t splits =
            (kTreeD2 || m_count == 1u) ? ((in_args.positions[0] < 64u) ? 1u : 7u)
                                      : ((m_count == 2u) ? 3u : ((m_count <= 4u) ? 2u : 1u));
        const uint32_t total_attn = m_count * kMtpQHeads * splits;
        float* partials = sc_f32(kQwen4_35bMtpAttnOffPartials);

        const float attn_scale = 0.0625f;
        for (uint32_t idx = cta; idx < total_attn; idx += active_grid()) {
            const uint32_t sp = idx % splits;
            const uint32_t mh = idx / splits;
            const uint32_t m = mh / kMtpQHeads;
            const uint32_t qh = mh % kMtpQHeads;
            const uint32_t kvh = qh >> 3u;
            const uint32_t pos = in_args.positions[m];
            const uint32_t visible = pos + 1u;

            const bf16_t* q_ptr = sc_bf16(kQwen4_35bMtpAttnOffQrot) + m * 4096u + qh * kMtpHeadDim + lane * 8u;
            float q_reg[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] = bf16_ptr(q_ptr + j);

            float run_max = -INFINITY;
            float run_sum = 0.0f;
            float acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            uint32_t sink_len = 0u;
            uint32_t win_beg = 0u;
            if (in_args.window_tokens != 0u) {
                const uint32_t sink_end =
                    in_args.sink_valid != 0u ? ((in_args.sink_tokens + 3u) & ~3u) : 0u;
                sink_len = sink_end < visible ? sink_end : visible;
                uint32_t first_tok =
                    (visible > in_args.window_tokens) ? (visible - in_args.window_tokens) : 0u;
                if (in_args.kv_valid_from > first_tok) first_tok = in_args.kv_valid_from;
                if (first_tok > pos) first_tok = pos;
                const uint32_t first_aligned = first_tok & ~3u;
                win_beg = first_aligned > sink_len ? first_aligned : sink_len;
            }
            const uint32_t vis_count = sink_len + (visible - win_beg);
            const uint32_t tok_per_split = (vis_count + splits - 1u) / splits;
            const uint32_t u_beg = sp * tok_per_split;
            const uint32_t u_end = (u_beg + tok_per_split < vis_count) ? (u_beg + tok_per_split) : vis_count;

            for (uint32_t u = u_beg + warp; u < u_end; u += 8u) {
                const uint32_t t = (u < sink_len) ? u : (win_beg + (u - sink_len));
                const uint8_t* kp = nullptr;
                const uint8_t* vp = nullptr;
                float ks = 1.0f;
                float vs = 1.0f;
                if constexpr (kTreeD2) {
                    if (t == pos) {
                        const uint8_t* const self_kv = in_args.scratch + kQwen4_35bMtpAttnOffKrot + m * 1024u;
                        kp = self_kv + kvh * kMtpHeadDim;
                        vp = self_kv + 512u + kvh * kMtpHeadDim;
                        const float* const self_sc = sc_f32(kQwen4_35bMtpOffYprime) + (m * kMtpKvHeads + kvh) * 2u;
                        ks = self_sc[0];
                        vs = self_sc[1];
                    }
                }
                if (kp == nullptr) {
                    const uint32_t lb = t / in_args.page_tokens;
                    const uint32_t off = t % in_args.page_tokens;
                    if (lb >= in_args.block_table_stride) continue;
                    const uint32_t pg = in_args.block_table[lb];
                    if (pg >= in_args.num_pages) continue;
                    const uint64_t elem = (static_cast<uint64_t>(pg) * in_args.page_tokens + off) *
                                              (kMtpKvHeads * kMtpHeadDim) +
                                          static_cast<uint64_t>(kvh) * kMtpHeadDim;
                    const size_t si = (static_cast<size_t>(pg) * in_args.page_tokens + off) * kMtpKvHeads + kvh;
                    ks = in_args.fp8_k_scale_pool[si];
                    vs = in_args.fp8_v_scale_pool[si];
                    kp = in_args.fp8_k_pool + elem;
                    vp = in_args.fp8_v_pool + elem;
                }
                const uint2 kw = *reinterpret_cast<const uint2*>(kp + lane * 8u);
                const uint2 vw_raw = *reinterpret_cast<const uint2*>(vp + lane * 8u);
                float k0, k1, k2, k3, k4, k5, k6, k7;
                mtp_unpack_fp8_4(kw.x, k0, k1, k2, k3);
                mtp_unpack_fp8_4(kw.y, k4, k5, k6, k7);
                float dot = q_reg[0] * k0 + q_reg[1] * k1 + q_reg[2] * k2 + q_reg[3] * k3 +
                            q_reg[4] * k4 + q_reg[5] * k5 + q_reg[6] * k6 + q_reg[7] * k7;
#pragma unroll
                for (uint32_t off_s = 16u; off_s > 0u; off_s >>= 1u) dot += __shfl_xor(dot, off_s, 32);
                const float score = dot * ks * attn_scale;
                const float next_max = fmaxf(run_max, score);
                const float alpha = __expf(run_max - next_max);
                const float w = __expf(score - next_max);
                const float vw = w * vs;
                run_sum = run_sum * alpha + w;
                run_max = next_max;
                float v0, v1, v2, v3, v4, v5, v6, v7;
                mtp_unpack_fp8_4(vw_raw.x, v0, v1, v2, v3);
                mtp_unpack_fp8_4(vw_raw.y, v4, v5, v6, v7);
                acc[0] = acc[0] * alpha + vw * v0;
                acc[1] = acc[1] * alpha + vw * v1;
                acc[2] = acc[2] * alpha + vw * v2;
                acc[3] = acc[3] * alpha + vw * v3;
                acc[4] = acc[4] * alpha + vw * v4;
                acc[5] = acc[5] * alpha + vw * v5;
                acc[6] = acc[6] * alpha + vw * v6;
                acc[7] = acc[7] * alpha + vw * v7;
            }

            if (lane == 0u) {
                s.red[warp] = run_max;
                s.red[8u + warp] = run_sum;
            }
            float* acc_lds = s.u.exl3.accum;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc_lds[warp * 256u + lane * 8u + j] = acc[j];
            lds_barrier();

            float gmax = -INFINITY;
            for (uint32_t w = 0u; w < 8u; ++w) gmax = fmaxf(gmax, s.red[w]);
            float gsum = 0.0f;
            float out_v = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float ws = s.red[8u + w];
                if (ws > 0.0f) {
                    const float sc = __expf(s.red[w] - gmax);
                    gsum += ws * sc;
                    out_v += acc_lds[w * 256u + tid] * sc;
                }
            }

            if (splits == 1u) {
                const float res = gsum > 0.0f ? (out_v / gsum) : 0.0f;
                const bf16_t g_bf = sc_bf16(kQwen4_35bMtpAttnOffQproj)[m * 8192u + qh * 512u + 256u + tid];
                const float gate = 1.0f / (1.0f + __expf(-bf16_ptr(&g_bf)));
                sc_bf16(kQwen4_35bMtpAttnOffGated)[m * 4096u + qh * 256u + tid] = to_bf16(res * gate);
            } else {
                float* p = partials + static_cast<size_t>(mh * splits + sp) * 258u;
                p[tid] = out_v;
                if (tid == 0u) {
                    p[256u] = gmax;
                    p[257u] = gsum;
                }
            }
            lds_barrier();
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);

        if (splits > 1u) {
            for (uint32_t mh = cta; mh < m_count * kMtpQHeads; mh += active_grid()) {
                const uint32_t m = mh / kMtpQHeads;
                const uint32_t qh = mh % kMtpQHeads;
                float gmax = -INFINITY;
                for (uint32_t sp = 0u; sp < splits; ++sp) {
                    gmax = fmaxf(gmax, partials[static_cast<size_t>(mh * splits + sp) * 258u + 256u]);
                }
                float gsum = 0.0f;
                float out_v = 0.0f;
                for (uint32_t sp = 0u; sp < splits; ++sp) {
                    const float* p = partials + static_cast<size_t>(mh * splits + sp) * 258u;
                    const float ps = p[257u];
                    if (ps > 0.0f) {
                        const float sc = __expf(p[256u] - gmax);
                        gsum += ps * sc;
                        out_v += p[tid] * sc;
                    }
                }
                const float res = gsum > 0.0f ? (out_v / gsum) : 0.0f;
                const bf16_t g_bf = sc_bf16(kQwen4_35bMtpAttnOffQproj)[m * 8192u + qh * 512u + 256u + tid];
                const float gate = 1.0f / (1.0f + __expf(-bf16_ptr(&g_bf)));
                sc_bf16(kQwen4_35bMtpAttnOffGated)[m * 4096u + qh * 256u + tid] = to_bf16(res * gate);
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
    }

    // 7. O-proj (2048 x 4096, 16 nblocks x 7 ksplits = 112 tasks <= 124 WG -> 1 wave!)
    {
        const auto& wo = in_args.weights[in_args.w_o];
        const uint32_t o_kchunks = wo.cols >> 7u;
        const uint32_t o_nblocks = wo.rows >> 7u;
        const uint32_t o_ksplits = (wo.format != kEncBf16 && o_nblocks == 16u && o_kchunks == 32u) ? 7u : 1u;
        if (wo.format != kEncBf16) {
            for (uint32_t gw = cta * 8u + warp; gw < m_count * o_kchunks; gw += active_grid() * 8u) {
                const uint32_t m = gw / o_kchunks;
                const uint32_t qkc = gw % o_kchunks;
                quantize_128_chunk_suh(
                    sc_bf16(kQwen4_35bMtpAttnOffGated) + m * wo.cols, nullptr,
                    static_cast<const uint16_t*>(wo.payload.exl3.suh),
                    qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
        float* yprime = sc_f32(kQwen4_35bMtpOffYprime);
        for (uint32_t task = cta; task < o_nblocks * o_ksplits; task += active_grid()) {
            const uint32_t nb = task % o_nblocks;
            const uint32_t sp = task / o_nblocks;
            const uint32_t kc0 = (sp * o_kchunks) / o_ksplits;
            const uint32_t kc1 = ((sp + 1u) * o_kchunks) / o_ksplits;
            if (tid < m_count) {
                s.u.exl3.q_base_lds[tid] = tid * o_kchunks;
                s.u.exl3.in_off_lds[tid] = tid * wo.cols;
                s.u.exl3.out_off_lds[tid] = tid * kH;
            }
            lds_barrier();
            mtp_exec_exl3_task(
                wo, 0u, nb, m_count, kc0, kc1, sc_qc(), sc_qs(),
                sc_bf16(kQwen4_35bMtpAttnOffGated), nullptr, o_ksplits == 1u,
                sc_bf16(kQwen4_35bMtpOffSublayer),
                yprime + sp * kH + nb * 128u, 16384u, s, tid);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);

        // 8. Attn HC Apply + fused O-proj reduce + MLP HC RMSNorm -> HyperB + Normed
        const bf16_t* mlp_nw = static_cast<const bf16_t*>(in_args.params[in_args.p_mlp_hc_norm].device_ptr);
        for (uint32_t idx = cta; idx < m_count * kHc; idx += active_grid()) {
            const uint32_t m = idx >> 2u;
            const uint32_t h = idx & 3u;
            const bf16_t* raw = sc_bf16(kQwen4_35bMtpOffHyperA) + m * kW + h * kH;
            const bf16_t* inj = sc_bf16(kQwen4_35bMtpOffInject) + m * 256u;
            bf16_t* nxt = sc_bf16(kQwen4_35bMtpOffHyperB) + m * kW + h * kH;
            bf16_t* normed = sc_bf16(kQwen4_35bMtpOffNormed) + m * kW + h * kH;
            const bf16_t* nw = mlp_nw + h * kH;
            const float inj_h = bf16_ptr(inj + h);
            if (o_ksplits > 1u) {
                const uint32_t c0 = warp * 128u + lane * 4u;
                const uint32_t c1 = c0 + kH / 2u;
                const float* yps = yprime + static_cast<size_t>(m) * 16384u;
                float4 s0{0.f, 0.f, 0.f, 0.f}, s1{0.f, 0.f, 0.f, 0.f};
                for (uint32_t sp = 0u; sp < o_ksplits; ++sp) {
                    const float4 p0 = *reinterpret_cast<const float4*>(yps + sp * kH + c0);
                    const float4 p1 = *reinterpret_cast<const float4*>(yps + sp * kH + c1);
                    s0.x += p0.x; s0.y += p0.y; s0.z += p0.z; s0.w += p0.w;
                    s1.x += p1.x; s1.y += p1.y; s1.z += p1.z; s1.w += p1.w;
                }
                exl3_detail::fwht128(s0.x, s0.y, s0.z, s0.w, lane);
                exl3_detail::fwht128(s1.x, s1.y, s1.z, s1.w, lane);
                const uint16_t* svh = static_cast<const uint16_t*>(wo.payload.exl3.svh);
                const bf16_t sb0[4] = {
                    to_bf16((s0.x * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 0u])),
                    to_bf16((s0.y * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 1u])),
                    to_bf16((s0.z * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 2u])),
                    to_bf16((s0.w * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 3u])),
                };
                const bf16_t sb1[4] = {
                    to_bf16((s1.x * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 0u])),
                    to_bf16((s1.y * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 1u])),
                    to_bf16((s1.z * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 2u])),
                    to_bf16((s1.w * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 3u])),
                };
                const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + c0);
                const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + c1);
                const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + c0);
                const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + c1);
                float xv0[4], xv1[4];
                short4_t n0, n1;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_ptr(&sb0[j]) * inj_h);
                    const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_ptr(&sb1[j]) * inj_h);
                    n0[j] = static_cast<short>(a0.data);
                    n1[j] = static_cast<short>(a1.data);
                    xv0[j] = bf16_ptr(&a0);
                    xv1[j] = bf16_ptr(&a1);
                }
                *reinterpret_cast<short4_t*>(nxt + c0) = n0;
                *reinterpret_cast<short4_t*>(nxt + c1) = n1;
                rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, c0, c1, in_args.eps, s, tid);
            } else {
                const bf16_t* sub = sc_bf16(kQwen4_35bMtpOffSublayer) + m * kH;
                const uint32_t b0 = tid * 4u;
                const uint32_t b1 = b0 + kThreads * 4u;
                const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
                const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
                const short4_t sub0 = *reinterpret_cast<const short4_t*>(sub + b0);
                const short4_t sub1 = *reinterpret_cast<const short4_t*>(sub + b1);
                const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                float xv0[4], xv1[4];
                short4_t n0, n1;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_short(sub0[j]) * inj_h);
                    const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_short(sub1[j]) * inj_h);
                    n0[j] = static_cast<short>(a0.data);
                    n1[j] = static_cast<short>(a1.data);
                    xv0[j] = bf16_ptr(&a0);
                    xv1[j] = bf16_ptr(&a1);
                }
                *reinterpret_cast<short4_t*>(nxt + b0) = n0;
                *reinterpret_cast<short4_t*>(nxt + b1) = n1;
                rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, in_args.eps, s, tid);
            }
            lds_barrier();
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    // 9. MLP HyperConnection: inject partials + hc_down -> hc_up_mix
    mtp_hc_inject_partials(
        in_args.weights[in_args.w_mlp_hc_inject], sc_bf16(kQwen4_35bMtpOffNormed),
        sc_qs(), m_count, s, cta, tid);
    mtp_hc_down_fast(
        in_args.weights[in_args.w_mlp_hc_down], sc_bf16(kQwen4_35bMtpOffNormed),
        sc_bf16(kQwen4_35bMtpOffHcLow), m_count, s, cta, tid);
    grid_barrier(in_args.ctrl, s.base_epoch, tid);
    mtp_hc_up_mix_fast(
        in_args.weights[in_args.w_mlp_hc_up], sc_bf16(kQwen4_35bMtpOffHcLow),
        sc_bf16(kQwen4_35bMtpOffNormed), sc_qs(),
        sc_bf16(kQwen4_35bMtpOffInject), sc_bf16(kQwen4_35bMtpOffMixed),
        true, m_count, s, cta, tid);
    grid_barrier(in_args.ctrl, s.base_epoch, tid);

    // 10. MoE Router + Shared Gate + Shared P1 prequant
    const bool has_shared = (in_args.w_shared_gate_proj != runtime::kNoWeight);
    {
        const bf16_t* post_norm = sc_bf16(kQwen4_35bMtpOffMixed);
        if (cta < 64u) {
            const bf16_t* wr_base = static_cast<const bf16_t*>(in_args.weights[in_args.w_router].payload.bf16.data);
            const uint32_t sub = warp >> 2u;
            const uint32_t sub_w = warp & 3u;
            for (uint32_t r_cta = cta; r_cta < 128u; r_cta += 64u) {
                const uint32_t e = r_cta * 2u + sub;
                const bf16_t* wr = wr_base + static_cast<uint64_t>(e) * kH;
                const uint32_t c0 = sub_w * 512u + lane * 8u;
                const uint32_t c1 = c0 + 256u;
                const short8_t wv0 = *reinterpret_cast<const short8_t*>(wr + c0);
                const short8_t wv1 = *reinterpret_cast<const short8_t*>(wr + c1);
                for (uint32_t m0 = 0u; m0 < m_count; m0 += 4u) {
                    const uint32_t m_sub = (m_count - m0) > 4u ? 4u : (m_count - m0);
                    float acc[4]{0.f, 0.f, 0.f, 0.f};
                    for (uint32_t mi = 0u; mi < m_sub; ++mi) {
                        const uint32_t m = m0 + mi;
                        const bf16_t* pm = post_norm + m * kH;
                        const short8_t xv0 = *reinterpret_cast<const short8_t*>(pm + c0);
                        const short8_t xv1 = *reinterpret_cast<const short8_t*>(pm + c1);
                        float am = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            am += bf16_short(wv0[j]) * bf16_short(xv0[j]) +
                                  bf16_short(wv1[j]) * bf16_short(xv1[j]);
                        acc[mi] = am;
                    }
                    for (uint32_t mi = 0u; mi < m_sub; ++mi) {
                        const uint32_t m = m0 + mi;
                        float am = acc[mi];
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                        if (lane == 0u) s.red[warp] = am;
                        lds_barrier();
                        if (tid < 2u) {
                            const uint32_t b = tid * 4u;
                            in_args.verify_ctrl->router_logits[m][r_cta * 2u + tid] =
                                s.red[b] + s.red[b + 1u] + s.red[b + 2u] + s.red[b + 3u];
                        }
                        lds_barrier();
                    }
                }
            }
        } else if (cta < 80u && in_args.w_shared_gate != runtime::kNoWeight) {
            const uint32_t m = (cta - 64u) * 4u + warp;
            if (warp < 4u && m < m_count) {
                const bf16_t* ws = static_cast<const bf16_t*>(in_args.weights[in_args.w_shared_gate].payload.bf16.data);
                const bf16_t* pm = post_norm + m * kH;
                float sg = 0.0f;
                for (uint32_t c = lane * 8u; c < kH; c += 256u) {
                    const short8_t wv = *reinterpret_cast<const short8_t*>(ws + c);
                    const short8_t xv = *reinterpret_cast<const short8_t*>(pm + c);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) sg += bf16_short(wv[j]) * bf16_short(xv[j]);
                }
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) sg += __shfl_down(sg, off, 32);
                if (lane == 0u) in_args.verify_ctrl->shared_logit[m] = sg;
            }
        } else if (cta >= 80u && has_shared) {
            for (uint32_t lc = cta - 80u; lc < m_count * 4u; lc += (active_grid() - 80u)) {
                const uint32_t m = lc >> 2u;
                const uint32_t hb = lc & 3u;
                const bool is_up = (hb >= 2u);
                const uint32_t kc = (hb & 1u) * 8u + warp;
                const auto& sw = in_args.weights[is_up ? in_args.w_shared_up_proj : in_args.w_shared_gate_proj];
                if (sw.format != kEncBf16) {
                    const uint32_t qslot = (is_up ? m_count * 16u : 0u) + m * 16u + kc;
                    quantize_128_chunk_suh(
                        post_norm + m * kH, nullptr,
                        static_cast<const uint16_t*>(sw.payload.exl3.suh),
                        kc, lane, true, sc_qc() + qslot * 32u, sc_qs() + qslot);
                }
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    // 11. Top-8 Routing + Shared P1 (gate + up)
    {
        if (cta == 0u) {
            for (uint32_t m = warp; m < m_count; m += 8u) {
                mtp_top8_one_warp(
                    in_args.verify_ctrl->router_logits[m],
                    in_args.verify_ctrl->sel_expert[m],
                    in_args.verify_ctrl->sel_weight[m], lane);
            }
            lds_barrier();
            group_verify_routes(*in_args.verify_ctrl, s.u.routes, m_count, tid);
        } else if (has_shared && cta >= 1u && cta <= 8u) {
            const bool is_up = (cta >= 5u);
            const uint32_t nb = (cta - 1u) & 3u;
            const auto& sw = in_args.weights[is_up ? in_args.w_shared_up_proj : in_args.w_shared_gate_proj];
            if (tid < m_count) {
                s.u.exl3.q_base_lds[tid] = (is_up ? m_count * 16u : 0u) + tid * 16u;
                s.u.exl3.in_off_lds[tid] = tid * kH;
                s.u.exl3.out_off_lds[tid] = tid * kI;
            }
            lds_barrier();
            mtp_exec_exl3_task(
                sw, 0u, nb, m_count, 0u, 16u, sc_qc(), sc_qs(),
                sc_bf16(kQwen4_35bMtpOffMixed), nullptr, true,
                sc_bf16(is_up ? kQwen4_35bMtpMoeOffSharedUp : kQwen4_35bMtpMoeOffSharedGate),
                nullptr, 128u, s, tid);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    // 12. Prequant for Routed P1 + Shared P2
    {
        const uint32_t ucnt = in_args.verify_ctrl->unique_count;
        const auto& wg = in_args.weights[in_args.w_gate_experts];
        const auto& wu = in_args.weights[in_args.w_up_experts];
        const auto& wsd = in_args.weights[in_args.w_shared_down_proj];
        const uint32_t routed_pq = m_count * kTopK * 32u;
        const uint32_t shared_pq = has_shared ? (m_count * 4u) : 0u;
        for (uint32_t gw = cta * 8u + warp; gw < routed_pq + shared_pq; gw += active_grid() * 8u) {
            if (gw < routed_pq) {
                const uint32_t ps = gw >> 5u;
                const uint32_t rem = gw & 31u;
                const bool is_up = (rem >= 16u);
                const uint32_t qkc = rem & 15u;
                const auto& pw = is_up ? wu : wg;
                if (pw.format != kEncBf16) {
                    const uint32_t pm = ps / kTopK;
                    const uint32_t pk = ps % kTopK;
                    const uint32_t exp_id = static_cast<uint32_t>(in_args.verify_ctrl->sel_expert[pm][pk]);
                    const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                        static_cast<const uint8_t*>(pw.payload.exl3.suh) +
                        static_cast<uint64_t>(exp_id) * pw.payload.exl3.suh_batch_stride_bytes);
                    quantize_128_chunk_suh(
                        sc_bf16(kQwen4_35bMtpOffMixed) + pm * kH, nullptr, suh,
                        qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
                }
            } else if (has_shared && wsd.format != kEncBf16) {
                const uint32_t srel = gw - routed_pq;
                const uint32_t m = srel >> 2u;
                const uint32_t qkc = srel & 3u;
                quantize_128_chunk_suh(
                    sc_bf16(kQwen4_35bMtpMoeOffSharedGate) + m * kI,
                    sc_bf16(kQwen4_35bMtpMoeOffSharedUp) + m * kI,
                    static_cast<const uint16_t*>(wsd.payload.exl3.suh),
                    qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);

        // 13. Routed P1 + Shared P2
        const uint32_t routed_tasks = ucnt * 8u;
        const uint32_t shared_tasks = has_shared ? 16u : 0u;
        for (uint32_t task = cta; task < routed_tasks + shared_tasks; task += active_grid()) {
            if (task < routed_tasks) {
                const uint32_t u = task >> 3u;
                const uint32_t sub = task & 7u;
                const bool is_up = (sub >= 4u);
                const uint32_t nb = is_up ? (sub - 4u) : sub;
                const uint32_t m_cnt = in_args.verify_ctrl->unique_pair_count[u];
                const uint32_t exp_id = static_cast<uint32_t>(in_args.verify_ctrl->unique_expert_id[u]);
                if (tid < m_cnt) {
                    const uint32_t pm = in_args.verify_ctrl->unique_pair_m[u][tid];
                    const uint32_t pk = in_args.verify_ctrl->unique_pair_k[u][tid];
                    const uint32_t ps = pm * kTopK + pk;
                    s.u.exl3.q_base_lds[tid] = ps * 32u + (is_up ? 16u : 0u);
                    s.u.exl3.in_off_lds[tid] = pm * kH;
                    s.u.exl3.out_off_lds[tid] = ps * kI;
                }
                lds_barrier();
                mtp_exec_exl3_task(
                    is_up ? wu : wg, exp_id, nb, m_cnt, 0u, 16u, sc_qc(), sc_qs(),
                    sc_bf16(kQwen4_35bMtpOffMixed), nullptr, true,
                    sc_bf16(is_up ? kQwen4_35bMtpMoeOffRoutedUp : kQwen4_35bMtpMoeOffRoutedGate),
                    nullptr, 128u, s, tid);
            } else {
                const uint32_t nb = task - routed_tasks;
                if (tid < m_count) {
                    s.u.exl3.q_base_lds[tid] = routed_pq + tid * 4u;
                    s.u.exl3.in_off_lds[tid] = tid * kI;
                    s.u.exl3.out_off_lds[tid] = tid * kH;
                }
                lds_barrier();
                mtp_exec_exl3_task(
                    wsd, 0u, nb, m_count, 0u, 4u, sc_qc(), sc_qs(),
                    sc_bf16(kQwen4_35bMtpMoeOffSharedGate),
                    sc_bf16(kQwen4_35bMtpMoeOffSharedUp),
                    true, sc_bf16(kQwen4_35bMtpMoeOffSharedOut), nullptr, 128u, s, tid);
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    // 14. Prequant for Routed P2 + Routed P2 GEMM
    {
        const uint32_t ucnt = in_args.verify_ctrl->unique_count;
        const auto& wd = in_args.weights[in_args.w_down_experts];
        if (wd.format != kEncBf16) {
            const uint32_t p2_pq = m_count * kTopK * 4u;
            for (uint32_t gw = cta * 8u + warp; gw < p2_pq; gw += active_grid() * 8u) {
                const uint32_t ps = gw >> 2u;
                const uint32_t qkc = gw & 3u;
                const uint32_t pm = ps / kTopK;
                const uint32_t pk = ps % kTopK;
                const uint32_t exp_id = static_cast<uint32_t>(in_args.verify_ctrl->sel_expert[pm][pk]);
                const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(wd.payload.exl3.suh) +
                    static_cast<uint64_t>(exp_id) * wd.payload.exl3.suh_batch_stride_bytes);
                quantize_128_chunk_suh(
                    sc_bf16(kQwen4_35bMtpMoeOffRoutedGate) + ps * kI,
                    sc_bf16(kQwen4_35bMtpMoeOffRoutedUp) + ps * kI,
                    suh, qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
        const uint32_t p2_tasks = ucnt * 16u;
        for (uint32_t task = cta; task < p2_tasks; task += active_grid()) {
            const uint32_t u = task >> 4u;
            const uint32_t nb = task & 15u;
            const uint32_t m_cnt = in_args.verify_ctrl->unique_pair_count[u];
            const uint32_t exp_id = static_cast<uint32_t>(in_args.verify_ctrl->unique_expert_id[u]);
            if (tid < m_cnt) {
                const uint32_t pm = in_args.verify_ctrl->unique_pair_m[u][tid];
                const uint32_t pk = in_args.verify_ctrl->unique_pair_k[u][tid];
                const uint32_t ps = pm * kTopK + pk;
                s.u.exl3.q_base_lds[tid] = ps * 4u;
                s.u.exl3.in_off_lds[tid] = ps * kI;
                s.u.exl3.out_off_lds[tid] = ps * kH;
            }
            lds_barrier();
            mtp_exec_exl3_task(
                wd, exp_id, nb, m_cnt, 0u, 4u, sc_qc(), sc_qs(),
                sc_bf16(kQwen4_35bMtpMoeOffRoutedGate),
                sc_bf16(kQwen4_35bMtpMoeOffRoutedUp),
                true, sc_bf16(kQwen4_35bMtpMoeOffRoutedOut), nullptr, 128u, s, tid);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    // 15. MoE Combine + MLP HC Apply -> wide_hidden_out[0..m_count-1] + Mixer RMSNorm on last row!
    {
        for (uint32_t idx = cta; idx < m_count * 8u; idx += active_grid()) {
            const uint32_t m = idx >> 3u;
            const uint32_t f = (idx & 7u) * kThreads + tid;
            float acc = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < kTopK; ++k) {
                const float w = in_args.verify_ctrl->sel_weight[m][k];
                const bf16_t* eo = sc_bf16(kQwen4_35bMtpMoeOffRoutedOut) + (m * kTopK + k) * kH;
                acc += bf16_ptr(eo + f) * w;
            }
            if (has_shared) {
                const float sg = in_args.verify_ctrl->shared_logit[m];
                const float gate = 1.0f / (1.0f + __expf(-sg));
                acc += bf16_ptr(sc_bf16(kQwen4_35bMtpMoeOffSharedOut) + m * kH + f) * gate;
            }
            sc_bf16(kQwen4_35bMtpOffSublayer)[m * kH + f] = to_bf16(acc);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);

        const bf16_t* mixer_nw = static_cast<const bf16_t*>(in_args.params[in_args.p_mixer_norm].device_ptr);
        for (uint32_t idx = cta; idx < m_count * kHc; idx += active_grid()) {
            const uint32_t m = idx >> 2u;
            const uint32_t h = idx & 3u;
            const bf16_t* raw = sc_bf16(kQwen4_35bMtpOffHyperB) + m * kW + h * kH;
            const bf16_t* sub = sc_bf16(kQwen4_35bMtpOffSublayer) + m * kH;
            const bf16_t* inj = sc_bf16(kQwen4_35bMtpOffInject) + m * 256u;
            bf16_t* wide_dst = in_args.wide_hidden_out + m * kW + h * kH;
            const float inj_h = bf16_ptr(inj + h);
            const uint32_t b0 = tid * 4u;
            const uint32_t b1 = b0 + kThreads * 4u;
            const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
            const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
            const short4_t sub0 = *reinterpret_cast<const short4_t*>(sub + b0);
            const short4_t sub1 = *reinterpret_cast<const short4_t*>(sub + b1);
            float xv0[4], xv1[4];
            short4_t n0, n1;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_short(sub0[j]) * inj_h);
                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_short(sub1[j]) * inj_h);
                n0[j] = static_cast<short>(a0.data);
                n1[j] = static_cast<short>(a1.data);
                xv0[j] = bf16_ptr(&a0);
                xv1[j] = bf16_ptr(&a1);
            }
            *reinterpret_cast<short4_t*>(wide_dst + b0) = n0;
            *reinterpret_cast<short4_t*>(wide_dst + b1) = n1;
            if (kTreeD2 || m + 1u == m_count) {
                const bf16_t* nw = mixer_nw + h * kH;
                const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                bf16_t* normed = sc_bf16(kQwen4_35bMtpOffNormed) + (kTreeD2 ? (m * kW) : 0u) + h * kH;
                rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, in_args.eps, s, tid);
                lds_barrier();
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    const uint32_t mix_rows = kTreeD2 ? m_count : 1u;
    mtp_hc_down_fast(
        in_args.weights[in_args.w_mixer_down], sc_bf16(kQwen4_35bMtpOffNormed),
        sc_bf16(kQwen4_35bMtpOffHcLow), mix_rows, s, cta, tid);
    grid_barrier(in_args.ctrl, s.base_epoch, tid);
    mtp_hc_up_mix_fast(
        in_args.weights[in_args.w_mixer_up], sc_bf16(kQwen4_35bMtpOffHcLow),
        sc_bf16(kQwen4_35bMtpOffNormed), sc_qs(),
        nullptr, in_args.final_hidden_out,
        false, mix_rows, s, cta, tid);

    if constexpr (!kTreeD2) {
    if (in_args.hs_suh != nullptr && in_args.hs_x_codes != nullptr &&
        in_args.hs_x_scales != nullptr && in_args.hs_scratch != nullptr) {
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
        if (cta < 16u && tid < 32u) {
            constexpr uint32_t kHidden = 2048u;
            constexpr uint32_t kGroups = 16u;
            using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
            const uint32_t col4 = cta * 128u + tid * 4u;
            const u32x2_t xp = *reinterpret_cast<const u32x2_t*>(in_args.final_hidden_out + col4);
            const u32x2_t sp = *reinterpret_cast<const u32x2_t*>(in_args.hs_suh + col4);
            float v0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[0] & 0xFFFFu));
            float v1 = __uint_as_float(xp[0] & 0xFFFF0000u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[0] >> 16u));
            float v2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[1] & 0xFFFFu));
            float v3 = __uint_as_float(xp[1] & 0xFFFF0000u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[1] >> 16u));
            exl3_detail::fwht128(v0, v1, v2, v3, tid);
            v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) peak = fmaxf(peak, __shfl_xor(peak, o, 32));
            const float sc = peak * (1.0f / 127.0f);
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            auto q8 = [&](float v) -> int8_t {
                return static_cast<int8_t>(static_cast<int32_t>(
                    fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f)));
            };
            const int8_t c0 = q8(v0), c1 = q8(v1), c2 = q8(v2), c3 = q8(v3);
            const uint32_t packed =
                (static_cast<uint32_t>(static_cast<uint8_t>(c0))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24u);
            *reinterpret_cast<uint32_t*>(in_args.hs_x_codes + col4) = packed;
            constexpr size_t kGscaleOff = (kHidden * sizeof(uint16_t) + 255u) & ~size_t(255u);
            constexpr size_t kGbiasOff = (kGscaleOff + kGroups * sizeof(float) + 255u) & ~size_t(255u);
            auto* sb = static_cast<uint8_t*>(in_args.hs_scratch);
            auto* xh = reinterpret_cast<_Float16*>(sb);
            const float f0 = static_cast<float>(c0) * (1.0f / 128.0f);
            const float f1 = static_cast<float>(c1) * (1.0f / 128.0f);
            const float f2 = static_cast<float>(c2) * (1.0f / 128.0f);
            const float f3 = static_cast<float>(c3) * (1.0f / 128.0f);
            xh[col4 + 0u] = static_cast<_Float16>(f0);
            xh[col4 + 1u] = static_cast<_Float16>(f1);
            xh[col4 + 2u] = static_cast<_Float16>(f2);
            xh[col4 + 3u] = static_cast<_Float16>(f3);
            float sum = (f0 + f1) + (f2 + f3);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            if (tid == 0u) {
                in_args.hs_x_scales[cta] = sc;
                reinterpret_cast<float*>(sb + kGscaleOff)[cta] = 128.0f * sc;
                reinterpret_cast<float*>(sb + kGbiasOff)[cta] = 1027.5f * sum;
            }
        }
    }
    }
}

}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_mtp_draft_fp8(const Qwen4_35bMtpDraftArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qwen4_35b_mtp_draft_fp8_body<false>(*in_args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_mtp_draft_tree_d2_fp8(const Qwen4_35bMtpDraftArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    qwen4_35b_mtp_draft_fp8_body<true>(*in_args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}
#endif

}
