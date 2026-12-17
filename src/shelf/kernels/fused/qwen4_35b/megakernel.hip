#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/kernels/fused/qwen4_35b/megakernel.h>
#include "detail/common_device.h"

namespace shelf::kernel {
namespace {

template <KVCacheDType kKvDType, uint32_t kTpSize, bool kEp2, typename... Cvec>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(kEp2 && kKvDType == KVCacheDType::ROTG4 ? 10 : 12, 12)))
void qwen4_35b_decode_megakernel_kernel(
    Qwen4_35bMegakernelArgs in_args, Cvec... extra) {
    constexpr bool kHasCvec = sizeof...(Cvec) != 0;
    const Qwen4_35bCvecArgs cvec{extra...};
    const uint32_t tid = threadIdx.x;

    __shared__ Qwen4SharedMem s;
    static_assert(sizeof(Qwen4_35bMegakernelArgs) % 4u == 0u, "args size multiple of 4");
    static_assert(sizeof(Qwen4_35bLayerDesc) % 4u == 0u, "ld size multiple of 4");
    static_assert(sizeof(Qwen4_35bLayerDesc) <= kThreads * 4u, "ld fits one warp copy pass");
    if (tid == 0u) {
        *reinterpret_cast<Qwen4_35bMegakernelArgs*>(s.args_buf) = in_args;
        s.base_epoch = __scoped_atomic_load_n(&in_args.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.tp_ar_target = (kTpSize > 1u)
            ? __scoped_atomic_load_n(&in_args.ctrl->tp_ar_arrived, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)
            : 0ull;
        s.cta_lds = blockIdx.x;
        s.tp_seq = (kTpSize == 2u && in_args.fg_my_flags != nullptr)
            ? tp_ld32_sys(&in_args.fg_my_flags[4u])
            : 0u;
        if constexpr (kTpSize == 4u) {
            if (blockIdx.x == 0u) {
                __scoped_atomic_store_n(&in_args.ctrl->tp_ar_aborted, 0u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
    lds_barrier();

    const Qwen4_35bMegakernelArgs& args =
        *reinterpret_cast<const Qwen4_35bMegakernelArgs*>(s.args_buf);
    const Qwen4_35bLayerDesc& ld =
        *reinterpret_cast<const Qwen4_35bLayerDesc*>(s.ld_buf);
    auto sc_bf16 = [&](uint32_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(args.scratch + off);
    };
    auto sc_qc = [&]() -> uint32_t* {
        return reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bScratchOffQCodes);
    };
    auto sc_qs = [&]() -> float* {
        return reinterpret_cast<float*>(args.scratch + kQwen4_35bScratchOffQScales);
    };

    {
        const int32_t tok = args.token_ids[0];
        const auto& ew = args.weights[args.w_embed];
        const bool is_int8_w32 = (ew.format == kEncInt8W32);
        const bool has_table = is_int8_w32
            ? (ew.payload.block.codes != nullptr && ew.payload.block.scales != nullptr)
            : (ew.format == kEncBf16 && ew.payload.bf16.data != nullptr);
        const bool tok_valid =
            has_table && tok >= 0 && static_cast<uint32_t>(tok) < ew.rows;
        if (!tok_valid) {
            if constexpr (kTpSize > 1u) {
                if (blockIdx.x == 0u && tid == 0u && args.fg_aborted) {
                    tp_st32_sys(args.fg_aborted, 1u);
                    tp_wait_stores();
                }
            }
            if (blockIdx.x == 0u && tid == 0u && args.error_word != nullptr) {
                atomicCAS(args.error_word,
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
            }
            if (blockIdx.x < 8u && args.final_hidden_out != nullptr) {
                args.final_hidden_out[blockIdx.x * kThreads + tid] = bf16_t{0};
            }
            if (blockIdx.x < 32u && args.wide_hidden_out != nullptr) {
                args.wide_hidden_out[blockIdx.x * kThreads + tid] = bf16_t{0};
            }
            if (blockIdx.x < 8u) {
                for (uint32_t t = 0u; t < kQwen4_35bMaxTaps; ++t) {
                    if (args.tap_outputs[t] != nullptr) {
                        args.tap_outputs[t][blockIdx.x * kThreads + tid] = bf16_t{0};
                    }
                }
            }
            return;
        }
        if (blockIdx.x < 8u) {
            const uint32_t c = blockIdx.x * kThreads + tid;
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
            bf16_t* hyper_a = sc_bf16(kQwen4_35bScratchOffHyperA);
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) hyper_a[h * kH + c] = val;
        } else if (blockIdx.x == 8u && tid < 32u) {
            const uint32_t pos0 = args.positions != nullptr ? args.positions[0] : 0u;
            const uint32_t rope_pos0 = args.rope_positions != nullptr ? args.rope_positions[0] : pos0;
            const double freq = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                ? args.rope_inv_freq[tid]
                : 1.0 / pow(static_cast<double>(args.rope_theta), static_cast<double>(tid) / 32.0);
            double sn = 0.0, cs = 0.0;
            sincos(static_cast<double>(rope_pos0) * freq, &sn, &cs);
            args.ctrl->qsa_rope_cos[tid] = static_cast<float>(cs) * args.rope_attention_factor;
            args.ctrl->qsa_rope_sin[tid] = static_cast<float>(sn) * args.rope_attention_factor;
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    uint32_t h_cur_off = kQwen4_35bScratchOffHyperA;
    uint32_t h_nxt_off = kQwen4_35bScratchOffHyperB;
    bool skip_next_hc_rmsnorm = false;
    constexpr uint32_t kExtPleIn = 0xFFFFFFFEu;
    constexpr uint32_t kExtFinalOut = 0xFFFFFFFDu;

    for (uint32_t li = 0u; li <= args.layer_count; ++li) {
        const bool is_final_mixer = (li == args.layer_count);
        if (tid < sizeof(Qwen4_35bLayerDesc) / 4u) {
            const uint32_t* src_ld = reinterpret_cast<const uint32_t*>(
                args.layers + (is_final_mixer ? 0u : li));
            reinterpret_cast<uint32_t*>(s.ld_buf)[tid] = src_ld[tid];
        }
        if (tid == 0u) {
            s.cta_lds = blockIdx.x;
            s.fused_o_proj_splits = 0u;
            s.fused_o_proj_w = runtime::kNoWeight;
        }
        lds_barrier();
        uint32_t pc = is_final_mixer ? 11u : (ld.has_ple != 0u && args.ple_external != nullptr ? 0u : 3u);
        bool skip_hc_mix = false;
        bool skip_mlp_rmsnorm = false;

        for (;;) {
            uint32_t tid_pc = tid;
            uint32_t cta_pc = s.cta_lds;
            asm("" : "+v"(tid_pc), "+v"(cta_pc));
            {
            const uint32_t tid = tid_pc;
            const uint32_t cta = cta_pc;
            const uint32_t slot = args.slots != nullptr ? args.slots[0] : 0u;
            const uint32_t pos = args.positions != nullptr ? args.positions[0] : 0u;
            GemmMode gemm_mode = kGemmNone;
            uint32_t w_idx = runtime::kNoWeight;
            uint32_t lin_in_off = 0u;
            uint32_t lin_out_off = 0u;
            uint32_t pq_count = 0u;
            bool skip_gemm = false;

            switch (pc) {
                case 0u:
                    skip_next_hc_rmsnorm = false;
                    pq_count = 32u;
                    lin_in_off = kExtPleIn;
                    gemm_mode = kGemmLinearPack;
                    break;
                case 2u:
                    run_ple_tail(args, ld, sc_bf16(h_cur_off), sc_bf16(h_nxt_off),
                                 args.ctrl, s.base_epoch, s, cta, tid, slot);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    pc = 3u;
                    continue;
                case 3u:
                    if (!skip_next_hc_rmsnorm) {
                        rmsnorm_groups_bf16_all_ctas(
                            sc_bf16(h_cur_off),
                            static_cast<const bf16_t*>(args.params[ld.p_attn_hc_norm].device_ptr),
                            sc_bf16(kQwen4_35bScratchOffNormed),
                            kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, tid);
                    }
                    skip_next_hc_rmsnorm = false;
                    hc_inject_partials(args.weights[ld.w_attn_hc_inject],
                                       sc_bf16(kQwen4_35bScratchOffNormed), sc_qs(), s, cta, tid);
                    pq_count = is_hc_fast_enc(args.weights[ld.w_attn_hc_down].format) ? 0u : 64u;
                    w_idx = ld.w_attn_hc_down;
                    lin_in_off = kQwen4_35bScratchOffNormed;
                    lin_out_off = kQwen4_35bScratchOffHcLow;
                    gemm_mode = kGemmLinear;
                    break;
                case 4u:
                    w_idx = ld.w_attn_hc_up;
                    lin_in_off = kQwen4_35bScratchOffHcLow;
                    lin_out_off = kQwen4_35bScratchOffHcUp;
                    gemm_mode = kGemmLinear;
                    break;
                case 5u: {
                    if (!skip_hc_mix) {
                        const bool inject_from_scales =
                            is_hc_fast_enc(args.weights[ld.w_attn_hc_down].format) &&
                            args.weights[ld.w_attn_hc_down].rows == 256u &&
                            args.weights[ld.w_attn_hc_down].cols == 8192u &&
                            args.weights[ld.w_attn_hc_up].format == kEncBf16;
                        hc_mix_reduce(inject_from_scales, sc_qs(), sc_bf16(kQwen4_35bScratchOffInject),
                                      sc_bf16(kQwen4_35bScratchOffHcUp),
                                      sc_bf16(kQwen4_35bScratchOffNormed),
                                      sc_bf16(kQwen4_35bScratchOffMixed),
                                      args.ctrl, s.base_epoch, cta, tid);
                    }
                    skip_hc_mix = false;
                    const bf16_t* mixed = sc_bf16(kQwen4_35bScratchOffMixed);
                    lin_in_off = kQwen4_35bScratchOffMixed;
                    const uint32_t warp = tid >> 5u;
                    const uint32_t lane = tid & 31u;
                    if (ld.is_gdn) {
                        const bool inline_gdn_pq =
                            args.weights[ld.w_attn0].format != kEncBf16 &&
                            args.weights[ld.w_attn1].format != kEncBf16 &&
                            args.weights[ld.w_attn0].cols == kH &&
                            args.weights[ld.w_attn1].cols == kH &&
                            args.weights[ld.w_attn1].rows == args.gdn_val_heads * 128u &&
                            (kTpSize == 1u
                                ? (args.gdn_val_heads == 32u)
                                : (kTpSize == 2u
                                    ? (args.gdn_val_heads == 16u && args.gdn_key_heads == 8u &&
                                       args.weights[ld.w_attn0].rows == 4096u)
                                    : (args.gdn_val_heads == 8u && args.gdn_key_heads == 4u &&
                                       args.weights[ld.w_attn0].rows == 2048u)));
                        if (!inline_gdn_pq) {
                            const uint32_t gdn_vh = args.gdn_val_heads;
                            if (cta >= 4u && cta < 4u + 2u * gdn_vh) {
                                const uint32_t idx_ab = cta - 4u;
                                const bool is_a = (idx_ab >= gdn_vh);
                                const uint32_t row = is_a ? (idx_ab - gdn_vh) : idx_ab;
                                const auto& abw = args.weights[is_a ? ld.w_attn3 : ld.w_attn2];
                                ConstGlobalPtr<bf16_t> wrow = as_global(
                                    static_cast<const bf16_t*>(abw.payload.bf16.data) +
                                    static_cast<uint64_t>(row) * kH);
                                ConstGlobalPtr<bf16_t> mx = as_global(mixed);
                                const uint32_t c = warp * 256u + lane * 8u;
                                const short8_t wv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(wrow + c);
                                const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(mx + c);
                                float acc = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    acc += bf16_short(wv[j]) * bf16_short(xv[j]);
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) s.red[warp] = acc;
                                lds_barrier();
                                if (warp == 0u) {
                                    float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                                    for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                                    if (lane == 0u) {
                                        sc_bf16(kQwen4_35bOffGdnAB +
                                                (is_a ? gdn_vh * sizeof(bf16_t) : 0u))[row] =
                                            to_bf16(bsum);
                                    }
                                }
                            }
                            pq_count = 32u;
                        }
                        gemm_mode = kGemmLinearPack;
                    } else {
                        const bool inline_qsa_pq =
                            args.weights[ld.w_attn0].format != kEncBf16 &&
                            args.weights[ld.w_attn1].format != kEncBf16 &&
                            args.weights[ld.w_attn2].format != kEncBf16 &&
                            args.weights[ld.w_attn4].format != kEncBf16 &&
                            args.weights[ld.w_attn0].cols == kH &&
                            args.weights[ld.w_attn1].cols == kH &&
                            args.weights[ld.w_attn2].cols == kH &&
                            args.weights[ld.w_attn4].cols == kH;
                        pq_count = inline_qsa_pq ? 0u : 64u;
                        gemm_mode = kGemmLinearPack;
                    }
                    break;
                }
                case 9u:
                    if constexpr (kTpSize == 2u) {
                        if (cta == 0u && tid == 0u) tp_ar_link_wake(args, s.tp_seq);
                    }
                    if (ld.is_gdn) {
                        const bool fused_gdn_ab =
                            args.weights[ld.w_attn0].format != kEncBf16 &&
                            args.weights[ld.w_attn1].format != kEncBf16 &&
                            args.weights[ld.w_attn0].cols == kH &&
                            args.weights[ld.w_attn1].cols == kH &&
                            args.weights[ld.w_attn1].rows == args.gdn_val_heads * 128u &&
                            (kTpSize == 1u
                                ? (args.gdn_val_heads == 32u)
                                : (kTpSize == 2u
                                    ? (args.gdn_val_heads == 16u && args.gdn_key_heads == 8u &&
                                       args.weights[ld.w_attn0].rows == 4096u)
                                    : (args.gdn_val_heads == 8u && args.gdn_key_heads == 4u &&
                                       args.weights[ld.w_attn0].rows == 2048u)));
                        const bool fused_gdn_p3 =
                            (args.gdn_val_heads == (kQwen4_35bGdnValHeads / kTpSize)) &&
                            args.weights[ld.w_attn4].format != kEncBf16 &&
                            args.weights[ld.w_attn4].rows == kH &&
                            args.weights[ld.w_attn4].cols == args.gdn_val_heads * 128u;
                        run_gdn_core<kTpSize>(args, ld, args.ctrl, s.base_epoch, s, cta, tid, slot,
                                              fused_gdn_ab, fused_gdn_p3);
                        w_idx = ld.w_attn4;
                        lin_in_off = kQwen4_35bOffGdnGated;
                    } else {
                        run_qsa_core<kKvDType, kTpSize>(args, ld, args.ctrl, s.base_epoch, s, cta, tid, slot, pos);
                        w_idx = ld.w_attn3;
                        lin_in_off = kQwen4_35bOffQsaAttnGated;
                    }
                    lin_out_off = kQwen4_35bScratchOffSublayer;
                    gemm_mode = kGemmLinear;
                    break;
                case 10u: {
                    bf16_t* sublayer = sc_bf16(kQwen4_35bScratchOffSublayer);
                    const bool did_fused_o_proj = (s.fused_o_proj_splits > 1u);
                    if constexpr (kTpSize == 2u) {
                        const uint32_t seq = s.tp_seq + 1u;
                        const uint32_t slot_ar = seq & 1u;
                        const uint64_t target = s.tp_ar_target + 8ull;
                        if (cta < 8u) {
                            uint4 local_u4 = make_uint4(0u, 0u, 0u, 0u);
                            if (did_fused_o_proj) {
                                tp_cta8_o_proj_split_to_lds(
                                    args, s.fused_o_proj_splits, s.fused_o_proj_w, cta, s, tid);
                                if (tid < 32u) local_u4 = reinterpret_cast<const uint4*>(s.u.sel.hist)[tid];
                            } else if (tid < 32u) {
                                local_u4 = reinterpret_cast<const uint4*>(sublayer)[cta * 32u + tid];
                            }
                            tp_cta8_exchange_and_signal(args, slot_ar, local_u4, sublayer, cta, tid);
                        }
                        if (cta < kHc) {
                            tp_cta4_wait_and_apply_hc_rmsnorm(
                                args, target, sublayer, h_cur_off, h_nxt_off, ld.p_mlp_hc_norm,
                                false, true, cta, s, tid);
                        }
                        if (tid == 0u) {
                            s.tp_seq = seq;
                            s.tp_ar_target = target;
                            s.fused_o_proj_splits = 0u;
                        }
                        grid_barrier(args.ctrl, s.base_epoch, tid);
                        { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                        skip_mlp_rmsnorm = true;
                        pc = 11u;
                        continue;
                    } else if constexpr (kTpSize == 4u) {
                        const uint64_t target = s.tp_ar_target + 1ull;
                        float* const ar_f32 =
                            reinterpret_cast<float*>(args.scratch + kQwen4_35bScratchOffYprime);
                        if (cta == 0u) {
                            uint4 local_u4 = make_uint4(0u, 0u, 0u, 0u);
                            if (did_fused_o_proj) {
                                tp4_cta0_o_proj_split_to_lds(
                                    args, s.fused_o_proj_splits, s.fused_o_proj_w, s, tid);
                                local_u4 = reinterpret_cast<const uint4*>(s.u.sel.hist)[tid];
                            } else {
                                local_u4 = reinterpret_cast<const uint4*>(sublayer)[tid];
                            }
                            tp4_cta0_exchange_and_signal(args, local_u4, ar_f32, s, tid);
                        }
                        if (cta < kHc) {
                            tp4_cta4_wait_and_apply_hc_rmsnorm(
                                args, target, ar_f32, h_cur_off, h_nxt_off, ld.p_mlp_hc_norm,
                                false, true, cta, s, tid);
                        }
                        if (tid == 0u) {
                            s.tp_ar_target = target;
                            s.fused_o_proj_splits = 0u;
                        }
                        grid_barrier(args.ctrl, s.base_epoch, tid);
                        if (__scoped_atomic_load_n(
                                &args.ctrl->tp_ar_aborted, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) != 0u) {
                            return;
                        }
                        { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                        skip_mlp_rmsnorm = true;
                        pc = 11u;
                        continue;
                    }
                    if (cta < kHc) {
                        const uint32_t h = cta;
                        const bf16_t* raw = sc_bf16(h_cur_off) + h * kH;
                        bf16_t* nxt = sc_bf16(h_nxt_off) + h * kH;
                        const bf16_t* inj = sc_bf16(kQwen4_35bScratchOffInject);
                        const bf16_t* nw =
                            static_cast<const bf16_t*>(args.params[ld.p_mlp_hc_norm].device_ptr) + h * kH;
                        bf16_t* normed = sc_bf16(kQwen4_35bScratchOffNormed) + h * kH;
                        const float inj_h = bf16_ptr(inj + h);
                        if (did_fused_o_proj) {
                            const uint32_t warp = tid >> 5u;
                            const uint32_t lane = tid & 31u;
                            const uint32_t c0 = warp * 128u + lane * 4u;
                            const uint32_t c1 = c0 + kH / 2u;
                            const float* yps = reinterpret_cast<const float*>(
                                args.scratch + kQwen4_35bScratchOffYprime);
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
                            rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, c0, c1, args.eps, s, tid);
                        } else {
                            const uint32_t b0 = tid * 4u;
                            const uint32_t b1 = b0 + kThreads * 4u;
                            const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
                            const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
                            const short4_t sub0 = *reinterpret_cast<const short4_t*>(sublayer + b0);
                            const short4_t sub1 = *reinterpret_cast<const short4_t*>(sublayer + b1);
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
                            rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, args.eps, s, tid);
                        }
                    }
                    if (tid == 0u) s.fused_o_proj_splits = 0u;
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    skip_mlp_rmsnorm = true;
                    pc = 11u;
                    continue;
                }
                case 11u: {
                    if (is_final_mixer && args.wide_hidden_out != nullptr &&
                        !skip_next_hc_rmsnorm && cta < 32u) {
                        args.wide_hidden_out[cta * kThreads + tid] =
                            sc_bf16(h_cur_off)[cta * kThreads + tid];
                    }
                    const uint32_t pn = is_final_mixer ? args.p_mixer_norm : ld.p_mlp_hc_norm;
                    if (!skip_mlp_rmsnorm && !skip_next_hc_rmsnorm) {
                        rmsnorm_groups_bf16_all_ctas(
                            sc_bf16(h_cur_off),
                            static_cast<const bf16_t*>(args.params[pn].device_ptr),
                            sc_bf16(kQwen4_35bScratchOffNormed),
                            kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, tid);
                    }
                    skip_mlp_rmsnorm = false;
                    skip_next_hc_rmsnorm = false;
                    const uint32_t w_dn = is_final_mixer ? args.w_mixer_down : ld.w_mlp_hc_down;
                    if (!is_final_mixer) {
                        hc_inject_partials(args.weights[ld.w_mlp_hc_inject],
                                           sc_bf16(kQwen4_35bScratchOffNormed), sc_qs(), s, cta, tid);
                    }
                    pq_count = is_hc_fast_enc(args.weights[w_dn].format) ? 0u : 64u;
                    w_idx = w_dn;
                    lin_in_off = kQwen4_35bScratchOffNormed;
                    lin_out_off = kQwen4_35bScratchOffHcLow;
                    gemm_mode = kGemmLinear;
                    break;
                }
                case 12u:
                    w_idx = is_final_mixer ? args.w_mixer_up : ld.w_mlp_hc_up;
                    lin_in_off = kQwen4_35bScratchOffHcLow;
                    lin_out_off = kQwen4_35bScratchOffHcUp;
                    gemm_mode = kGemmLinear;
                    break;
                case 13u: {
                    if (!skip_hc_mix) {
                        const bool inject_from_scales =
                            !is_final_mixer &&
                            is_hc_fast_enc(args.weights[ld.w_mlp_hc_down].format) &&
                            args.weights[ld.w_mlp_hc_down].rows == 256u &&
                            args.weights[ld.w_mlp_hc_down].cols == 8192u &&
                            args.weights[ld.w_mlp_hc_up].format == kEncBf16;
                        hc_mix_reduce(inject_from_scales, sc_qs(), sc_bf16(kQwen4_35bScratchOffInject),
                                      sc_bf16(kQwen4_35bScratchOffHcUp),
                                      sc_bf16(kQwen4_35bScratchOffNormed),
                                      is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bScratchOffMixed),
                                      args.ctrl, s.base_epoch, cta, tid);
                    }
                    skip_hc_mix = false;
                    if (is_final_mixer) {
                        gemm_mode = kGemmNone;
                        pc = 99u;
                        break;
                    }
                    const bool moe_fused =
                        !kEp2 &&
                        (ld.w_shared_gate_proj != runtime::kNoWeight) &&
                        (ld.w_shared_up_proj != runtime::kNoWeight) &&
                        (ld.w_shared_down_proj != runtime::kNoWeight) &&
                        args.weights[ld.w_shared_gate_proj].format != kEncBf16 &&
                        args.weights[ld.w_shared_up_proj].format != kEncBf16 &&
                        args.weights[ld.w_shared_down_proj].format != kEncBf16 &&
                        (args.moe_inter == 512u || args.moe_inter == 256u || (kTpSize == 4u && args.moe_inter == 128u)) &&
                        args.weights[ld.w_shared_gate_proj].rows == args.moe_inter &&
                        args.weights[ld.w_shared_gate_proj].cols == 2048u &&
                        args.weights[ld.w_shared_up_proj].rows == args.moe_inter &&
                        args.weights[ld.w_shared_up_proj].cols == 2048u &&
                        args.weights[ld.w_shared_down_proj].cols == args.moe_inter &&
                        args.weights[ld.w_gate_experts].format != kEncBf16 &&
                        args.weights[ld.w_up_experts].format != kEncBf16 &&
                        args.weights[ld.w_gate_experts].cols == 2048u &&
                        args.weights[ld.w_up_experts].cols == 2048u;
                    if (moe_fused) {
                        run_moe_router_and_shared_p1_fused(
                            args, ld, sc_bf16(kQwen4_35bScratchOffMixed),
                            reinterpret_cast<float*>(args.scratch + kQwen4_35bScratchOffQCodes + 8192u),
                            args.ctrl, s.base_epoch, s, cta, tid);
                        pc = 14u;
                        continue;
                    }
                    run_moe_router_and_prequant_shared(
                        args, ld, sc_bf16(kQwen4_35bScratchOffMixed), sc_qc(), sc_qs(),
                        args.ctrl, s.base_epoch, s, cta, tid);
                    gemm_mode = kGemmMoeSharedP1;
                    break;
                }
                case 14u: {
                    const uint32_t n_local = kEp2 ? args.ctrl->local_expert_count : kTopK;
                    const bool has_shared = (ld.w_shared_gate_proj != runtime::kNoWeight);
                    const uint32_t shared_rows = has_shared
                        ? args.weights[ld.w_shared_gate_proj].rows : 0u;
                    const bool shared_split8 =
                        has_shared &&
                        args.weights[ld.w_shared_gate_proj].format != kEncBf16 &&
                        args.weights[ld.w_shared_up_proj].format != kEncBf16 &&
                        (shared_rows == 512u || shared_rows == 256u || (kTpSize == 4u && shared_rows == 128u)) &&
                        args.weights[ld.w_shared_gate_proj].cols == 2048u &&
                        args.weights[ld.w_shared_up_proj].rows == shared_rows &&
                        args.weights[ld.w_shared_up_proj].cols == 2048u;
                    const bool moe_fused =
                        !kEp2 && shared_split8 && shared_rows == args.moe_inter &&
                        (ld.w_shared_down_proj != runtime::kNoWeight) &&
                        args.weights[ld.w_shared_down_proj].format != kEncBf16 &&
                        args.weights[ld.w_shared_down_proj].cols == args.moe_inter &&
                        args.weights[ld.w_gate_experts].format != kEncBf16 &&
                        args.weights[ld.w_up_experts].format != kEncBf16 &&
                        args.weights[ld.w_gate_experts].cols == 2048u &&
                        args.weights[ld.w_up_experts].cols == 2048u &&
                        (args.moe_inter == 512u || args.moe_inter == 256u || (kTpSize == 4u && args.moe_inter == 128u));
                    pq_count = moe_fused
                        ? 0u
                        : (n_local * 32u + ((has_shared && !shared_split8) ? (args.weights[ld.w_shared_down_proj].cols >> 7u) : 0u));
                    gemm_mode = kGemmMoeP1;
                    break;
                }
                case 15u: {
                    if constexpr (kTpSize == 2u) {
                        if (cta == 0u && tid == 0u) tp_ar_link_wake(args, s.tp_seq);
                    }
                    const uint32_t n_local = kEp2 ? args.ctrl->local_expert_count : kTopK;
                    const bool has_shared = (ld.w_shared_gate_proj != runtime::kNoWeight);
                    const bool routed_split_fast =
                        args.weights[ld.w_gate_experts].format != kEncBf16 &&
                        args.weights[ld.w_up_experts].format != kEncBf16 &&
                        args.weights[ld.w_gate_experts].cols == 2048u &&
                        args.weights[ld.w_up_experts].cols == 2048u &&
                        (kEp2 ? (args.moe_inter == 512u)
                              : (args.moe_inter == 512u || args.moe_inter == 256u || (kTpSize == 4u && args.moe_inter == 128u)));
                    if (routed_split_fast) {
                        const uint32_t moe_nb = args.moe_inter >> 7u;
                        const uint32_t p1_splits = kEp2
                            ? ((n_local == 0u) ? 0u : (n_local <= 2u ? 8u : (n_local <= 4u ? 4u : 2u)))
                            : (kTpSize == 4u ? 8u : ((args.moe_inter == 256u) ? 4u : 2u));
                        const uint32_t red_ctas = n_local * moe_nb;
                        const float* yprime_split =
                            reinterpret_cast<const float*>(args.scratch + kQwen4_35bScratchOffYprime);
                        if (cta < red_ctas) {
                            const uint32_t ls = cta / moe_nb;
                            const uint32_t kc = cta % moe_nb;
                            const uint32_t slot_k = kEp2
                                ? static_cast<uint32_t>(args.ctrl->local_slots[ls])
                                : ls;
                            const uint32_t exp_id =
                                static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]) - args.expert_begin;
                            if (tid < 128u) {
                                const uint32_t g_base = ls * 2u * moe_nb * p1_splits;
                                const uint32_t u_base = g_base + moe_nb * p1_splits;
                                float gs = 0.0f;
                                float us = 0.0f;
                                for (uint32_t sp = 0u; sp < p1_splits; ++sp) {
                                    gs += yprime_split[(g_base + sp * moe_nb + kc) * 128u + tid];
                                    us += yprime_split[(u_base + sp * moe_nb + kc) * 128u + tid];
                                }
                                s.u.exl3.accum[tid] = gs;
                                s.u.exl3.accum[128u + tid] = us;
                            }
                            lds_barrier();
                            const uint32_t warp = tid >> 5u;
                            const uint32_t lane = tid & 31u;
                            const bool down_is_bf16 =
                                (args.weights[ld.w_down_experts].format == kEncBf16);
                            float gate_f[4]{};
                            if (warp < 2u) {
                                const bool is_up = (warp == 1u);
                                const auto& rw = args.weights[is_up ? ld.w_up_experts : ld.w_gate_experts];
                                const uint16_t* svh = reinterpret_cast<const uint16_t*>(
                                    static_cast<const uint8_t*>(rw.payload.exl3.svh) +
                                    static_cast<uint64_t>(exp_id) * rw.payload.exl3.svh_batch_stride_bytes) +
                                    kc * 128u;
                                const float* src_yp = s.u.exl3.accum + (is_up ? 128u : 0u);
                                float v0 = src_yp[lane * 4u + 0u];
                                float v1 = src_yp[lane * 4u + 1u];
                                float v2 = src_yp[lane * 4u + 2u];
                                float v3 = src_yp[lane * 4u + 3u];
                                exl3_detail::fwht128(v0, v1, v2, v3, lane);
                                const bf16_t b0 = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh[lane * 4u + 0u]));
                                const bf16_t b1 = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh[lane * 4u + 1u]));
                                const bf16_t b2 = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh[lane * 4u + 2u]));
                                const bf16_t b3 = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh[lane * 4u + 3u]));
                                if (down_is_bf16) {
                                    bf16_t* dst_r = sc_bf16(is_up ? kQwen4_35bOffMoeRoutedUp : kQwen4_35bOffMoeRoutedGate) +
                                        ls * args.moe_inter + kc * 128u;
                                    dst_r[lane * 4u + 0u] = b0;
                                    dst_r[lane * 4u + 1u] = b1;
                                    dst_r[lane * 4u + 2u] = b2;
                                    dst_r[lane * 4u + 3u] = b3;
                                } else if (!is_up) {
                                    gate_f[0] = bf16_ptr(&b0);
                                    gate_f[1] = bf16_ptr(&b1);
                                    gate_f[2] = bf16_ptr(&b2);
                                    gate_f[3] = bf16_ptr(&b3);
                                } else {
                                    s.red[lane * 4u + 0u] = bf16_ptr(&b0);
                                    s.red[lane * 4u + 1u] = bf16_ptr(&b1);
                                    s.red[lane * 4u + 2u] = bf16_ptr(&b2);
                                    s.red[lane * 4u + 3u] = bf16_ptr(&b3);
                                }
                            }
                            lds_barrier();
                            if (!down_is_bf16 && warp == 0u) {
                                const auto& dw = args.weights[ld.w_down_experts];
                                const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                                    static_cast<const uint8_t*>(dw.payload.exl3.suh) +
                                    static_cast<uint64_t>(exp_id) * dw.payload.exl3.suh_batch_stride_bytes) +
                                    kc * 128u + lane * 4u;
                                auto swi = [&](uint32_t j) -> float {
                                    const float g = gate_f[j];
                                    const float u = s.red[lane * 4u + j];
                                    const float a = __bfloat162float(
                                        __float2bfloat16(u * (g / (1.0f + __expf(-g)))));
                                    return a * f16_bits_to_f32(suh[j]);
                                };
                                float qsc = 0.0f;
                                const uint32_t packed = quantize_128_chunk(
                                    swi(0u), swi(1u), swi(2u), swi(3u), lane, qsc, false);
                                sc_qc()[cta * 32u + lane] = packed;
                                if (lane == 0u) sc_qs()[cta] = qsc;
                            }
                        } else if (has_shared && cta >= 32u && cta < 48u) {
                            const uint32_t task_nb = cta - 32u;
                            const auto& sw = args.weights[ld.w_shared_down_proj];
                            const bf16_t* task_in = sc_bf16(kQwen4_35bOffMoeSharedGate);
                            const bf16_t* task_up = sc_bf16(kQwen4_35bOffMoeSharedUp);
                            bf16_t* task_out = sc_bf16(kQwen4_35bOffMoeSharedOut);
                            if (sw.format == kEncBf16) {
                                const uint32_t tn = sw.rows;
                                const uint32_t tk = sw.cols;
                                const bf16_t* wbase = static_cast<const bf16_t*>(sw.payload.bf16.data);
                                const uint32_t warp = tid >> 5u;
                                const uint32_t lane = tid & 31u;
                                for (uint32_t r = task_nb * 128u + warp; r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
                                    const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
                                    float acc = 0.0f;
                                    for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                                        const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const float gv = bf16_ptr(task_in + c + j);
                                            const float xval = __bfloat162float(
                                                __float2bfloat16(bf16_ptr(task_up + c + j) * (gv / (1.0f + expf(-gv)))));
                                            acc += bf16_short(wv[j]) * xval;
                                        }
                                    }
#pragma unroll
                                    for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                                    if (lane == 0u) task_out[r] = to_bf16(acc);
                                }
                                lds_barrier();
                            } else {
                                const uint32_t warp = tid >> 5u;
                                const uint32_t lane = tid & 31u;
                                const uint32_t sw_chunks = sw.cols >> 7u;
                                const bool moe_fused =
                                    !kEp2 &&
                                    args.weights[ld.w_shared_gate_proj].format != kEncBf16 &&
                                    args.weights[ld.w_shared_up_proj].format != kEncBf16 &&
                                    (args.moe_inter == 512u || args.moe_inter == 256u || (kTpSize == 4u && args.moe_inter == 128u)) &&
                                    args.weights[ld.w_shared_gate_proj].rows == args.moe_inter &&
                                    args.weights[ld.w_shared_gate_proj].cols == 2048u &&
                                    args.weights[ld.w_shared_up_proj].rows == args.moe_inter &&
                                    args.weights[ld.w_shared_up_proj].cols == 2048u &&
                                    sw.cols == args.moe_inter;
                                if (moe_fused) {
                                    const bool is_up = (warp >= 4u);
                                    const uint32_t nb_s = warp & 3u;
                                    if (nb_s < sw_chunks) {
                                        const float* syp = reinterpret_cast<const float*>(
                                            args.scratch + kQwen4_35bScratchOffQCodes + 8192u) +
                                            (is_up ? 4096u : 0u) + nb_s * 128u + lane * 4u;
                                        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
                                        for (uint32_t sp = 0u; sp < 8u; ++sp) {
                                            const float4 p = *reinterpret_cast<const float4*>(syp + sp * 512u);
                                            v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
                                        }
                                        exl3_detail::fwht128(v0, v1, v2, v3, lane);
                                        const uint32_t w_sg = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                                        const uint16_t* svh_s =
                                            static_cast<const uint16_t*>(args.weights[w_sg].payload.exl3.svh) +
                                            nb_s * 128u + lane * 4u;
                                        bf16_t* dst_lds = is_up
                                            ? reinterpret_cast<bf16_t*>(s.u.exl3.accum)
                                            : reinterpret_cast<bf16_t*>(s.red);
                                        dst_lds[nb_s * 128u + lane * 4u + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh_s[0]));
                                        dst_lds[nb_s * 128u + lane * 4u + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh_s[1]));
                                        dst_lds[nb_s * 128u + lane * 4u + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh_s[2]));
                                        dst_lds[nb_s * 128u + lane * 4u + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh_s[3]));
                                    }
                                    lds_barrier();
                                    if (warp < sw_chunks) {
                                        const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
                                        quantize_128_chunk_suh(
                                            reinterpret_cast<const bf16_t*>(s.red),
                                            reinterpret_cast<const bf16_t*>(s.u.exl3.accum),
                                            suh, warp, lane, true,
                                            s.u.exl3.shared_q_codes + warp * 32u,
                                            s.u.exl3.shared_q_scales + warp);
                                    }
                                    lds_barrier();
                                } else {
                                    if (warp < sw_chunks) {
                                        const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
                                        quantize_128_chunk_suh(
                                            task_in, task_up, suh, warp, lane, true,
                                            s.u.exl3.shared_q_codes + warp * 32u,
                                            s.u.exl3.shared_q_scales + warp);
                                    }
                                    lds_barrier();
                                }
                                const uint32_t* tbase = nullptr;
                                uint32_t rate_x2 = 0u, local_nt = 0u;
                                resolve_exl3_expert_block(sw, 0u, task_nb, tbase, rate_x2, local_nt);
                                gemm_exl3_prequant_f32(
                                    true, tbase, rate_x2, local_nt,
                                    s.u.exl3.shared_q_codes, s.u.exl3.shared_q_scales,
                                    sw.rows, sw.cols, 0u, sw.cols >> 7u, s.u.exl3.accum, tid);
                                const uint16_t* svh = static_cast<const uint16_t*>(sw.payload.exl3.svh);
                                rotate_out_128_bf16(s.u.exl3.accum, svh + task_nb * 128u,
                                                    task_out + task_nb * 128u, tid);
                            }
                        }
                        grid_barrier(args.ctrl, s.base_epoch, tid);
                    } else if (args.weights[ld.w_down_experts].format != kEncBf16) {
                        pq_count = n_local * (args.moe_inter >> 7u);
                    }
                    gemm_mode = kGemmMoeP2;
                    break;
                }
                case 16u: {
                    const uint32_t n_local = kEp2 ? args.ctrl->local_expert_count : kTopK;
                    bf16_t* routed_out = sc_bf16(kQwen4_35bOffMoeRoutedOut);
                    bf16_t* shared_out_g = sc_bf16(kQwen4_35bOffMoeSharedOut);
                    const bool next_is_final = (li + 1u == args.layer_count);
                    const bool next_has_ple =
                        !next_is_final &&
                        (args.layers[li + 1u].has_ple != 0u && args.ple_external != nullptr);
                    const bool has_shared = (ld.w_shared_gate_proj != runtime::kNoWeight);
                    if constexpr (kTpSize == 2u) {
                        const uint32_t seq = s.tp_seq + 1u;
                        const uint32_t slot_ar = seq & 1u;
                        const uint64_t target = s.tp_ar_target + 8ull;
                        bf16_t* sublayer = sc_bf16(kQwen4_35bScratchOffSublayer);
                        if (cta < 8u) {
                            uint4 local_u4 = make_uint4(0u, 0u, 0u, 0u);
                            if (tid < 32u) {
                                const float sg = has_shared
                                    ? (1.0f / (1.0f + __expf(-args.ctrl->shared_logit)))
                                    : 0.0f;
                                const uint32_t base_f = (cta * 32u + tid) * 8u;
                                float acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                                for (uint32_t ls = 0u; ls < n_local; ++ls) {
                                    const uint32_t slot_k = kEp2
                                        ? static_cast<uint32_t>(args.ctrl->local_slots[ls])
                                        : ls;
                                    const float ew = args.ctrl->sel_weight[slot_k];
                                    const short8_t rv =
                                        *reinterpret_cast<const short8_t*>(routed_out + ls * kH + base_f);
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j)
                                        acc[j] = __fmaf_rn(ew, bf16_short(rv[j]), acc[j]);
                                }
                                if (has_shared) {
                                    const short8_t sv =
                                        *reinterpret_cast<const short8_t*>(shared_out_g + base_f);
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j)
                                        acc[j] = __fmaf_rn(sg, bf16_short(sv[j]), acc[j]);
                                }
                                auto pack2 = [](float a, float b) -> uint32_t {
                                    return static_cast<uint32_t>(to_bf16(a).data) |
                                           (static_cast<uint32_t>(to_bf16(b).data) << 16u);
                                };
                                local_u4 = make_uint4(
                                    pack2(acc[0], acc[1]), pack2(acc[2], acc[3]),
                                    pack2(acc[4], acc[5]), pack2(acc[6], acc[7]));
                            }
                            tp_cta8_exchange_and_signal(args, slot_ar, local_u4, sublayer, cta, tid);
                        }
                        if (cta < kHc) {
                            const uint32_t next_pn = next_is_final
                                ? args.p_mixer_norm
                                : args.layers[li + 1u].p_attn_hc_norm;
                            tp_cta4_wait_and_apply_hc_rmsnorm<kHasCvec>(
                                args, target, sublayer, h_cur_off, h_nxt_off, next_pn,
                                next_is_final, !next_has_ple, cta, s, tid, li, cvec);
                        }
                        if (tid == 0u) {
                            s.tp_seq = seq;
                            s.tp_ar_target = target;
                        }
                        skip_next_hc_rmsnorm = !next_has_ple;
                    } else if constexpr (kTpSize == 4u) {
                        const uint64_t target = s.tp_ar_target + 1ull;
                        float* const ar_f32 =
                            reinterpret_cast<float*>(args.scratch + kQwen4_35bScratchOffYprime);
                        if (cta == 0u) {
                            const float sg = has_shared
                                ? (1.0f / (1.0f + __expf(-args.ctrl->shared_logit)))
                                : 0.0f;
                            const uint32_t base_f = tid * 8u;
                            float acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                            for (uint32_t ls = 0u; ls < n_local; ++ls) {
                                const float ew = args.ctrl->sel_weight[ls];
                                const short8_t rv =
                                    *reinterpret_cast<const short8_t*>(routed_out + ls * kH + base_f);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    acc[j] = __fmaf_rn(ew, bf16_short(rv[j]), acc[j]);
                            }
                            if (has_shared) {
                                const short8_t sv =
                                    *reinterpret_cast<const short8_t*>(shared_out_g + base_f);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    acc[j] = __fmaf_rn(sg, bf16_short(sv[j]), acc[j]);
                            }
                            auto pack2 = [](float a, float b) -> uint32_t {
                                return static_cast<uint32_t>(to_bf16(a).data) |
                                       (static_cast<uint32_t>(to_bf16(b).data) << 16u);
                            };
                            const uint4 local_u4 = make_uint4(
                                pack2(acc[0], acc[1]), pack2(acc[2], acc[3]),
                                pack2(acc[4], acc[5]), pack2(acc[6], acc[7]));
                            tp4_cta0_exchange_and_signal(args, local_u4, ar_f32, s, tid);
                        }
                        if (cta < kHc) {
                            const uint32_t next_pn = next_is_final
                                ? args.p_mixer_norm
                                : args.layers[li + 1u].p_attn_hc_norm;
                            tp4_cta4_wait_and_apply_hc_rmsnorm<kHasCvec>(
                                args, target, ar_f32, h_cur_off, h_nxt_off, next_pn,
                                next_is_final, !next_has_ple, cta, s, tid, li, cvec);
                        }
                        if (tid == 0u) s.tp_ar_target = target;
                        skip_next_hc_rmsnorm = !next_has_ple;
                    } else if (!next_has_ple) {
                        bf16_t* h_cur = sc_bf16(h_cur_off);
                        bf16_t* h_nxt = sc_bf16(h_nxt_off);
                        const bf16_t* inj = sc_bf16(kQwen4_35bScratchOffInject);
                        if (cta < kHc) {
                            const bf16_t* shared_out = shared_out_g;
                            const uint32_t h = cta;
                            const uint32_t next_down = next_is_final
                                ? args.w_mixer_down : args.layers[li + 1u].w_attn_hc_down;
                            const bool exl3_hc = args.weights[next_down].format ==
                                quantization::WeightFormat::Exl3Mul24;
                            const uint32_t b0 = tid * (exl3_hc ? 8u : 4u);
                            const uint32_t b1 = b0 + (exl3_hc ? 4u : kThreads * 4u);
                            float acc0[4]{0.f, 0.f, 0.f, 0.f};
                            float acc1[4]{0.f, 0.f, 0.f, 0.f};
                            for (uint32_t e = 0u; e < kTopK; ++e) {
                                const float ew = args.ctrl->sel_weight[e];
                                const short4_t r0 =
                                    *reinterpret_cast<const short4_t*>(routed_out + e * kH + b0);
                                const short4_t r1 =
                                    *reinterpret_cast<const short4_t*>(routed_out + e * kH + b1);
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    acc0[j] = __fmaf_rn(ew, bf16_short(r0[j]), acc0[j]);
                                    acc1[j] = __fmaf_rn(ew, bf16_short(r1[j]), acc1[j]);
                                }
                            }
                            const float sg = 1.0f / (1.0f + __expf(-args.ctrl->shared_logit));
                            const short4_t sh0 = *reinterpret_cast<const short4_t*>(shared_out + b0);
                            const short4_t sh1 = *reinterpret_cast<const short4_t*>(shared_out + b1);
                            const short4_t raw0 =
                                *reinterpret_cast<const short4_t*>(h_cur + h * kH + b0);
                            const short4_t raw1 =
                                *reinterpret_cast<const short4_t*>(h_cur + h * kH + b1);
                            const uint32_t next_pn = next_is_final
                                ? args.p_mixer_norm
                                : args.layers[li + 1u].p_attn_hc_norm;
                            const bf16_t* nw =
                                static_cast<const bf16_t*>(args.params[next_pn].device_ptr) + h * kH;
                            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                            const float inj_h = bf16_ptr(inj + h);
                            float xv0[4], xv1[4];
                            short4_t n0, n1;
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t s0 =
                                    to_bf16(__fmaf_rn(sg, bf16_short(sh0[j]), acc0[j]));
                                const bf16_t s1 =
                                    to_bf16(__fmaf_rn(sg, bf16_short(sh1[j]), acc1[j]));
                                const bf16_t a0 =
                                    to_bf16(bf16_short(raw0[j]) + bf16_ptr(&s0) * inj_h);
                                const bf16_t a1 =
                                    to_bf16(bf16_short(raw1[j]) + bf16_ptr(&s1) * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                xv0[j] = bf16_ptr(&a0);
                                xv1[j] = bf16_ptr(&a1);
                            }
                            if constexpr (kHasCvec) {
                                float cvec_s = 0.0f;
                                if (cvec_layer_active_uniform(cvec, li, cvec_s)) {
                                    const float* const cvec_v =
                                        cvec.cvec_dirs + static_cast<size_t>(li) * kH;
                                    cvec_project_2048_in_regs(n0, n1, b0, b1, cvec_v, cvec_s, s, tid);
#pragma unroll
                                    for (uint32_t j = 0u; j < 4u; ++j) {
                                        xv0[j] = bf16_short(n0[j]);
                                        xv1[j] = bf16_short(n1[j]);
                                    }
                                }
                            }
                            *reinterpret_cast<short4_t*>(h_nxt + h * kH + b0) = n0;
                            *reinterpret_cast<short4_t*>(h_nxt + h * kH + b1) = n1;
                            if (next_is_final && args.wide_hidden_out != nullptr) {
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + h * kH + b0) = n0;
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + h * kH + b1) = n1;
                            }
                            bf16_t* normed = sc_bf16(kQwen4_35bScratchOffNormed) + h * kH;
                            rmsnorm_2048_from_regs(
                                xv0, xv1, wv0, wv1, normed, b0, b1, args.eps, s, tid);
                        }
                        skip_next_hc_rmsnorm = true;
                    } else {
                        bf16_t* h_cur = sc_bf16(h_cur_off);
                        bf16_t* h_nxt = sc_bf16(h_nxt_off);
                        const bf16_t* inj = sc_bf16(kQwen4_35bScratchOffInject);
                        if (cta < 8u) {
                            const uint32_t f = cta * kThreads + tid;
                            float acc = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < kTopK; ++j)
                                acc = __fmaf_rn(args.ctrl->sel_weight[j], bf16_ptr(routed_out + j * kH + f), acc);
                            const float sg = 1.0f / (1.0f + __expf(-args.ctrl->shared_logit));
                            acc = __fmaf_rn(sg, bf16_ptr(shared_out_g + f), acc);
                            const bf16_t sub_bf = to_bf16(acc);
                            const float sub_f = bf16_ptr(&sub_bf);
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const uint32_t idx = h * kH + f;
                                h_nxt[idx] = to_bf16(bf16_ptr(h_cur + idx) + sub_f * bf16_ptr(inj + h));
                            }
                        }
                        if constexpr (kHasCvec) {
                            float cvec_s = 0.0f;
                            if (cvec_layer_active_uniform(cvec, li, cvec_s)) {
                                grid_barrier(args.ctrl, s.base_epoch, tid);
                                if (cta < kHc) {
                                    const uint32_t b0 = tid * 4u;
                                    const uint32_t b1 = b0 + kThreads * 4u;
                                    const float* const cvec_v =
                                        cvec.cvec_dirs + static_cast<size_t>(li) * kH;
                                    bf16_t* dst = h_nxt + cta * kH;
                                    short4_t n0 = *reinterpret_cast<const short4_t*>(dst + b0);
                                    short4_t n1 = *reinterpret_cast<const short4_t*>(dst + b1);
                                    cvec_project_2048_in_regs(n0, n1, b0, b1, cvec_v, cvec_s, s, tid);
                                    *reinterpret_cast<short4_t*>(dst + b0) = n0;
                                    *reinterpret_cast<short4_t*>(dst + b1) = n1;
                                }
                            }
                        }
                        skip_next_hc_rmsnorm = false;
                    }
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                    if constexpr (kTpSize == 4u) {
                        if (__scoped_atomic_load_n(
                                &args.ctrl->tp_ar_aborted, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) != 0u) {
                            return;
                        }
                    }
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    if (ld.tap_index < kQwen4_35bMaxTaps &&
                        args.tap_outputs[ld.tap_index] != nullptr && cta < 8u) {
                        const uint32_t f = cta * kThreads + tid;
                        const bf16_t* h_layer = sc_bf16(h_cur_off) + f;
                        const float sum =
                            bf16_ptr(h_layer) +
                            bf16_ptr(h_layer + kH) +
                            bf16_ptr(h_layer + 2u * kH) +
                            bf16_ptr(h_layer + 3u * kH);
                        args.tap_outputs[ld.tap_index][f] = to_bf16(sum * 0.25f);
                    }
                    pc = 99u;
                    break;
                }
                default:
                    pc = 99u;
                    break;
            }

            if (pc == 99u) break;

            constexpr bool is_ep2_cur = kEp2;
            const uint32_t n_local_cur = kEp2 ? args.ctrl->local_expert_count : kTopK;
            const bool has_shared_cur = (ld.w_shared_gate_proj != runtime::kNoWeight);
            const uint32_t shared_rows_cur = has_shared_cur
                ? args.weights[ld.w_shared_gate_proj].rows : 0u;
            const bool shared_split8_cur =
                has_shared_cur &&
                args.weights[ld.w_shared_gate_proj].format != kEncBf16 &&
                args.weights[ld.w_shared_up_proj].format != kEncBf16 &&
                (shared_rows_cur == 512u || shared_rows_cur == 256u || (kTpSize == 4u && shared_rows_cur == 128u)) &&
                args.weights[ld.w_shared_gate_proj].cols == 2048u &&
                args.weights[ld.w_shared_up_proj].rows == shared_rows_cur &&
                args.weights[ld.w_shared_up_proj].cols == 2048u;
            const bool moe_fused_cur =
                !is_ep2_cur && shared_split8_cur && shared_rows_cur == args.moe_inter &&
                (ld.w_shared_down_proj != runtime::kNoWeight) &&
                args.weights[ld.w_shared_down_proj].format != kEncBf16 &&
                args.weights[ld.w_shared_down_proj].cols == args.moe_inter &&
                args.weights[ld.w_gate_experts].format != kEncBf16 &&
                args.weights[ld.w_up_experts].format != kEncBf16 &&
                args.weights[ld.w_gate_experts].cols == 2048u &&
                args.weights[ld.w_up_experts].cols == 2048u &&
                (args.moe_inter == 512u || args.moe_inter == 256u || (kTpSize == 4u && args.moe_inter == 128u));
            const bool need_shared_red = (pc == 14u && shared_split8_cur && !moe_fused_cur);

            if (pq_count > 0u || need_shared_red) {
                const uint32_t gw = cta * 8u + (tid >> 5u);
                const uint32_t lane = tid & 31u;
                if (gw < pq_count) {
                    uint32_t qw = runtime::kNoWeight, qexp = 0u, qkc = 0u;
                    const bf16_t* qin = nullptr;
                    const bf16_t* qup = nullptr;
                    if (pc == 0u) {
                        qw = (gw >= 16u) ? ld.w_ple_val : ld.w_ple_key;
                        qin = args.ple_external;
                        qkc = gw & 15u;
                    } else if (pc == 3u || pc == 11u) {
                        qw = is_final_mixer ? args.w_mixer_down
                            : (pc == 3u ? ld.w_attn_hc_down : ld.w_mlp_hc_down);
                        qin = sc_bf16(kQwen4_35bScratchOffNormed);
                        qkc = gw;
                    } else if (pc == 5u) {
                        const uint32_t slot_id = gw >> 4u;
                        qw = ld.is_gdn
                            ? ((slot_id == 0u) ? ld.w_attn0 : ld.w_attn1)
                            : ((slot_id == 0u) ? ld.w_attn0
                                : ((slot_id == 1u) ? ld.w_attn1
                                    : ((slot_id == 2u) ? ld.w_attn2 : ld.w_attn4)));
                        qin = sc_bf16(kQwen4_35bScratchOffMixed);
                        qkc = gw & 15u;
                    } else if (pc == 14u) {
                        const uint32_t routed_pq = n_local_cur * 32u;
                        if (gw < routed_pq) {
                            const uint32_t ls = gw >> 5u;
                            const uint32_t slot_k = is_ep2_cur
                                ? static_cast<uint32_t>(args.ctrl->local_slots[ls])
                                : ls;
                            const bool is_up = ((gw >> 4u) & 1u) != 0u;
                            qw = is_up ? ld.w_up_experts : ld.w_gate_experts;
                            qexp = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]) - args.expert_begin;
                            qin = sc_bf16(kQwen4_35bScratchOffMixed);
                            qkc = gw & 15u;
                        } else {
                            qw = ld.w_shared_down_proj;
                            qin = sc_bf16(kQwen4_35bOffMoeSharedGate);
                            qup = sc_bf16(kQwen4_35bOffMoeSharedUp);
                            qkc = gw - routed_pq;
                        }
                    } else {
                        const uint32_t p2_chunks = args.moe_inter >> 7u;
                        const uint32_t ls = gw / p2_chunks;
                        const uint32_t slot_k = is_ep2_cur
                            ? static_cast<uint32_t>(args.ctrl->local_slots[ls])
                            : ls;
                        qw = ld.w_down_experts;
                        qexp = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]) - args.expert_begin;
                        qin = sc_bf16(kQwen4_35bOffMoeRoutedGate) + ls * args.moe_inter;
                        qup = sc_bf16(kQwen4_35bOffMoeRoutedUp) + ls * args.moe_inter;
                        qkc = gw % p2_chunks;
                    }
                    const auto& pw = args.weights[qw];
                    if (pw.format != kEncBf16) {
                        const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                            static_cast<const uint8_t*>(pw.payload.exl3.suh) +
                            static_cast<uint64_t>(qexp) * pw.payload.exl3.suh_batch_stride_bytes);
                        const bool use_exact_div = !(pc == 15u || (pc == 14u && gw < n_local_cur * 32u));
                        quantize_128_chunk_suh(qin, qup, suh, qkc, lane, use_exact_div,
                                               sc_qc() + gw * 32u, sc_qs() + gw);
                    }
                } else if (need_shared_red && cta >= 32u && cta < 40u) {
                    const bool is_up = (cta >= 36u);
                    const uint32_t nb = (cta - 32u) & 3u;
                    const uint32_t w_sg = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                    if (nb < (args.weights[w_sg].rows >> 7u)) {
                        const float* yp_base =
                            reinterpret_cast<const float*>(args.scratch + kQwen4_35bScratchOffYprime) +
                            (is_up ? 4096u : 0u) + nb * 128u;
                        if (tid < 128u) {
                            float sum = 0.0f;
#pragma unroll
                            for (uint32_t sp = 0u; sp < 8u; ++sp) sum += yp_base[sp * 512u + tid];
                            s.u.exl3.accum[tid] = sum;
                        }
                        lds_barrier();
                        const uint16_t* svh = static_cast<const uint16_t*>(args.weights[w_sg].payload.exl3.svh);
                        bf16_t* dst_sg = reinterpret_cast<bf16_t*>(
                            args.scratch +
                            (is_up ? kQwen4_35bOffMoeSharedUp : kQwen4_35bOffMoeSharedGate));
                        rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, dst_sg + nb * 128u, tid);
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, tid);
            }

            const bool is_linear = (gemm_mode == kGemmLinear);
            const bool is_linear_pack = (gemm_mode == kGemmLinearPack);
            const bool is_moe_shared_p1 = (gemm_mode == kGemmMoeSharedP1);
            const bool is_moe_p1 = (gemm_mode == kGemmMoeP1);
            const bf16_t* lin_in = (lin_in_off == kExtPleIn) ? args.ple_external : sc_bf16(lin_in_off);
            bf16_t* lin_out = (lin_out_off == kExtFinalOut) ? args.final_hidden_out : sc_bf16(lin_out_off);
            float* yprime_split = reinterpret_cast<float*>(args.scratch + kQwen4_35bScratchOffYprime);

            if (is_linear && is_hc_fast_enc(args.weights[w_idx].format)) {
                const auto& lw = args.weights[w_idx];
                const bool is_i8 = (lw.format == kEncInt8W32);
                const uint32_t n = lw.rows;
                const uint32_t k = lw.cols;
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const uint32_t global_warp = cta * 8u + warp;
                if (n == 256u && k == 8192u) {
                    hc_down_fast_common_m<1u, true>(
                        lw, lin_in, lin_out, yprime_split, 1u, s, cta, tid);
                } else if (n == 8192u && k == 256u) {
                    const bf16_t* normed = sc_bf16(kQwen4_35bScratchOffNormed);
                    bf16_t* mixed_out = (pc == 12u && is_final_mixer)
                        ? args.final_hidden_out
                        : sc_bf16(kQwen4_35bScratchOffMixed);
                    const bool finish_inj = !is_final_mixer && [&]() {
                        const uint32_t w_dn = (pc == 4u) ? ld.w_attn_hc_down : ld.w_mlp_hc_down;
                        return is_hc_fast_enc(args.weights[w_dn].format) &&
                               args.weights[w_dn].rows == 256u && args.weights[w_dn].cols == 8192u;
                    }();
                    hc_up_mix_fast_common_m<1u, true>(
                        lw, lin_in, yprime_split, normed, sc_qs(), 512u,
                        sc_bf16(kQwen4_35bScratchOffInject), 256u, mixed_out,
                        finish_inj, 1u, s, cta, tid);
                    skip_hc_mix = true;
                } else if (!is_i8) {
                    const bf16_t* wmat = static_cast<const bf16_t*>(lw.payload.bf16.data);
                    for (uint32_t r = global_warp; r < n; r += kGrid * 8u) {
                        const bf16_t* wrow = wmat + static_cast<uint64_t>(r) * k;
                        float acc = 0.0f;
                        for (uint32_t c = lane * 8u; c < k; c += 256u) {
                            if (c + 8u <= k) {
                                const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                                const short8_t xv = *reinterpret_cast<const short8_t*>(lin_in + c);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    acc += bf16_short(wv[j]) * bf16_short(xv[j]);
                            } else {
                                for (uint32_t j = 0u; c + j < k; ++j)
                                    acc += bf16_ptr(wrow + c + j) * bf16_ptr(lin_in + c + j);
                            }
                        }
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u)
                            acc += __shfl_down(acc, off, 32);
                        if (lane == 0u) lin_out[r] = to_bf16(acc);
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, tid);
                if (skip_hc_mix && pc == 12u && is_final_mixer) {
                    pc = 99u;
                    break;
                }
            } else {
                uint32_t lin_n = 0u, lin_k = 0u, lin_nblocks = 0u, lin_kchunks = 0u, lin_ksplits = 1u;
                uint32_t ep_p2_split = 1u;
                uint8_t* sc = args.scratch;
                if (is_linear) {
                    lin_n = args.weights[w_idx].rows;
                    lin_k = args.weights[w_idx].cols;
                    lin_nblocks = lin_n >> 7u;
                    lin_kchunks = lin_k >> 7u;
                    if (lin_nblocks >= 8u && lin_nblocks <= 16u && lin_kchunks >= 8u) {
                        lin_ksplits = kGrid / lin_nblocks;
                        if (lin_ksplits > (lin_kchunks >> 1u)) lin_ksplits = (lin_kchunks >> 1u);
                        const uint32_t max_yprime_splits = static_cast<uint32_t>(
                            (kQwen4_35bScratchOffQCodes - kQwen4_35bScratchOffYprime) /
                            (static_cast<size_t>(lin_n) * sizeof(float)));
                        if (lin_ksplits > max_yprime_splits) lin_ksplits = max_yprime_splits;
                        if (lin_ksplits == 0u) lin_ksplits = 1u;
                    }
                }

                static_assert(kQwen4_35bWidth / 128u <= kGrid,
                              "single-pass linear EXL3 assumes lin_nblocks <= kGrid");
                const bool routed_split_fast =
                    is_moe_p1 &&
                    args.weights[ld.w_gate_experts].format != kEncBf16 &&
                    args.weights[ld.w_up_experts].format != kEncBf16 &&
                    args.weights[ld.w_gate_experts].cols == 2048u &&
                    args.weights[ld.w_up_experts].cols == 2048u &&
                    (is_ep2_cur ? (args.moe_inter == 512u)
                                : (args.moe_inter == 512u || args.moe_inter == 256u || (kTpSize == 4u && args.moe_inter == 128u)));
                const bool is_moe_p2 = (gemm_mode == kGemmMoeP2);
                if (is_moe_p2 && is_ep2_cur && args.weights[ld.w_down_experts].format != kEncBf16 &&
                    args.moe_inter == 512u && n_local_cur > 0u) {
                    ep_p2_split = (n_local_cur <= 2u) ? 4u : ((n_local_cur <= 4u) ? 2u : 1u);
                }

                do {
                    if (skip_gemm) break;
                    uint32_t task_w = w_idx;
                    uint32_t task_exp = 0u;
                    uint32_t task_nb = 0u;
                    uint32_t kc0 = 0u, kc1 = 0u;
                    uint32_t q_chunk_base = 0u;
                    const bf16_t* task_in = lin_in;
                    const bf16_t* task_up = nullptr;
                    bf16_t* task_out = lin_out;
                    float* task_partial = s.u.exl3.accum;
                    bool do_rotate = true;

                    if (is_linear) {
                        if (lin_ksplits == 1u) {
                            if (cta >= lin_nblocks) break;
                            task_nb = cta;
                            kc0 = 0u;
                            kc1 = lin_kchunks;
                        } else {
                            if (cta >= lin_nblocks * lin_ksplits) break;
                            task_nb = cta % lin_nblocks;
                            const uint32_t sp = cta / lin_nblocks;
                            kc0 = (sp * lin_kchunks) / lin_ksplits;
                            kc1 = ((sp + 1u) * lin_kchunks) / lin_ksplits;
                            task_partial = yprime_split + sp * lin_n + task_nb * 128u;
                            do_rotate = false;
                        }
                    } else if (is_linear_pack) {
                        if (pc == 0u) {
                            if (cta >= 80u) break;
                            const bool is_v = (cta >= 64u);
                            task_w = is_v ? ld.w_ple_val : ld.w_ple_key;
                            task_nb = is_v ? (cta - 64u) : cta;
                            task_out = sc_bf16(is_v ? kQwen4_35bOffPleVal : kQwen4_35bOffPleKey);
                            q_chunk_base = is_v ? 16u : 0u;
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        } else if (ld.is_gdn) {
                            const uint32_t gdn_qkv_nb = 2u * args.gdn_key_heads + args.gdn_val_heads;
                            const uint32_t gdn_z_nb = args.gdn_val_heads;
                            const bool gdn_exl3_cols =
                                args.weights[ld.w_attn0].format != kEncBf16 &&
                                args.weights[ld.w_attn1].format != kEncBf16 &&
                                args.weights[ld.w_attn0].cols == kH &&
                                args.weights[ld.w_attn1].cols == kH;
                            const bool gdn_tp2_split =
                                (kTpSize == 2u) &&
                                gdn_exl3_cols && args.gdn_val_heads == 16u && args.gdn_key_heads == 8u &&
                                args.weights[ld.w_attn0].rows == 4096u &&
                                args.weights[ld.w_attn1].rows == 2048u;
                            const bool gdn_tp4_split =
                                (kTpSize == 4u) &&
                                gdn_exl3_cols && args.gdn_val_heads == 8u && args.gdn_key_heads == 4u &&
                                args.weights[ld.w_attn0].rows == 2048u &&
                                args.weights[ld.w_attn1].rows == 1024u;
                            if (gdn_tp2_split) {
                                if (cta < 64u) {
                                    const uint32_t sp = cta >> 5u;
                                    task_w = ld.w_attn0;
                                    task_nb = cta & 31u;
                                    q_chunk_base = 0u;
                                    kc0 = sp * 8u;
                                    kc1 = kc0 + 8u;
                                    task_partial = yprime_split + cta * 128u;
                                    do_rotate = false;
                                } else {
                                    const uint32_t u = cta - 64u;
                                    const uint32_t sp = u >> 4u;
                                    task_w = ld.w_attn1;
                                    task_nb = u & 15u;
                                    q_chunk_base = 16u;
                                    kc0 = sp * 4u;
                                    kc1 = kc0 + 4u;
                                    task_partial = yprime_split + cta * 128u;
                                    do_rotate = false;
                                }
                            } else if (gdn_tp4_split) {
                                if (cta < 64u) {
                                    const uint32_t sp = cta >> 4u;
                                    task_w = ld.w_attn0;
                                    task_nb = cta & 15u;
                                    q_chunk_base = 0u;
                                    kc0 = sp * 4u;
                                    kc1 = kc0 + 4u;
                                    task_partial = yprime_split + cta * 128u;
                                    do_rotate = false;
                                } else {
                                    const uint32_t u = cta - 64u;
                                    const uint32_t sp = u >> 3u;
                                    task_w = ld.w_attn1;
                                    task_nb = u & 7u;
                                    q_chunk_base = 16u;
                                    kc0 = sp * 2u;
                                    kc1 = kc0 + 2u;
                                    task_partial = yprime_split + cta * 128u;
                                    do_rotate = false;
                                }
                            } else {
                                const bool z_split2 =
                                    (args.weights[ld.w_attn1].format != kEncBf16) &&
                                    (args.weights[ld.w_attn1].rows == kQwen4_35bGdnValFeat) &&
                                    (args.weights[ld.w_attn1].cols == kH);
                                if (cta < gdn_qkv_nb) {
                                    task_w = ld.w_attn0;
                                    task_nb = cta;
                                    task_out = sc_bf16(kQwen4_35bOffGdnQkv);
                                    q_chunk_base = 0u;
                                    kc0 = 0u;
                                    kc1 = args.weights[task_w].cols >> 7u;
                                } else if (z_split2) {
                                    if (cta >= 128u) break;
                                    const uint32_t u = cta - 64u;
                                    const uint32_t sp = u >> 5u;
                                    task_w = ld.w_attn1;
                                    task_nb = u & 31u;
                                    q_chunk_base = 16u;
                                    kc0 = sp * 8u;
                                    kc1 = kc0 + 8u;
                                    task_partial = yprime_split + u * 128u;
                                    do_rotate = false;
                                } else {
                                    if (cta >= gdn_qkv_nb + gdn_z_nb) break;
                                    task_w = ld.w_attn1;
                                    task_nb = cta - gdn_qkv_nb;
                                    task_out = sc_bf16(kQwen4_35bOffGdnZ);
                                    q_chunk_base = 16u;
                                    kc0 = 0u;
                                    kc1 = args.weights[task_w].cols >> 7u;
                                }
                            }
                        } else {
                            const uint32_t qsa_q_nb = args.qsa_num_heads * 4u;
                            const uint32_t qsa_kv_nb = args.qsa_kv_heads * 2u;
                            const uint32_t qsa_k_end = qsa_q_nb + qsa_kv_nb;
                            const uint32_t qsa_v_end = qsa_k_end + qsa_kv_nb;
                            const uint32_t qsa_end = qsa_v_end + 5u;
                            const bool qsa_exl3_cols =
                                args.weights[ld.w_attn0].format != kEncBf16 &&
                                args.weights[ld.w_attn1].format != kEncBf16 &&
                                args.weights[ld.w_attn2].format != kEncBf16 &&
                                args.weights[ld.w_attn4].format != kEncBf16 &&
                                args.weights[ld.w_attn0].cols == kH &&
                                args.weights[ld.w_attn1].cols == kH &&
                                args.weights[ld.w_attn2].cols == kH &&
                                args.weights[ld.w_attn4].cols == kH;
                            const bool qsa_tp2_split =
                                (kTpSize == 2u) && qsa_end == 41u && qsa_exl3_cols;
                            const bool qsa_tp4_split =
                                (kTpSize == 4u) && qsa_end == 25u && qsa_exl3_cols;
                            uint32_t blk = cta;
                            if (qsa_tp2_split) {
                                if (cta >= 82u) break;
                                const bool is_hi = (cta >= 41u);
                                blk = is_hi ? (cta - 41u) : cta;
                                kc0 = is_hi ? 8u : 0u;
                                kc1 = is_hi ? 16u : 8u;
                                task_partial = yprime_split + cta * 128u;
                                do_rotate = false;
                            } else if (qsa_tp4_split) {
                                if (cta >= 100u) break;
                                const uint32_t sp = cta / 25u;
                                blk = cta - sp * 25u;
                                kc0 = sp * 4u;
                                kc1 = kc0 + 4u;
                                task_partial = yprime_split + cta * 128u;
                                do_rotate = false;
                            } else {
                                if (cta >= qsa_end) break;
                            }
                            if (blk < qsa_q_nb) {
                                task_w = ld.w_attn0;
                                task_nb = blk;
                                task_out = sc_bf16(kQwen4_35bOffQsaQproj);
                                q_chunk_base = 0u;
                            } else if (blk < qsa_k_end) {
                                task_w = ld.w_attn1;
                                task_nb = blk - qsa_q_nb;
                                task_out = sc_bf16(kQwen4_35bOffQsaKRaw);
                                q_chunk_base = 16u;
                            } else if (blk < qsa_v_end) {
                                task_w = ld.w_attn2;
                                task_nb = blk - qsa_k_end;
                                task_out = sc_bf16(kQwen4_35bOffQsaVRaw);
                                q_chunk_base = 32u;
                            } else {
                                task_w = ld.w_attn4;
                                task_nb = blk - qsa_v_end;
                                task_out = sc_bf16(kQwen4_35bOffQsaIdxQk);
                                q_chunk_base = 48u;
                            }
                            if (!qsa_tp2_split && !qsa_tp4_split) {
                                kc0 = 0u;
                                kc1 = args.weights[task_w].cols >> 7u;
                            }
                        }
                    } else if (is_moe_shared_p1) {
                        if (shared_split8_cur) {
                            if (cta == 0u) {
                                run_moe_top8_select<kEp2>(args, args.ctrl, s, tid);
                                break;
                            }
                            if (cta > 64u) break;
                            const uint32_t u = cta - 1u;
                            const bool is_up = (u >= 32u);
                            const uint32_t uu = u & 31u;
                            const uint32_t sp = uu >> 2u;
                            task_w = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                            task_exp = 0u;
                            task_nb = uu & 3u;
                            if (task_nb >= (args.weights[task_w].rows >> 7u)) break;
                            task_in = sc_bf16(kQwen4_35bScratchOffMixed);
                            q_chunk_base = is_up ? 16u : 0u;
                            kc0 = sp * 2u;
                            kc1 = kc0 + 2u;
                            task_partial =
                                yprime_split + (is_up ? 4096u : 0u) + sp * 512u + task_nb * 128u;
                            do_rotate = false;
                        } else {
                            if (cta == 0u) {
                                run_moe_top8_select<kEp2>(args, args.ctrl, s, tid);
                                break;
                            }
                            if (!has_shared_cur || cta > 8u) break;
                            const bool is_up = (cta > 4u);
                            task_w = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                            task_exp = 0u;
                            task_nb = (cta - 1u) & 3u;
                            if (task_nb >= (args.weights[task_w].rows >> 7u)) break;
                            task_in = sc_bf16(kQwen4_35bScratchOffMixed);
                            task_out = reinterpret_cast<bf16_t*>(
                                sc + (is_up ? kQwen4_35bOffMoeSharedUp : kQwen4_35bOffMoeSharedGate));
                            q_chunk_base = is_up ? 16u : 0u;
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                    } else if (is_moe_p1) {
                        if (moe_fused_cur) {
                            run_moe_top8_select_local(args, args.ctrl, s, cta, tid);
                        }
                        const uint32_t moe_nb = args.moe_inter >> 7u;
                        const uint32_t routed_tasks = n_local_cur * 2u * moe_nb;
                        if (routed_split_fast) {
                            const uint32_t p1_splits = is_ep2_cur
                                ? ((n_local_cur == 0u) ? 0u : (n_local_cur <= 2u ? 8u : (n_local_cur <= 4u ? 4u : 2u)))
                                : (kTpSize == 4u ? 8u : ((args.moe_inter == 256u) ? 4u : 2u));
                            const uint32_t total_p1 = routed_tasks * p1_splits;
                            if (cta >= total_p1) break;
                            const uint32_t per_exp = 2u * moe_nb * p1_splits;
                            const uint32_t ls = cta / per_exp;
                            const uint32_t rem = cta - ls * per_exp;
                            const bool is_up = (rem >= moe_nb * p1_splits);
                            const uint32_t rem2 = is_up ? (rem - moe_nb * p1_splits) : rem;
                            const uint32_t sp = rem2 / moe_nb;
                            const uint32_t slot_k = is_ep2_cur
                                ? static_cast<uint32_t>(args.ctrl->local_slots[ls])
                                : ls;
                            task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                            task_exp = (moe_fused_cur
                                ? static_cast<uint32_t>(s.sel_expert[ls])
                                : static_cast<uint32_t>(args.ctrl->sel_expert[slot_k])) - args.expert_begin;
                            task_nb = rem2 - sp * moe_nb;
                            task_in = sc_bf16(kQwen4_35bScratchOffMixed);
                            q_chunk_base = (ls * 2u + (is_up ? 1u : 0u)) * 16u;
                            const uint32_t kc_w = 16u / p1_splits;
                            kc0 = sp * kc_w;
                            kc1 = kc0 + kc_w;
                            task_partial = yprime_split + cta * 128u;
                            do_rotate = false;
                        } else {
                            if (cta >= routed_tasks + (has_shared_cur ? 16u : 0u)) break;
                            if (cta < routed_tasks) {
                                const uint32_t ls = cta / (2u * moe_nb);
                                const uint32_t sub = cta % (2u * moe_nb);
                                const bool is_up = (sub >= moe_nb);
                                const uint32_t slot_k = is_ep2_cur
                                    ? static_cast<uint32_t>(args.ctrl->local_slots[ls])
                                    : ls;
                                task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                                task_exp = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]) - args.expert_begin;
                                task_nb = is_up ? (sub - moe_nb) : sub;
                                task_in = sc_bf16(kQwen4_35bScratchOffMixed);
                                task_out = reinterpret_cast<bf16_t*>(
                                    sc + (is_up ? kQwen4_35bOffMoeRoutedUp : kQwen4_35bOffMoeRoutedGate)) + ls * args.moe_inter;
                                q_chunk_base = (ls * 2u + (is_up ? 1u : 0u)) * 16u;
                            } else {
                                task_w = ld.w_shared_down_proj;
                                task_exp = 0u;
                                task_nb = cta - routed_tasks;
                                task_in = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeSharedGate);
                                task_up = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeSharedUp);
                                task_out = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeSharedOut);
                                q_chunk_base = n_local_cur * 32u;
                            }
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                    } else {
                        const uint32_t p2_chunks = args.moe_inter >> 7u;
                        const uint32_t total_p2 = n_local_cur * 16u * ep_p2_split;
                        if (cta >= total_p2) break;
                        const uint32_t per_exp = 16u * ep_p2_split;
                        const uint32_t ls = cta / per_exp;
                        const uint32_t rem = cta - ls * per_exp;
                        const uint32_t sp = rem >> 4u;
                        const uint32_t slot_k = is_ep2_cur
                            ? static_cast<uint32_t>(args.ctrl->local_slots[ls])
                            : ls;
                        task_w = ld.w_down_experts;
                        task_exp = static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]) - args.expert_begin;
                        task_nb = rem & 15u;
                        task_in = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeRoutedGate) + ls * args.moe_inter;
                        task_up = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeRoutedUp) + ls * args.moe_inter;
                        task_out = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeRoutedOut) + ls * kH;
                        q_chunk_base = ls * p2_chunks;
                        if (ep_p2_split > 1u) {
                            const uint32_t kc_w = p2_chunks / ep_p2_split;
                            kc0 = sp * kc_w;
                            kc1 = kc0 + kc_w;
                            task_partial = yprime_split + cta * 128u;
                            do_rotate = false;
                        } else {
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                    }

                    const auto& tw = args.weights[task_w];
                    if (tw.format == kEncBf16) {
                        const uint32_t tn = tw.rows;
                        const uint32_t tk = tw.cols;
                        const bf16_t* wbase = static_cast<const bf16_t*>(tw.payload.bf16.data) +
                                              static_cast<uint64_t>(task_exp) * tn * tk;
                        const uint32_t warp = tid >> 5u;
                        const uint32_t lane = tid & 31u;
                        for (uint32_t r = task_nb * 128u + warp; r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
                            const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
                            float acc = 0.0f;
                            for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                                const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const float gv = bf16_ptr(task_in + c + j);
                                    const float xval = (task_up != nullptr)
                                        ? __bfloat162float(__float2bfloat16(bf16_ptr(task_up + c + j) * (gv / (1.0f + expf(-gv)))))
                                        : gv;
                                    acc += bf16_short(wv[j]) * xval;
                                }
                            }
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                            if (lane == 0u) task_out[r] = to_bf16(acc);
                        }
                        lds_barrier();
                    } else {
                        const uint32_t* q_codes_arg = sc_qc() + q_chunk_base * 32u;
                        const float* q_scales_arg = sc_qs() + q_chunk_base;
                        uint32_t q_kc_base_arg = 0u;
                        const bool fused_gdn_p3_cur =
                            is_linear && (pc == 9u) && ld.is_gdn &&
                            (args.gdn_val_heads == (kQwen4_35bGdnValHeads / kTpSize)) &&
                            args.weights[ld.w_attn4].format != kEncBf16 &&
                            args.weights[ld.w_attn4].rows == kH &&
                            args.weights[ld.w_attn4].cols == args.gdn_val_heads * 128u;
                        const bool inline_pc5_cur =
                            is_linear_pack && (pc == 5u) &&
                            (ld.is_gdn
                                ? (args.weights[ld.w_attn0].format != kEncBf16 &&
                                   args.weights[ld.w_attn1].format != kEncBf16 &&
                                   args.weights[ld.w_attn0].cols == kH &&
                                   args.weights[ld.w_attn1].cols == kH &&
                                   args.weights[ld.w_attn1].rows == args.gdn_val_heads * 128u &&
                                   (kTpSize == 1u
                                       ? (args.gdn_val_heads == 32u)
                                       : (kTpSize == 2u
                                           ? (args.gdn_val_heads == 16u && args.gdn_key_heads == 8u &&
                                              args.weights[ld.w_attn0].rows == 4096u)
                                           : (args.gdn_val_heads == 8u && args.gdn_key_heads == 4u &&
                                              args.weights[ld.w_attn0].rows == 2048u))))
                                : (args.weights[ld.w_attn0].format != kEncBf16 &&
                                   args.weights[ld.w_attn1].format != kEncBf16 &&
                                   args.weights[ld.w_attn2].format != kEncBf16 &&
                                   args.weights[ld.w_attn4].format != kEncBf16 &&
                                   args.weights[ld.w_attn0].cols == kH &&
                                   args.weights[ld.w_attn1].cols == kH &&
                                   args.weights[ld.w_attn2].cols == kH &&
                                   args.weights[ld.w_attn4].cols == kH));
                        if (fused_gdn_p3_cur) {
                            const uint32_t warp = tid >> 5u;
                            const uint32_t lane = tid & 31u;
                            if (warp < (kc1 - kc0)) {
                                const uint32_t v_head = kc0 + warp;
                                const float* rv = reinterpret_cast<const float*>(sc + kQwen4_35bOffGdnRec) +
                                                  v_head * 128u;
                                const bf16_t* zv = reinterpret_cast<const bf16_t*>(sc + kQwen4_35bOffGdnZ) +
                                                   v_head * 128u;
                                const bf16_t* nw =
                                    static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
                                const float x0 = rv[lane * 4u + 0u], x1 = rv[lane * 4u + 1u];
                                const float x2 = rv[lane * 4u + 2u], x3 = rv[lane * 4u + 3u];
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
                                const bf16_t b0 = apply(lane * 4u + 0u, x0);
                                const bf16_t b1 = apply(lane * 4u + 1u, x1);
                                const bf16_t b2 = apply(lane * 4u + 2u, x2);
                                const bf16_t b3 = apply(lane * 4u + 3u, x3);
                                const uint16_t* suh =
                                    static_cast<const uint16_t*>(tw.payload.exl3.suh) +
                                    v_head * 128u + lane * 4u;
                                float qsc = 0.0f;
                                const uint32_t packed = quantize_128_chunk(
                                    bf16_ptr(&b0) * f16_bits_to_f32(suh[0]),
                                    bf16_ptr(&b1) * f16_bits_to_f32(suh[1]),
                                    bf16_ptr(&b2) * f16_bits_to_f32(suh[2]),
                                    bf16_ptr(&b3) * f16_bits_to_f32(suh[3]),
                                    lane, qsc, true);
                                s.u.exl3.shared_q_codes[warp * 32u + lane] = packed;
                                if (lane == 0u) s.u.exl3.shared_q_scales[warp] = qsc;
                            }
                            lds_barrier();
                            q_codes_arg = s.u.exl3.shared_q_codes;
                            q_scales_arg = s.u.exl3.shared_q_scales;
                            q_kc_base_arg = kc0;
                        } else if (inline_pc5_cur || (is_moe_p1 && moe_fused_cur)) {
                            const uint32_t warp = tid >> 5u;
                            const uint32_t lane = tid & 31u;
                            const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                                static_cast<const uint8_t*>(tw.payload.exl3.suh) +
                                static_cast<uint64_t>(task_exp) * tw.payload.exl3.suh_batch_stride_bytes);
                            const bool exact_div_inline = inline_pc5_cur;
                            for (uint32_t kc = kc0 + warp; kc < kc1; kc += 8u) {
                                quantize_128_chunk_suh(
                                    task_in, nullptr, suh, kc, lane, exact_div_inline,
                                    s.u.exl3.shared_q_codes + (kc - kc0) * 32u,
                                    s.u.exl3.shared_q_scales + (kc - kc0));
                            }
                            lds_barrier();
                            q_codes_arg = s.u.exl3.shared_q_codes;
                            q_scales_arg = s.u.exl3.shared_q_scales;
                            q_kc_base_arg = kc0;
                        } else if (is_moe_p1 && ld.w_shared_down_proj != runtime::kNoWeight &&
                            cta >= n_local_cur * 2u * (args.moe_inter >> 7u) && shared_split8_cur &&
                            !routed_split_fast) {
                            const uint32_t warp = tid >> 5u;
                            const uint32_t lane = tid & 31u;
                            const uint32_t tw_chunks = tw.cols >> 7u;
                            if (warp < tw_chunks) {
                                const uint16_t* suh = static_cast<const uint16_t*>(tw.payload.exl3.suh);
                                quantize_128_chunk_suh(
                                    task_in, task_up, suh, warp, lane, true,
                                    s.u.exl3.shared_q_codes + warp * 32u,
                                    s.u.exl3.shared_q_scales + warp);
                            }
                            lds_barrier();
                            q_codes_arg = s.u.exl3.shared_q_codes;
                            q_scales_arg = s.u.exl3.shared_q_scales;
                        }
                        const uint32_t* tbase = nullptr;
                        uint32_t rate_x2 = 0u, local_nt = 0u;
                        resolve_exl3_expert_block(tw, task_exp, task_nb, tbase, rate_x2, local_nt);
                        const bool nmajor = (tw.experts <= 1u) || tw.payload.exl3.cpu_nmajor;
                        gemm_exl3_prequant_f32(
                            nmajor, tbase, rate_x2, local_nt, q_codes_arg,
                            q_scales_arg, tw.rows, tw.cols, kc0, kc1, task_partial, tid, q_kc_base_arg);
                        if (do_rotate) {
                            const uint16_t* svh = reinterpret_cast<const uint16_t*>(
                                static_cast<const uint8_t*>(tw.payload.exl3.svh) +
                                static_cast<uint64_t>(task_exp) * tw.payload.exl3.svh_batch_stride_bytes);
                            rotate_out_128_bf16(task_partial, svh + task_nb * 128u,
                                                task_out + task_nb * 128u, tid);
                        }
                    }
                } while (false);

                grid_barrier(args.ctrl, s.base_epoch, tid);

                if (is_linear && lin_ksplits > 1u) {
                    bool did_fuse = false;
                    if (pc == 9u && lin_n == kH) {
                        did_fuse = true;
                        if (tid == 0u) {
                            s.fused_o_proj_splits = lin_ksplits;
                            s.fused_o_proj_w = w_idx;
                        }
                        lds_barrier();
                    }
                    if (!did_fuse) {
                        if (cta < lin_nblocks) {
                            const uint32_t nb = cta;
                            if (tid < 128u) {
                                const float* yp = yprime_split + nb * 128u + tid;
                                float sum = 0.0f;
                                for (uint32_t sp = 0u; sp < lin_ksplits; ++sp) sum += yp[sp * lin_n];
                                s.u.exl3.accum[tid] = sum;
                            }
                            lds_barrier();
                            const uint16_t* svh = static_cast<const uint16_t*>(args.weights[w_idx].payload.exl3.svh);
                            rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, lin_out + nb * 128u, tid);
                        }
                        grid_barrier(args.ctrl, s.base_epoch, tid);
                    }
                } else if (is_moe_p2 && ep_p2_split > 1u) {
                    if (cta < n_local_cur * 16u) {
                        const uint32_t ls = cta >> 4u;
                        const uint32_t nb = cta & 15u;
                        const uint32_t slot_k = static_cast<uint32_t>(args.ctrl->local_slots[ls]);
                        const uint32_t exp_id =
                            static_cast<uint32_t>(args.ctrl->sel_expert[slot_k]) - args.expert_begin;
                        if (tid < 128u) {
                            float sum = 0.0f;
                            const uint32_t base_cta = ls * 16u * ep_p2_split + nb;
                            for (uint32_t sp = 0u; sp < ep_p2_split; ++sp) {
                                sum += yprime_split[(base_cta + sp * 16u) * 128u + tid];
                            }
                            s.u.exl3.accum[tid] = sum;
                        }
                        lds_barrier();
                        const auto& dw = args.weights[ld.w_down_experts];
                        const uint16_t* svh = reinterpret_cast<const uint16_t*>(
                            static_cast<const uint8_t*>(dw.payload.exl3.svh) +
                            static_cast<uint64_t>(exp_id) * dw.payload.exl3.svh_batch_stride_bytes);
                        bf16_t* dst = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffMoeRoutedOut) + ls * kH;
                        rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, dst + nb * 128u, tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                }
            }

            if (pc == 3u || pc == 11u) {
                const uint32_t w_dn_hc = is_final_mixer
                    ? args.w_mixer_down
                    : (pc == 3u ? ld.w_attn_hc_down : ld.w_mlp_hc_down);
                const uint32_t w_up_hc = is_final_mixer
                    ? args.w_mixer_up
                    : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up);
                const bool already_silu =
                    is_hc_fast_enc(args.weights[w_dn_hc].format) &&
                    args.weights[w_dn_hc].rows == 256u &&
                    args.weights[w_dn_hc].cols == 8192u;
                const bool up_is_fast = is_hc_fast_enc(args.weights[w_up_hc].format);
                if (!(already_silu && up_is_fast)) {
                    hc_inject_finish_and_silu(
                        !is_final_mixer, already_silu, args.weights[w_up_hc],
                        sc_bf16(kQwen4_35bScratchOffHcLow),
                        sc_bf16(kQwen4_35bScratchOffInject),
                        sc_qc(), sc_qs(), args.ctrl, s.base_epoch, cta, tid);
                }
            }

            if (pc == 0u) pc = 2u;
            else if (pc == 5u) pc = 9u;
            else ++pc;
            }
        }
    }
    if constexpr (kTpSize == 2u) {
        if (s.cta_lds == 0u && tid == 0u && args.fg_my_flags != nullptr) {
            tp_st32_sys(&args.fg_my_flags[4u], s.tp_seq);
            tp_wait_stores();
        }
    }
}

template <typename... Cvec>
bool decode_supported() {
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
        fits(qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16, 1u, false, Cvec...>) &&
        fits(qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4, 1u, false, Cvec...>) &&
        fits(qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16, 2u, false, Cvec...>) &&
        fits(qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4, 2u, false, Cvec...>) &&
        fits(qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16, 2u, true, Cvec...>) &&
        fits(qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4, 2u, true, Cvec...>) &&
        fits(qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16, 4u, false, Cvec...>) &&
        fits(qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4, 4u, false, Cvec...>);
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

template <typename... Cvec>
hipError_t launch_decode(const Qwen4_35bMegakernelArgs& args, hipStream_t stream, Cvec... extra) {
    if (!decode_supported<Cvec...>()) return hipErrorNotSupported;
    void* kernel_args[] = {const_cast<Qwen4_35bMegakernelArgs*>(&args), &extra...};
    auto launch = [&](auto kernel) {
        return hipLaunchCooperativeKernel(kernel, dim3(kGrid), dim3(kThreads), kernel_args, 0, stream);
    };
    const bool rotg4 = args.kv_dtype == KVCacheDType::ROTG4;
    if (args.tp_size == 4u) {
        return rotg4 ? launch(qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4, 4u, false, Cvec...>)
                     : launch(qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16, 4u, false, Cvec...>);
    }
    if (args.tp_size == 2u) {
        if (args.local_experts < kQwen4_35bExperts) {
            return rotg4 ? launch(qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4, 2u, true, Cvec...>)
                         : launch(qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16, 2u, true, Cvec...>);
        }
        return rotg4 ? launch(qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4, 2u, false, Cvec...>)
                     : launch(qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16, 2u, false, Cvec...>);
    }
    return rotg4 ? launch(qwen4_35b_decode_megakernel_kernel<KVCacheDType::ROTG4, 1u, false, Cvec...>)
                 : launch(qwen4_35b_decode_megakernel_kernel<KVCacheDType::BF16, 1u, false, Cvec...>);
}

}

bool qwen4_35b_megakernel_supported(bool has_cvec) {
    return has_cvec ? decode_supported<Qwen4_35bCvecArgs>() : decode_supported<>();
}

hipError_t launch_qwen4_35b_megakernel(const Qwen4_35bMegakernelArgs& args, hipStream_t stream,
                                        Qwen4_35bCvecArgs cvec) {
    if (args.layer_count == 0u || args.layer_count > kQwen4_35bLayers || args.layers == nullptr ||
        args.weights == nullptr || args.params == nullptr || args.token_ids == nullptr ||
        args.final_hidden_out == nullptr || args.ctrl == nullptr || args.scratch == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.tp_size == 4u && !valid_tp4_geometry(args)) {
        return hipErrorInvalidValue;
    }
    if (cvec.cvec_dirs != nullptr && cvec.cvec_scales != nullptr && cvec.cvec_layer_count != 0u) {
        return launch_decode(args, stream, cvec);
    }
    return launch_decode(args, stream);
}

}  // namespace shelf::kernel
