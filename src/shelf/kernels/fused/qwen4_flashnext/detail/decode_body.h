#pragma once

#include "qsa_device.h"

namespace shelf::kernel::flashnext_detail {

template <KVCacheDType kKvDType, uint32_t kTpSize = 4u>
__device__ __forceinline__ void qwen4_flashnext_decode_body(
    const Qwen4FlashNextMegakernelArgs& in_args) {
    const uint32_t tid = threadIdx.x;

    __shared__ FlashNextSharedMem s;
    static_assert(sizeof(Qwen4FlashNextMegakernelArgs) % 4u == 0u, "args size multiple of 4");
    static_assert(sizeof(Qwen4FlashNextLayerDesc) % 4u == 0u, "ld size multiple of 4");
    static_assert(sizeof(Qwen4FlashNextLayerDesc) <= kThreads * 4u, "ld fits one pass");
#if defined(SHELF_GPU_MCU_HSACO)
    {
        constexpr uint32_t kArgWords = sizeof(Qwen4FlashNextMegakernelArgs) / 4u;
        static_assert(kArgWords <= 2u * kThreads, "args fits two passes");
        const uint32_t* src_a = reinterpret_cast<const uint32_t*>(&in_args);
        uint32_t* dst_a = reinterpret_cast<uint32_t*>(s.args_buf);
        if (tid + kThreads < kArgWords) {
            uint32_t w0 = 0u, w1 = 0u;
            fn_ld32x2_sys(src_a + tid, src_a + tid + kThreads, w0, w1);
            dst_a[tid] = w0;
            dst_a[tid + kThreads] = w1;
        } else if (tid < kArgWords) {
            dst_a[tid] = fn_ld32_sys(src_a + tid);
        }
    }
    lds_barrier();
    if (tid == 0u) {
        const Qwen4FlashNextMegakernelArgs& a0 =
            *reinterpret_cast<const Qwen4FlashNextMegakernelArgs*>(s.args_buf);
        s.base_epoch = __scoped_atomic_load_n(&a0.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.tp_ar_target = __scoped_atomic_load_n(&a0.ctrl->tp_ar_arrived, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.tp_ar_send_target = __scoped_atomic_load_n(&a0.ctrl->tp_ar_send_arrived, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.tp_ar_peer_epoch = __scoped_atomic_load_n(&a0.ctrl->tp_ar_peer_ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.cta_lds = blockIdx.x;
        if (blockIdx.x == 0u) {
            __scoped_atomic_store_n(&a0.ctrl->aborted, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();
#else
    if (tid == 0u) {
        *reinterpret_cast<Qwen4FlashNextMegakernelArgs*>(s.args_buf) = in_args;
        s.base_epoch = __scoped_atomic_load_n(&in_args.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.tp_ar_target = __scoped_atomic_load_n(&in_args.ctrl->tp_ar_arrived, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.tp_ar_send_target = __scoped_atomic_load_n(&in_args.ctrl->tp_ar_send_arrived, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.tp_ar_peer_epoch = __scoped_atomic_load_n(&in_args.ctrl->tp_ar_peer_ready, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.cta_lds = blockIdx.x;
        if (blockIdx.x == 0u) {
            __scoped_atomic_store_n(&in_args.ctrl->aborted, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();
#endif

    const Qwen4FlashNextMegakernelArgs& args =
        *reinterpret_cast<const Qwen4FlashNextMegakernelArgs*>(s.args_buf);
    const Qwen4FlashNextLayerDesc& ld =
        *reinterpret_cast<const Qwen4FlashNextLayerDesc*>(s.ld_buf);
    auto sc_bf16 = [&](size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(args.scratch + off);
    };
    auto sc_qc = [&]() -> uint32_t* {
        return reinterpret_cast<uint32_t*>(args.scratch + kQwen4FlashNextScratchOffQCodes);
    };
    auto sc_qs = [&]() -> float* {
        return reinterpret_cast<float*>(args.scratch + kQwen4FlashNextScratchOffQScales);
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
        if (!uniform_bool(tok_valid)) {
            if (blockIdx.x == 0u && tid == 0u) {
                fn_set_error_word(args.error_word, ::shelf::runtime::ProgramStatus::INVALID_BINDING);
            }
            if (blockIdx.x < 10u && args.final_hidden_out != nullptr) {
                args.final_hidden_out[blockIdx.x * kThreads + tid] = bf16_t{0};
            }
            if (blockIdx.x < 40u && args.wide_hidden_out != nullptr) {
                args.wide_hidden_out[blockIdx.x * kThreads + tid] = bf16_t{0};
            }
            if (blockIdx.x < 10u) {
                for (uint32_t t = 0u; t < kQwen4FlashNextMaxTaps; ++t) {
                    if (args.tap_outputs[t] != nullptr) {
                        args.tap_outputs[t][blockIdx.x * kThreads + tid] = bf16_t{0};
                    }
                }
            }
            return;
        }
        if (blockIdx.x < 10u) {
            const uint32_t c = blockIdx.x * kThreads + tid;
            bf16_t val{};
            if (is_int8_w32) {
                const size_t codes_stride =
                    ew.payload.block.codes_row_stride_bytes != 0u
                        ? ew.payload.block.codes_row_stride_bytes : kH;
                const size_t scale_stride_bytes =
                    ew.payload.block.scale_row_stride_bytes != 0u
                        ? ew.payload.block.scale_row_stride_bytes : ((kH >> 5u) * 2u);
                const int8_t* row_codes =
                    static_cast<const int8_t*>(ew.payload.block.codes) +
                    static_cast<size_t>(tok) * codes_stride;
                const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(ew.payload.block.scales) +
                    static_cast<size_t>(tok) * scale_stride_bytes);
                val = to_bf16(static_cast<float>(row_codes[c]) * f16_bits_to_f32(row_scales[c >> 5u]));
            } else {
                const bf16_t* src =
                    static_cast<const bf16_t*>(ew.payload.bf16.data) + static_cast<size_t>(tok) * kH;
                val = src[c];
            }
            bf16_t* hyper_a = sc_bf16(kQwen4FlashNextScratchOffHyperA);
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) hyper_a[h * kH + c] = val;
        } else if (blockIdx.x == 10u && tid < 32u) {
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

    uint32_t h_phase = 0u;
    auto h_cur_off = [&]() -> size_t {
        return (h_phase == 0u) ? kQwen4FlashNextScratchOffHyperA : kQwen4FlashNextScratchOffHyperB;
    };
    auto h_nxt_off = [&]() -> size_t {
        return (h_phase == 0u) ? kQwen4FlashNextScratchOffHyperB : kQwen4FlashNextScratchOffHyperA;
    };
    bool skip_next_hc_rmsnorm = false;
    constexpr uint32_t kExtPleIn = 0xFFFFFFFEu;
    constexpr uint32_t kExtFinalOut = 0xFFFFFFFDu;

    for (uint32_t li = 0u; li <= args.layer_count; ++li) {
        const bool is_final_mixer = (li == args.layer_count);
        const uint32_t layer_tid = (kKvDType == KVCacheDType::ROTG4) ? vector_live_u32(tid) : tid;
        if (layer_tid < sizeof(Qwen4FlashNextLayerDesc) / 4u) {
            const uint32_t* src_ld = reinterpret_cast<const uint32_t*>(
                args.layers + (is_final_mixer ? 0u : li));
            reinterpret_cast<uint32_t*>(s.ld_buf)[layer_tid] = src_ld[layer_tid];
        }
        if (tid == 0u) s.cta_lds = blockIdx.x;
        lds_barrier();

        uint32_t pc = is_final_mixer ? 11u
            : (ld.has_ple != 0u && args.ple_external != nullptr ? 0u : 3u);
        bool skip_hc_mix = false;
        bool skip_mlp_rmsnorm = false;
        bool hc_low_in_yprime = false;
        bool gdn_tp4_split4 = false;
        bool qsa_tp4_split = false;

        for (;;) {
#if defined(SHELF_GPU_MCU_HSACO)
            asm volatile("" ::: "memory");
            const uint32_t cta = scalar_live_u32(s.cta_lds);
#else
            const uint32_t cta = vector_live_u32(s.cta_lds);
#endif
            const uint32_t tid_pc = vector_live_u32(tid);
            {
            const uint32_t tid = tid_pc;
            const uint32_t slot = args.slots != nullptr ? args.slots[0] : 0u;
            const uint32_t pos = args.positions != nullptr ? args.positions[0] : 0u;

            GemmMode gemm_mode = kGemmNone;
            uint32_t w_idx = runtime::kNoWeight;
            uint32_t lin_in_off = 0u;
            uint32_t lin_out_off = 0u;
            uint32_t pq_count = 0u;

            switch (pc) {
                case 0u:
                    pq_count = 40u;
                    lin_in_off = kExtPleIn;
                    gemm_mode = kGemmLinearPack;
                    break;
                case 2u:
                    run_ple_tail(args, ld, sc_bf16(h_cur_off()), sc_bf16(h_nxt_off()),
                                 args.ctrl, s.base_epoch, s, cta, tid, slot);
                    h_phase ^= 1u;
                    skip_next_hc_rmsnorm = false;
                    pc = 3u;
                    continue;
                case 3u:
                    if (!skip_next_hc_rmsnorm) {
                        rmsnorm_groups_bf16_all_ctas(
                            sc_bf16(h_cur_off()),
                            static_cast<const bf16_t*>(args.params[ld.p_attn_hc_norm].device_ptr),
                            sc_bf16(kQwen4FlashNextScratchOffNormed),
                            kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, tid);
                    }
                    skip_next_hc_rmsnorm = false;
                    pq_count = is_hc_fast_enc(args.weights[ld.w_attn_hc_down].format) ? 0u : 80u;
                    w_idx = ld.w_attn_hc_down;
                    lin_in_off = kQwen4FlashNextScratchOffNormed;
                    lin_out_off = kQwen4FlashNextScratchOffHcLow;
                    gemm_mode = kGemmLinear;
                    break;
                case 4u:
                    w_idx = ld.w_attn_hc_up;
                    lin_in_off = kQwen4FlashNextScratchOffHcLow;
                    lin_out_off = kQwen4FlashNextScratchOffHcUp;
                    gemm_mode = kGemmLinear;
                    break;
                case 5u: {
                    if (!skip_hc_mix) {
                        hc_mix_reduce(sc_bf16(kQwen4FlashNextScratchOffHcUp),
                                      sc_bf16(kQwen4FlashNextScratchOffNormed),
                                      sc_bf16(kQwen4FlashNextScratchOffMixed),
                                      args.ctrl, s.base_epoch, cta, tid);
                    }
                    skip_hc_mix = false;
                    const bf16_t* mixed = sc_bf16(kQwen4FlashNextScratchOffMixed);
                    lin_in_off = kQwen4FlashNextScratchOffMixed;
                    const uint32_t warp = tid >> 5u;
                    const uint32_t lane = tid & 31u;
                    if (ld.is_gdn) {

                        const uint32_t gdn_vh = args.gdn_val_heads;
                        if (cta < 2u * gdn_vh) {
                            const uint32_t idx_ab = cta;
                            const bool is_a = (idx_ab >= gdn_vh);
                            const uint32_t row = is_a ? (idx_ab - gdn_vh) : idx_ab;
                            const auto& abw = args.weights[is_a ? ld.w_attn3 : ld.w_attn2];
                            ConstGlobalPtr<bf16_t> wrow = as_global(
                                static_cast<const bf16_t*>(abw.payload.bf16.data) +
                                static_cast<uint64_t>(row) * kH);
                            ConstGlobalPtr<bf16_t> mx = as_global(mixed);
                            float acc = 0.0f;
                            {

                                const uint32_t c0 = warp * 320u + lane * 8u;
                                const short8_t wv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(wrow + c0);
                                const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(mx + c0);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j)
                                    acc += bf16_short(wv[j]) * bf16_short(xv[j]);
                                const uint32_t c2 = warp * 320u + 256u + lane * 2u;
                                const short2_t wv2 = *reinterpret_cast<ConstGlobalPtr<short2_t>>(wrow + c2);
                                const short2_t xv2 = *reinterpret_cast<ConstGlobalPtr<short2_t>>(mx + c2);
                                acc += bf16_short(wv2[0]) * bf16_short(xv2[0]) +
                                       bf16_short(wv2[1]) * bf16_short(xv2[1]);
                            }
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                            if (lane == 0u) s.red[warp] = acc;
                            lds_barrier();
                            if (warp == 0u) {
                                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                                if (lane == 0u) {
                                    sc_bf16(kQwen4FlashNextOffGdnAB +
                                            (is_a ? gdn_vh * sizeof(bf16_t) : 0u))[row] =
                                        to_bf16(bsum);
                                }
                            }
                        }
                        pq_count = 40u;
                        gdn_tp4_split4 =
                            (kTpSize == 4u || kTpSize == 2u) &&
                            args.weights[ld.w_attn0].format != kEncBf16 &&
                            args.weights[ld.w_attn1].format != kEncBf16 &&
                            args.weights[ld.w_attn0].rows == (kTpSize == 4u ? 2560u : 5120u) &&
                            args.weights[ld.w_attn1].rows == (kTpSize == 4u ? 1536u : 3072u) &&
                            args.weights[ld.w_attn0].cols == kH &&
                            args.weights[ld.w_attn1].cols == kH;
                        gemm_mode = kGemmLinearPack;
                    } else {
                        pq_count = 80u;
                        qsa_tp4_split =
                            (kTpSize == 4u || kTpSize == 2u) &&
                            args.weights[ld.w_attn0].format != kEncBf16 &&
                            args.weights[ld.w_attn1].format != kEncBf16 &&
                            args.weights[ld.w_attn2].format != kEncBf16 &&
                            args.weights[ld.w_attn4].format != kEncBf16 &&
                            args.weights[ld.w_attn0].rows == (kTpSize == 4u ? 3072u : 6144u) &&
                            args.weights[ld.w_attn1].rows == 256u &&
                            args.weights[ld.w_attn2].rows == 256u &&
                            args.weights[ld.w_attn4].rows == 640u &&
                            args.weights[ld.w_attn0].cols == kH &&
                            args.weights[ld.w_attn1].cols == kH &&
                            args.weights[ld.w_attn2].cols == kH &&
                            args.weights[ld.w_attn4].cols == kH;
                        gemm_mode = kGemmLinearPack;
                    }
                    break;
                }
                case 9u:
                    if (ld.is_gdn) {
                        run_gdn_core<kTpSize>(args, ld, args.ctrl, s.base_epoch, s,
                                              cta, tid, slot, gdn_tp4_split4);
                        w_idx = ld.w_attn4;
                        lin_in_off = kQwen4FlashNextOffGdnGated;
                    } else {
                        run_qsa_core<kKvDType, kTpSize>(args, ld, args.ctrl, s.base_epoch, s,
                                                        cta, tid, slot, pos, qsa_tp4_split);
                        w_idx = ld.w_attn3;
                        lin_in_off = kQwen4FlashNextOffQsaAttnGated;
                    }
                    lin_out_off = kQwen4FlashNextScratchOffSublayer;
                    gemm_mode = kGemmLinear;
                    break;
                case 10u: {
                    bf16_t* sublayer = sc_bf16(kQwen4FlashNextScratchOffSublayer);
                    if constexpr (kTpSize > 1u) {
                        if (!tp4_allreduce_m1_hyper_apply_rmsnorm<false, kTpSize>(
                                args, sublayer, nullptr, nullptr, false,
                                sc_bf16(h_cur_off()), sc_bf16(h_nxt_off()), nullptr,
                                sc_bf16(kQwen4FlashNextScratchOffInject),
                                static_cast<const bf16_t*>(args.params[ld.p_mlp_hc_norm].device_ptr),
                                sc_bf16(kQwen4FlashNextScratchOffNormed),
                                ld.w_mlp_hc_down, s.base_epoch, s, cta, tid)) {
                            return;
                        }
                    } else {

                        if (cta < kHc) {
                            const uint32_t h = cta;
                            const bf16_t* raw = sc_bf16(h_cur_off()) + h * kH;
                            bf16_t* nxt = sc_bf16(h_nxt_off()) + h * kH;
                            const bf16_t* inj = sc_bf16(kQwen4FlashNextScratchOffInject);
                            const bf16_t* nw =
                                static_cast<const bf16_t*>(args.params[ld.p_mlp_hc_norm].device_ptr) + h * kH;
                            bf16_t* normed = sc_bf16(kQwen4FlashNextScratchOffNormed) + h * kH;
                            const float inj_h = bf16_ptr(inj + h);
                            const uint32_t b0 = tid * 4u;
                            const uint32_t b1 = b0 + kThreads * 4u;
                            const uint32_t b2 = 2048u + tid * 2u;
                            const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
                            const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
                            const short2_t raw2 = *reinterpret_cast<const short2_t*>(raw + b2);
                            const short4_t sub0 = *reinterpret_cast<const short4_t*>(sublayer + b0);
                            const short4_t sub1 = *reinterpret_cast<const short4_t*>(sublayer + b1);
                            const short2_t sub2 = *reinterpret_cast<const short2_t*>(sublayer + b2);
                            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                            const short2_t wv2 = *reinterpret_cast<const short2_t*>(nw + b2);
                            float xv0[4], xv1[4], xv2[2];
                            short4_t n0, n1;
                            short2_t n2;
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_short(sub0[j]) * inj_h);
                                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_short(sub1[j]) * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                xv0[j] = bf16_ptr(&a0);
                                xv1[j] = bf16_ptr(&a1);
                            }
                            {
                                const bf16_t a20 = to_bf16(bf16_short(raw2[0]) + bf16_short(sub2[0]) * inj_h);
                                const bf16_t a21 = to_bf16(bf16_short(raw2[1]) + bf16_short(sub2[1]) * inj_h);
                                n2[0] = static_cast<short>(a20.data);
                                n2[1] = static_cast<short>(a21.data);
                                xv2[0] = bf16_ptr(&a20);
                                xv2[1] = bf16_ptr(&a21);
                            }
                            *reinterpret_cast<short4_t*>(nxt + b0) = n0;
                            *reinterpret_cast<short4_t*>(nxt + b1) = n1;
                            *reinterpret_cast<short2_t*>(nxt + b2) = n2;
                            rmsnorm_2560_from_regs(xv0, xv1, xv2, wv0, wv1, wv2,
                                                   normed, b0, b1, b2, args.eps, s, tid);
                        }
                        grid_barrier(args.ctrl, s.base_epoch, tid);
                    }
                    h_phase ^= 1u;
                    skip_mlp_rmsnorm = true;
                    pc = 11u;
                    continue;
                }
                case 11u: {
                    if (is_final_mixer && args.wide_hidden_out != nullptr &&
                        !skip_next_hc_rmsnorm && cta < 40u) {
                        args.wide_hidden_out[cta * kThreads + tid] =
                            sc_bf16(h_cur_off())[cta * kThreads + tid];
                    }
                    const uint32_t pn = is_final_mixer ? args.p_mixer_norm : ld.p_mlp_hc_norm;
                    if (!skip_mlp_rmsnorm && !skip_next_hc_rmsnorm) {
                        rmsnorm_groups_bf16_all_ctas(
                            sc_bf16(h_cur_off()),
                            static_cast<const bf16_t*>(args.params[pn].device_ptr),
                            sc_bf16(kQwen4FlashNextScratchOffNormed),
                            kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, tid);
                    }
                    skip_mlp_rmsnorm = false;
                    skip_next_hc_rmsnorm = false;
                    const uint32_t w_dn = is_final_mixer ? args.w_mixer_down : ld.w_mlp_hc_down;
                    pq_count = is_hc_fast_enc(args.weights[w_dn].format) ? 0u : 80u;
                    w_idx = w_dn;
                    lin_in_off = kQwen4FlashNextScratchOffNormed;
                    lin_out_off = kQwen4FlashNextScratchOffHcLow;
                    gemm_mode = kGemmLinear;
                    break;
                }
                case 12u:
                    w_idx = is_final_mixer ? args.w_mixer_up : ld.w_mlp_hc_up;
                    lin_in_off = kQwen4FlashNextScratchOffHcLow;
                    lin_out_off = kQwen4FlashNextScratchOffHcUp;
                    gemm_mode = kGemmLinear;
                    break;
                case 13u:
                    if (!skip_hc_mix) {
                        hc_mix_reduce(sc_bf16(kQwen4FlashNextScratchOffHcUp),
                                      sc_bf16(kQwen4FlashNextScratchOffNormed),
                                      is_final_mixer ? args.final_hidden_out
                                                     : sc_bf16(kQwen4FlashNextScratchOffMixed),
                                      args.ctrl, s.base_epoch, cta, tid);
                    }
                    skip_hc_mix = false;
                    if (is_final_mixer) {
                        gemm_mode = kGemmNone;
                        pc = 99u;
                        break;
                    }
                    run_moe_router_and_prequant_shared(
                        args, ld, sc_bf16(kQwen4FlashNextScratchOffMixed), sc_qc(), sc_qs(),
                        args.ctrl, s.base_epoch, s, cta, tid);
                    gemm_mode = kGemmMoeSharedP1;
                    break;
                case 14u:
                    pq_count = kTopK * 40u;
                    gemm_mode = kGemmMoeP1;
                    break;
                case 15u: {
                    const bool has_shared = (ld.w_shared_gate_proj != runtime::kNoWeight);
                    const bool routed_exl3 =
                        args.weights[ld.w_gate_experts].format != kEncBf16 &&
                        args.weights[ld.w_up_experts].format != kEncBf16;
                    const uint32_t total_blk = args.ctrl->routed_total_blocks;
                    const uint32_t grid_n_p1 = active_grid_size();
                    const uint32_t routed_stride = (args.moe_inter + 127u) & ~127u;
                    const uint32_t p1_splits =
                        routed_exl3 ? ((total_blk * 8u <= kGrid) ? 4u : ((total_blk * 4u <= kGrid) ? 2u : 1u)) : 1u;
                    const bool down_is_bf16 =
                        (args.weights[ld.w_down_experts].format == kEncBf16);

                    if (routed_exl3 && cta < total_blk) {
                        for (uint32_t blk_i = cta; blk_i < total_blk; blk_i += grid_n_p1) {
                            uint32_t ls = 0u;
                            for (uint32_t k = 0u; k < kTopK; ++k) {
                                if (blk_i >= args.ctrl->routed_block_off[k + 1u]) ls = k + 1u;
                            }
                            const uint32_t local_nb = blk_i - args.ctrl->routed_block_off[ls];
                            const uint32_t exp_id = static_cast<uint32_t>(args.ctrl->sel_expert[ls]);
                            const uint32_t warp = tid >> 5u;
                            const uint32_t lane = tid & 31u;
                            if (p1_splits > 1u) {
                                const float* yprime_split =
                                    reinterpret_cast<const float*>(args.scratch + kQwen4FlashNextScratchOffYprime);
                                if (tid < 128u) {
                                    float gs = 0.0f, us = 0.0f;
                                    for (uint32_t sp = 0u; sp < p1_splits; ++sp) {
                                        gs += yprime_split[(sp * total_blk + blk_i) * 128u + tid];
                                        us += yprime_split[((p1_splits + sp) * total_blk + blk_i) * 128u + tid];
                                    }
                                    s.u.exl3.accum[tid] = gs;
                                    s.u.exl3.accum[128u + tid] = us;
                                }
                                lds_barrier();
                                float gate_f[4]{};
                                if (warp < 2u) {
                                    const bool is_up = (warp == 1u);
                                    const auto& rw = args.weights[is_up ? ld.w_up_experts : ld.w_gate_experts];
                                    const uint16_t* svh = resolve_exl3_svh(rw, exp_id) + local_nb * 128u;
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
                                        bf16_t* dst_r = sc_bf16(is_up ? kQwen4FlashNextOffMoeRoutedUp
                                                                      : kQwen4FlashNextOffMoeRoutedGate) +
                                                        ls * routed_stride + local_nb * 128u;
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
                                    const uint16_t* suh = resolve_exl3_suh(dw, exp_id) +
                                                          local_nb * 128u + lane * 4u;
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
                                    sc_qc()[blk_i * 32u + lane] = packed;
                                    if (lane == 0u) sc_qs()[blk_i] = qsc;
                                }
                            } else if (!down_is_bf16 && warp == 0u) {
                                const auto& dw = args.weights[ld.w_down_experts];
                                const uint16_t* suh = resolve_exl3_suh(dw, exp_id);
                                quantize_128_chunk_suh(
                                    sc_bf16(kQwen4FlashNextOffMoeRoutedGate) + ls * routed_stride,
                                    sc_bf16(kQwen4FlashNextOffMoeRoutedUp) + ls * routed_stride,
                                    suh, local_nb, lane, false,
                                    sc_qc() + blk_i * 32u, sc_qs() + blk_i);
                            }
                            if (blk_i + grid_n_p1 < total_blk) lds_barrier();
                        }
                    } else if (has_shared && cta >= 64u && cta < 84u) {

                        const uint32_t task_nb = cta - 64u;
                        const auto& sw = args.weights[ld.w_shared_down_proj];
                        const bf16_t* task_in = sc_bf16(kQwen4FlashNextOffMoeSharedGate);
                        const bf16_t* task_up = sc_bf16(kQwen4FlashNextOffMoeSharedUp);
                        bf16_t* task_out = sc_bf16(kQwen4FlashNextOffMoeSharedOut);
                        const uint32_t warp = tid >> 5u;
                        const uint32_t lane = tid & 31u;
                        if (sw.format == kEncBf16) {
                            const uint32_t tn = sw.rows;
                            const uint32_t tk = sw.cols;
                            const bf16_t* wbase = static_cast<const bf16_t*>(sw.payload.bf16.data);
                            for (uint32_t r = task_nb * 128u + warp; r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
                                const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
                                float acc = 0.0f;
                                for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                                    if (c + 8u <= tk) {
                                        const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const float gv = bf16_ptr(task_in + c + j);
                                            const float xval = __bfloat162float(
                                                __float2bfloat16(bf16_ptr(task_up + c + j) *
                                                                 (gv / (1.0f + expf(-gv)))));
                                            acc += bf16_short(wv[j]) * xval;
                                        }
                                    } else {
                                        for (uint32_t j = 0u; c + j < tk; ++j) {
                                            const float gv = bf16_ptr(task_in + c + j);
                                            const float xval = __bfloat162float(
                                                __float2bfloat16(bf16_ptr(task_up + c + j) *
                                                                 (gv / (1.0f + expf(-gv)))));
                                            acc += bf16_ptr(wrow + c + j) * xval;
                                        }
                                    }
                                }
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) task_out[r] = to_bf16(acc);
                            }
                        } else {
                            const uint32_t sw_chunks = sw.cols >> 7u;
                            if (warp < sw_chunks) {
                                const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
                                quantize_128_chunk_suh(
                                    task_in, task_up, suh, warp, lane, true,
                                    s.u.exl3.shared_q_codes + warp * 32u,
                                    s.u.exl3.shared_q_scales + warp);
                            }
                            lds_barrier();
                            const uint32_t* tbase = nullptr;
                            uint32_t rate_x2 = 0u, local_nt = 0u, rows_eff = 0u, cols_eff = 0u;
                            resolve_exl3_expert_block(sw, 0u, task_nb, tbase, rate_x2, local_nt,
                                                      rows_eff, cols_eff);
                            gemm_exl3_prequant_f32(
                                true, tbase, rate_x2, local_nt,
                                s.u.exl3.shared_q_codes, s.u.exl3.shared_q_scales,
                                rows_eff, cols_eff, 0u, sw_chunks, s.u.exl3.accum, tid);
                            const uint16_t* svh = static_cast<const uint16_t*>(sw.payload.exl3.svh);
                            rotate_out_128_bf16(s.u.exl3.accum, svh + task_nb * 128u,
                                                task_out + task_nb * 128u, tid);
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                    gemm_mode = kGemmMoeP2;
                    break;
                }
                case 16u: {
                    bf16_t* routed_out = sc_bf16(kQwen4FlashNextOffMoeRoutedOut);
                    bf16_t* shared_out = sc_bf16(kQwen4FlashNextOffMoeSharedOut);
                    bf16_t* sublayer = sc_bf16(kQwen4FlashNextScratchOffSublayer);
                    bf16_t* h_cur = sc_bf16(h_cur_off());
                    bf16_t* h_nxt = sc_bf16(h_nxt_off());
                    const bf16_t* inj = sc_bf16(kQwen4FlashNextScratchOffInject);
                    const bool next_is_final = (li + 1u == args.layer_count);
                    const bool next_has_ple =
                        !next_is_final &&
                        (args.layers[li + 1u].has_ple != 0u && args.ple_external != nullptr);
                    const bool has_shared = (ld.w_shared_gate_proj != runtime::kNoWeight);

                    if constexpr (kTpSize > 1u) {
                        if (!next_has_ple) {
                            const uint32_t next_pn = next_is_final
                                ? args.p_mixer_norm
                                : args.layers[li + 1u].p_attn_hc_norm;
                            const uint32_t next_w_dn = next_is_final
                                ? args.w_mixer_down
                                : args.layers[li + 1u].w_attn_hc_down;
                            if (!tp4_allreduce_m1_hyper_apply_rmsnorm<true, kTpSize>(
                                    args, sublayer, routed_out, shared_out, has_shared,
                                    h_cur, h_nxt, next_is_final ? args.wide_hidden_out : nullptr,
                                    inj, static_cast<const bf16_t*>(args.params[next_pn].device_ptr),
                                    sc_bf16(kQwen4FlashNextScratchOffNormed),
                                    next_w_dn, s.base_epoch, s, cta, tid)) {
                                return;
                            }
                            skip_next_hc_rmsnorm = true;
                            if (ld.tap_index < kQwen4FlashNextMaxTaps &&
                                args.tap_outputs[ld.tap_index] != nullptr) {
                                if (cta < 10u) {
                                    const uint32_t f = cta * kThreads + tid;
                                    float sum = 0.0f;
#pragma unroll
                                    for (uint32_t h = 0u; h < kHc; ++h) sum += bf16_ptr(h_nxt + h * kH + f);
                                    args.tap_outputs[ld.tap_index][f] = to_bf16(sum * (1.0f / static_cast<float>(kHc)));
                                }
                                grid_barrier(args.ctrl, s.base_epoch, tid);
                            }
                            h_phase ^= 1u;
                            pc = 99u;
                            break;
                        }
                    }

                    if (cta < 10u) {
                        const uint32_t f = cta * kThreads + tid;
                        float acc = 0.0f;
#pragma unroll
                        for (uint32_t ls = 0u; ls < kTopK; ++ls) {
                            acc = __fmaf_rn(args.ctrl->sel_weight[ls],
                                            bf16_ptr(routed_out + ls * kH + f), acc);
                        }
                        if (has_shared) {
                            const float sg = 1.0f / (1.0f + __expf(-args.ctrl->shared_logit));
                            acc = __fmaf_rn(sg, bf16_ptr(shared_out + f), acc);
                        }
                        sublayer[f] = to_bf16(acc);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, tid);

                    float* const ar_f32 = kTpSize == 2u
                        ? reinterpret_cast<float*>(args.scratch + kQwen4FlashNextScratchOffYprime)
                        : nullptr;
                    if constexpr (kTpSize > 1u) {
                        const uint32_t next_w_dn = next_is_final
                            ? args.w_mixer_down
                            : (next_has_ple ? args.layers[li + 1u].w_ple_key
                                            : args.layers[li + 1u].w_attn_hc_down);
                        const uint32_t next_w_up = next_is_final
                            ? args.w_mixer_up
                            : (next_has_ple ? args.layers[li + 1u].w_ple_val
                                            : args.layers[li + 1u].w_attn_hc_up);
                        if (!tp4_allreduce_bf16_rows<kTpSize>(
                                args, sublayer, ar_f32, 1u,
                                next_w_dn, next_w_up,
                                s.base_epoch, s, cta, tid)) {
                            return;
                        }
                    }

                    if (!next_has_ple) {
                        if (cta < kHc) {
                            const uint32_t h = cta;
                            const uint32_t b0 = tid * 4u;
                            const uint32_t b1 = b0 + kThreads * 4u;
                            const uint32_t b2 = 2048u + tid * 2u;
                            const short4_t sub0 = *reinterpret_cast<const short4_t*>(sublayer + b0);
                            const short4_t sub1 = *reinterpret_cast<const short4_t*>(sublayer + b1);
                            const short2_t sub2 = *reinterpret_cast<const short2_t*>(sublayer + b2);
                            const short4_t raw0 = *reinterpret_cast<const short4_t*>(h_cur + h * kH + b0);
                            const short4_t raw1 = *reinterpret_cast<const short4_t*>(h_cur + h * kH + b1);
                            const short2_t raw2 = *reinterpret_cast<const short2_t*>(h_cur + h * kH + b2);
                            const uint32_t next_pn = next_is_final
                                ? args.p_mixer_norm
                                : args.layers[li + 1u].p_attn_hc_norm;
                            const bf16_t* nw =
                                static_cast<const bf16_t*>(args.params[next_pn].device_ptr) + h * kH;
                            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                            const short2_t wv2 = *reinterpret_cast<const short2_t*>(nw + b2);
                            const float inj_h = bf16_ptr(inj + h);
                            float xv0[4], xv1[4], xv2[2];
                            short4_t n0, n1;
                            short2_t n2;
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t a0 =
                                    to_bf16(bf16_short(raw0[j]) + bf16_short(sub0[j]) * inj_h);
                                const bf16_t a1 =
                                    to_bf16(bf16_short(raw1[j]) + bf16_short(sub1[j]) * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                xv0[j] = bf16_ptr(&a0);
                                xv1[j] = bf16_ptr(&a1);
                            }
                            {
                                const bf16_t a20 =
                                    to_bf16(bf16_short(raw2[0]) + bf16_short(sub2[0]) * inj_h);
                                const bf16_t a21 =
                                    to_bf16(bf16_short(raw2[1]) + bf16_short(sub2[1]) * inj_h);
                                n2[0] = static_cast<short>(a20.data);
                                n2[1] = static_cast<short>(a21.data);
                                xv2[0] = bf16_ptr(&a20);
                                xv2[1] = bf16_ptr(&a21);
                            }
                            *reinterpret_cast<short4_t*>(h_nxt + h * kH + b0) = n0;
                            *reinterpret_cast<short4_t*>(h_nxt + h * kH + b1) = n1;
                            *reinterpret_cast<short2_t*>(h_nxt + h * kH + b2) = n2;
                            if (next_is_final && args.wide_hidden_out != nullptr) {
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + h * kH + b0) = n0;
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + h * kH + b1) = n1;
                                *reinterpret_cast<short2_t*>(args.wide_hidden_out + h * kH + b2) = n2;
                            }
                            bf16_t* normed = sc_bf16(kQwen4FlashNextScratchOffNormed) + h * kH;
                            rmsnorm_2560_from_regs(xv0, xv1, xv2, wv0, wv1, wv2,
                                                   normed, b0, b1, b2, args.eps, s, tid);
                        }
                    } else if (cta < 10u) {
                        const uint32_t f = cta * kThreads + tid;
                        const float sub_f = kTpSize == 2u ? ar_f32[f] : bf16_ptr(sublayer + f);
#pragma unroll
                        for (uint32_t h = 0u; h < kHc; ++h) {
                            const uint32_t idx = h * kH + f;
                            h_nxt[idx] = to_bf16(bf16_ptr(h_cur + idx) + sub_f * bf16_ptr(inj + h));
                        }
                    }
                    skip_next_hc_rmsnorm = !next_has_ple;
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                    if (ld.tap_index < kQwen4FlashNextMaxTaps &&
                        args.tap_outputs[ld.tap_index] != nullptr) {
                        if (cta < 10u) {
                            const uint32_t f = cta * kThreads + tid;
                            float sum = 0.0f;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) sum += bf16_ptr(h_nxt + h * kH + f);
                            args.tap_outputs[ld.tap_index][f] = to_bf16(sum * (1.0f / static_cast<float>(kHc)));
                        }
                        grid_barrier(args.ctrl, s.base_epoch, tid);
                    }
                    h_phase ^= 1u;
                    pc = 99u;
                    break;
                }
                default:
                    pc = 99u;
                    break;
            }
            if (pc == 99u) break;

            const bool is_linear = (gemm_mode == kGemmLinear);
            const bool is_linear_pack = (gemm_mode == kGemmLinearPack);
            const bool is_moe_shared_p1 = (gemm_mode == kGemmMoeSharedP1);
            const bool is_moe_p1 = (gemm_mode == kGemmMoeP1);
            const bool is_moe_p2 = (gemm_mode == kGemmMoeP2);
            const bool has_shared_cur = (ld.w_shared_gate_proj != runtime::kNoWeight);
            const uint32_t shared_rows_cur =
                has_shared_cur ? args.weights[ld.w_shared_gate_proj].rows : 0u;
            const bool shared_split10_cur =
                has_shared_cur &&
                args.weights[ld.w_shared_gate_proj].format != kEncBf16 &&
                args.weights[ld.w_shared_up_proj].format != kEncBf16 &&
                (shared_rows_cur == 128u || shared_rows_cur == 256u || shared_rows_cur == 384u) &&
                args.weights[ld.w_shared_gate_proj].cols == kH &&
                args.weights[ld.w_shared_up_proj].rows == shared_rows_cur &&
                args.weights[ld.w_shared_up_proj].cols == kH;

            const bf16_t* lin_in = (lin_in_off == kExtPleIn) ? args.ple_external : sc_bf16(lin_in_off);
            bf16_t* lin_out = (lin_out_off == kExtFinalOut) ? args.final_hidden_out : sc_bf16(lin_out_off);
            float* yprime_split = reinterpret_cast<float*>(args.scratch + kQwen4FlashNextScratchOffYprime);

            const bool need_shared_red = (pc == 14u && shared_split10_cur);
            if (pq_count > 0u || need_shared_red) {
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const uint32_t grid_n_pq = active_grid_size();
                for (uint32_t gw = cta * 8u + warp; gw < pq_count; gw += grid_n_pq * 8u) {
                    uint32_t qw = runtime::kNoWeight;
                    uint32_t qexp = 0u;
                    uint32_t qkc = 0u;
                    const bf16_t* qin = lin_in;
                    if (pc == 0u) {
                        qw = (gw < 20u) ? ld.w_ple_key : ld.w_ple_val;
                        qkc = (gw < 20u) ? gw : (gw - 20u);
                        qin = args.ple_external;
                    } else if (pc == 3u || pc == 11u) {
                        qw = is_final_mixer ? args.w_mixer_down
                                            : (pc == 3u ? ld.w_attn_hc_down : ld.w_mlp_hc_down);
                        qkc = gw;
                    } else if (pc == 5u) {
                        if (ld.is_gdn) {
                            qw = (gw < 20u) ? ld.w_attn0 : ld.w_attn1;
                            qkc = (gw < 20u) ? gw : (gw - 20u);
                        } else {
                            const uint32_t g = gw / 20u;
                            qw = (g == 0u) ? ld.w_attn0 : (g == 1u) ? ld.w_attn1
                               : (g == 2u) ? ld.w_attn2 : ld.w_attn4;
                            qkc = gw - g * 20u;
                        }
                    } else if (pc == 14u) {
                        const uint32_t ls = gw / 40u;
                        const uint32_t rem = gw - ls * 40u;
                        const bool is_up = (rem >= 20u);
                        qw = is_up ? ld.w_up_experts : ld.w_gate_experts;
                        qexp = static_cast<uint32_t>(args.ctrl->sel_expert[ls]);
                        qkc = is_up ? (rem - 20u) : rem;
                        qin = sc_bf16(kQwen4FlashNextScratchOffMixed);
                    }
                    if (qw != runtime::kNoWeight && args.weights[qw].format != kEncBf16) {
                        const auto& tw = args.weights[qw];
                        const uint16_t* suh = resolve_exl3_suh(tw, qexp);
                        const bool use_exact_div = (pc != 14u);
                        quantize_128_chunk_suh(qin, nullptr, suh, qkc, lane, use_exact_div,
                                               sc_qc() + gw * 32u, sc_qs() + gw);
                    }
                }
                if (need_shared_red) {
                    const uint32_t shared_nb = shared_rows_cur >> 7u;
                    if (cta >= 64u && cta < 64u + 2u * shared_nb) {
                        const uint32_t u = cta - 64u;
                        const bool is_up = (u >= shared_nb);
                        const uint32_t nb = is_up ? (u - shared_nb) : u;
                        if (tid < 128u) {
                            float sum = 0.0f;
                            const uint32_t base = is_up ? (10u * shared_nb) : 0u;
#pragma unroll
                            for (uint32_t sp = 0u; sp < 10u; ++sp) {
                                sum += yprime_split[(base + sp * shared_nb + nb) * 128u + tid];
                            }
                            s.u.exl3.accum[tid] = sum;
                        }
                        lds_barrier();
                        const uint32_t w_sg = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                        const uint16_t* svh =
                            static_cast<const uint16_t*>(args.weights[w_sg].payload.exl3.svh);
                        bf16_t* dst_sh = sc_bf16(is_up ? kQwen4FlashNextOffMoeSharedUp
                                                       : kQwen4FlashNextOffMoeSharedGate);
                        rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u,
                                            dst_sh + nb * 128u, tid);
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, tid);
            }

            if (is_linear && is_hc_fast_enc(args.weights[w_idx].format)) {
                const auto& lw = args.weights[w_idx];
                const bool is_i8 = (lw.format == kEncInt8W32);
                const uint32_t n = lw.rows;
                const uint32_t k = lw.cols;
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const uint32_t global_warp = cta * 8u + warp;

                if (n == kLow && k == kW) {
                    const uint32_t next_up_w = (pc == 3u)
                        ? ld.w_attn_hc_up
                        : (is_final_mixer ? args.w_mixer_up : ld.w_mlp_hc_up);
                    if (is_hc_fast_enc(args.weights[next_up_w].format)) {

                        for (uint32_t hc_cta = cta; hc_cta < 128u; hc_cta += active_grid_size()) {
                            if (hc_cta < 120u) {
                                const uint32_t sp = hc_cta / 40u;
                                const uint32_t grp = hc_cta - sp * 40u;
                                const uint32_t r = grp * 8u + warp;
                                const uint32_t chunk_start = (sp == 0u) ? 0u : ((sp == 1u) ? 14u : 27u);
                                const uint32_t chunk_cnt = (sp == 0u) ? 14u : 13u;
                                const uint32_t c0 = chunk_start * 256u + lane * 8u;
                                ConstGlobalPtr<bf16_t> xin_g = as_global(lin_in);
                                float acc = 0.0f;
                                if (is_i8) {
                                    ConstGlobalPtr<uint8_t> wcodes = as_global(
                                        static_cast<const uint8_t*>(lw.payload.block.codes) +
                                        static_cast<uint64_t>(r) * kW);
                                    ConstGlobalPtr<uint16_t> wscales = as_global(
                                        static_cast<const uint16_t*>(lw.payload.block.scales) +
                                        static_cast<uint64_t>(r) * (kW >> 5u));
#pragma clang loop unroll(disable)
                                    for (uint32_t iter = 0u; iter < chunk_cnt; ++iter) {
                                        const uint32_t ca = c0 + iter * 256u;
                                        const uint2 wa = load_nt_u2(wcodes + ca);
                                        const float sa = f16_bits_to_f32(wscales[ca >> 5u]);
                                        const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(xin_g + ca);
                                        float pa = 0.0f;
#pragma unroll
                                        for (uint32_t j = 0u; j < 4u; ++j) {
                                            pa += static_cast<float>(static_cast<int8_t>((wa.x >> (j * 8u)) & 0xFFu)) *
                                                  bf16_short(xa[j]);
                                            pa += static_cast<float>(static_cast<int8_t>((wa.y >> (j * 8u)) & 0xFFu)) *
                                                  bf16_short(xa[j + 4u]);
                                        }
                                        acc += pa * sa;
                                    }
                                } else {
                                    ConstGlobalPtr<bf16_t> wrow = as_global(
                                        static_cast<const bf16_t*>(lw.payload.bf16.data) +
                                        static_cast<uint64_t>(r) * kW);
#pragma clang loop unroll(disable)
                                    for (uint32_t iter = 0u; iter < chunk_cnt; ++iter) {
                                        const uint32_t ca = c0 + iter * 256u;
                                        const short8_t wa = load_nt_s8(wrow + ca);
                                        const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(xin_g + ca);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            acc += bf16_short(wa[j]) * bf16_short(xa[j]);
                                        }
                                    }
                                }
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) yprime_split[sp * kLow + r] = acc;
                            } else if (!is_final_mixer) {
                                const uint32_t w_inj = (pc == 3u) ? ld.w_attn_hc_inject : ld.w_mlp_hc_inject;
                                hc_inject_direct_m1(args.weights[w_inj],
                                                    sc_bf16(kQwen4FlashNextScratchOffNormed),
                                                    sc_bf16(kQwen4FlashNextScratchOffInject),
                                                    s, hc_cta, 120u, tid);
                            }
                            if (hc_cta + active_grid_size() < 128u) lds_barrier();
                        }
                        hc_low_in_yprime = true;
                    } else {

                        for (uint32_t hc_cta = cta; hc_cta < 88u; hc_cta += active_grid_size()) {
                            if (hc_cta < 80u) {
                                const uint32_t r = hc_cta * 4u + (warp >> 1u);
                                const uint32_t sp = warp & 1u;
                                const uint32_t c0 = sp * 5120u + lane * 8u;
                                ConstGlobalPtr<bf16_t> xin_g = as_global(lin_in);
                                float acc = 0.0f;
                                if (is_i8) {
                                    ConstGlobalPtr<uint8_t> wcodes = as_global(
                                        static_cast<const uint8_t*>(lw.payload.block.codes) +
                                        static_cast<uint64_t>(r) * kW);
                                    ConstGlobalPtr<uint16_t> wscales = as_global(
                                        static_cast<const uint16_t*>(lw.payload.block.scales) +
                                        static_cast<uint64_t>(r) * (kW >> 5u));
#pragma clang loop unroll(disable)
                                    for (uint32_t iter = 0u; iter < 10u; ++iter) {
                                        const uint32_t ca = c0 + iter * 512u;
                                        const uint32_t cb = ca + 256u;
                                        const uint2 wa = load_nt_u2(wcodes + ca);
                                        const uint2 wb = load_nt_u2(wcodes + cb);
                                        const float sa = f16_bits_to_f32(wscales[ca >> 5u]);
                                        const float sb = f16_bits_to_f32(wscales[cb >> 5u]);
                                        const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(xin_g + ca);
                                        const short8_t xb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(xin_g + cb);
                                        float pa = 0.0f, pb = 0.0f;
#pragma unroll
                                        for (uint32_t j = 0u; j < 4u; ++j) {
                                            pa += static_cast<float>(static_cast<int8_t>((wa.x >> (j * 8u)) & 0xFFu)) *
                                                  bf16_short(xa[j]);
                                            pa += static_cast<float>(static_cast<int8_t>((wa.y >> (j * 8u)) & 0xFFu)) *
                                                  bf16_short(xa[j + 4u]);
                                            pb += static_cast<float>(static_cast<int8_t>((wb.x >> (j * 8u)) & 0xFFu)) *
                                                  bf16_short(xb[j]);
                                            pb += static_cast<float>(static_cast<int8_t>((wb.y >> (j * 8u)) & 0xFFu)) *
                                                  bf16_short(xb[j + 4u]);
                                        }
                                        acc += pa * sa + pb * sb;
                                    }
                                } else {
                                    ConstGlobalPtr<bf16_t> wrow = as_global(
                                        static_cast<const bf16_t*>(lw.payload.bf16.data) +
                                        static_cast<uint64_t>(r) * kW);
#pragma clang loop unroll(disable)
                                    for (uint32_t iter = 0u; iter < 10u; ++iter) {
                                        const uint32_t ca = c0 + iter * 512u;
                                        const uint32_t cb = ca + 256u;
                                        const short8_t wa = load_nt_s8(wrow + ca);
                                        const short8_t wb = load_nt_s8(wrow + cb);
                                        const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(xin_g + ca);
                                        const short8_t xb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(xin_g + cb);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            acc += bf16_short(wa[j]) * bf16_short(xa[j]) +
                                                   bf16_short(wb[j]) * bf16_short(xb[j]);
                                        }
                                    }
                                }
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) s.red[warp] = acc;
                                lds_barrier();
                                if (tid < 4u) {
                                    const float raw = __bfloat162float(__float2bfloat16(
                                        s.red[tid * 2u] + s.red[tid * 2u + 1u]));
                                    const float v = raw * (1.0f / static_cast<float>(kHc));
                                    lin_out[hc_cta * 4u + tid] = to_bf16(v / (1.0f + __expf(-v)));
                                }
                            } else if (!is_final_mixer) {
                                const uint32_t w_inj = (pc == 3u) ? ld.w_attn_hc_inject : ld.w_mlp_hc_inject;
                                hc_inject_direct_m1(args.weights[w_inj],
                                                    sc_bf16(kQwen4FlashNextScratchOffNormed),
                                                    sc_bf16(kQwen4FlashNextScratchOffInject),
                                                    s, hc_cta, 80u, tid);
                            }
                            if (hc_cta + active_grid_size() < 88u) lds_barrier();
                        }
                        hc_low_in_yprime = false;
                    }
                } else if (n == kW && k == kLow) {

                    const bf16_t* normed = sc_bf16(kQwen4FlashNextScratchOffNormed);
                    bf16_t* mixed_out = (pc == 12u && is_final_mixer)
                        ? args.final_hidden_out
                        : sc_bf16(kQwen4FlashNextScratchOffMixed);
                    float xf0[8], xf1[2];
                    if (hc_low_in_yprime) {
                        auto finish_hc_low = [&](uint32_t c) -> float {
                            const float sum = yprime_split[c] + yprime_split[kLow + c] + yprime_split[2u * kLow + c];
                            const float raw = __bfloat162float(__float2bfloat16(sum));
                            const float v = raw * (1.0f / static_cast<float>(kHc));
                            const bf16_t bv = to_bf16(v / (1.0f + __expf(-v)));
                            return bf16_ptr(&bv);
                        };
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) xf0[j] = finish_hc_low(lane * 8u + j);
                        xf1[0] = finish_hc_low(256u + lane * 2u + 0u);
                        xf1[1] = finish_hc_low(256u + lane * 2u + 1u);
                        hc_low_in_yprime = false;
                    } else {
                        const short8_t xv0 = *reinterpret_cast<ConstGlobalPtr<short8_t>>(
                            as_global(lin_in) + lane * 8u);
                        const short2_t xv1 = *reinterpret_cast<ConstGlobalPtr<short2_t>>(
                            as_global(lin_in) + 256u + lane * 2u);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) xf0[j] = bf16_short(xv0[j]);
                        xf1[0] = bf16_short(xv1[0]);
                        xf1[1] = bf16_short(xv1[1]);
                    }

                    for (uint32_t ch_cta = cta; ch_cta < 128u; ch_cta += active_grid_size()) {
                        const uint32_t ch0 = ch_cta * 20u;
                        if (is_i8) {
                            ConstGlobalPtr<uint8_t> wc_base0 = as_global(
                                static_cast<const uint8_t*>(lw.payload.block.codes) + lane * 8u);
                            ConstGlobalPtr<uint8_t> wc_base1 = as_global(
                                static_cast<const uint8_t*>(lw.payload.block.codes) + 256u + lane * 2u);
                            ConstGlobalPtr<uint16_t> ws_base0 = as_global(
                                static_cast<const uint16_t*>(lw.payload.block.scales) + (lane >> 2u));
                            ConstGlobalPtr<uint16_t> ws_base1 = as_global(
                                static_cast<const uint16_t*>(lw.payload.block.scales) + 8u + (lane >> 4u));
#pragma clang loop unroll(disable)
                            for (uint32_t idx = warp; idx < 80u; idx += 8u) {
                                const uint32_t h = idx / 20u;
                                const uint32_t c_in = idx - h * 20u;
                                const uint32_t r = h * kH + ch0 + c_in;
                                const uint2 w0 = load_nt_u2(wc_base0 + static_cast<uint64_t>(r) * kLow);
                                const uint16_t w1 = *reinterpret_cast<ConstGlobalPtr<uint16_t>>(
                                    wc_base1 + static_cast<uint64_t>(r) * kLow);
                                const float s0 = f16_bits_to_f32(ws_base0[static_cast<uint64_t>(r) * 10u]);
                                const float s1 = f16_bits_to_f32(ws_base1[static_cast<uint64_t>(r) * 10u]);
                                float a0 = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    a0 += static_cast<float>(static_cast<int8_t>((w0.x >> (j * 8u)) & 0xFFu)) * xf0[j];
                                    a0 += static_cast<float>(static_cast<int8_t>((w0.y >> (j * 8u)) & 0xFFu)) * xf0[j + 4u];
                                }
                                float a1 = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)) * xf1[0] +
                                           static_cast<float>(static_cast<int8_t>((w1 >> 8u) & 0xFFu)) * xf1[1];
                                float acc = a0 * s0 + a1 * s1;
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                                    acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) {
                                    const bf16_t up_bf = to_bf16(acc);
                                    const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                                    s.red[idx] = g * bf16_ptr(normed + r);
                                }
                            }
                        } else {
                            ConstGlobalPtr<bf16_t> wbf0 = as_global(
                                static_cast<const bf16_t*>(lw.payload.bf16.data) + lane * 8u);
                            ConstGlobalPtr<bf16_t> wbf1 = as_global(
                                static_cast<const bf16_t*>(lw.payload.bf16.data) + 256u + lane * 2u);
#pragma clang loop unroll(disable)
                            for (uint32_t idx = warp; idx < 80u; idx += 8u) {
                                const uint32_t h = idx / 20u;
                                const uint32_t c_in = idx - h * 20u;
                                const uint32_t r = h * kH + ch0 + c_in;
                                const short8_t w0 = load_nt_s8(wbf0 + static_cast<uint64_t>(r) * kLow);
                                const uint32_t w1_u = load_nt_u32(
                                    reinterpret_cast<ConstGlobalPtr<uint32_t>>(wbf1 + static_cast<uint64_t>(r) * kLow));
                                float acc = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(w0[j]) * xf0[j];
                                acc += __uint_as_float((w1_u & 0xFFFFu) << 16u) * xf1[0] +
                                       __uint_as_float(w1_u & 0xFFFF0000u) * xf1[1];
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                                    acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) {
                                    const bf16_t up_bf = to_bf16(acc);
                                    const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                                    s.red[idx] = g * bf16_ptr(normed + r);
                                }
                            }
                        }
                        lds_barrier();
                        if (tid < 20u) {
                            const float mix_acc =
                                s.red[tid] + s.red[20u + tid] + s.red[40u + tid] + s.red[60u + tid];
                            mixed_out[ch0 + tid] = to_bf16(mix_acc * (1.0f / static_cast<float>(kHc)));
                        }
                        if (ch_cta + active_grid_size() < 128u) lds_barrier();
                    }
                    skip_hc_mix = true;
                } else if (!is_i8) {
                    const bf16_t* wmat = static_cast<const bf16_t*>(lw.payload.bf16.data);
                    const uint32_t grid_n_bf = active_grid_size();
                    for (uint32_t r = global_warp; r < n; r += grid_n_bf * 8u) {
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
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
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
                if (is_linear) {
                    lin_n = args.weights[w_idx].rows;
                    lin_k = args.weights[w_idx].cols;
                    lin_nblocks = lin_n >> 7u;
                    lin_kchunks = lin_k >> 7u;

                    const uint32_t grid_n_lin = active_grid_size();
                    if (lin_nblocks == 20u && lin_kchunks == 12u) {
                        lin_ksplits = 6u;
                    } else if (lin_nblocks == 20u && lin_kchunks >= 24u) {
                        lin_ksplits = 6u;
                    } else if (lin_nblocks >= 8u && lin_nblocks <= 20u && lin_kchunks >= 8u) {
                        lin_ksplits = grid_n_lin / lin_nblocks;
                        if (lin_ksplits > (lin_kchunks >> 1u)) lin_ksplits = (lin_kchunks >> 1u);
                        const uint32_t max_yprime_splits = static_cast<uint32_t>(
                            (kQwen4FlashNextScratchOffQCodes - kQwen4FlashNextScratchOffYprime) /
                            (static_cast<size_t>(lin_n) * sizeof(float)));
                        if (lin_ksplits > max_yprime_splits) lin_ksplits = max_yprime_splits;
                    }
                    const uint32_t max_grid_splits = grid_n_lin / lin_nblocks;
                    if (lin_ksplits > max_grid_splits) lin_ksplits = max_grid_splits;
                    if (lin_ksplits == 0u) lin_ksplits = 1u;
                }

                const uint32_t total_blk_cur = is_moe_p1 || is_moe_p2 ? args.ctrl->routed_total_blocks : 0u;
                const bool routed_exl3_cur =
                    is_moe_p1 &&
                    args.weights[ld.w_gate_experts].format != kEncBf16 &&
                    args.weights[ld.w_up_experts].format != kEncBf16;
                const uint32_t grid_n_gemm = active_grid_size();
                const uint32_t routed_stride_cur = (args.moe_inter + 127u) & ~127u;
                const uint32_t p1_splits_cur = routed_exl3_cur
                    ? ((total_blk_cur * 8u <= kGrid) ? 4u
                       : ((total_blk_cur * 4u <= kGrid) ? 2u : 1u))
                    : 1u;

                uint32_t loop_tasks = 1u;
                if (is_moe_p2) {
                    loop_tasks = kTopK * 20u;
                } else if (is_moe_p1 && !routed_exl3_cur) {
                    const uint32_t moe_nb_bf = (args.moe_inter + 127u) >> 7u;
                    loop_tasks = kTopK * 2u * moe_nb_bf;
                } else if (is_moe_p1 && p1_splits_cur == 1u) {
                    loop_tasks = 2u * total_blk_cur;
                } else if (is_linear) {
                    loop_tasks = lin_nblocks * lin_ksplits;
                } else if (is_linear_pack || is_moe_shared_p1) {
                    loop_tasks = kGrid;
                } else {
                    loop_tasks = 2u * total_blk_cur * p1_splits_cur;
                }

                const bool is_looped =
                    is_moe_p2 ||
                    (is_moe_p1 && (!routed_exl3_cur || p1_splits_cur == 1u)) ||
                    (loop_tasks > grid_n_gemm);
                const uint32_t iter_end = is_looped ? loop_tasks : (cta + 1u);

#if defined(SHELF_GPU_MCU_HSACO)
                if (tid == 0u) {
                    s.cfg_w = w_idx;
                    s.cfg_nb = lin_nblocks;
                    s.cfg_kc = lin_kchunks;
                    s.cfg_ks = lin_ksplits;
                    s.cfg_ln = lin_n;
                    s.cfg_in_o = lin_in_off;
                    s.cfg_out_o = lin_out_off;
                    s.cfg_iter_end = iter_end;
                    s.cfg_total_blk = total_blk_cur;
                    s.cfg_routed_stride = routed_stride_cur;
                    s.cfg_p1_splits = p1_splits_cur;
                    s.cfg_flags = static_cast<uint32_t>(gemm_mode) |
                                  (routed_exl3_cur ? 0x100u : 0u);
                }
                lds_barrier();
                asm volatile("" ::: "memory");
                for (uint32_t t_idx = cta; t_idx < uniform_u32(s.cfg_iter_end); t_idx += active_grid_size()) {
                    const uint32_t cfg_w = uniform_u32(s.cfg_w);
                    const uint32_t cfg_nb = uniform_u32(s.cfg_nb);
                    const uint32_t cfg_kc = uniform_u32(s.cfg_kc);
                    const uint32_t cfg_ks = uniform_u32(s.cfg_ks);
                    const uint32_t cfg_ln = uniform_u32(s.cfg_ln);
                    const uint32_t cfg_in_o = uniform_u32(s.cfg_in_o);
                    const uint32_t cfg_out_o = uniform_u32(s.cfg_out_o);
                    const uint32_t total_blk_cur = uniform_u32(s.cfg_total_blk);
                    const uint32_t routed_stride_cur = uniform_u32(s.cfg_routed_stride);
                    const uint32_t p1_splits_cur = uniform_u32(s.cfg_p1_splits);
                    const uint32_t cfg_fl = uniform_u32(s.cfg_flags);
                    const uint32_t cfg_m = cfg_fl & 0xFFu;
                    const bool is_linear = (cfg_m == kGemmLinear);
                    const bool is_linear_pack = (cfg_m == kGemmLinearPack);
                    const bool is_moe_shared_p1 = (cfg_m == kGemmMoeSharedP1);
                    const bool is_moe_p1 = (cfg_m == kGemmMoeP1);
                    const bool is_moe_p2 = (cfg_m == kGemmMoeP2);
                    const bool routed_exl3_cur = (cfg_fl & 0x100u) != 0u;
                    const uint32_t iter_end_u = uniform_u32(s.cfg_iter_end);
#else
                const uint32_t iter_end_u = iter_end;
                for (uint32_t t_idx = cta; t_idx < iter_end_u; t_idx += active_grid_size()) {
                    const uint32_t cfg_w = w_idx;
                    const uint32_t cfg_nb = lin_nblocks;
                    const uint32_t cfg_kc = lin_kchunks;
                    const uint32_t cfg_ks = lin_ksplits;
                    const uint32_t cfg_ln = lin_n;
                    const uint32_t cfg_in_o = lin_in_off;
                    const uint32_t cfg_out_o = lin_out_off;
#endif
                    uint32_t task_w = cfg_w;
                    uint32_t task_exp = 0u;
                    uint32_t task_nb = 0u;
                    uint32_t kc0 = 0u, kc1 = 0u;
                    uint32_t q_chunk_base = 0u;
                    const bf16_t* task_in = (cfg_in_o == kExtPleIn) ? args.ple_external : sc_bf16(cfg_in_o);
                    const bf16_t* task_up = nullptr;
                    bf16_t* task_out = (cfg_out_o == kExtFinalOut) ? args.final_hidden_out : sc_bf16(cfg_out_o);
                    float* task_partial = s.u.exl3.accum;
                    bool do_rotate = true;
                    bool active = true;

                    if (is_linear) {
                        if (cfg_ks == 1u) {
                            if (t_idx >= cfg_nb) { active = false; }
                            else {
                                task_nb = t_idx;
                                kc0 = 0u;
                                kc1 = cfg_kc;
                            }
                        } else {
                            if (t_idx >= cfg_nb * cfg_ks) { active = false; }
                            else {
                                task_nb = t_idx % cfg_nb;
                                const uint32_t sp = t_idx / cfg_nb;
                                kc0 = (sp * cfg_kc) / cfg_ks;
                                kc1 = ((sp + 1u) * cfg_kc) / cfg_ks;
                                task_partial = yprime_split + sp * cfg_ln + task_nb * 128u;
                                do_rotate = false;
                            }
                        }
                    } else if (is_linear_pack) {
                        if (pc == 0u) {

                            if (t_idx >= 100u) { active = false; }
                            else {
                                const bool is_v = (t_idx >= 80u);
                                task_w = is_v ? ld.w_ple_val : ld.w_ple_key;
                                task_nb = is_v ? (t_idx - 80u) : t_idx;
                                task_out = sc_bf16(is_v ? kQwen4FlashNextOffPleVal : kQwen4FlashNextOffPleKey);
                                q_chunk_base = is_v ? 20u : 0u;
                                kc0 = 0u;
                                kc1 = args.weights[task_w].cols >> 7u;
                            }
                        } else if (ld.is_gdn) {
                            if (gdn_tp4_split4) {
                                constexpr uint32_t qkv_nb = (kTpSize == 4u) ? 20u : 40u;
                                constexpr uint32_t z_nb = (kTpSize == 4u) ? 12u : 24u;
                                constexpr uint32_t kc_step = (kTpSize == 4u) ? 5u : 10u;
                                if (t_idx < 80u) {
                                    const uint32_t sp = t_idx / qkv_nb;
                                    task_w = ld.w_attn0;
                                    task_nb = t_idx - sp * qkv_nb;
                                    q_chunk_base = 0u;
                                    kc0 = sp * kc_step;
                                    kc1 = kc0 + kc_step;
                                } else {
                                    const uint32_t u = t_idx - 80u;
                                    const uint32_t sp = u / z_nb;
                                    task_w = ld.w_attn1;
                                    task_nb = u - sp * z_nb;
                                    q_chunk_base = 20u;
                                    kc0 = sp * kc_step;
                                    kc1 = kc0 + kc_step;
                                }
                                task_partial = yprime_split + t_idx * 128u;
                                do_rotate = false;
                            } else {
                                const uint32_t gdn_qkv_nb = 2u * args.gdn_key_heads + args.gdn_val_heads;
                                const uint32_t gdn_z_nb = args.gdn_val_heads;
                                if (t_idx >= gdn_qkv_nb + gdn_z_nb) { active = false; }
                                else if (t_idx < gdn_qkv_nb) {
                                    task_w = ld.w_attn0;
                                    task_nb = t_idx;
                                    task_out = sc_bf16(kQwen4FlashNextOffGdnQkv);
                                    q_chunk_base = 0u;
                                } else {
                                    task_w = ld.w_attn1;
                                    task_nb = t_idx - gdn_qkv_nb;
                                    task_out = sc_bf16(kQwen4FlashNextOffGdnZ);
                                    q_chunk_base = 20u;
                                }
                                if (active) {
                                    kc0 = 0u;
                                    kc1 = args.weights[task_w].cols >> 7u;
                                }
                            }
                        } else {
                            if (qsa_tp4_split) {
                                constexpr uint32_t q_nb = (kTpSize == 4u) ? 24u : 48u;
                                constexpr uint32_t q_kc = (kTpSize == 4u) ? 5u : 10u;
                                if (t_idx >= 114u) { active = false; }
                                else if (t_idx < 96u) {
                                    const uint32_t sp = t_idx / q_nb;
                                    task_w = ld.w_attn0;
                                    task_nb = t_idx - sp * q_nb;
                                    q_chunk_base = 0u;
                                    kc0 = sp * q_kc;
                                    kc1 = kc0 + q_kc;
                                } else {
                                    const uint32_t u = t_idx - 96u;
                                    const uint32_t sp = (u >= 9u) ? 1u : 0u;
                                    const uint32_t kb = sp ? (u - 9u) : u;
                                    if (kb < 2u) {
                                        task_w = ld.w_attn1;
                                        task_nb = kb;
                                        q_chunk_base = 20u;
                                    } else if (kb < 4u) {
                                        task_w = ld.w_attn2;
                                        task_nb = kb - 2u;
                                        q_chunk_base = 40u;
                                    } else {
                                        task_w = ld.w_attn4;
                                        task_nb = kb - 4u;
                                        q_chunk_base = 60u;
                                    }
                                    kc0 = sp * 10u;
                                    kc1 = kc0 + 10u;
                                }
                                if (active) {
                                    task_partial = yprime_split + t_idx * 128u;
                                    do_rotate = false;
                                }
                            } else {
                                const uint32_t qsa_q_nb = args.qsa_num_heads * 4u;
                                const uint32_t qsa_kv_nb = args.qsa_kv_heads * 2u;
                                const uint32_t qsa_k_end = qsa_q_nb + qsa_kv_nb;
                                const uint32_t qsa_v_end = qsa_k_end + qsa_kv_nb;
                                const uint32_t qsa_end = qsa_v_end + 5u;
                                if (t_idx >= qsa_end) { active = false; }
                                else {
                                    if (t_idx < qsa_q_nb) {
                                        task_w = ld.w_attn0;
                                        task_nb = t_idx;
                                        task_out = sc_bf16(kQwen4FlashNextOffQsaQproj);
                                        q_chunk_base = 0u;
                                    } else if (t_idx < qsa_k_end) {
                                        task_w = ld.w_attn1;
                                        task_nb = t_idx - qsa_q_nb;
                                        task_out = sc_bf16(kQwen4FlashNextOffQsaKRaw);
                                        q_chunk_base = 20u;
                                    } else if (t_idx < qsa_v_end) {
                                        task_w = ld.w_attn2;
                                        task_nb = t_idx - qsa_k_end;
                                        task_out = sc_bf16(kQwen4FlashNextOffQsaVRaw);
                                        q_chunk_base = 40u;
                                    } else {
                                        task_w = ld.w_attn4;
                                        task_nb = t_idx - qsa_v_end;
                                        task_out = sc_bf16(kQwen4FlashNextOffQsaIdxQk);
                                        q_chunk_base = 60u;
                                    }
                                    kc0 = 0u;
                                    kc1 = args.weights[task_w].cols >> 7u;
                                }
                            }
                        }
                    } else if (is_moe_shared_p1) {
                        if (t_idx == 0u) {
                            top10_select_one_cta(args.ctrl->router_logits,
                                                 args.ctrl->sel_expert,
                                                 args.ctrl->sel_weight,
                                                 args.error_word, s, tid);
                            if (tid == 0u) {
                                const auto& gw = args.weights[ld.w_gate_experts];
                                uint32_t off = 0u;
                                for (uint32_t k = 0u; k < kTopK; ++k) {
                                    const uint32_t eid = static_cast<uint32_t>(args.ctrl->sel_expert[k]);
                                    const uint32_t blk = (gw.format != kEncBf16)
                                        ? resolve_exl3_expert_blocks(gw, eid, false)
                                        : ((gw.rows + 127u) >> 7u);
                                    args.ctrl->routed_blocks[k] = blk;
                                    args.ctrl->routed_block_off[k] = off;
                                    off += blk;
                                }
                                args.ctrl->routed_block_off[kTopK] = off;
                                args.ctrl->routed_total_blocks = off;
                            }
                            active = false;
                        } else if (!has_shared_cur) {
                            active = false;
                        } else if (shared_split10_cur) {
                            const uint32_t sh_nb = shared_rows_cur >> 7u;
                            const uint32_t half_sh = 10u * sh_nb;
                            if (t_idx > 2u * half_sh) { active = false; }
                            else {
                                const uint32_t u = t_idx - 1u;
                                const bool is_up = (u >= half_sh);
                                const uint32_t uu = is_up ? (u - half_sh) : u;
                                const uint32_t sp = uu / sh_nb;
                                task_nb = uu - sp * sh_nb;
                                task_w = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                                task_in = sc_bf16(kQwen4FlashNextScratchOffMixed);
                                q_chunk_base = is_up ? 20u : 0u;
                                kc0 = sp * 2u;
                                kc1 = kc0 + 2u;
                                task_partial = yprime_split +
                                    ((is_up ? half_sh : 0u) + sp * sh_nb + task_nb) * 128u;
                                do_rotate = false;
                            }
                        } else {
                            const uint32_t sh_nb = (shared_rows_cur + 127u) >> 7u;
                            if (t_idx > 2u * sh_nb) { active = false; }
                            else {
                                const uint32_t u = t_idx - 1u;
                                const bool is_up = (u >= sh_nb);
                                task_w = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                                task_nb = is_up ? (u - sh_nb) : u;
                                task_in = sc_bf16(kQwen4FlashNextScratchOffMixed);
                                task_out = sc_bf16(is_up ? kQwen4FlashNextOffMoeSharedUp
                                                         : kQwen4FlashNextOffMoeSharedGate);
                                q_chunk_base = is_up ? 20u : 0u;
                                kc0 = 0u;
                                kc1 = args.weights[task_w].cols >> 7u;
                            }
                        }
                    } else if (is_moe_p1) {
                        if (routed_exl3_cur) {
                            const uint32_t half_tasks = total_blk_cur * p1_splits_cur;
                            if (t_idx >= 2u * half_tasks) { active = false; }
                            else {
                                const bool is_up = (t_idx >= half_tasks);
                                const uint32_t rem = is_up ? (t_idx - half_tasks) : t_idx;
                                const uint32_t sp = rem / total_blk_cur;
                                const uint32_t blk_g = rem - sp * total_blk_cur;
                                uint32_t ls = 0u;
                                for (uint32_t k = 0u; k < kTopK; ++k) {
                                    if (blk_g >= args.ctrl->routed_block_off[k + 1u]) ls = k + 1u;
                                }
                                task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                                task_exp = static_cast<uint32_t>(args.ctrl->sel_expert[ls]);
                                task_nb = blk_g - args.ctrl->routed_block_off[ls];
                                task_in = sc_bf16(kQwen4FlashNextScratchOffMixed);
                                q_chunk_base = (ls * 2u + (is_up ? 1u : 0u)) * 20u;
                                const uint32_t kc_w = 20u / p1_splits_cur;
                                kc0 = sp * kc_w;
                                kc1 = kc0 + kc_w;
                                if (p1_splits_cur > 1u) {
                                    task_partial = yprime_split + t_idx * 128u;
                                    do_rotate = false;
                                } else {
                                    task_out = sc_bf16(is_up ? kQwen4FlashNextOffMoeRoutedUp
                                                             : kQwen4FlashNextOffMoeRoutedGate) +
                                               ls * routed_stride_cur;
                                }
                            }
                        } else {
                            const uint32_t moe_nb_bf = (args.moe_inter + 127u) >> 7u;
                            const uint32_t ls = t_idx / (2u * moe_nb_bf);
                            const uint32_t sub = t_idx - ls * (2u * moe_nb_bf);
                            const bool is_up = (sub >= moe_nb_bf);
                            task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                            task_exp = static_cast<uint32_t>(args.ctrl->sel_expert[ls]);
                            task_nb = is_up ? (sub - moe_nb_bf) : sub;
                            task_in = sc_bf16(kQwen4FlashNextScratchOffMixed);
                            task_out = sc_bf16(is_up ? kQwen4FlashNextOffMoeRoutedUp
                                                     : kQwen4FlashNextOffMoeRoutedGate) +
                                       ls * routed_stride_cur;
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                    } else {

                        const uint32_t ls = t_idx / 20u;
                        task_nb = t_idx - ls * 20u;
                        task_w = ld.w_down_experts;
                        task_exp = static_cast<uint32_t>(args.ctrl->sel_expert[ls]);
                        task_in = sc_bf16(kQwen4FlashNextOffMoeRoutedGate) + ls * routed_stride_cur;
                        task_up = sc_bf16(kQwen4FlashNextOffMoeRoutedUp) + ls * routed_stride_cur;
                        task_out = sc_bf16(kQwen4FlashNextOffMoeRoutedOut) + ls * kH;
                        q_chunk_base = args.ctrl->routed_block_off[ls];
                        kc0 = 0u;
                        kc1 = args.ctrl->routed_blocks[ls];
                    }

                    if (active) {
                        const auto& tw = args.weights[task_w];
                        if (tw.format == kEncBf16) {
                            const uint32_t tn = tw.rows;
                            const uint32_t tk = tw.cols;
                            const bf16_t* wbase = static_cast<const bf16_t*>(tw.payload.bf16.data) +
                                                  static_cast<uint64_t>(task_exp) * tn * tk;
                            const uint32_t warp = tid >> 5u;
                            const uint32_t lane = tid & 31u;
                            for (uint32_t r = task_nb * 128u + warp;
                                 r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
                                const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
                                float acc = 0.0f;
                                for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                                    if (c + 8u <= tk) {
                                        const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const float gv = bf16_ptr(task_in + c + j);
                                            const float xval = (task_up != nullptr)
                                                ? __bfloat162float(__float2bfloat16(
                                                      bf16_ptr(task_up + c + j) * (gv / (1.0f + expf(-gv)))))
                                                : gv;
                                            acc += bf16_short(wv[j]) * xval;
                                        }
                                    } else {
                                        for (uint32_t j = 0u; c + j < tk; ++j) {
                                            const float gv = bf16_ptr(task_in + c + j);
                                            const float xval = (task_up != nullptr)
                                                ? __bfloat162float(__float2bfloat16(
                                                      bf16_ptr(task_up + c + j) * (gv / (1.0f + expf(-gv)))))
                                                : gv;
                                            acc += bf16_ptr(wrow + c + j) * xval;
                                        }
                                    }
                                }
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) task_out[r] = to_bf16(acc);
                            }
                            lds_barrier();
                        } else {
                            const uint32_t* tbase = nullptr;
                            uint32_t rate_x2 = 0u, local_nt = 0u, rows_eff = 0u, cols_eff = 0u;
                            resolve_exl3_expert_block(tw, task_exp, task_nb, tbase, rate_x2,
                                                      local_nt, rows_eff, cols_eff);
                            const bool nmajor = (tw.experts <= 1u) || tw.payload.exl3.cpu_nmajor;
                            gemm_exl3_prequant_f32(
                                nmajor, tbase, rate_x2, local_nt,
                                sc_qc() + q_chunk_base * 32u,
                                sc_qs() + q_chunk_base,
                                rows_eff, cols_eff, kc0, kc1, task_partial, tid, 0u);
                            if (do_rotate) {
                                const uint16_t* svh = resolve_exl3_svh(tw, task_exp);
                                rotate_out_128_bf16(task_partial, svh + task_nb * 128u,
                                                    task_out + task_nb * 128u, tid);
                            }
                        }
                    }
                    if (t_idx + active_grid_size() < iter_end_u) lds_barrier();
                }

                grid_barrier(args.ctrl, s.base_epoch, tid);

#if defined(SHELF_GPU_MCU_HSACO)
                const uint32_t post_ks = uniform_u32(s.cfg_ks);
                if ((uniform_u32(s.cfg_flags) & 0xFFu) == kGemmLinear && post_ks > 1u) {
                    const uint32_t post_nb = uniform_u32(s.cfg_nb);
                    const uint32_t post_ln = uniform_u32(s.cfg_ln);
                    const uint32_t post_w = uniform_u32(s.cfg_w);
                    const uint32_t post_out_o = uniform_u32(s.cfg_out_o);
#else
                const uint32_t post_ks = lin_ksplits;
                if (is_linear && post_ks > 1u) {
                    const uint32_t post_nb = lin_nblocks;
                    const uint32_t post_ln = lin_n;
                    const uint32_t post_w = w_idx;
                    const uint32_t post_out_o = lin_out_off;
#endif
                    bf16_t* post_out = (post_out_o == kExtFinalOut) ? args.final_hidden_out : sc_bf16(post_out_o);
                    if (cta < post_nb) {
                        if (tid < 128u) {
                            float sum = 0.0f;
                            for (uint32_t sp = 0u; sp < post_ks; ++sp) {
                                sum += yprime_split[sp * post_ln + cta * 128u + tid];
                            }
                            s.u.exl3.accum[tid] = sum;
                        }
                        lds_barrier();
                        const uint16_t* svh =
                            static_cast<const uint16_t*>(args.weights[post_w].payload.exl3.svh);
                        rotate_out_128_bf16(s.u.exl3.accum, svh + cta * 128u,
                                            post_out + cta * 128u, tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, tid);
                }
            }

            if (pc == 0u) pc = 2u;
            else if (pc == 5u) pc = 9u;
            else ++pc;
            }
        }
    }
}

}
