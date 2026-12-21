#pragma once

#include "verify_device.h"

namespace shelf::kernel::flashnext_detail {

template <KVCacheDType kKvDType, uint32_t kTpSize = 4u>
__device__ __forceinline__ void qwen4_flashnext_verify_body(
    const Qwen4FlashNextMegakernelArgs& in_args) {
    const uint32_t tid = threadIdx.x;

    __shared__ FlashNextVerifySharedMem s;
    static_assert(sizeof(Qwen4FlashNextMegakernelArgs) % 4u == 0u);
    static_assert(sizeof(Qwen4FlashNextLayerDesc) % 4u == 0u);
    static_assert(sizeof(Qwen4FlashNextLayerDesc) <= kThreads * 4u);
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
        s.cta_lds = blockIdx.x;
        if (blockIdx.x == 0u) {
            __scoped_atomic_store_n(&a0.ctrl->aborted, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();

    const Qwen4FlashNextMegakernelArgs& args =
        *reinterpret_cast<const Qwen4FlashNextMegakernelArgs*>(s.args_buf);
    const Qwen4FlashNextLayerDesc& ld =
        *reinterpret_cast<const Qwen4FlashNextLayerDesc*>(s.ld_buf);
    const uint32_t m_count = args.rows;
    auto sc_bf16 = [&](size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(args.scratch + off);
    };
    auto sc_qc = [&]() -> uint32_t* {
        return reinterpret_cast<uint32_t*>(args.scratch + kQwen4FlashNextVerifyOffQCodes);
    };
    auto sc_qs = [&]() -> float* {
        return reinterpret_cast<float*>(args.scratch + kQwen4FlashNextVerifyOffQScales);
    };

    {
        const auto& ew = args.weights[args.w_embed];
        const bool is_int8_w32 = (ew.format == kEncInt8W32);
        const bool has_table = is_int8_w32
            ? (ew.payload.block.codes != nullptr && ew.payload.block.scales != nullptr)
            : (ew.format == kEncBf16 && ew.payload.bf16.data != nullptr);
        bool all_valid = has_table;
        for (uint32_t m = 0u; m < m_count; ++m) {
            const int32_t tok = args.token_ids[m];
            if (tok < 0 || static_cast<uint32_t>(tok) >= ew.rows) all_valid = false;
        }
        if (!uniform_bool(all_valid)) {
            if (blockIdx.x == 0u && tid == 0u) {
                fn_set_error_word(args.error_word, ::shelf::runtime::ProgramStatus::INVALID_BINDING);
            }
            for (uint32_t idx = blockIdx.x; idx < m_count * 10u; idx += active_grid_size()) {
                const uint32_t m = idx / 10u;
                const uint32_t c = (idx - m * 10u) * kThreads + tid;
                if (args.final_hidden_out != nullptr) args.final_hidden_out[m * kH + c] = bf16_t{0};
                for (uint32_t t = 0u; t < kQwen4FlashNextMaxTaps; ++t) {
                    if (args.tap_outputs[t] != nullptr) args.tap_outputs[t][m * kH + c] = bf16_t{0};
                }
            }
            for (uint32_t idx = blockIdx.x; idx < m_count * 40u; idx += active_grid_size()) {
                const uint32_t m = idx / 40u;
                const uint32_t c = (idx - m * 40u) * kThreads + tid;
                if (args.wide_hidden_out != nullptr) args.wide_hidden_out[m * kW + c] = bf16_t{0};
            }
            return;
        }
        bf16_t* hyper_a = sc_bf16(kQwen4FlashNextVerifyOffHyperA);
        for (uint32_t idx = blockIdx.x; idx < m_count * 10u; idx += active_grid_size()) {
            const uint32_t m = idx / 10u;
            const uint32_t c = (idx - m * 10u) * kThreads + tid;
            const int32_t tok = args.token_ids[m];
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
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) hyper_a[m * kW + h * kH + c] = val;
        }
        if (blockIdx.x == 0u && tid == 0u) {
            uint32_t rc = 0u;
            uint32_t m = 0u;
            while (m < m_count) {
                const uint32_t sl = args.slots != nullptr ? args.slots[m] : 0u;
                uint32_t end = m + 1u;
                while (end < m_count &&
                       (args.slots != nullptr ? args.slots[end] : 0u) == sl) {
                    ++end;
                }
                args.verify_ctrl->run_begin[rc] = m;
                args.verify_ctrl->run_len[rc] = end - m;
                args.verify_ctrl->run_slot[rc] = sl;
                ++rc;
                m = end;
            }
            args.verify_ctrl->run_count = rc;
        }
        if (blockIdx.x >= 1u && blockIdx.x <= m_count && tid < 32u) {
            const uint32_t m = blockIdx.x - 1u;
            const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
            const uint32_t rope_pos = args.rope_positions != nullptr ? args.rope_positions[m] : pos;
            const double freq = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                ? args.rope_inv_freq[tid]
                : 1.0 / pow(static_cast<double>(args.rope_theta), static_cast<double>(tid) / 32.0);
            double sn = 0.0, cs = 0.0;
            sincos(static_cast<double>(rope_pos) * freq, &sn, &cs);
            args.verify_ctrl->qsa_rope_cos[m][tid] = static_cast<float>(cs) * args.rope_attention_factor;
            args.verify_ctrl->qsa_rope_sin[m][tid] = static_cast<float>(sn) * args.rope_attention_factor;
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, tid);

    // Bitmask: bit0=h_phase, bit1=skip_next_hc_rmsnorm, bit2=skip_hc_mix,
    // bit3=skip_mlp_rmsnorm, bit4=gdn_tp4_split4, bit5=qsa_tp4_split, bit6=shared_split10.
    uint32_t loop_flags = 0u;
    auto h_cur_off = [&]() -> size_t {
        return ((loop_flags & 1u) == 0u) ? kQwen4FlashNextVerifyOffHyperA : kQwen4FlashNextVerifyOffHyperB;
    };
    auto h_nxt_off = [&]() -> size_t {
        return ((loop_flags & 1u) == 0u) ? kQwen4FlashNextVerifyOffHyperB : kQwen4FlashNextVerifyOffHyperA;
    };
    auto flg = [&](uint32_t bit) -> bool { return (loop_flags & bit) != 0u; };
    auto set_flg = [&](uint32_t bit, bool v) {
        if (v) loop_flags |= bit;
        else loop_flags &= ~bit;
    };
    constexpr uint32_t kExtPleIn = 0xFFFFFFFEu;

    for (uint32_t li = 0u; li <= args.layer_count; ++li) {
        const uint32_t layer_tid = (kKvDType == KVCacheDType::ROTG4) ? vector_live_u32(tid) : tid;
        if (layer_tid < sizeof(Qwen4FlashNextLayerDesc) / 4u) {
            const uint32_t* src_ld = reinterpret_cast<const uint32_t*>(
                args.layers + ((li == args.layer_count) ? 0u : li));
            reinterpret_cast<uint32_t*>(s.ld_buf)[layer_tid] = src_ld[layer_tid];
        }
        if (tid == 0u) s.cta_lds = blockIdx.x;
        lds_barrier();

        uint32_t pc = (li == args.layer_count) ? 11u
            : (ld.has_ple != 0u && args.ple_external != nullptr ? 0u : 3u);
        loop_flags &= 3u;

        for (;;) {
            asm volatile("" ::: "memory");
            const uint32_t cta = scalar_live_u32(s.cta_lds);
            const uint32_t m_p = scalar_live_u32(args.rows);
            const bool is_final_mixer = (li == args.layer_count);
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
                    pq_count = 40u * m_p;
                    lin_in_off = kExtPleIn;
                    gemm_mode = kGemmLinearPack;
                    break;
                case 2u:
                    run_ple_tail_verify(args, ld, sc_bf16(h_cur_off()), sc_bf16(h_nxt_off()),
                                        m_p, s.base_epoch, s, cta, p_tid);
                    loop_flags ^= 1u;
                    set_flg(2u, false);
                    pc = 3u;
                    continue;
                case 3u:
                    if (!flg(2u)) {
                        rmsnorm_strided_groups_m(
                            sc_bf16(h_cur_off()), kW,
                            static_cast<const bf16_t*>(args.params[ld.p_attn_hc_norm].device_ptr),
                            sc_bf16(kQwen4FlashNextVerifyOffNormed), kW,
                            m_p, kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, p_tid);
                    }
                    set_flg(2u, false);
                    w_idx = ld.w_attn_hc_down;
                    if (!is_hc_fast_enc(args.weights[w_idx].format)) {
                        hc_inject_direct_m(args.weights[ld.w_attn_hc_inject],
                                           sc_bf16(kQwen4FlashNextVerifyOffNormed),
                                           sc_bf16(kQwen4FlashNextVerifyOffInject),
                                           m_p, s, cta, p_tid);
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    lin_in_off = kQwen4FlashNextVerifyOffNormed;
                    lin_out_off = kQwen4FlashNextVerifyOffHcLow;
                    lin_in_m_stride = kW;
                    lin_out_m_stride = kLow;
                    gemm_mode = kGemmLinear;
                    break;
                case 4u:
                    w_idx = ld.w_attn_hc_up;
                    lin_in_off = kQwen4FlashNextVerifyOffHcLow;
                    lin_out_off = kQwen4FlashNextVerifyOffHcUp;
                    lin_in_m_stride = kLow;
                    lin_out_m_stride = kW;
                    gemm_mode = kGemmLinear;
                    break;
                case 5u: {
                    if (!flg(4u)) {
                        for (uint32_t idx = cta; idx < m_p * 10u; idx += active_grid_size()) {
                            const uint32_t m = idx / 10u;
                            const uint32_t i = (idx - m * 10u) * kThreads + p_tid;
                            float acc = 0.0f;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const size_t off = static_cast<size_t>(m) * kW + h * kH + i;
                                const float g = 1.0f / (1.0f + __expf(-bf16_ptr(sc_bf16(kQwen4FlashNextVerifyOffHcUp) + off)));
                                acc += g * bf16_ptr(sc_bf16(kQwen4FlashNextVerifyOffNormed) + off);
                            }
                            sc_bf16(kQwen4FlashNextVerifyOffMixed)[m * kH + i] =
                                to_bf16(acc * (1.0f / static_cast<float>(kHc)));
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    set_flg(4u, false);
                    lin_in_off = kQwen4FlashNextVerifyOffMixed;
                    if (ld.is_gdn) {

                        const uint32_t gdn_vh = args.gdn_val_heads;
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        const uint32_t gw = cta * 8u + warp;
                        const uint32_t total_ab = m_p * 2u * gdn_vh;
                        const bf16_t* mixed_base = sc_bf16(kQwen4FlashNextVerifyOffMixed);
                        uint8_t* gdn_base = args.scratch + kQwen4FlashNextVerifyOffUnion;
                        for (uint32_t idx = gw; idx < total_ab; idx += active_grid_size() * 8u) {
                            const uint32_t m = idx / (2u * gdn_vh);
                            const uint32_t rem = idx - m * (2u * gdn_vh);
                            const bool is_a = (rem >= gdn_vh);
                            const uint32_t row = is_a ? (rem - gdn_vh) : rem;
                            const auto& abw = args.weights[is_a ? ld.w_attn3 : ld.w_attn2];
                            const bf16_t* wrow = static_cast<const bf16_t*>(abw.payload.bf16.data) +
                                                 static_cast<uint64_t>(row) * kH;
                            const bf16_t* xrow = mixed_base + static_cast<size_t>(m) * kH;
                            float acc = 0.0f;
                            for (uint32_t c = lane * 8u; c < kH; c += 256u) {
                                const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                                const short8_t xv = *reinterpret_cast<const short8_t*>(xrow + c);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
                            }
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                            if (lane == 0u) {
                                bf16_t* ab_dst = reinterpret_cast<bf16_t*>(
                                    gdn_base + m * kQwen4FlashNextVerifyGdnTokStride +
                                    kQwen4FlashNextVerifyGdnOffAB) + (is_a ? gdn_vh : 0u);
                                ab_dst[row] = to_bf16(acc);
                            }
                        }
                        pq_count = 40u * m_p;
                        const bool gdn_s4_v =
                            (kTpSize == 4u || kTpSize == 2u) &&
                            args.weights[ld.w_attn0].format != kEncBf16 &&
                            args.weights[ld.w_attn1].format != kEncBf16 &&
                            args.weights[ld.w_attn0].rows == (kTpSize == 4u ? 2560u : 5120u) &&
                            args.weights[ld.w_attn1].rows == (kTpSize == 4u ? 1536u : 3072u) &&
                            args.weights[ld.w_attn0].cols == kH &&
                            args.weights[ld.w_attn1].cols == kH;
                        set_flg(16u, gdn_s4_v);
                    } else {
                        pq_count = 80u * m_p;
                        const bool qsa_sp_v =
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
                        set_flg(32u, qsa_sp_v);
                    }
                    gemm_mode = kGemmLinearPack;
                    break;
                }
                case 9u:
                    if (ld.is_gdn) {
                        asm volatile("" ::: "memory");
                        run_gdn_core_verify<kTpSize>(
                            args, ld, m_p, s.base_epoch, s,
                            scalar_live_u32(cta), vector_live_u32(p_tid));
                        w_idx = ld.w_attn4;
                        lin_in_off = kQwen4FlashNextVerifyOffUnion + kQwen4FlashNextVerifyGdnOffGated;
                        lin_in_m_stride = static_cast<uint32_t>(kQwen4FlashNextVerifyGdnTokStride / 2u);
                    } else {
                        asm volatile("" ::: "memory");
                        uint64_t active_lo = 0ull, active_hi = 0ull;
                        for (uint32_t m = 0u; m < m_p; ++m) {
                            if (m < 8u) active_lo |= static_cast<uint64_t>(m) << (m * 8u);
                            else active_hi |= static_cast<uint64_t>(m) << ((m - 8u) * 8u);
                        }
                        run_qsa_core_batch<kKvDType, kTpSize>(
                            args, ld, s, s.base_epoch,
                            scalar_live_u32(cta), vector_live_u32(p_tid),
                            m_p, active_lo, active_hi);
                        w_idx = ld.w_attn3;
                        lin_in_off = kQwen4FlashNextVerifyOffUnion + kQwen4FlashNextVerifyQsaTokOffAttnGated;
                        lin_in_m_stride = static_cast<uint32_t>(kQwen4FlashNextVerifyQsaTokStride / 2u);
                    }
                    lin_out_off = kQwen4FlashNextVerifyOffSublayer;
                    lin_out_m_stride = kH;
                    gemm_mode = kGemmLinear;
                    break;
                case 10u: {
                    bf16_t* sublayer = sc_bf16(kQwen4FlashNextVerifyOffSublayer);
                    float* ar_f32 = reinterpret_cast<float*>(args.scratch + kQwen4FlashNextVerifyOffYprime);
                    if constexpr (kTpSize > 1u) {
                        if (!uniform_bool(tp4_allreduce_bf16_rows<kTpSize>(
                                args, sublayer, ar_f32, m_p,
                                ld.w_mlp_hc_down, ld.w_mlp_hc_up,
                                s.base_epoch, s, cta, p_tid))) {
                            return;
                        }
                    }

                    if (cta < m_p * kHc) {
                        const uint32_t m = cta >> 2u;
                        const uint32_t h = cta & 3u;
                        const bf16_t* raw = sc_bf16(h_cur_off()) + m * kW + h * kH;
                        bf16_t* nxt = sc_bf16(h_nxt_off()) + m * kW + h * kH;
                        const bf16_t* nw =
                            static_cast<const bf16_t*>(args.params[ld.p_mlp_hc_norm].device_ptr) + h * kH;
                        bf16_t* normed = sc_bf16(kQwen4FlashNextVerifyOffNormed) + m * kW + h * kH;
                        const float inj_h = bf16_ptr(sc_bf16(kQwen4FlashNextVerifyOffInject) + m * kHc + h);
                        const uint32_t b0 = p_tid * 4u;
                        const uint32_t b1 = b0 + kThreads * 4u;
                        const uint32_t b2 = 2048u + p_tid * 2u;
                        const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
                        const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
                        const short2_t raw2 = *reinterpret_cast<const short2_t*>(raw + b2);
                        float sub0_f[4], sub1_f[4], sub2_f[2];
                        if constexpr (kTpSize > 1u) {
                            const float4 sf0 = *reinterpret_cast<const float4*>(ar_f32 + m * kH + b0);
                            const float4 sf1 = *reinterpret_cast<const float4*>(ar_f32 + m * kH + b1);
                            const float2 sf2 = *reinterpret_cast<const float2*>(ar_f32 + m * kH + b2);
                            sub0_f[0] = sf0.x; sub0_f[1] = sf0.y; sub0_f[2] = sf0.z; sub0_f[3] = sf0.w;
                            sub1_f[0] = sf1.x; sub1_f[1] = sf1.y; sub1_f[2] = sf1.z; sub1_f[3] = sf1.w;
                            sub2_f[0] = sf2.x; sub2_f[1] = sf2.y;
                        } else {
                            const short4_t s0 = *reinterpret_cast<const short4_t*>(sublayer + m * kH + b0);
                            const short4_t s1 = *reinterpret_cast<const short4_t*>(sublayer + m * kH + b1);
                            const short2_t s2 = *reinterpret_cast<const short2_t*>(sublayer + m * kH + b2);
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                sub0_f[j] = bf16_short(s0[j]);
                                sub1_f[j] = bf16_short(s1[j]);
                            }
                            sub2_f[0] = bf16_short(s2[0]);
                            sub2_f[1] = bf16_short(s2[1]);
                        }
                        short4_t n0, n1;
                        short2_t n2;
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                            const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
                            n0[j] = static_cast<short>(a0.data);
                            n1[j] = static_cast<short>(a1.data);
                            sub0_f[j] = bf16_ptr(&a0);
                            sub1_f[j] = bf16_ptr(&a1);
                        }
                        {
                            const bf16_t a20 = to_bf16(bf16_short(raw2[0]) + sub2_f[0] * inj_h);
                            const bf16_t a21 = to_bf16(bf16_short(raw2[1]) + sub2_f[1] * inj_h);
                            n2[0] = static_cast<short>(a20.data);
                            n2[1] = static_cast<short>(a21.data);
                            sub2_f[0] = bf16_ptr(&a20);
                            sub2_f[1] = bf16_ptr(&a21);
                        }
                        *reinterpret_cast<short4_t*>(nxt + b0) = n0;
                        *reinterpret_cast<short4_t*>(nxt + b1) = n1;
                        *reinterpret_cast<short2_t*>(nxt + b2) = n2;
                        const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                        const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                        const short2_t wv2 = *reinterpret_cast<const short2_t*>(nw + b2);
                        rmsnorm_2560_from_regs(sub0_f, sub1_f, sub2_f, wv0, wv1, wv2,
                                               normed, b0, b1, b2, args.eps, s, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    loop_flags ^= 1u;
                    set_flg(8u, true);
                    pc = 11u;
                    continue;
                }
                case 11u: {
                    if (is_final_mixer && args.wide_hidden_out != nullptr && !flg(2u)) {
                        for (uint32_t idx = cta; idx < m_p * 40u; idx += active_grid_size()) {
                            const uint32_t m = idx / 40u;
                            const uint32_t c = (idx - m * 40u) * kThreads + p_tid;
                            args.wide_hidden_out[m * kW + c] = sc_bf16(h_cur_off())[m * kW + c];
                        }
                    }
                    const uint32_t pn = is_final_mixer ? args.p_mixer_norm : ld.p_mlp_hc_norm;
                    if (!flg(8u) && !flg(2u)) {
                        rmsnorm_strided_groups_m(
                            sc_bf16(h_cur_off()), kW,
                            static_cast<const bf16_t*>(args.params[pn].device_ptr),
                            sc_bf16(kQwen4FlashNextVerifyOffNormed), kW,
                            m_p, kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, p_tid);
                    }
                    set_flg(8u, false);
                    set_flg(2u, false);
                    w_idx = is_final_mixer ? args.w_mixer_down : ld.w_mlp_hc_down;
                    if (!is_final_mixer && !is_hc_fast_enc(args.weights[w_idx].format)) {
                        hc_inject_direct_m(args.weights[ld.w_mlp_hc_inject],
                                           sc_bf16(kQwen4FlashNextVerifyOffNormed),
                                           sc_bf16(kQwen4FlashNextVerifyOffInject),
                                           m_p, s, cta, p_tid);
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    lin_in_off = kQwen4FlashNextVerifyOffNormed;
                    lin_out_off = kQwen4FlashNextVerifyOffHcLow;
                    lin_in_m_stride = kW;
                    lin_out_m_stride = kLow;
                    gemm_mode = kGemmLinear;
                    break;
                }
                case 12u:
                    w_idx = is_final_mixer ? args.w_mixer_up : ld.w_mlp_hc_up;
                    lin_in_off = kQwen4FlashNextVerifyOffHcLow;
                    lin_out_off = kQwen4FlashNextVerifyOffHcUp;
                    lin_in_m_stride = kLow;
                    lin_out_m_stride = kW;
                    gemm_mode = kGemmLinear;
                    break;
                case 13u: {
                    if (!flg(4u)) {
                        bf16_t* mixed_dst = is_final_mixer
                            ? args.final_hidden_out
                            : sc_bf16(kQwen4FlashNextVerifyOffMixed);
                        for (uint32_t idx = cta; idx < m_p * 10u; idx += active_grid_size()) {
                            const uint32_t m = idx / 10u;
                            const uint32_t i = (idx - m * 10u) * kThreads + p_tid;
                            float acc = 0.0f;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const size_t off = static_cast<size_t>(m) * kW + h * kH + i;
                                const float g = 1.0f / (1.0f + __expf(-bf16_ptr(sc_bf16(kQwen4FlashNextVerifyOffHcUp) + off)));
                                acc += g * bf16_ptr(sc_bf16(kQwen4FlashNextVerifyOffNormed) + off);
                            }
                            mixed_dst[m * kH + i] = to_bf16(acc * (1.0f / static_cast<float>(kHc)));
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    set_flg(4u, false);
                    if (is_final_mixer) {
                        pc = 99u;
                        break;
                    }

                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    const uint32_t gw = cta * 8u + warp;
                    const bf16_t* mixed_base = sc_bf16(kQwen4FlashNextVerifyOffMixed);
                    const bf16_t* w_rtr =
                        static_cast<const bf16_t*>(args.weights[ld.w_router].payload.bf16.data);
                    for (uint32_t idx = gw; idx < m_p * kE; idx += active_grid_size() * 8u) {
                        const uint32_t m = idx / kE;
                        const uint32_t e = idx - m * kE;
                        ConstGlobalPtr<bf16_t> wr = as_global(w_rtr + static_cast<uint64_t>(e) * kH);
                        ConstGlobalPtr<bf16_t> xr = as_global(mixed_base + static_cast<size_t>(m) * kH);
                        float acc = 0.0f;
                        for (uint32_t c = lane * 8u; c < kH; c += 256u) {
                            const short8_t wv = load_nt_s8(wr + c);
                            const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(xr + c);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
                        }
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                        if (lane == 0u) args.verify_ctrl->router_logits[m][e] = acc;
                    }
                    if (ld.w_shared_gate != runtime::kNoWeight && cta < m_p && warp == 0u) {
                        ConstGlobalPtr<bf16_t> ws = as_global(
                            static_cast<const bf16_t*>(args.weights[ld.w_shared_gate].payload.bf16.data));
                        ConstGlobalPtr<bf16_t> xr = as_global(mixed_base + static_cast<size_t>(cta) * kH);
                        float acc = 0.0f;
                        for (uint32_t c = lane * 8u; c < kH; c += 256u) {
                            const short8_t wv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(ws + c);
                            const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(xr + c);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
                        }
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                        if (lane == 0u) args.verify_ctrl->shared_logit[cta] = acc;
                    }
                    if (ld.w_shared_gate_proj != runtime::kNoWeight) {
                        const uint32_t sh_pq = m_p * 40u;
                        for (uint32_t idx = gw; idx < sh_pq; idx += active_grid_size() * 8u) {
                            const uint32_t m = idx / 40u;
                            const uint32_t rem = idx - m * 40u;
                            const bool is_up = (rem >= 20u);
                            const uint32_t kc = is_up ? (rem - 20u) : rem;
                            const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
                            if (sw.format != kEncBf16) {
                                const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
                                quantize_128_chunk_suh(
                                    mixed_base + static_cast<size_t>(m) * kH, nullptr,
                                    suh, kc, lane, true, sc_qc() + idx * 32u, sc_qs() + idx);
                            }
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);

                    if (cta < m_p) {
                        top10_select_one_cta(args.verify_ctrl->router_logits[cta],
                                             args.verify_ctrl->sel_expert[cta],
                                             args.verify_ctrl->sel_weight[cta],
                                             args.error_word, s, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);

                    gemm_mode = kGemmMoeSharedP1;
                    break;
                }
                case 14u: {

                    const uint32_t ucnt = args.verify_ctrl->unique_count;
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    const uint32_t gw = cta * 8u + warp;
                    const bf16_t* mixed_base = sc_bf16(kQwen4FlashNextVerifyOffMixed);
                    if (args.weights[ld.w_gate_experts].format != kEncBf16) {

                        const uint32_t total_pq = m_p * kTopK * 40u;
                        for (uint32_t idx = gw; idx < total_pq; idx += active_grid_size() * 8u) {
                            const uint32_t pslot = idx / 40u;
                            const uint32_t rem = idx - pslot * 40u;
                            const bool is_up = (rem >= 20u);
                            const uint32_t kc = is_up ? (rem - 20u) : rem;
                            const uint32_t m = pslot / kTopK;
                            const uint32_t k_i = pslot - m * kTopK;
                            const uint32_t eid = static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][k_i]);
                            const auto& rw = args.weights[is_up ? ld.w_up_experts : ld.w_gate_experts];
                            const uint16_t* suh = resolve_exl3_suh(rw, eid);
                            quantize_128_chunk_suh(
                                mixed_base + static_cast<size_t>(m) * kH, nullptr,
                                suh, kc, lane, false, sc_qc() + idx * 32u, sc_qs() + idx);
                        }
                    }

                    if (flg(64u)) {
                        const uint32_t sh_rows = args.weights[ld.w_shared_gate_proj].rows;
                        const uint32_t sh_nb = sh_rows >> 7u;
                        if (cta < 2u * sh_nb) {
                            const bool is_up = (cta >= sh_nb);
                            const uint32_t nb = is_up ? (cta - sh_nb) : cta;
                            const float* yprime_split = reinterpret_cast<const float*>(
                                args.scratch + kQwen4FlashNextVerifyOffYprime);
                            const uint32_t base_sp = is_up ? (10u * sh_nb) : 0u;
                            const uint32_t stride_m = 20u * sh_nb * 128u;
                            for (uint32_t w = warp; w < m_p; w += 8u) {
                                float* acc = s.u.exl3.accum + w * 128u;
                                for (uint32_t i = lane; i < 128u; i += 32u) {
                                    float sum = 0.0f;
#pragma unroll
                                    for (uint32_t sp = 0u; sp < 10u; ++sp) {
                                        sum += yprime_split[w * stride_m + (base_sp + sp * sh_nb + nb) * 128u + i];
                                    }
                                    acc[i] = sum;
                                }
                            }
                            if (p_tid < m_p) s.u.exl3.out_off_lds[p_tid] = p_tid * sh_rows;
                            lds_barrier();
                            const uint32_t w_sg = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                            const uint16_t* svh =
                                static_cast<const uint16_t*>(args.weights[w_sg].payload.exl3.svh);
                            bf16_t* dst_sh = sc_bf16(is_up ? kQwen4FlashNextVerifyOffMoeSharedUp
                                                           : kQwen4FlashNextVerifyOffMoeSharedGate);
                            rotate_out_128_bf16_scatter(
                                s.u.exl3.accum, 128u, svh + nb * 128u, dst_sh, nb << 7u, m_p, s, p_tid);
                        }
                    }
                    set_flg(64u, false);
                    (void)ucnt;
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    gemm_mode = kGemmMoeP1;
                    break;
                }
                case 15u: {
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    const uint32_t gw = cta * 8u + warp;
                    const bool has_shared = (ld.w_shared_down_proj != runtime::kNoWeight);

                    if (args.weights[ld.w_down_experts].format != kEncBf16) {
                        const uint32_t ucnt = args.verify_ctrl->unique_count;
                        const auto& dw = args.weights[ld.w_down_experts];
                        const uint32_t max_blk = args.moe_inter >> 7u;
                        const uint32_t total_down_pq = m_p * kTopK * max_blk;
                        for (uint32_t idx = gw; idx < total_down_pq; idx += active_grid_size() * 8u) {
                            const uint32_t pslot = idx / max_blk;
                            const uint32_t kc = idx - pslot * max_blk;
                            const uint32_t m = pslot / kTopK;
                            const uint32_t k_i = pslot - m * kTopK;
                            const uint32_t eid = static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][k_i]);
                            const uint32_t blk = resolve_exl3_expert_blocks(dw, eid, true);
                            if (kc < blk) {
                                const uint16_t* suh = resolve_exl3_suh(dw, eid);
                                quantize_128_chunk_suh(
                                    sc_bf16(kQwen4FlashNextVerifyOffMoeRoutedGate) +
                                        static_cast<size_t>(pslot) * args.moe_inter,
                                    sc_bf16(kQwen4FlashNextVerifyOffMoeRoutedUp) +
                                        static_cast<size_t>(pslot) * args.moe_inter,
                                    suh, kc, lane, false,
                                    sc_qc() + idx * 32u, sc_qs() + idx);
                            }
                        }
                        (void)ucnt;
                    }

                    if (has_shared && args.weights[ld.w_shared_down_proj].format != kEncBf16) {
                        const auto& sw = args.weights[ld.w_shared_down_proj];
                        const uint32_t sw_chunks = sw.cols >> 7u;
                        const uint32_t sh_base = m_p * kTopK * (args.moe_inter >> 7u);
                        const uint32_t total_sh_pq = m_p * sw_chunks;
                        const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
                        for (uint32_t idx = gw; idx < total_sh_pq; idx += active_grid_size() * 8u) {
                            const uint32_t m = idx / sw_chunks;
                            const uint32_t kc = idx - m * sw_chunks;
                            quantize_128_chunk_suh(
                                sc_bf16(kQwen4FlashNextVerifyOffMoeSharedGate) + static_cast<size_t>(m) * sw.cols,
                                sc_bf16(kQwen4FlashNextVerifyOffMoeSharedUp) + static_cast<size_t>(m) * sw.cols,
                                suh, kc, lane, true,
                                sc_qc() + (sh_base + idx) * 32u, sc_qs() + (sh_base + idx));
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    gemm_mode = kGemmMoeP2;
                    break;
                }
                case 16u: {
                    bf16_t* routed_out = sc_bf16(kQwen4FlashNextVerifyOffMoeRoutedOut);
                    bf16_t* shared_out = sc_bf16(kQwen4FlashNextVerifyOffMoeSharedOut);
                    bf16_t* sublayer = sc_bf16(kQwen4FlashNextVerifyOffSublayer);
                    bf16_t* h_cur = sc_bf16(h_cur_off());
                    bf16_t* h_nxt = sc_bf16(h_nxt_off());
                    const bf16_t* inj = sc_bf16(kQwen4FlashNextVerifyOffInject);
                    const bool next_is_final = (li + 1u == args.layer_count);
                    const bool next_has_ple =
                        !next_is_final &&
                        (args.layers[li + 1u].has_ple != 0u && args.ple_external != nullptr);
                    const bool has_shared = (ld.w_shared_gate_proj != runtime::kNoWeight);
                    float* ar_f32 = reinterpret_cast<float*>(args.scratch + kQwen4FlashNextVerifyOffYprime);

                    for (uint32_t idx = cta; idx < m_p * 10u; idx += active_grid_size()) {
                        const uint32_t m = idx / 10u;
                        const uint32_t f = (idx - m * 10u) * kThreads + p_tid;
                        const bf16_t* ro_m = routed_out + static_cast<size_t>(m) * kTopK * kH;
                        float acc = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < kTopK; ++j) {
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

                    if constexpr (kTpSize > 1u) {
                        const uint32_t next_w_dn = next_is_final
                            ? args.w_mixer_down
                            : (next_has_ple ? args.layers[li + 1u].w_ple_key
                                            : args.layers[li + 1u].w_attn_hc_down);
                        const uint32_t next_w_up = next_is_final
                            ? args.w_mixer_up
                            : (next_has_ple ? args.layers[li + 1u].w_ple_val
                                            : args.layers[li + 1u].w_attn_hc_up);
                        if (!uniform_bool(tp4_allreduce_bf16_rows<kTpSize>(
                                args, sublayer, ar_f32, m_p,
                                next_w_dn, next_w_up,
                                s.base_epoch, s, cta, p_tid))) {
                            return;
                        }
                    }

                    if (!next_has_ple) {
                        if (cta < m_p * kHc) {
                            const uint32_t m = cta >> 2u;
                            const uint32_t h = cta & 3u;
                            const uint32_t b0 = p_tid * 4u;
                            const uint32_t b1 = b0 + kThreads * 4u;
                            const uint32_t b2 = 2048u + p_tid * 2u;
                            float sub0_f[4], sub1_f[4], sub2_f[2];
                            if constexpr (kTpSize > 1u) {
                                const float4 sf0 = *reinterpret_cast<const float4*>(ar_f32 + m * kH + b0);
                                const float4 sf1 = *reinterpret_cast<const float4*>(ar_f32 + m * kH + b1);
                                const float2 sf2 = *reinterpret_cast<const float2*>(ar_f32 + m * kH + b2);
                                sub0_f[0] = sf0.x; sub0_f[1] = sf0.y; sub0_f[2] = sf0.z; sub0_f[3] = sf0.w;
                                sub1_f[0] = sf1.x; sub1_f[1] = sf1.y; sub1_f[2] = sf1.z; sub1_f[3] = sf1.w;
                                sub2_f[0] = sf2.x; sub2_f[1] = sf2.y;
                            } else {
                                const short4_t s0 = *reinterpret_cast<const short4_t*>(sublayer + m * kH + b0);
                                const short4_t s1 = *reinterpret_cast<const short4_t*>(sublayer + m * kH + b1);
                                const short2_t s2 = *reinterpret_cast<const short2_t*>(sublayer + m * kH + b2);
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    sub0_f[j] = bf16_short(s0[j]);
                                    sub1_f[j] = bf16_short(s1[j]);
                                }
                                sub2_f[0] = bf16_short(s2[0]);
                                sub2_f[1] = bf16_short(s2[1]);
                            }
                            const short4_t raw0 = *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b0);
                            const short4_t raw1 = *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b1);
                            const short2_t raw2 = *reinterpret_cast<const short2_t*>(h_cur + m * kW + h * kH + b2);
                            const float inj_h = bf16_ptr(inj + m * kHc + h);
                            short4_t n0, n1;
                            short2_t n2;
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                sub0_f[j] = bf16_ptr(&a0);
                                sub1_f[j] = bf16_ptr(&a1);
                            }
                            {
                                const bf16_t a20 = to_bf16(bf16_short(raw2[0]) + sub2_f[0] * inj_h);
                                const bf16_t a21 = to_bf16(bf16_short(raw2[1]) + sub2_f[1] * inj_h);
                                n2[0] = static_cast<short>(a20.data);
                                n2[1] = static_cast<short>(a21.data);
                                sub2_f[0] = bf16_ptr(&a20);
                                sub2_f[1] = bf16_ptr(&a21);
                            }
                            *reinterpret_cast<short4_t*>(h_nxt + m * kW + h * kH + b0) = n0;
                            *reinterpret_cast<short4_t*>(h_nxt + m * kW + h * kH + b1) = n1;
                            *reinterpret_cast<short2_t*>(h_nxt + m * kW + h * kH + b2) = n2;
                            if (next_is_final && args.wide_hidden_out != nullptr) {
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + m * kW + h * kH + b0) = n0;
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + m * kW + h * kH + b1) = n1;
                                *reinterpret_cast<short2_t*>(args.wide_hidden_out + m * kW + h * kH + b2) = n2;
                            }
                            const uint32_t next_pn = next_is_final
                                ? args.p_mixer_norm
                                : args.layers[li + 1u].p_attn_hc_norm;
                            const bf16_t* nw =
                                static_cast<const bf16_t*>(args.params[next_pn].device_ptr) + h * kH;
                            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                            const short2_t wv2 = *reinterpret_cast<const short2_t*>(nw + b2);
                            bf16_t* normed = sc_bf16(kQwen4FlashNextVerifyOffNormed) + m * kW + h * kH;
                            rmsnorm_2560_from_regs(sub0_f, sub1_f, sub2_f, wv0, wv1, wv2,
                                                   normed, b0, b1, b2, args.eps, s, p_tid);
                        }
                    } else {
                        for (uint32_t idx = cta; idx < m_p * 10u; idx += active_grid_size()) {
                            const uint32_t m = idx / 10u;
                            const uint32_t f = (idx - m * 10u) * kThreads + p_tid;
                            const float sub_f = (kTpSize > 1u)
                                ? ar_f32[m * kH + f]
                                : bf16_ptr(sublayer + m * kH + f);
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const size_t off = static_cast<size_t>(m) * kW + h * kH + f;
                                h_nxt[off] = to_bf16(bf16_ptr(h_cur + off) + sub_f * bf16_ptr(inj + m * kHc + h));
                            }
                        }
                    }
                    set_flg(2u, !next_has_ple);
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    if (ld.tap_index < kQwen4FlashNextMaxTaps &&
                        args.tap_outputs[ld.tap_index] != nullptr) {
                        for (uint32_t idx = cta; idx < m_p * 10u; idx += active_grid_size()) {
                            const uint32_t m = idx / 10u;
                            const uint32_t f = (idx - m * 10u) * kThreads + p_tid;
                            float sum = 0.0f;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h)
                                sum += bf16_ptr(h_nxt + m * kW + h * kH + f);
                            args.tap_outputs[ld.tap_index][m * kH + f] =
                                to_bf16(sum * (1.0f / static_cast<float>(kHc)));
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    loop_flags ^= 1u;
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
            const bf16_t* lin_in = (lin_in_off == kExtPleIn) ? args.ple_external : sc_bf16(lin_in_off);
            bf16_t* lin_out = sc_bf16(lin_out_off);
            float* yprime_split = reinterpret_cast<float*>(args.scratch + kQwen4FlashNextVerifyOffYprime);

            if (pq_count > 0u) {
                const uint32_t warp = p_tid >> 5u;
                const uint32_t lane = p_tid & 31u;
                const uint32_t per_row = pq_count / m_p;
                for (uint32_t gw = cta * 8u + warp; gw < pq_count; gw += active_grid_size() * 8u) {
                    const uint32_t m = gw / per_row;
                    const uint32_t rem = gw - m * per_row;
                    uint32_t qw = runtime::kNoWeight;
                    uint32_t qkc = 0u;
                    if (pc == 0u) {
                        qw = (rem < 20u) ? ld.w_ple_key : ld.w_ple_val;
                        qkc = (rem < 20u) ? rem : (rem - 20u);
                    } else if (pc == 5u) {
                        if (ld.is_gdn) {
                            qw = (rem < 20u) ? ld.w_attn0 : ld.w_attn1;
                            qkc = (rem < 20u) ? rem : (rem - 20u);
                        } else {
                            const uint32_t g = rem / 20u;
                            qw = (g == 0u) ? ld.w_attn0 : (g == 1u) ? ld.w_attn1
                               : (g == 2u) ? ld.w_attn2 : ld.w_attn4;
                            qkc = rem - g * 20u;
                        }
                    }
                    if (qw != runtime::kNoWeight && args.weights[qw].format != kEncBf16) {
                        const uint16_t* suh =
                            static_cast<const uint16_t*>(args.weights[qw].payload.exl3.suh);
                        quantize_128_chunk_suh(
                            lin_in + static_cast<size_t>(m) * kH, nullptr,
                            suh, qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, p_tid);
            }

            asm volatile("" ::: "memory");
            if (is_linear && is_hc_fast_enc(args.weights[w_idx].format)) {
                const auto& lw = args.weights[w_idx];
                if (lw.rows == kLow && lw.cols == kW) {
                    const runtime::WeightSlot* inj_w = is_final_mixer
                        ? nullptr
                        : &args.weights[(pc == 3u) ? ld.w_attn_hc_inject : ld.w_mlp_hc_inject];
                    bf16_t* inj_out = is_final_mixer
                        ? nullptr
                        : sc_bf16(kQwen4FlashNextVerifyOffInject);
                    hc_down_wmma_m(lw, lin_in, lin_out, yprime_split, inj_w, inj_out, m_p,
                                   args.ctrl, s.base_epoch, s, cta, p_tid);
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                } else if (lw.rows == kW && lw.cols == kLow) {
                    bf16_t* mixed_out = (pc == 12u && is_final_mixer)
                        ? args.final_hidden_out
                        : sc_bf16(kQwen4FlashNextVerifyOffMixed);
                    hc_up_mix_wmma_m(lw, lin_in, sc_bf16(kQwen4FlashNextVerifyOffNormed),
                                     mixed_out, m_p, s, cta, p_tid);
                    set_flg(4u, true);
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    if (pc == 12u && is_final_mixer) {
                        pc = 99u;
                        break;
                    }
                } else if (lw.format == kEncBf16) {
                    bf16_linear_all_ctas_m(
                        static_cast<const bf16_t*>(lw.payload.bf16.data),
                        lin_in, lin_in_m_stride, lin_out, lin_out_m_stride,
                        m_p, lw.rows, lw.cols, cta, p_tid);
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                }
            } else if (is_moe_shared_p1) {

                const bool has_sh = (ld.w_shared_gate_proj != runtime::kNoWeight);
                const uint32_t sh_rows = has_sh ? args.weights[ld.w_shared_gate_proj].rows : 0u;
                const bool sh_sp10_v =
                    has_sh &&
                    args.weights[ld.w_shared_gate_proj].format != kEncBf16 &&
                    args.weights[ld.w_shared_up_proj].format != kEncBf16 &&
                    (sh_rows == 128u || sh_rows == 256u || sh_rows == 384u) &&
                    args.weights[ld.w_shared_gate_proj].cols == kH &&
                    args.weights[ld.w_shared_up_proj].rows == sh_rows &&
                    args.weights[ld.w_shared_up_proj].cols == kH;
                set_flg(64u, sh_sp10_v);
                if (cta == 0u) {
                    group_verify_routes(*args.verify_ctrl, s.u.routes,
                                        args.weights[ld.w_gate_experts], m_p, p_tid);
                } else if (has_sh && flg(64u)) {
                    const uint32_t sh_nb = sh_rows >> 7u;
                    const uint32_t half_sh = 10u * sh_nb;
                    if (cta <= 2u * half_sh) {
                        const uint32_t u = cta - 1u;
                        const bool is_up = (u >= half_sh);
                        const uint32_t uu = is_up ? (u - half_sh) : u;
                        const uint32_t sp = uu / sh_nb;
                        const uint32_t task_nb = uu - sp * sh_nb;
                        const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = p_tid * 40u + (is_up ? 20u : 0u);
                            s.u.exl3.out_off_lds[p_tid] = p_tid * sh_rows;
                        }
                        lds_barrier();
                        const uint32_t* tbase = nullptr;
                        uint32_t rate_x2 = 0u, local_nt = 0u, rows_eff = 0u, cols_eff = 0u;
                        resolve_exl3_expert_block(sw, 0u, task_nb, tbase, rate_x2, local_nt,
                                                  rows_eff, cols_eff);
                        float* part_out = yprime_split +
                            ((is_up ? half_sh : 0u) + sp * sh_nb + task_nb) * 128u;
                        gemm_exl3_prequant_f32_mt1(
                            true, tbase, rate_x2, local_nt, m_p, args.scratch,
                            rows_eff, cols_eff, sp * 2u, sp * 2u + 2u, false,
                            nullptr, nullptr, task_nb, part_out, 20u * sh_nb * 128u, s, p_tid);
                    }
                } else if (has_sh) {
                    const uint32_t sh_nb = (sh_rows + 127u) >> 7u;
                    const uint32_t sh_task = cta - 1u;
                    if (sh_task < 2u * sh_nb) {
                        const bool is_up = (sh_task >= sh_nb);
                        const uint32_t task_nb = is_up ? (sh_task - sh_nb) : sh_task;
                        const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
                        bf16_t* dst = sc_bf16(is_up ? kQwen4FlashNextVerifyOffMoeSharedUp
                                                    : kQwen4FlashNextVerifyOffMoeSharedGate);
                        if (sw.format == kEncBf16) {
                            const bf16_t* wbase = static_cast<const bf16_t*>(sw.payload.bf16.data);
                            const bf16_t* in_b = sc_bf16(kQwen4FlashNextVerifyOffMixed);
                            const uint32_t warp = p_tid >> 5u;
                            const uint32_t lane = p_tid & 31u;
                            for (uint32_t m = 0u; m < m_p; ++m) {
                                const bf16_t* xrow = in_b + static_cast<size_t>(m) * kH;
                                for (uint32_t r = task_nb * 128u + warp;
                                     r < (task_nb + 1u) * 128u && r < sw.rows; r += 8u) {
                                    const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * sw.cols;
                                    float acc = 0.0f;
                                    for (uint32_t c = lane * 8u; c < sw.cols; c += 256u) {
                                        const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                                        const short8_t xv = *reinterpret_cast<const short8_t*>(xrow + c);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j)
                                            acc += bf16_short(wv[j]) * bf16_short(xv[j]);
                                    }
#pragma unroll
                                    for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                                    if (lane == 0u) dst[static_cast<size_t>(m) * sh_rows + r] = to_bf16(acc);
                                }
                            }
                        } else {
                            if (p_tid < m_p) {
                                s.u.exl3.q_base_lds[p_tid] = p_tid * 40u + (is_up ? 20u : 0u);
                                s.u.exl3.out_off_lds[p_tid] = p_tid * sh_rows;
                            }
                            lds_barrier();
                            const uint32_t* tbase = nullptr;
                            uint32_t rate_x2 = 0u, local_nt = 0u, rows_eff = 0u, cols_eff = 0u;
                            resolve_exl3_expert_block(sw, 0u, task_nb, tbase, rate_x2, local_nt,
                                                      rows_eff, cols_eff);
                            const uint16_t* svh = static_cast<const uint16_t*>(sw.payload.exl3.svh);
                            gemm_exl3_prequant_f32_mt1(
                                true, tbase, rate_x2, local_nt, m_p, args.scratch,
                                rows_eff, cols_eff, 0u, 20u, true,
                                svh + task_nb * 128u, dst, task_nb, nullptr, 0u, s, p_tid);
                        }
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, p_tid);
            } else {

                uint32_t total_tasks = 0u;
                uint32_t lin_nblocks = 0u;
                uint32_t lin_kchunks = 0u;
                uint32_t lin_ksplits = 1u;
                const bool routed_p1_exl3 =
                    is_moe_p1 &&
                    args.weights[ld.w_gate_experts].format != kEncBf16 &&
                    args.weights[ld.w_up_experts].format != kEncBf16;
                const uint32_t p1_tot_blk = is_moe_p1 ? args.verify_ctrl->unique_total_blocks : 0u;
                const uint32_t moe_p1_splits = routed_p1_exl3
                    ? ((p1_tot_blk <= 16u) ? 4u : ((p1_tot_blk <= 32u) ? 2u : 1u))
                    : 1u;
                const bool pack_gdn_s4 = (is_linear_pack && pc == 5u && ld.is_gdn && flg(16u));
                const bool pack_qsa_sp = (is_linear_pack && pc == 5u && !ld.is_gdn && flg(32u));
                if (is_linear) {
                    lin_nblocks = args.weights[w_idx].rows >> 7u;
                    lin_kchunks = args.weights[w_idx].cols >> 7u;
                    if (args.weights[w_idx].format != kEncBf16 &&
                        lin_nblocks == 20u && (lin_kchunks == 12u || lin_kchunks == 24u)) {
                        lin_ksplits = (active_grid_size() < 120u) ? 5u : 6u;
                    }
                    total_tasks = lin_nblocks * lin_ksplits;
                } else if (is_linear_pack) {
                    if (pc == 0u) {
                        total_tasks = 100u;
                    } else if (pack_gdn_s4) {
                        total_tasks = (kTpSize == 4u && active_grid_size() < 128u) ? 104u : 128u;
                    } else if (pack_qsa_sp) {
                        total_tasks = 114u;
                    } else if (ld.is_gdn) {
                        total_tasks = 2u * args.gdn_key_heads + 2u * args.gdn_val_heads;
                    } else {
                        total_tasks = args.qsa_num_heads * 4u + args.qsa_kv_heads * 4u + 5u;
                    }
                } else if (is_moe_p1) {
                    total_tasks = 2u * p1_tot_blk * moe_p1_splits;
                } else if (is_moe_p2) {
                    const uint32_t sh_tasks = (ld.w_shared_down_proj != runtime::kNoWeight) ? 20u : 0u;
                    total_tasks = args.verify_ctrl->unique_count * 20u + sh_tasks;
                }

                if (p_tid == 0u) {
                    s.cfg_w = w_idx;
                    s.cfg_nb = lin_nblocks;
                    s.cfg_kc = lin_kchunks;
                    s.cfg_ks = lin_ksplits;
                    s.cfg_in_o = lin_in_off;
                    s.cfg_out_o = lin_out_off;
                    s.cfg_in_ms = lin_in_m_stride;
                    s.cfg_out_ms = lin_out_m_stride;
                    s.cfg_flags = static_cast<uint32_t>(gemm_mode) |
                                  (pack_gdn_s4 ? 0x100u : 0u) |
                                  (pack_qsa_sp ? 0x200u : 0u);
                    s.cfg_total_tasks = total_tasks;
                    s.cfg_p1_blk = p1_tot_blk;
                    s.cfg_p1_sp = moe_p1_splits;
                }
                lds_barrier();
                asm volatile("" ::: "memory");
                for (uint32_t t_idx = cta; t_idx < uniform_u32(s.cfg_total_tasks); t_idx += active_grid_size()) {
                    const uint32_t cfg_w = uniform_u32(s.cfg_w);
                    const uint32_t cfg_nb = uniform_u32(s.cfg_nb);
                    const uint32_t cfg_kc = uniform_u32(s.cfg_kc);
                    const uint32_t cfg_ks = uniform_u32(s.cfg_ks);
                    const uint32_t cfg_in_o = uniform_u32(s.cfg_in_o);
                    const uint32_t cfg_out_o = uniform_u32(s.cfg_out_o);
                    const uint32_t cfg_in_ms = uniform_u32(s.cfg_in_ms);
                    const uint32_t cfg_out_ms = uniform_u32(s.cfg_out_ms);
                    const uint32_t cfg_flags = uniform_u32(s.cfg_flags);
                    const uint32_t cfg_mode = cfg_flags & 0xFFu;
                    const uint32_t p1_tot_blk = uniform_u32(s.cfg_p1_blk);
                    const uint32_t moe_p1_splits = uniform_u32(s.cfg_p1_sp);
                    const uint32_t total_tasks_u = uniform_u32(s.cfg_total_tasks);
                    uint32_t task_w = cfg_w;
                    uint32_t task_exp = 0u;
                    uint32_t task_nb = 0u;
                    uint32_t kc0 = 0u, kc1 = 0u;
                    uint32_t row_cnt = m_p;
                    bf16_t* task_out = sc_bf16(cfg_out_o);
                    const bf16_t* bf_in = (cfg_in_o == kExtPleIn) ? args.ple_external : sc_bf16(cfg_in_o);
                    const bf16_t* bf_up = nullptr;
                    uint32_t bf_in_stride = cfg_in_ms;
                    bool is_scattered_bf = false;
                    uint32_t u_idx_cur = 0u;
                    bool do_rot = true;
                    float* part_out = nullptr;
                    uint32_t part_stride = 0u;

                    if (cfg_mode == kGemmLinear) {
                        const uint32_t sp = t_idx / cfg_nb;
                        task_nb = t_idx - sp * cfg_nb;
                        kc0 = (sp * cfg_kc) / cfg_ks;
                        kc1 = ((sp + 1u) * cfg_kc) / cfg_ks;
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = p_tid * cfg_kc;
                            s.u.exl3.out_off_lds[p_tid] = p_tid * cfg_out_ms;
                        }
                        if (cfg_ks > 1u) {
                            do_rot = false;
                            part_out = yprime_split + (sp * cfg_nb + task_nb) * 128u;
                            part_stride = cfg_ks * cfg_nb * 128u;
                        }
                    } else if (cfg_mode == kGemmLinearPack) {
                        uint32_t q_off_in_row = 0u;
                        uint32_t q_row_stride = 0u;
                        uint32_t out_row_stride = 0u;
                        if (pc == 0u) {
                            const bool is_v = (t_idx >= 80u);
                            task_w = is_v ? ld.w_ple_val : ld.w_ple_key;
                            task_nb = is_v ? (t_idx - 80u) : t_idx;
                            task_out = sc_bf16(kQwen4FlashNextVerifyOffUnion +
                                               (is_v ? kQwen4FlashNextVerifyPleOffVal
                                                     : kQwen4FlashNextVerifyPleOffKey));
                            out_row_stride = static_cast<uint32_t>(kQwen4FlashNextVerifyPleTokStride / 2u);
                            q_off_in_row = is_v ? 20u : 0u;
                            q_row_stride = 40u;
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        } else if ((cfg_flags & 0x100u) != 0u) {
                            constexpr uint32_t qkv_nb = (kTpSize == 4u) ? 20u : 40u;
                            constexpr uint32_t z_nb = (kTpSize == 4u) ? 12u : 24u;
                            constexpr uint32_t kc_step = (kTpSize == 4u) ? 5u : 10u;
                            if (t_idx < 80u) {
                                const uint32_t sp = t_idx / qkv_nb;
                                task_w = ld.w_attn0;
                                task_nb = t_idx - sp * qkv_nb;
                                q_off_in_row = 0u;
                                kc0 = sp * kc_step;
                                kc1 = kc0 + kc_step;
                            } else {
                                const uint32_t u = t_idx - 80u;
                                const uint32_t sp = u / z_nb;
                                task_w = ld.w_attn1;
                                task_nb = u - sp * z_nb;
                                q_off_in_row = 20u;
                                if constexpr (kTpSize == 4u) {
                                    if (active_grid_size() < 128u) {
                                        kc0 = sp * 10u;
                                        kc1 = kc0 + 10u;
                                    } else {
                                        kc0 = sp * kc_step;
                                        kc1 = kc0 + kc_step;
                                    }
                                } else {
                                    kc0 = sp * kc_step;
                                    kc1 = kc0 + kc_step;
                                }
                            }
                            q_row_stride = 40u;
                            out_row_stride = static_cast<uint32_t>(kQwen4FlashNextVerifyGdnTokStride / 2u);
                            do_rot = false;
                            part_out = yprime_split + t_idx * 128u;
                            part_stride = 128u * 128u;
                        } else if ((cfg_flags & 0x200u) != 0u) {
                            constexpr uint32_t q_nb = (kTpSize == 4u) ? 24u : 48u;
                            constexpr uint32_t q_kc = (kTpSize == 4u) ? 5u : 10u;
                            if (t_idx < 96u) {
                                const uint32_t sp = t_idx / q_nb;
                                task_w = ld.w_attn0;
                                task_nb = t_idx - sp * q_nb;
                                q_off_in_row = 0u;
                                kc0 = sp * q_kc;
                                kc1 = kc0 + q_kc;
                            } else {
                                const uint32_t u = t_idx - 96u;
                                const uint32_t sp = (u >= 9u) ? 1u : 0u;
                                const uint32_t kb = sp ? (u - 9u) : u;
                                if (kb < 2u) {
                                    task_w = ld.w_attn1;
                                    task_nb = kb;
                                    q_off_in_row = 20u;
                                } else if (kb < 4u) {
                                    task_w = ld.w_attn2;
                                    task_nb = kb - 2u;
                                    q_off_in_row = 40u;
                                } else {
                                    task_w = ld.w_attn4;
                                    task_nb = kb - 4u;
                                    q_off_in_row = 60u;
                                }
                                kc0 = sp * 10u;
                                kc1 = kc0 + 10u;
                            }
                            q_row_stride = 80u;
                            out_row_stride = static_cast<uint32_t>(kQwen4FlashNextVerifyQsaTokStride / 2u);
                            do_rot = false;
                            part_out = yprime_split + t_idx * 128u;
                            part_stride = 128u * 128u;
                        } else if (ld.is_gdn) {
                            const uint32_t gdn_qkv_nb = 2u * args.gdn_key_heads + args.gdn_val_heads;
                            const bool is_z = (t_idx >= gdn_qkv_nb);
                            task_w = is_z ? ld.w_attn1 : ld.w_attn0;
                            task_nb = is_z ? (t_idx - gdn_qkv_nb) : t_idx;
                            task_out = sc_bf16(kQwen4FlashNextVerifyOffUnion +
                                               (is_z ? kQwen4FlashNextVerifyGdnOffZ
                                                     : kQwen4FlashNextVerifyGdnOffQkv));
                            out_row_stride = static_cast<uint32_t>(kQwen4FlashNextVerifyGdnTokStride / 2u);
                            q_off_in_row = is_z ? 20u : 0u;
                            q_row_stride = 40u;
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        } else {
                            const uint32_t q_nb = args.qsa_num_heads * 4u;
                            const uint32_t kv_nb = args.qsa_kv_heads * 2u;
                            const uint32_t k_end = q_nb + kv_nb;
                            const uint32_t v_end = k_end + kv_nb;
                            out_row_stride = static_cast<uint32_t>(kQwen4FlashNextVerifyQsaTokStride / 2u);
                            q_row_stride = 80u;
                            if (t_idx < q_nb) {
                                task_w = ld.w_attn0;
                                task_nb = t_idx;
                                task_out = sc_bf16(kQwen4FlashNextVerifyOffUnion +
                                                   kQwen4FlashNextVerifyQsaTokOffQproj);
                                q_off_in_row = 0u;
                            } else if (t_idx < k_end) {
                                task_w = ld.w_attn1;
                                task_nb = t_idx - q_nb;
                                task_out = sc_bf16(kQwen4FlashNextVerifyOffUnion +
                                                   kQwen4FlashNextVerifyQsaTokOffKRaw);
                                q_off_in_row = 20u;
                            } else if (t_idx < v_end) {
                                task_w = ld.w_attn2;
                                task_nb = t_idx - k_end;
                                task_out = sc_bf16(kQwen4FlashNextVerifyOffUnion +
                                                   kQwen4FlashNextVerifyQsaTokOffVRaw);
                                q_off_in_row = 40u;
                            } else {
                                task_w = ld.w_attn4;
                                task_nb = t_idx - v_end;
                                task_out = sc_bf16(kQwen4FlashNextVerifyOffUnion +
                                                   kQwen4FlashNextVerifyQsaTokOffIdxQk);
                                q_off_in_row = 60u;
                            }
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = p_tid * q_row_stride + q_off_in_row;
                            s.u.exl3.out_off_lds[p_tid] = p_tid * out_row_stride;
                        }
                        bf_in_stride = kH;
                    } else if (cfg_mode == kGemmMoeP1) {
                        const uint32_t cfg_p1_blk = p1_tot_blk;
                        const uint32_t cfg_p1_sp = moe_p1_splits;
                        const uint32_t half_tasks = cfg_p1_blk * cfg_p1_sp;
                        const bool is_up = (t_idx >= half_tasks);
                        const uint32_t rem = is_up ? (t_idx - half_tasks) : t_idx;
                        const uint32_t sp = (cfg_p1_sp > 1u) ? (rem / cfg_p1_blk) : 0u;
                        const uint32_t blk_g = (cfg_p1_sp > 1u) ? (rem - sp * cfg_p1_blk) : rem;
                        uint32_t lo = 0u, hi = args.verify_ctrl->unique_count;
                        while (lo + 1u < hi) {
                            const uint32_t mid = (lo + hi) >> 1u;
                            if (args.verify_ctrl->unique_block_off[mid] <= blk_g) lo = mid;
                            else hi = mid;
                        }
                        u_idx_cur = lo;
                        task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                        task_exp = static_cast<uint32_t>(args.verify_ctrl->unique_expert_id[lo]);
                        task_nb = blk_g - args.verify_ctrl->unique_block_off[lo];
                        row_cnt = args.verify_ctrl->unique_pair_count[lo];
                        task_out = sc_bf16(is_up ? kQwen4FlashNextVerifyOffMoeRoutedUp
                                                 : kQwen4FlashNextVerifyOffMoeRoutedGate);
                        bf_in = sc_bf16(kQwen4FlashNextVerifyOffMixed);
                        is_scattered_bf = true;
                        const uint32_t kc_w = 20u / cfg_p1_sp;
                        kc0 = sp * kc_w;
                        kc1 = kc0 + kc_w;
                        if (cfg_p1_sp > 1u) {
                            do_rot = false;
                            part_out = yprime_split + t_idx * 128u;
                            part_stride = 128u * 128u;
                        }
                        if (p_tid < row_cnt) {
                            const uint32_t pm = args.verify_ctrl->unique_pair_m[lo][p_tid];
                            const uint32_t pk = args.verify_ctrl->unique_pair_k[lo][p_tid];
                            const uint32_t pslot = pm * kTopK + pk;
                            s.u.exl3.q_base_lds[p_tid] = pslot * 40u + (is_up ? 20u : 0u);
                            s.u.exl3.out_off_lds[p_tid] = pslot * args.moe_inter;
                        }
                    } else {

                        const uint32_t routed_down_tasks = args.verify_ctrl->unique_count * 20u;
                        if (t_idx < routed_down_tasks) {
                            u_idx_cur = t_idx / 20u;
                            task_nb = t_idx - u_idx_cur * 20u;
                            task_w = ld.w_down_experts;
                            task_exp = static_cast<uint32_t>(args.verify_ctrl->unique_expert_id[u_idx_cur]);
                            row_cnt = args.verify_ctrl->unique_pair_count[u_idx_cur];
                            task_out = sc_bf16(kQwen4FlashNextVerifyOffMoeRoutedOut);
                            bf_in = sc_bf16(kQwen4FlashNextVerifyOffMoeRoutedGate);
                            bf_up = sc_bf16(kQwen4FlashNextVerifyOffMoeRoutedUp);
                            is_scattered_bf = true;
                            kc0 = 0u;
                            kc1 = args.verify_ctrl->unique_blocks[u_idx_cur];
                            const uint32_t max_blk = args.moe_inter >> 7u;
                            if (p_tid < row_cnt) {
                                const uint32_t pm = args.verify_ctrl->unique_pair_m[u_idx_cur][p_tid];
                                const uint32_t pk = args.verify_ctrl->unique_pair_k[u_idx_cur][p_tid];
                                const uint32_t pslot = pm * kTopK + pk;
                                s.u.exl3.q_base_lds[p_tid] = pslot * max_blk;
                                s.u.exl3.out_off_lds[p_tid] = pslot * kH;
                            }
                        } else {
                            task_w = ld.w_shared_down_proj;
                            task_exp = 0u;
                            task_nb = t_idx - routed_down_tasks;
                            row_cnt = m_p;
                            task_out = sc_bf16(kQwen4FlashNextVerifyOffMoeSharedOut);
                            bf_in = sc_bf16(kQwen4FlashNextVerifyOffMoeSharedGate);
                            bf_up = sc_bf16(kQwen4FlashNextVerifyOffMoeSharedUp);
                            bf_in_stride = args.weights[task_w].cols;
                            kc0 = 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                            const uint32_t sh_base = m_p * kTopK * (args.moe_inter >> 7u);
                            if (p_tid < m_p) {
                                s.u.exl3.q_base_lds[p_tid] = sh_base + p_tid * kc1;
                                s.u.exl3.out_off_lds[p_tid] = p_tid * kH;
                            }
                        }
                    }
                    lds_barrier();

                    const auto& tw = args.weights[task_w];
                    if (tw.format == kEncBf16) {
                        const uint32_t tn = tw.rows;
                        const uint32_t tk = tw.cols;
                        const bf16_t* wbase = static_cast<const bf16_t*>(tw.payload.bf16.data) +
                                              static_cast<uint64_t>(task_exp) * tn * tk;
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        for (uint32_t r_i = 0u; r_i < row_cnt; ++r_i) {
                            const bf16_t* xrow = nullptr;
                            const bf16_t* urow = nullptr;
                            if (is_scattered_bf) {
                                const uint32_t pm = args.verify_ctrl->unique_pair_m[u_idx_cur][r_i];
                                const uint32_t pk = args.verify_ctrl->unique_pair_k[u_idx_cur][r_i];
                                const uint32_t pslot = pm * kTopK + pk;
                                if (bf_up != nullptr) {
                                    xrow = bf_in + static_cast<size_t>(pslot) * args.moe_inter;
                                    urow = bf_up + static_cast<size_t>(pslot) * args.moe_inter;
                                } else {
                                    xrow = bf_in + static_cast<size_t>(pm) * kH;
                                }
                            } else {
                                xrow = bf_in + static_cast<size_t>(r_i) * bf_in_stride;
                                urow = (bf_up != nullptr) ? (bf_up + static_cast<size_t>(r_i) * bf_in_stride) : nullptr;
                            }
                            bf16_t* dst_row = task_out + s.u.exl3.out_off_lds[r_i];
                            for (uint32_t r = task_nb * 128u + warp;
                                 r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
                                const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
                                float acc = 0.0f;
                                for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                                    if (c + 8u <= tk) {
                                        const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const float gv = bf16_ptr(xrow + c + j);
                                            const float xval = (urow != nullptr)
                                                ? __bfloat162float(__float2bfloat16(
                                                      bf16_ptr(urow + c + j) * (gv / (1.0f + expf(-gv)))))
                                                : gv;
                                            acc += bf16_short(wv[j]) * xval;
                                        }
                                    } else {
                                        for (uint32_t j = 0u; c + j < tk; ++j) {
                                            const float gv = bf16_ptr(xrow + c + j);
                                            const float xval = (urow != nullptr)
                                                ? __bfloat162float(__float2bfloat16(
                                                      bf16_ptr(urow + c + j) * (gv / (1.0f + expf(-gv)))))
                                                : gv;
                                            acc += bf16_ptr(wrow + c + j) * xval;
                                        }
                                    }
                                }
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
                                if (lane == 0u) dst_row[r] = to_bf16(acc);
                            }
                        }
                        lds_barrier();
                    } else {
                        const uint32_t* tbase = nullptr;
                        uint32_t rate_x2 = 0u, local_nt = 0u, rows_eff = 0u, cols_eff = 0u;
                        resolve_exl3_expert_block(tw, task_exp, task_nb, tbase, rate_x2, local_nt,
                                                  rows_eff, cols_eff);
                        const bool nmajor = (tw.experts <= 1u) || tw.payload.exl3.cpu_nmajor;
                        const uint16_t* svh = resolve_exl3_svh(tw, task_exp);
                        if (row_cnt == 1u && rate_x2 == 8u) {
                            const uint32_t qb0 = s.u.exl3.q_base_lds[0];
                            float* pout = do_rot ? s.u.exl3.accum : part_out;
                            gemm_exl3_prequant_f32<false>(
                                nmajor, tbase, rate_x2, local_nt,
                                sc_qc() + static_cast<size_t>(qb0) * 32u,
                                sc_qs() + qb0,
                                rows_eff, cols_eff, kc0, kc1, pout, p_tid, 0u);
                            if (do_rot) {
                                rotate_out_128_bf16(
                                    pout, svh + task_nb * 128u,
                                    task_out + s.u.exl3.out_off_lds[0] + (task_nb << 7u), p_tid);
                            }
                        } else if (row_cnt == 2u && rate_x2 == 8u) {
                            float* pout = do_rot ? s.u.exl3.accum : part_out;
                            const uint32_t pstride = do_rot ? 128u : part_stride;
                            gemm_exl3_prequant_f32_dot2<false>(
                                nmajor, tbase, rate_x2, local_nt,
                                sc_qc(), sc_qs(), s.u.exl3.q_base_lds,
                                rows_eff, cols_eff, kc0, kc1, pout, pstride, p_tid);
                            if (do_rot) {
                                rotate_out_128_bf16_scatter(
                                    pout, 128u, svh + task_nb * 128u,
                                    task_out, task_nb << 7u, 2u, s, p_tid);
                            }
                        } else {
                            gemm_exl3_prequant_f32_mt1(
                                nmajor, tbase, rate_x2, local_nt, row_cnt, args.scratch,
                                rows_eff, cols_eff, kc0, kc1, do_rot,
                                svh + task_nb * 128u, task_out, task_nb,
                                part_out, part_stride, s, p_tid);
                        }
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, p_tid);

                const uint32_t post_ks = uniform_u32(s.cfg_ks);
                const uint32_t post_flags = uniform_u32(s.cfg_flags);
                const uint32_t post_mode = post_flags & 0xFFu;
                const uint32_t post_p1_blk = uniform_u32(s.cfg_p1_blk);
                const uint32_t post_p1_sp = uniform_u32(s.cfg_p1_sp);
                if (post_mode == kGemmLinear && post_ks > 1u) {
                    const uint32_t post_nb = uniform_u32(s.cfg_nb);
                    const uint32_t post_out_ms = uniform_u32(s.cfg_out_ms);
                    const uint32_t post_w = uniform_u32(s.cfg_w);
                    bf16_t* post_out = sc_bf16(uniform_u32(s.cfg_out_o));
                    if (cta < post_nb) {
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        const uint32_t stride_m = post_ks * post_nb * 128u;
                        for (uint32_t w = warp; w < m_p; w += 8u) {
                            float* acc = s.u.exl3.accum + w * 128u;
                            for (uint32_t i = lane; i < 128u; i += 32u) {
                                float sum = 0.0f;
                                for (uint32_t sp = 0u; sp < post_ks; ++sp) {
                                    sum += yprime_split[w * stride_m + (sp * post_nb + cta) * 128u + i];
                                }
                                acc[i] = sum;
                            }
                        }
                        if (p_tid < m_p) s.u.exl3.out_off_lds[p_tid] = p_tid * post_out_ms;
                        lds_barrier();
                        const uint16_t* svh =
                            static_cast<const uint16_t*>(args.weights[post_w].payload.exl3.svh);
                        rotate_out_128_bf16_scatter(
                            s.u.exl3.accum, 128u, svh + cta * 128u,
                            post_out, cta << 7u, m_p, s, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                } else if ((post_flags & 0x100u) != 0u) {
                    constexpr uint32_t qkv_nb = (kTpSize == 4u) ? 20u : 40u;
                    constexpr uint32_t z_nb = (kTpSize == 4u) ? 12u : 24u;
                    constexpr uint32_t splits = (kTpSize == 4u) ? 4u : 2u;
                    if (cta < qkv_nb + z_nb) {
                        const bool is_z = (cta >= qkv_nb);
                        const uint32_t nb = is_z ? (cta - qkv_nb) : cta;
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        constexpr uint32_t stride_m = 128u * 128u;
                        for (uint32_t w = warp; w < m_p; w += 8u) {
                            float* acc = s.u.exl3.accum + w * 128u;
                            for (uint32_t i = lane; i < 128u; i += 32u) {
                                float sum = 0.0f;
                                if (!is_z) {
#pragma unroll
                                    for (uint32_t sp = 0u; sp < splits; ++sp)
                                        sum += yprime_split[w * stride_m + (sp * qkv_nb + nb) * 128u + i];
                                } else {
                                    const uint32_t z_splits =
                                        (kTpSize == 4u && active_grid_size() < 128u) ? 2u : splits;
                                    for (uint32_t sp = 0u; sp < z_splits; ++sp)
                                        sum += yprime_split[w * stride_m + (80u + sp * z_nb + nb) * 128u + i];
                                }
                                acc[i] = sum;
                            }
                        }
                        const uint32_t out_stride = static_cast<uint32_t>(kQwen4FlashNextVerifyGdnTokStride / 2u);
                        if (p_tid < m_p) s.u.exl3.out_off_lds[p_tid] = p_tid * out_stride;
                        lds_barrier();
                        const uint32_t w_i = is_z ? ld.w_attn1 : ld.w_attn0;
                        const uint16_t* svh =
                            static_cast<const uint16_t*>(args.weights[w_i].payload.exl3.svh);
                        bf16_t* dst = sc_bf16(kQwen4FlashNextVerifyOffUnion +
                                              (is_z ? kQwen4FlashNextVerifyGdnOffZ
                                                    : kQwen4FlashNextVerifyGdnOffQkv));
                        rotate_out_128_bf16_scatter(
                            s.u.exl3.accum, 128u, svh + nb * 128u, dst, nb << 7u, m_p, s, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                } else if ((post_flags & 0x200u) != 0u) {
                    constexpr uint32_t q_nb = (kTpSize == 4u) ? 24u : 48u;
                    constexpr uint32_t q_sp = (kTpSize == 4u) ? 4u : 2u;
                    if (cta < q_nb + 9u) {
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        constexpr uint32_t stride_m = 128u * 128u;
                        for (uint32_t w = warp; w < m_p; w += 8u) {
                            float* acc = s.u.exl3.accum + w * 128u;
                            for (uint32_t i = lane; i < 128u; i += 32u) {
                                float sum = 0.0f;
                                if (cta < q_nb) {
#pragma unroll
                                    for (uint32_t sp = 0u; sp < q_sp; ++sp)
                                        sum += yprime_split[w * stride_m + (sp * q_nb + cta) * 128u + i];
                                } else {
                                    const uint32_t kb = cta - q_nb;
                                    sum = yprime_split[w * stride_m + (96u + kb) * 128u + i] +
                                          yprime_split[w * stride_m + (96u + 9u + kb) * 128u + i];
                                }
                                acc[i] = sum;
                            }
                        }
                        const uint32_t out_stride = static_cast<uint32_t>(kQwen4FlashNextVerifyQsaTokStride / 2u);
                        if (p_tid < m_p) s.u.exl3.out_off_lds[p_tid] = p_tid * out_stride;
                        lds_barrier();
                        uint32_t w_i = ld.w_attn0;
                        uint32_t nb = cta;
                        bf16_t* dst = sc_bf16(kQwen4FlashNextVerifyOffUnion + kQwen4FlashNextVerifyQsaTokOffQproj);
                        if (cta >= q_nb && cta < q_nb + 2u) {
                            w_i = ld.w_attn1;
                            nb = cta - q_nb;
                            dst = sc_bf16(kQwen4FlashNextVerifyOffUnion + kQwen4FlashNextVerifyQsaTokOffKRaw);
                        } else if (cta >= q_nb + 2u && cta < q_nb + 4u) {
                            w_i = ld.w_attn2;
                            nb = cta - (q_nb + 2u);
                            dst = sc_bf16(kQwen4FlashNextVerifyOffUnion + kQwen4FlashNextVerifyQsaTokOffVRaw);
                        } else if (cta >= q_nb + 4u) {
                            w_i = ld.w_attn4;
                            nb = cta - (q_nb + 4u);
                            dst = sc_bf16(kQwen4FlashNextVerifyOffUnion + kQwen4FlashNextVerifyQsaTokOffIdxQk);
                        }
                        const uint16_t* svh =
                            static_cast<const uint16_t*>(args.weights[w_i].payload.exl3.svh);
                        rotate_out_128_bf16_scatter(
                            s.u.exl3.accum, 128u, svh + nb * 128u, dst, nb << 7u, m_p, s, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                } else if (post_mode == kGemmMoeP1 && post_p1_sp > 1u) {
                    if (cta < 2u * post_p1_blk) {
                        const bool is_up = (cta >= post_p1_blk);
                        const uint32_t blk_g = is_up ? (cta - post_p1_blk) : cta;
                        uint32_t lo = 0u, hi = args.verify_ctrl->unique_count;
                        while (lo + 1u < hi) {
                            const uint32_t mid = (lo + hi) >> 1u;
                            if (args.verify_ctrl->unique_block_off[mid] <= blk_g) lo = mid;
                            else hi = mid;
                        }
                        const uint32_t exp_id = static_cast<uint32_t>(args.verify_ctrl->unique_expert_id[lo]);
                        const uint32_t nb = blk_g - args.verify_ctrl->unique_block_off[lo];
                        const uint32_t rcnt = args.verify_ctrl->unique_pair_count[lo];
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        constexpr uint32_t stride_m = 128u * 128u;
                        const uint32_t half_base = is_up ? (post_p1_blk * post_p1_sp) : 0u;
                        for (uint32_t w = warp; w < rcnt; w += 8u) {
                            float* acc = s.u.exl3.accum + w * 128u;
                            for (uint32_t i = lane; i < 128u; i += 32u) {
                                float sum = 0.0f;
                                for (uint32_t sp = 0u; sp < post_p1_sp; ++sp) {
                                    sum += yprime_split[w * stride_m + (half_base + sp * post_p1_blk + blk_g) * 128u + i];
                                }
                                acc[i] = sum;
                            }
                        }
                        if (p_tid < rcnt) {
                            const uint32_t pm = args.verify_ctrl->unique_pair_m[lo][p_tid];
                            const uint32_t pk = args.verify_ctrl->unique_pair_k[lo][p_tid];
                            s.u.exl3.out_off_lds[p_tid] = (pm * kTopK + pk) * args.moe_inter;
                        }
                        lds_barrier();
                        const auto& rw = args.weights[is_up ? ld.w_up_experts : ld.w_gate_experts];
                        const uint16_t* svh = resolve_exl3_svh(rw, exp_id);
                        bf16_t* dst = sc_bf16(is_up ? kQwen4FlashNextVerifyOffMoeRoutedUp
                                                    : kQwen4FlashNextVerifyOffMoeRoutedGate);
                        rotate_out_128_bf16_scatter(
                            s.u.exl3.accum, 128u, svh + nb * 128u, dst, nb << 7u, rcnt, s, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                }
            }

            if (pc == 0u) pc = 2u;
            else if (pc == 5u) pc = 9u;
            else ++pc;
        }
    }
}

}
