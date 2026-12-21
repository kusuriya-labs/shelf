#pragma once

#if defined(SHELF_GPU_MCU_HSACO)

namespace shelf::kernel {

__device__ __forceinline__ int32x2_t mcu_decode_exl3_tile_a_rate8_with_w0(
    uint32_t w1, uint32_t w0, uint32_t bias_c) {
    int32x2_t a;
    a[1] = pack4_exl3_b3_signed(
        __builtin_amdgcn_ubfe(w1, 12u, 16u),
        __builtin_amdgcn_ubfe(w1, 8u, 16u),
        __builtin_amdgcn_ubfe(w1, 4u, 16u),
        w1 & 0xFFFFu, bias_c);
    const uint32_t u_hi = __builtin_amdgcn_alignbit(w0, w1, 20u);
    a[0] = pack4_exl3_b3_signed(
        __builtin_amdgcn_ubfe(u_hi, 8u, 16u),
        __builtin_amdgcn_ubfe(u_hi, 4u, 16u),
        u_hi & 0xFFFFu,
        w1 >> 16u, bias_c);
    return a;
}

template <uint32_t kM, bool kIncludeFallback = false, bool kTemporal = false>
__device__ __forceinline__ void gemm_exl3_prequant_f32_dotM(
    bool nmajor,
    const uint32_t* trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    const uint32_t* __restrict__ q_codes_all,
    const float* __restrict__ q_scales_all,
    const uint32_t* q_base_rows,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    float* partial_out_m,
    uint32_t partial_m_stride,
    uint32_t tid,
    uint32_t* qc_lds = nullptr) {
    static_assert(kM >= 1u && kM <= 5u);
    constexpr uint32_t kAccumWords = sizeof(Qwen4VerifySharedMem::u.exl3.accum) / sizeof(uint32_t);
    constexpr uint32_t kTileChunks = (kM <= 4u) ? 16u : 12u;
    constexpr uint32_t kScaleOffset = (kM <= 3u) ? (3u * 16u * 32u) : (kM * kTileChunks * 32u);
    constexpr bool kCacheScales = (kM <= 3u) || (kM == 5u);
    static_assert(kM * kTileChunks * 32u <= kAccumWords);
    static_assert(!kCacheScales || (kScaleOffset + kM * kTileChunks <= kAccumWords));
    const bool nm_u = uniform_bool(nmajor);
    const uint32_t rate_u = uniform_u32(rate_x2);
    const uint32_t kc0_u = uniform_u32(kc0);
    const uint32_t kc1_u = uniform_u32(kc1);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t k_tiles_total = k >> 4u;
    const uint32_t n_tiles_total = n >> 4u;
    const uint32_t local_nt = local_nt_base + warp;
    const uint32_t kWords = 4u * rate_u;
    const uint32_t kt_stride = nm_u ? kWords : (n_tiles_total * kWords);
    const uint64_t base_tile = nm_u
        ? (static_cast<uint64_t>(local_nt) * k_tiles_total + static_cast<uint64_t>(kc0_u) * 8u)
        : (static_cast<uint64_t>(kc0_u) * 8u * n_tiles_total + local_nt);
    ConstGlobalPtr<uint32_t> qc_g = as_global(q_codes_all);
    ConstGlobalPtr<float> qs_g = as_global(q_scales_all);
    uint32_t qb[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) qb[m] = uniform_u32(q_base_rows[m]);

    float acc[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) acc[m] = 0.0f;

    if (kc0_u < kc1_u) {
        ConstGlobalPtr<uint32_t> wp = as_global(trellis_base) + base_tile * kWords;
        if (rate_u == 8u) {
            uint32_t bias_c = 0x80C0u;
            asm("" : "+v"(bias_c));
            const uint32_t prev_lane = (lane + 31u) & 31u;
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            auto step_tile = [&](uint32_t w1, const uint32_t (&qw)[kM],
                                 int32_t (&acci)[kM], uint32_t sl0) {
                const uint32_t w0 = __shfl(w1, prev_lane);
                const int32x2_t a = mcu_decode_exl3_tile_a_rate8_with_w0(w1, w0, bias_c);
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    const uint32_t b0 = __shfl(qw[m], sl0);
                    const uint32_t b1 = __shfl(qw[m], sl0 + 1u);
                    acci[m] = signed_dot4(a[0], static_cast<int32_t>(b0), acci[m]);
                    acci[m] = signed_dot4(a[1], static_cast<int32_t>(b1), acci[m]);
                }
            };
            auto ld_w = [&](ConstGlobalPtr<uint32_t> p) -> uint32_t {
                if constexpr (kTemporal) return *p;
                else return load_nt_u32(p);
            };
            if constexpr (kM == 1u) {
                uint32_t cur[8]{};
                uint32_t nxt[8]{};
                auto load8 = [&](uint32_t dst[8]) {
                    if (nm_u) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
                            dst[s_i] = ld_w(wp_fast + s_i * 32u);
                        }
                        wp_fast += 256u;
                    } else {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
                            dst[s_i] = ld_w(wp_fast);
                            wp_fast += kt_stride;
                        }
                    }
                };
                load8(cur);
                for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                    uint32_t qw[kM];
                    int32_t acci[kM];
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) {
                        qw[m] = qc_g[static_cast<size_t>(qb[m] + kc) * 32u + lane];
                        acci[m] = 0;
                    }
                    step_tile(cur[0], qw, acci, lane_high * 2u);
                    __builtin_amdgcn_sched_barrier(0);
                    if (kc + 1u < kc1_u) {
                        load8(nxt);
                    }
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (uint32_t ks = 1u; ks < 8u; ++ks) {
                        step_tile(cur[ks], qw, acci, ks * 4u + lane_high * 2u);
                    }
                    if (kc + 1u < kc1_u) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 8u; ++s_i) cur[s_i] = nxt[s_i];
                    }
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) {
                        acci[m] += __shfl_xor(acci[m], 16u);
                        acc[m] += static_cast<float>(acci[m]) * qs_g[qb[m] + kc];
                    }
                }
            } else {
                uint32_t cur[4]{};
                uint32_t nxt[4]{};
                auto load4 = [&](uint32_t dst[4]) {
                    if (nm_u) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                            dst[s_i] = ld_w(wp_fast + s_i * 32u);
                        }
                        wp_fast += 128u;
                    } else {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                            dst[s_i] = ld_w(wp_fast);
                            wp_fast += kt_stride;
                        }
                    }
                };
                const uint32_t nkc = kc1_u - kc0_u;
                const bool use_qc_lds = uniform_bool(qc_lds != nullptr);
                load4(cur);
                if (use_qc_lds) {
                    float* qs_lds = kCacheScales ? reinterpret_cast<float*>(qc_lds + kScaleOffset) : nullptr;
                    for (uint32_t kc_base = 0u; kc_base < nkc; kc_base += kTileChunks) {
                        const uint32_t blk_nkc = (nkc - kc_base < kTileChunks) ? (nkc - kc_base) : kTileChunks;
                        const uint32_t total_chunks = blk_nkc * kM;
                        for (uint32_t ci = warp; ci < total_chunks; ci += 8u) {
                            const uint32_t dkc = ci / kM;
                            const uint32_t m = ci - dkc * kM;
                            const uint32_t q_idx = qb[m] + kc0_u + kc_base + dkc;
                            qc_lds[ci * 32u + lane] = qc_g[static_cast<size_t>(q_idx) * 32u + lane];
                            if constexpr (kCacheScales) {
                                if (lane == 0u) qs_lds[ci] = qs_g[q_idx];
                            }
                        }
                        lds_barrier();
                        for (uint32_t dkc = 0u; dkc < blk_nkc; ++dkc) {
                            const uint32_t kc_global = kc_base + dkc;
                            const uint32_t* qc_base = qc_lds + dkc * (kM * 32u);
                            int32_t acci[kM];
#pragma unroll
                            for (uint32_t m = 0u; m < kM; ++m) acci[m] = 0;
                            auto step_lds = [&](uint32_t w1, uint32_t sl0) {
                                const uint32_t w0 = __shfl(w1, prev_lane);
                                const int32x2_t a = mcu_decode_exl3_tile_a_rate8_with_w0(w1, w0, bias_c);
#pragma unroll
                                for (uint32_t m = 0u; m < kM; ++m) {
                                    const uint2 bp = *reinterpret_cast<const uint2*>(qc_base + m * 32u + sl0);
                                    acci[m] = signed_dot4(a[0], static_cast<int32_t>(bp.x), acci[m]);
                                    acci[m] = signed_dot4(a[1], static_cast<int32_t>(bp.y), acci[m]);
                                }
                            };
#pragma clang loop unroll(disable)
                            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                                const uint32_t kh_lane = kh * 16u + lane_high * 2u;
                                step_lds(cur[0], kh_lane);
                                __builtin_amdgcn_sched_barrier(0);
                                if (kh == 0u || kc_global + 1u < nkc) {
                                    load4(nxt);
                                }
                                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                                for (uint32_t ks = 1u; ks < 4u; ++ks) {
                                    step_lds(cur[ks], kh_lane + ks * 4u);
                                }
                                if (kh == 0u || kc_global + 1u < nkc) {
#pragma unroll
                                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) cur[s_i] = nxt[s_i];
                                }
                            }
#pragma unroll
                            for (uint32_t m = 0u; m < kM; ++m) {
                                acci[m] += __shfl_xor(acci[m], 16u);
                                const float sc_m = kCacheScales
                                    ? qs_lds[dkc * kM + m]
                                    : qs_g[qb[m] + kc0_u + kc_global];
                                acc[m] += static_cast<float>(acci[m]) * sc_m;
                            }
                        }
                        lds_barrier();
                    }
                } else {
                    for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                        uint32_t qw[kM];
                        int32_t acci[kM];
#pragma unroll
                        for (uint32_t m = 0u; m < kM; ++m) {
                            qw[m] = qc_g[static_cast<size_t>(qb[m] + kc) * 32u + lane];
                            acci[m] = 0;
                        }
#pragma clang loop unroll(disable)
                        for (uint32_t kh = 0u; kh < 2u; ++kh) {
                            const uint32_t kh_lane = kh * 16u + lane_high * 2u;
                            step_tile(cur[0], qw, acci, kh_lane);
                            __builtin_amdgcn_sched_barrier(0);
                            if (kh == 0u || kc + 1u < kc1_u) {
                                load4(nxt);
                            }
                            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                            for (uint32_t ks = 1u; ks < 4u; ++ks) {
                                step_tile(cur[ks], qw, acci, kh_lane + ks * 4u);
                            }
                            if (kh == 0u || kc + 1u < kc1_u) {
#pragma unroll
                                for (uint32_t s_i = 0u; s_i < 4u; ++s_i) cur[s_i] = nxt[s_i];
                            }
                        }
#pragma unroll
                        for (uint32_t m = 0u; m < kM; ++m) {
                            acci[m] += __shfl_xor(acci[m], 16u);
                            acc[m] += static_cast<float>(acci[m]) * qs_g[qb[m] + kc];
                        }
                    }
                }
            }
        } else {
            uint32_t step_v = kt_stride;
            asm("" : "+v"(step_v));
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                uint32_t qw[kM];
                int32_t acci[kM];
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    qw[m] = qc_g[static_cast<size_t>(qb[m] + kc) * 32u + lane];
                    acci[m] = 0;
                }
                uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    int32x2_t a;
                    if (rate_u == 10u) {
                        if ((ks & 3u) == 0u) {
                            uint32_t cur[5];
                            load4_rate10(wp_fast, step_v, lane, !kTemporal, cur);
                            wp_fast += static_cast<uint64_t>(step_v) * 4u;
                            w0 = cur[0]; w1 = cur[1]; w2 = cur[2]; w3 = cur[3]; w4 = cur[4];
                        }
                        a = decode_exl3_tile_a_rate10_step<false>(w0, w1, lane, (ks & 3u) << 3u);
                        w0 = w1; w1 = w2; w2 = w3; w3 = w4;
                    } else if (rate_u == 12u || !kIncludeFallback) {
                        if ((ks & 1u) == 0u) {
                            uint32_t cur[3];
                            load2_rate12(wp_fast, step_v, lane_high, nm_u, !kTemporal, cur);
                            wp_fast += static_cast<uint64_t>(step_v) * 2u;
                            w0 = cur[0]; w1 = cur[1]; w2 = cur[2];
                        }
                        a = decode_exl3_tile_a_rate12_step<false>(w0, w1, lane, (ks & 1u) << 4u);
                        w0 = w1; w1 = w2;
                    } else if constexpr (kIncludeFallback) {
                        uint32_t rate_v = rate_u;
                        asm("" : "+v"(rate_v));
                        a = decode_exl3_tile_a(wp, rate_v, lane);
                        wp += step_v;
                    }
                    const uint32_t sl0 = ks * 4u + lane_high * 2u;
                    const uint32_t sl1 = sl0 + 1u;
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) {
                        const uint32_t b0 = __shfl(qw[m], sl0);
                        const uint32_t b1 = __shfl(qw[m], sl1);
                        acci[m] = signed_dot4(a[0], static_cast<int32_t>(b0), acci[m]);
                        acci[m] = signed_dot4(a[1], static_cast<int32_t>(b1), acci[m]);
                    }
                }
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    acci[m] += __shfl_xor(acci[m], 16u);
                    acc[m] += static_cast<float>(acci[m]) * qs_g[qb[m] + kc];
                }
            }
        }
    }

    if (lane_high == 0u) {
        const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            partial_out_m[static_cast<size_t>(m) * partial_m_stride + warp * 16u + lane16] =
                acc[m] * grid_step;
        }
    }
    lds_barrier();
}

}

#endif
