#pragma once

#include <shelf/kernels/fused/detail/sr_kv_tables.h>
#include <shelf/kernels/kv_types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace shelf::kernel::detail::sr_kv {

inline constexpr uint32_t kSaltKQ = 11u;
inline constexpr uint32_t kSaltVO = 29u;
inline constexpr uint32_t kPageTokens = 16u;
inline constexpr float kInvSqrt256 = 0.0625f;
inline constexpr float kInvSqrt128 = 0.08838834764831844f;

inline float host_sign_of(uint32_t index, uint32_t salt) noexcept {
    uint32_t x = index * 2654435761u + salt * 40503u + 12345u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (x & 1u) != 0u ? -1.0f : 1.0f;
}

inline uint32_t sr_kv_lo32_offset(uint32_t d32_idx, uint32_t sub, uint32_t tok) noexcept {
    return ((d32_idx * 2u + sub) * 16u + tok) * 4u;
}

inline uint32_t sr_kv_hi16_offset(uint32_t d32_count, uint32_t d32_idx, uint32_t sub, uint32_t tok) noexcept {
    return d32_count * 128u + ((d32_idx * 2u + sub) * 16u + tok) * 2u;
}

inline uint32_t sr_kv_u2_offset(uint32_t d32_idx, uint32_t sub, uint32_t tok) noexcept {
    return ((d32_idx * 2u + sub) * 16u + tok) * 8u;
}

inline uint32_t sr_kv_seed_hi2_offset(uint32_t bits, uint32_t d32_count, uint32_t d32_idx, uint32_t sub) noexcept {
    const uint32_t base = bits == 3u ? (d32_count * 192u) : (d32_count * 256u);
    return base + (d32_idx * 2u + sub) * 4u;
}

inline uint32_t sr_kv_svec_offset(uint32_t bits, uint32_t d32_count, uint32_t tok) noexcept {
    const uint32_t base = bits == 3u ? (d32_count * 200u) : (d32_count * 264u);
    return base + tok * 2u;
}

inline uint32_t half_seed_a(uint32_t snA, uint32_t snB, uint32_t hi2, SrKVSeedMode mode) noexcept {
    if (mode == SrKVSeedMode::Indep5) return snA | ((hi2 & 1u) << 4u);
    return snA | ((snB & 3u) << 4u);
}

inline uint32_t half_seed_b(uint32_t snB, uint32_t hi2, SrKVSeedMode mode) noexcept {
    if (mode == SrKVSeedMode::Indep5) return snB | ((hi2 >> 1u) << 4u);
    return snB | (hi2 << 4u);
}

inline uint16_t host_f32_to_f16_bits(float v) noexcept {
    const _Float16 h = static_cast<_Float16>(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float host_f16_bits_to_f32(uint16_t bits) noexcept {
    _Float16 h{};
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

inline void host_wht_inplace(float* x, uint32_t n) noexcept {
    for (uint32_t stride = 1u; stride < n; stride <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (stride << 1u)) {
            for (uint32_t j = 0u; j < stride; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + stride];
                x[i + j] = a + b;
                x[i + j + stride] = a - b;
            }
        }
    }
    const float inv = (n == 128u) ? kInvSqrt128 : kInvSqrt256;
    for (uint32_t i = 0u; i < n; ++i) x[i] *= inv;
}

inline void host_compute_online_stats(
    const float* k_rows,
    const float* v_rows,
    uint32_t n_stat,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float* mu_k_out,
    float* u_k_out,
    float* mu_v_out,
    float* u_v_out) noexcept {
    if (n_stat == 0u) {
        for (uint32_t d = 0u; d < head_dim; ++d) {
            mu_k_out[d] = 0.0f;
            u_k_out[d] = host_sign_of(d, kSaltKQ);
            mu_v_out[d] = 0.0f;
            u_v_out[d] = host_sign_of(d, kSaltVO);
        }
        return;
    }

    double mu_k[256]{};
    double var_k[256]{};
    double mu_v[256]{};
    double var_v[256]{};
    for (uint32_t d = 0u; d < head_dim; ++d) {
        double sk = 0.0, sk2 = 0.0, sv = 0.0, sv2 = 0.0;
        for (uint32_t r = 0u; r < n_stat; ++r) {
            const double kv = static_cast<double>(k_rows[static_cast<size_t>(r) * head_dim + d]);
            const double vv = static_cast<double>(v_rows[static_cast<size_t>(r) * head_dim + d]);
            sk += kv;
            sk2 += kv * kv;
            sv += vv;
            sv2 += vv * vv;
        }
        const double inv_n = 1.0 / static_cast<double>(n_stat);
        mu_k[d] = sk * inv_n;
        var_k[d] = std::max(0.0, sk2 * inv_n - mu_k[d] * mu_k[d]);
        mu_v[d] = sv * inv_n;
        var_v[d] = std::max(0.0, sv2 * inv_n - mu_v[d] * mu_v[d]);
    }

    float sig_k[256]{};
    float sig_v[256]{};
    const uint32_t rot = std::min(rotary_dim, head_dim) & ~1u;
    const uint32_t rot_half = rot >> 1u;
    for (uint32_t d = 0u; d < head_dim; ++d) {
        if (d < rot) {
            const uint32_t partner = (d < rot_half) ? (d + rot_half) : (d - rot_half);
            sig_k[d] = static_cast<float>(std::sqrt(0.5 * (var_k[d] + var_k[partner])));
        } else {
            sig_k[d] = static_cast<float>(std::sqrt(var_k[d]));
        }
        sig_v[d] = static_cast<float>(std::sqrt(var_v[d]));
    }

    auto median_of = [&](const float* arr) -> float {
        float tmp[256];
        for (uint32_t d = 0u; d < head_dim; ++d) tmp[d] = arr[d];
        std::sort(tmp, tmp + head_dim);
        return 0.5f * (tmp[head_dim / 2u - 1u] + tmp[head_dim / 2u]);
    };

    const float med_k = std::max(median_of(sig_k), 1e-4f);
    const float floor_k = std::max(0.05f * med_k, 1e-4f);
    const float med_v = std::max(median_of(sig_v), 1e-4f);
    const float floor_v = std::max(0.05f * med_v, 1e-4f);

    const float w_d = std::min(1.0f, static_cast<float>(n_stat) / 64.0f);
    const float w_mu = std::min(1.0f, static_cast<float>(n_stat) / 16.0f);

    for (uint32_t d = 0u; d < head_dim; ++d) {
        const float dk_raw = std::sqrt(std::max(sig_k[d], floor_k) / med_k);
        const float dk = std::clamp(1.0f + w_d * (dk_raw - 1.0f), 1e-4f, 65504.0f);
        mu_k_out[d] = w_mu * static_cast<float>(mu_k[d]);
        u_k_out[d] = host_sign_of(d, kSaltKQ) / dk;

        const float dv_raw = std::sqrt(std::max(sig_v[d], floor_v) / med_v);
        const float dv = std::clamp(1.0f + w_d * (dv_raw - 1.0f), 1e-4f, 65504.0f);
        mu_v_out[d] = w_mu * static_cast<float>(mu_v[d]);
        u_v_out[d] = host_sign_of(d, kSaltVO) / dv;
    }
}

struct SrKvTablePtrs {
    uint32_t k_base;
    uint32_t s_count;
    uint32_t lut_g;
    float c_mult;
    float max_rec;
    float inv_step;
    const float* tb_f32;
    const float* td_f32;
    const uint8_t* lut_j1;
    const uint8_t* nbr2;
    const uint16_t* k_tp_u16;
    const uint32_t* k_td_u32;
    const uint32_t* v_tp_h2;
    const uint32_t* v_td_h8;
};

inline SrKvTablePtrs get_table_ptrs(bool is_v, uint32_t bits, SrKVSeedMode mode) noexcept {
    if (!is_v) {
        if (bits == 3u && mode == SrKVSeedMode::Indep5) {
            return {kMeta_k3_indep5.k_base, kMeta_k3_indep5.s_count, kMeta_k3_indep5.lut_g,
                    kMeta_k3_indep5.c_base, static_cast<float>(kMeta_k3_indep5.max_rec_int),
                    kMeta_k3_indep5.inv_step, kTbF32_k3_indep5, kTdF32_k3_indep5,
                    kLutJ1_k3_indep5, kNbr2_k3_indep5, kTpU16_k3_indep5, kTdU32_k3_indep5,
                    nullptr, nullptr};
        }
        if (bits == 3u && mode == SrKVSeedMode::Ov424) {
            return {kMeta_k3_ov424.k_base, kMeta_k3_ov424.s_count, kMeta_k3_ov424.lut_g,
                    kMeta_k3_ov424.c_base, static_cast<float>(kMeta_k3_ov424.max_rec_int),
                    kMeta_k3_ov424.inv_step, kTbF32_k3_ov424, kTdF32_k3_ov424,
                    kLutJ1_k3_ov424, kNbr2_k3_ov424, kTpU16_k3_ov424, kTdU32_k3_ov424,
                    nullptr, nullptr};
        }
        if (bits == 4u && mode == SrKVSeedMode::Indep5) {
            return {kMeta_k4_indep5.k_base, kMeta_k4_indep5.s_count, kMeta_k4_indep5.lut_g,
                    kMeta_k4_indep5.c_base, static_cast<float>(kMeta_k4_indep5.max_rec_int),
                    kMeta_k4_indep5.inv_step, kTbF32_k4_indep5, kTdF32_k4_indep5,
                    kLutJ1_k4_indep5, kNbr2_k4_indep5, kTpU16_k4_indep5, kTdU32_k4_indep5,
                    nullptr, nullptr};
        }
        return {kMeta_k4_ov424.k_base, kMeta_k4_ov424.s_count, kMeta_k4_ov424.lut_g,
                kMeta_k4_ov424.c_base, static_cast<float>(kMeta_k4_ov424.max_rec_int),
                kMeta_k4_ov424.inv_step, kTbF32_k4_ov424, kTdF32_k4_ov424,
                kLutJ1_k4_ov424, kNbr2_k4_ov424, kTpU16_k4_ov424, kTdU32_k4_ov424,
                nullptr, nullptr};
    }
    if (bits == 3u && mode == SrKVSeedMode::Indep5) {
        return {kMeta_v3_indep5.k_base, kMeta_v3_indep5.s_count, kMeta_v3_indep5.lut_g,
                1.0f, kMeta_v3_indep5.max_rec, kMeta_v3_indep5.inv_step,
                kTbF32_v3_indep5, kTdF32_v3_indep5, kLutJ1_v3_indep5, kNbr2_v3_indep5,
                nullptr, nullptr, kTpH2_v3_indep5, kTdH8_v3_indep5};
    }
    if (bits == 3u && mode == SrKVSeedMode::Ov424) {
        return {kMeta_v3_ov424.k_base, kMeta_v3_ov424.s_count, kMeta_v3_ov424.lut_g,
                1.0f, kMeta_v3_ov424.max_rec, kMeta_v3_ov424.inv_step,
                kTbF32_v3_ov424, kTdF32_v3_ov424, kLutJ1_v3_ov424, kNbr2_v3_ov424,
                nullptr, nullptr, kTpH2_v3_ov424, kTdH8_v3_ov424};
    }
    if (bits == 4u && mode == SrKVSeedMode::Indep5) {
        return {kMeta_v4_indep5.k_base, kMeta_v4_indep5.s_count, kMeta_v4_indep5.lut_g,
                1.0f, kMeta_v4_indep5.max_rec, kMeta_v4_indep5.inv_step,
                kTbF32_v4_indep5, kTdF32_v4_indep5, kLutJ1_v4_indep5, kNbr2_v4_indep5,
                nullptr, nullptr, kTpH2_v4_indep5, kTdH8_v4_indep5};
    }
    return {kMeta_v4_ov424.k_base, kMeta_v4_ov424.s_count, kMeta_v4_ov424.lut_g,
            1.0f, kMeta_v4_ov424.max_rec, kMeta_v4_ov424.inv_step,
            kTbF32_v4_ov424, kTdF32_v4_ov424, kLutJ1_v4_ov424, kNbr2_v4_ov424,
            nullptr, nullptr, kTpH2_v4_ov424, kTdH8_v4_ov424};
}

inline void host_encode_rotated_vec_to_page(
    const float* y_rot,
    uint32_t head_dim,
    uint32_t tok_in_page,
    bool is_v,
    uint32_t bits,
    SrKVSeedMode mode,
    uint8_t* plane_page) noexcept {
    const uint32_t d32_count = head_dim >> 5u;
    const SrKvTablePtrs t = get_table_ptrs(is_v, bits, mode);

    double sq = 0.0;
    float amax = 0.0f;
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const float v = std::isfinite(y_rot[d]) ? y_rot[d] : 0.0f;
        sq += static_cast<double>(v) * static_cast<double>(v);
        amax = std::max(amax, std::fabs(v));
    }

    if (amax == 0.0f) {
        const uint16_t zero_h = 0u;
        std::memcpy(plane_page + sr_kv_svec_offset(bits, d32_count, tok_in_page), &zero_h, 2u);
        for (uint32_t d32 = 0u; d32 < d32_count; ++d32) {
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                if (bits == 3u) {
                    const uint32_t lo = 0u;
                    const uint16_t hi = 0u;
                    std::memcpy(plane_page + sr_kv_lo32_offset(d32, sub, tok_in_page), &lo, 4u);
                    std::memcpy(plane_page + sr_kv_hi16_offset(d32_count, d32, sub, tok_in_page), &hi, 2u);
                } else {
                    const uint32_t w[2] = {0u, 0u};
                    std::memcpy(plane_page + sr_kv_u2_offset(d32, sub, tok_in_page), w, 8u);
                }
                uint32_t hi2_word = 0u;
                uint8_t* hi2_ptr = plane_page + sr_kv_seed_hi2_offset(bits, d32_count, d32, sub);
                std::memcpy(&hi2_word, hi2_ptr, 4u);
                hi2_word &= ~(3u << (2u * tok_in_page));
                std::memcpy(hi2_ptr, &hi2_word, 4u);
            }
        }
        return;
    }

    const float rms = static_cast<float>(std::sqrt(sq / static_cast<double>(head_dim)));
    const float s_raw = std::clamp(std::max(rms * t.c_mult, amax / t.max_rec), 1e-7f, 65504.0f);
    const uint16_t s_f16 = host_f32_to_f16_bits(s_raw);
    const float s_vec = host_f16_bits_to_f32(s_f16);
    const float inv_s = 1.0f / s_vec;
    std::memcpy(plane_page + sr_kv_svec_offset(bits, d32_count, tok_in_page), &s_f16, 2u);

    auto lut_err8 = [&](const float y8[8], uint32_t s) -> float {
        const float* td = t.td_f32 + s * 8u;
        float err = 0.0f;
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float ax = std::fabs(y8[2u * p] - td[2u * p]);
            const float ay = std::fabs(y8[2u * p + 1u] - td[2u * p + 1u]);
            const int gx = std::clamp(static_cast<int>(ax * t.inv_step), 0, static_cast<int>(t.lut_g) - 1);
            const int gy = std::clamp(static_cast<int>(ay * t.inv_step), 0, static_cast<int>(t.lut_g) - 1);
            const uint32_t j = t.lut_j1[static_cast<uint32_t>(gy) * t.lut_g + static_cast<uint32_t>(gx)];
            const float dx = ax - t.tb_f32[j * 2u];
            const float dy = ay - t.tb_f32[j * 2u + 1u];
            err += dx * dx + dy * dy;
        }
        return err;
    };

    auto encode_half4 = [&](const float y8[8], uint32_t s, uint32_t out_c[4]) {
        const float* td = t.td_f32 + s * 8u;
        const uint32_t sgn_shift = (bits == 3u) ? 3u : 5u;
        for (uint32_t p = 0u; p < 4u; ++p) {
            const float rx = y8[2u * p] - td[2u * p];
            const float ry = y8[2u * p + 1u] - td[2u * p + 1u];
            const float ax = std::fabs(rx);
            const float ay = std::fabs(ry);
            uint32_t best_j = 0u;
            if (bits == 3u) {
                float best_d2 = 1e30f;
                for (uint32_t j = 0u; j < t.k_base; ++j) {
                    const float dx = ax - t.tb_f32[j * 2u];
                    const float dy = ay - t.tb_f32[j * 2u + 1u];
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_j = j;
                    }
                }
            } else {
                const int gx = std::clamp(static_cast<int>(ax * t.inv_step), 0, static_cast<int>(t.lut_g) - 1);
                const int gy = std::clamp(static_cast<int>(ay * t.inv_step), 0, static_cast<int>(t.lut_g) - 1);
                const uint32_t j0 = t.lut_j1[static_cast<uint32_t>(gy) * t.lut_g + static_cast<uint32_t>(gx)];
                const uint32_t cands[3] = {j0, t.nbr2[j0 * 2u], t.nbr2[j0 * 2u + 1u]};
                float best_d2 = 1e30f;
                for (uint32_t ci = 0u; ci < 3u; ++ci) {
                    const uint32_t j = cands[ci];
                    const float dx = ax - t.tb_f32[j * 2u];
                    const float dy = ay - t.tb_f32[j * 2u + 1u];
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_j = j;
                    }
                }
            }
            const uint32_t sgn0 = (rx < 0.0f) ? 1u : 0u;
            const uint32_t sgn1 = (ry < 0.0f) ? 1u : 0u;
            out_c[p] = best_j | (sgn0 << sgn_shift) | (sgn1 << (sgn_shift + 1u));
        }
    };

    for (uint32_t d32 = 0u; d32 < d32_count; ++d32) {
        const float* slice = y_rot + d32 * 32u;
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            float yA[8], yB[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                yA[i] = slice[sub * 8u + i] * inv_s;
                yB[i] = slice[16u + sub * 8u + i] * inv_s;
            }
            uint32_t sA = 0u, sB = 0u, snA = 0u, snB = 0u, hi2 = 0u;
            if (mode == SrKVSeedMode::Indep5) {
                float bestA = 1e30f, bestB = 1e30f;
                for (uint32_t s = 0u; s < 32u; ++s) {
                    const float eA = lut_err8(yA, s);
                    if (eA < bestA) { bestA = eA; sA = s; }
                    const float eB = lut_err8(yB, s);
                    if (eB < bestB) { bestB = eB; sB = s; }
                }
                snA = sA & 15u;
                snB = sB & 15u;
                hi2 = ((sA >> 4u) & 1u) | (((sB >> 4u) & 1u) << 1u);
            } else {
                float errA[64], errB[64];
                for (uint32_t s = 0u; s < 64u; ++s) {
                    errA[s] = lut_err8(yA, s);
                    errB[s] = lut_err8(yB, s);
                }
                float best_tot = 1e30f;
                for (uint32_t g2 = 0u; g2 < 4u; ++g2) {
                    float mA = 1e30f, mB = 1e30f;
                    uint32_t aA = 0u, aB = 0u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t idxA = g2 * 16u + k;
                        if (errA[idxA] < mA) { mA = errA[idxA]; aA = idxA; }
                        const uint32_t idxB = g2 + k * 4u;
                        if (errB[idxB] < mB) { mB = errB[idxB]; aB = idxB; }
                    }
                    if (mA + mB < best_tot) {
                        best_tot = mA + mB;
                        sA = aA;
                        sB = aB;
                    }
                }
                snA = sA & 15u;
                snB = sB & 15u;
                hi2 = (sB >> 4u) & 3u;
            }

            uint32_t cA[4], cB[4];
            encode_half4(yA, sA, cA);
            encode_half4(yB, sB, cB);

            if (bits == 3u) {
                const uint32_t segA = cA[0] | (cA[1] << 5u) | (cA[2] << 10u) | (cA[3] << 15u) | (snA << 20u);
                const uint32_t segB = cB[0] | (cB[1] << 5u) | (cB[2] << 10u) | (cB[3] << 15u) | (snB << 20u);
                const uint32_t lo32 = segA | ((segB & 0xFFu) << 24u);
                const uint16_t hi16 = static_cast<uint16_t>(segB >> 8u);
                std::memcpy(plane_page + sr_kv_lo32_offset(d32, sub, tok_in_page), &lo32, 4u);
                std::memcpy(plane_page + sr_kv_hi16_offset(d32_count, d32, sub, tok_in_page), &hi16, 2u);
            } else {
                const uint32_t wA = cA[0] | (cA[1] << 7u) | (cA[2] << 14u) | (cA[3] << 21u) | (snA << 28u);
                const uint32_t wB = cB[0] | (cB[1] << 7u) | (cB[2] << 14u) | (cB[3] << 21u) | (snB << 28u);
                const uint32_t w[2] = {wA, wB};
                std::memcpy(plane_page + sr_kv_u2_offset(d32, sub, tok_in_page), w, 8u);
            }
            uint32_t hi2_word = 0u;
            uint8_t* hi2_ptr = plane_page + sr_kv_seed_hi2_offset(bits, d32_count, d32, sub);
            std::memcpy(&hi2_word, hi2_ptr, 4u);
            hi2_word = (hi2_word & ~(3u << (2u * tok_in_page))) | (hi2 << (2u * tok_in_page));
            std::memcpy(hi2_ptr, &hi2_word, 4u);
        }
    }
}

inline void host_decode_k_page_tok_u8(
    const uint8_t* plane_page,
    uint32_t head_dim,
    uint32_t tok_in_page,
    uint32_t bits,
    SrKVSeedMode mode,
    uint8_t* u8_out,
    float& s_vec_out) noexcept {
    const uint32_t d32_count = head_dim >> 5u;
    const SrKvTablePtrs t = get_table_ptrs(false, bits, mode);
    uint16_t s_f16 = 0u;
    std::memcpy(&s_f16, plane_page + sr_kv_svec_offset(bits, d32_count, tok_in_page), 2u);
    s_vec_out = host_f16_bits_to_f32(s_f16);

    for (uint32_t d32 = 0u; d32 < d32_count; ++d32) {
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            uint32_t cA[4], cB[4], snA = 0u, snB = 0u;
            if (bits == 3u) {
                uint32_t lo32 = 0u;
                uint16_t hi16 = 0u;
                std::memcpy(&lo32, plane_page + sr_kv_lo32_offset(d32, sub, tok_in_page), 4u);
                std::memcpy(&hi16, plane_page + sr_kv_hi16_offset(d32_count, d32, sub, tok_in_page), 2u);
                const uint32_t segA = lo32 & 0xFFFFFFu;
                const uint32_t segB = (lo32 >> 24u) | (static_cast<uint32_t>(hi16) << 8u);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    cA[p] = (segA >> (p * 5u)) & 0x1Fu;
                    cB[p] = (segB >> (p * 5u)) & 0x1Fu;
                }
                snA = (segA >> 20u) & 0xFu;
                snB = (segB >> 20u) & 0xFu;
            } else {
                uint32_t w[2] = {0u, 0u};
                std::memcpy(w, plane_page + sr_kv_u2_offset(d32, sub, tok_in_page), 8u);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    cA[p] = (w[0] >> (p * 7u)) & 0x7Fu;
                    cB[p] = (w[1] >> (p * 7u)) & 0x7Fu;
                }
                snA = (w[0] >> 28u) & 0xFu;
                snB = (w[1] >> 28u) & 0xFu;
            }
            uint32_t hi2_word = 0u;
            std::memcpy(&hi2_word, plane_page + sr_kv_seed_hi2_offset(bits, d32_count, d32, sub), 4u);
            const uint32_t hi2 = (hi2_word >> (2u * tok_in_page)) & 3u;
            const uint32_t sA = half_seed_a(snA, snB, hi2, mode);
            const uint32_t sB = half_seed_b(snB, hi2, mode);

            const uint32_t uA0 = (static_cast<uint32_t>(t.k_tp_u16[cA[0]]) | (static_cast<uint32_t>(t.k_tp_u16[cA[1]]) << 16u)) + t.k_td_u32[sA * 2u];
            const uint32_t uA1 = (static_cast<uint32_t>(t.k_tp_u16[cA[2]]) | (static_cast<uint32_t>(t.k_tp_u16[cA[3]]) << 16u)) + t.k_td_u32[sA * 2u + 1u];
            const uint32_t uB0 = (static_cast<uint32_t>(t.k_tp_u16[cB[0]]) | (static_cast<uint32_t>(t.k_tp_u16[cB[1]]) << 16u)) + t.k_td_u32[sB * 2u];
            const uint32_t uB1 = (static_cast<uint32_t>(t.k_tp_u16[cB[2]]) | (static_cast<uint32_t>(t.k_tp_u16[cB[3]]) << 16u)) + t.k_td_u32[sB * 2u + 1u];

            uint8_t* dstA = u8_out + d32 * 32u + sub * 8u;
            uint8_t* dstB = u8_out + d32 * 32u + 16u + sub * 8u;
            std::memcpy(dstA, &uA0, 4u);
            std::memcpy(dstA + 4u, &uA1, 4u);
            std::memcpy(dstB, &uB0, 4u);
            std::memcpy(dstB + 4u, &uB1, 4u);
        }
    }
}

inline void host_decode_v_page_tok_f16(
    const uint8_t* plane_page,
    uint32_t head_dim,
    uint32_t tok_in_page,
    uint32_t bits,
    SrKVSeedMode mode,
    float* f32_unit_out,
    float& s_vec_out) noexcept {
    const uint32_t d32_count = head_dim >> 5u;
    const SrKvTablePtrs t = get_table_ptrs(true, bits, mode);
    uint16_t s_f16 = 0u;
    std::memcpy(&s_f16, plane_page + sr_kv_svec_offset(bits, d32_count, tok_in_page), 2u);
    s_vec_out = host_f16_bits_to_f32(s_f16);

    auto add_h2 = [](uint32_t a, uint32_t b, float& o0, float& o1) {
        const _Float16 a0 = static_cast<_Float16>(host_f16_bits_to_f32(static_cast<uint16_t>(a & 0xFFFFu)));
        const _Float16 a1 = static_cast<_Float16>(host_f16_bits_to_f32(static_cast<uint16_t>(a >> 16u)));
        const _Float16 b0 = static_cast<_Float16>(host_f16_bits_to_f32(static_cast<uint16_t>(b & 0xFFFFu)));
        const _Float16 b1 = static_cast<_Float16>(host_f16_bits_to_f32(static_cast<uint16_t>(b >> 16u)));
        o0 = static_cast<float>(static_cast<_Float16>(a0 + b0));
        o1 = static_cast<float>(static_cast<_Float16>(a1 + b1));
    };

    for (uint32_t d32 = 0u; d32 < d32_count; ++d32) {
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            uint32_t cA[4], cB[4], snA = 0u, snB = 0u;
            if (bits == 3u) {
                uint32_t lo32 = 0u;
                uint16_t hi16 = 0u;
                std::memcpy(&lo32, plane_page + sr_kv_lo32_offset(d32, sub, tok_in_page), 4u);
                std::memcpy(&hi16, plane_page + sr_kv_hi16_offset(d32_count, d32, sub, tok_in_page), 2u);
                const uint32_t segA = lo32 & 0xFFFFFFu;
                const uint32_t segB = (lo32 >> 24u) | (static_cast<uint32_t>(hi16) << 8u);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    cA[p] = (segA >> (p * 5u)) & 0x1Fu;
                    cB[p] = (segB >> (p * 5u)) & 0x1Fu;
                }
                snA = (segA >> 20u) & 0xFu;
                snB = (segB >> 20u) & 0xFu;
            } else {
                uint32_t w[2] = {0u, 0u};
                std::memcpy(w, plane_page + sr_kv_u2_offset(d32, sub, tok_in_page), 8u);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    cA[p] = (w[0] >> (p * 7u)) & 0x7Fu;
                    cB[p] = (w[1] >> (p * 7u)) & 0x7Fu;
                }
                snA = (w[0] >> 28u) & 0xFu;
                snB = (w[1] >> 28u) & 0xFu;
            }
            uint32_t hi2_word = 0u;
            std::memcpy(&hi2_word, plane_page + sr_kv_seed_hi2_offset(bits, d32_count, d32, sub), 4u);
            const uint32_t hi2 = (hi2_word >> (2u * tok_in_page)) & 3u;
            const uint32_t sA = half_seed_a(snA, snB, hi2, mode);
            const uint32_t sB = half_seed_b(snB, hi2, mode);

            float* dstA = f32_unit_out + d32 * 32u + sub * 8u;
            float* dstB = f32_unit_out + d32 * 32u + 16u + sub * 8u;
            for (uint32_t p = 0u; p < 4u; ++p) {
                add_h2(t.v_tp_h2[cA[p]], t.v_td_h8[sA * 4u + p], dstA[2u * p], dstA[2u * p + 1u]);
                add_h2(t.v_tp_h2[cB[p]], t.v_td_h8[sB * 4u + p], dstB[2u * p], dstB[2u * p + 1u]);
            }
        }
    }
}

}
