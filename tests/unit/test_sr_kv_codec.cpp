#include <shelf/kernels/fused/detail/sr_kv_common.h>
#include <shelf/kernels/kv_types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace shelf::kernel;
using namespace shelf::kernel::detail::sr_kv;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s\n", msg);
    }
}

float det_normal_approx(uint32_t seed) {
    float s = 0.0f;
    for (uint32_t k = 0u; k < 6u; ++k) {
        uint32_t x = (seed * 6u + k) * 747796405u + 2891336453u;
        x ^= x >> 16;
        x *= 0x27d4eb2du;
        x ^= x >> 15;
        s += static_cast<float>(x & 0xFFFFu) / 65536.0f - 0.5f;
    }
    return s * 1.41421356f;
}

void test_format_parser() {
    SrKVCacheFormat fmt{};
    check(parse_sr_kv_cache_format("sr_kv", fmt) &&
              fmt.k_bits == 4u && fmt.v_bits == 3u &&
              fmt.seed_mode == SrKVSeedMode::Ov424 && fmt.sink_tokens == 16u,
          "parse sr_kv default");
    check(parse_sr_kv_cache_format("sr_kv:k4v3", fmt) &&
              fmt.k_bits == 4u && fmt.v_bits == 3u && fmt.seed_mode == SrKVSeedMode::Ov424,
          "parse sr_kv:k4v3");
    check(parse_sr_kv_cache_format("sr_kv:k4v3:indep5", fmt) &&
              fmt.k_bits == 4u && fmt.v_bits == 3u && fmt.seed_mode == SrKVSeedMode::Indep5,
          "parse sr_kv:k4v3:indep5");
    check(parse_sr_kv_cache_format("sr_kv:k4v4", fmt) &&
              fmt.k_bits == 4u && fmt.v_bits == 4u && fmt.seed_mode == SrKVSeedMode::Ov424,
          "parse sr_kv:k4v4");
    check(parse_sr_kv_cache_format("sr_kv:k4v4:indep5", fmt) &&
              fmt.k_bits == 4u && fmt.v_bits == 4u && fmt.seed_mode == SrKVSeedMode::Indep5,
          "parse sr_kv:k4v4:indep5");
    check(parse_sr_kv_cache_format("sr_kv:k4v4:ov424:s16", fmt) &&
              fmt.k_bits == 4u && fmt.v_bits == 4u && fmt.seed_mode == SrKVSeedMode::Ov424,
          "parse sr_kv:k4v4:ov424:s16");
    check(parse_sr_kv_cache_format("sr_kv:k3v3", fmt) &&
              fmt.k_bits == 3u && fmt.v_bits == 3u && fmt.seed_mode == SrKVSeedMode::Ov424,
          "parse sr_kv:k3v3 default ov424");
    check(parse_sr_kv_cache_format("sr_kv:k3v3:indep5", fmt) &&
              fmt.k_bits == 3u && fmt.v_bits == 3u && fmt.seed_mode == SrKVSeedMode::Indep5,
          "parse sr_kv:k3v3:indep5");
    check(!parse_sr_kv_cache_format("sr_kv:", fmt), "reject empty sr_kv:");
    check(!parse_sr_kv_cache_format("sr_kv:k5v3", fmt), "reject k5v3");
    check(!parse_sr_kv_cache_format("rotg4:k4v4", fmt), "reject rotg4");

    check(sr_kv_plane_page_bytes(3u, 256u) == 1632u, "3b d256 page bytes == 1632");
    check(sr_kv_plane_page_bytes(4u, 256u) == 2144u, "4b d256 page bytes == 2144");
    check(sr_kv_plane_page_bytes(3u, 128u) == 832u, "3b d128 page bytes == 832");
    check(sr_kv_plane_page_bytes(4u, 128u) == 1088u, "4b d128 page bytes == 1088");
}

void test_exhaustive_zero_carry() {
    auto verify_k = [](const SrKvKTableMeta& meta, const uint16_t* tp, const uint32_t* td,
                       const char* label) {
        check(meta.t_max + meta.td_max <= 126u, label);
        check(meta.b_p + meta.b_d == 128u, label);
        uint64_t diff = 0u;
        uint32_t umin = 255u, umax = 0u;
        for (uint32_t s = 0u; s < meta.s_count; ++s) {
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t td_w = td[s * 2u + h];
                const uint32_t td_b[4] = {
                    td_w & 0xFFu, (td_w >> 8u) & 0xFFu,
                    (td_w >> 16u) & 0xFFu, (td_w >> 24u) & 0xFFu,
                };
                for (uint32_t c0 = 0u; c0 < meta.k_p; ++c0) {
                    const uint32_t p0 = tp[c0] & 0xFFu;
                    const uint32_t p1 = (tp[c0] >> 8u) & 0xFFu;
                    for (uint32_t c1 = 0u; c1 < meta.k_p; ++c1) {
                        const uint32_t p2 = tp[c1] & 0xFFu;
                        const uint32_t p3 = (tp[c1] >> 8u) & 0xFFu;
                        const uint32_t tp_w = static_cast<uint32_t>(tp[c0]) |
                                              (static_cast<uint32_t>(tp[c1]) << 16u);
                        const uint32_t packed = tp_w + td_w;
                        const uint32_t e0 = p0 + td_b[0];
                        const uint32_t e1 = p1 + td_b[1];
                        const uint32_t e2 = p2 + td_b[2];
                        const uint32_t e3 = p3 + td_b[3];
                        const uint32_t exp = e0 | (e1 << 8u) | (e2 << 16u) | (e3 << 24u);
                        if (packed != exp) ++diff;
                        umin = std::min({umin, e0, e1, e2, e3});
                        umax = std::max({umax, e0, e1, e2, e3});
                    }
                }
            }
        }
        check(diff == 0u && umin >= 2u && umax <= 254u, label);
    };

    verify_k(kMeta_k3_indep5, kTpU16_k3_indep5, kTdU32_k3_indep5, "zero-carry k3_indep5");
    verify_k(kMeta_k3_ov424, kTpU16_k3_ov424, kTdU32_k3_ov424, "zero-carry k3_ov424");
    verify_k(kMeta_k4_indep5, kTpU16_k4_indep5, kTdU32_k4_indep5, "zero-carry k4_indep5");
    verify_k(kMeta_k4_ov424, kTpU16_k4_ov424, kTdU32_k4_ov424, "zero-carry k4_ov424");
}

void test_zero_input_and_roundtrip() {
    for (uint32_t hd : {128u, 256u}) {
        for (uint32_t bits : {3u, 4u}) {
            for (SrKVSeedMode mode : {SrKVSeedMode::Indep5, SrKVSeedMode::Ov424}) {
                const uint32_t pbytes = sr_kv_plane_page_bytes(bits, hd);
                std::vector<uint8_t> page_k(pbytes, 0u);
                std::vector<uint8_t> page_v(pbytes, 0u);

                std::vector<float> zero_vec(hd, 0.0f);
                host_encode_rotated_vec_to_page(zero_vec.data(), hd, 0u, false, bits, mode, page_k.data());
                host_encode_rotated_vec_to_page(zero_vec.data(), hd, 0u, true, bits, mode, page_v.data());

                std::vector<uint8_t> u8_k(hd, 0u);
                std::vector<float> f32_v(hd, 0.0f);
                float sk = -1.0f, sv = -1.0f;
                host_decode_k_page_tok_u8(page_k.data(), hd, 0u, bits, mode, u8_k.data(), sk);
                host_decode_v_page_tok_f16(page_v.data(), hd, 0u, bits, mode, f32_v.data(), sv);
                check(sk == 0.0f && sv == 0.0f, "amax==0 exact zero s_vec");

                double k_mse_sum = 0.0, v_mse_sum = 0.0;
                for (uint32_t t = 1u; t < 16u; ++t) {
                    std::vector<float> x(hd);
                    for (uint32_t d = 0u; d < hd; ++d) x[d] = det_normal_approx(t * 503u + d + bits * 17u);
                    host_encode_rotated_vec_to_page(x.data(), hd, t, false, bits, mode, page_k.data());
                    host_encode_rotated_vec_to_page(x.data(), hd, t, true, bits, mode, page_v.data());

                    host_decode_k_page_tok_u8(page_k.data(), hd, t, bits, mode, u8_k.data(), sk);
                    host_decode_v_page_tok_f16(page_v.data(), hd, t, bits, mode, f32_v.data(), sv);
                    for (uint32_t d = 0u; d < hd; ++d) {
                        const double rk = (static_cast<double>(u8_k[d]) - 128.0) * static_cast<double>(sk);
                        const double rv = static_cast<double>(f32_v[d]) * static_cast<double>(sv);
                        k_mse_sum += (static_cast<double>(x[d]) - rk) * (static_cast<double>(x[d]) - rk);
                        v_mse_sum += (static_cast<double>(x[d]) - rv) * (static_cast<double>(x[d]) - rv);
                    }
                }
                const double k_mse = k_mse_sum / static_cast<double>(15u * hd);
                const double v_mse = v_mse_sum / static_cast<double>(15u * hd);
                const double limit = (bits == 4u) ? 0.008 : 0.028;
                check(k_mse < limit && v_mse < limit, "codec MSE within spec");
            }
        }
    }
}

void test_online_stats_and_sink_softmax_invariance() {
    constexpr uint32_t hd = 256u;
    constexpr uint32_t rot_dim = 64u;
    constexpr uint32_t n_tok = 96u;

    std::vector<float> k_rows(n_tok * hd), v_rows(n_tok * hd);
    for (uint32_t t = 0u; t < n_tok; ++t) {
        for (uint32_t d = 0u; d < hd; ++d) {
            const float dc = (d % 4u == 0u) ? 3.5f : -1.2f;
            const float sig = (d == 5u) ? 1e-6f : (d % 8u == 0u ? 4.0f : 0.4f);
            k_rows[t * hd + d] = dc + sig * det_normal_approx(t * 977u + d * 13u + 1u);
            v_rows[t * hd + d] = -0.7f * dc + sig * det_normal_approx(t * 1009u + d * 17u + 3u);
        }
    }

    float mu_k[hd], u_k[hd], mu_v[hd], u_v[hd];
    host_compute_online_stats(k_rows.data() + 16u * hd, v_rows.data() + 16u * hd,
                              n_tok - 16u, hd, rot_dim, mu_k, u_k, mu_v, u_v);

    for (uint32_t i = 0u; i < rot_dim / 2u; ++i) {
        const float dk0 = std::fabs(1.0f / u_k[i]);
        const float dk1 = std::fabs(1.0f / u_k[i + rot_dim / 2u]);
        check(std::fabs(dk0 - dk1) < 1e-5f, "RoPE pair variance symmetrization");
    }

    const float dead_dk = std::fabs(1.0f / u_k[5u]);
    check(dead_dk > 0.1f && dead_dk < 1.5f, "dead channel floor clamp");

    float q[hd];
    for (uint32_t d = 0u; d < hd; ++d) q[d] = det_normal_approx(99991u + d);

    float q_rot[hd];
    for (uint32_t d = 0u; d < hd; ++d) q_rot[d] = q[d] * (1.0f / u_k[d]);
    host_wht_inplace(q_rot, hd);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<double> sc_ref(n_tok), sc_rot(n_tok);
    double mx_ref = -1e300, mx_rot = -1e300;
    for (uint32_t t = 0u; t < n_tok; ++t) {
        double dr = 0.0;
        for (uint32_t d = 0u; d < hd; ++d) dr += static_cast<double>(q[d]) * static_cast<double>(k_rows[t * hd + d]);
        sc_ref[t] = dr * scale;
        mx_ref = std::max(mx_ref, sc_ref[t]);

        float kr[hd];
        for (uint32_t d = 0u; d < hd; ++d) kr[d] = (k_rows[t * hd + d] - mu_k[d]) * u_k[d];
        host_wht_inplace(kr, hd);
        double drot = 0.0;
        for (uint32_t d = 0u; d < hd; ++d) drot += static_cast<double>(q_rot[d]) * static_cast<double>(kr[d]);
        sc_rot[t] = drot * scale;
        mx_rot = std::max(mx_rot, sc_rot[t]);
    }

    double sum_ref = 0.0, sum_rot = 0.0;
    double o_ref[hd]{}, o_rot_acc[hd]{};
    for (uint32_t t = 0u; t < n_tok; ++t) {
        const double p_ref = std::exp(sc_ref[t] - mx_ref);
        const double p_rot = std::exp(sc_rot[t] - mx_rot);
        sum_ref += p_ref;
        sum_rot += p_rot;

        float vr[hd];
        for (uint32_t d = 0u; d < hd; ++d) vr[d] = (v_rows[t * hd + d] - mu_v[d]) * u_v[d];
        host_wht_inplace(vr, hd);
        for (uint32_t d = 0u; d < hd; ++d) {
            o_ref[d] += p_ref * static_cast<double>(v_rows[t * hd + d]);
            o_rot_acc[d] += p_rot * static_cast<double>(vr[d]);
        }
    }

    float o_rot_f[hd];
    for (uint32_t d = 0u; d < hd; ++d) o_rot_f[d] = static_cast<float>(o_rot_acc[d] / sum_rot);
    host_wht_inplace(o_rot_f, hd);

    double max_err = 0.0;
    for (uint32_t d = 0u; d < hd; ++d) {
        const double out_rec = static_cast<double>(o_rot_f[d]) * static_cast<double>(1.0f / u_v[d]) +
                               static_cast<double>(mu_v[d]);
        const double out_ref = o_ref[d] / sum_ref;
        max_err = std::max(max_err, std::fabs(out_rec - out_ref));
    }
    check(max_err < 1e-4, "Softmax shift invariance + V exit FMA closure");
}

}

int main() {
    test_format_parser();
    test_exhaustive_zero_carry();
    test_zero_input_and_roundtrip();
    test_online_stats_and_sink_softmax_invariance();
    if (g_failures != 0) {
        std::printf("test_sr_kv_codec: %d failures\n", g_failures);
        return 1;
    }
    std::printf("test_sr_kv_codec: PASS\n");
    return 0;
}
