#include "fixture.h"

namespace exl3_mul24_test {

bool test_8a8_rb32_and_super64_gemmd(uint32_t rows, uint32_t n, uint32_t k, uint32_t out_stride, uint32_t seed, uint32_t rate_x2, bool mixed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x(static_cast<size_t>(rows) * k);
    std::vector<float> xf(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = ::shelf::f32_to_bf16_rne(nd(rng) * (1.0f + 0.1f * static_cast<float>(i % 7u)));
        xf[i] = bf16_to_f32(x[i]);
    }
    if (k >= 256u) {
        for (uint32_t m = 1u; m < rows; m += 5u) {
            for (uint32_t c = 128u; c < 256u; ++c) {
                const size_t idx = static_cast<size_t>(m) * k + c;
                x[idx] = ::shelf::f32_to_bf16_rne(xf[idx] * 250.0f);
                xf[idx] = bf16_to_f32(x[idx]);
            }
        }
    }
    std::vector<float> suh(k), svh(n);
    for (auto& s : suh) s = (rng() & 1u) ? 1.0f : -1.0f;
    for (auto& s : svh) s = static_cast<float>(static_cast<_Float16>(0.5f + std::fabs(nd(rng))));
    std::vector<uint16_t> resident;
    std::vector<int8_t> q;
    std::vector<shelf::quantization::exl3::RateBlock> table;
    if (!make_trellis(k, n, rate_x2, mixed, rng, resident, q, table)) return false;
    Dev<shelf::quantization::exl3::RateBlock> d_blocks(table.size());
    if (mixed) HIP_OK(hipMemcpy(d_blocks.p, table.data(), table.size() * sizeof(table[0]), hipMemcpyHostToDevice));
    auto f16_bits = [](const std::vector<float>& v) {
        std::vector<uint16_t> out(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            const _Float16 h = static_cast<_Float16>(v[i]);
            std::memcpy(&out[i], &h, sizeof(uint16_t));
        }
        return out;
    };
    const auto suh_bits = f16_bits(suh);
    const auto svh_bits = f16_bits(svh);
    const uint32_t code_stride = (k + 15u) & ~15u;
    const uint32_t scale_stride_bytes = (((k / 128u) * 4u) + 15u) & ~15u;
    const uint32_t padded_rows = (rows + 15u) & ~15u;
    const uint32_t ctl_words = (n / 128u) * 3u;

    Dev<uint16_t> d_x(x.size()), d_suh(k), d_svh(n), d_trellis(resident.size());
    Dev<uint16_t> d_out(static_cast<size_t>(padded_rows) * out_stride), d_out_ref(static_cast<size_t>(rows) * out_stride);
    Dev<int8_t> d_codes(static_cast<size_t>(rows) * code_stride), d_dense(static_cast<size_t>(n) * k);
    Dev<float> d_scales(static_cast<size_t>(rows) * scale_stride_bytes / 4u), d_yref(static_cast<size_t>(rows) * n);
    Dev<uint32_t> d_ctl(ctl_words);
    HIP_OK(hipMemcpy(d_x.p, x.data(), x.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh.p, suh_bits.data(), k * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_svh.p, svh_bits.data(), n * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_trellis.p, resident.data(), resident.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemset(d_ctl.p, 0x77, ctl_words * 4u));
    HIP_OK(hipMemset(d_out.p, 0x55, static_cast<size_t>(padded_rows) * out_stride * 2u));

    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize_fast(
        reinterpret_cast<const shelf::bf16_t*>(d_x.p), k, d_suh.p, d_codes.p, d_scales.p,
        rows, k, code_stride, scale_stride_bytes, nullptr, d_ctl.p, ctl_words));
    if (shelf::kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
            d_codes.p + 1u, d_scales.p, code_stride, scale_stride_bytes,
            d_trellis.p, rate_x2 / 2u, d_dense.p, d_ctl.p, d_svh.p, d_out.p, out_stride,
            rows, n, k, nullptr, false, rate_x2 & 1u, mixed ? d_blocks.p : nullptr) != hipErrorInvalidValue)
        return false;
    for (int iter = 0; iter < 2; ++iter) {
        HIP_OK(shelf::kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
            d_codes.p, d_scales.p, code_stride, scale_stride_bytes,
            d_trellis.p, rate_x2 / 2u, d_dense.p, d_ctl.p, d_svh.p, d_out.p, out_stride,
            rows, n, k, nullptr, iter == 1, rate_x2 & 1u, mixed ? d_blocks.p : nullptr));
    }
    HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(
        d_codes.p, d_scales.p, code_stride, scale_stride_bytes,
        d_trellis.p, rate_x2 / 2u, d_yref.p, rows, n, k, 1u, nullptr, nullptr, rate_x2 & 1u, mixed ? d_blocks.p : nullptr));
    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out(
        d_yref.p, d_svh.p, d_out_ref.p, shelf::kernel::Exl3OutputDType::BF16,
        rows, n, out_stride, 1u, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<uint16_t> got(static_cast<size_t>(padded_rows) * out_stride);
    std::vector<uint16_t> ref(static_cast<size_t>(rows) * out_stride);
    std::vector<uint32_t> ctl_after(ctl_words);
    HIP_OK(hipMemcpy(got.data(), d_out.p, got.size() * 2u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ref.data(), d_out_ref.p, ref.size() * 2u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ctl_after.data(), d_ctl.p, ctl_words * 4u, hipMemcpyDeviceToHost));
    for (uint32_t v : ctl_after) {
        if (v != 0u) {
            std::printf("FAIL 8a8_rb32 ctl not reset to 0\n");
            return false;
        }
    }
    double err2 = 0.0, ref2 = 0.0;
    for (uint32_t m = 0u; m < padded_rows; ++m) {
        for (uint32_t col = 0u; col < out_stride; ++col) {
            const uint16_t gv = got[static_cast<size_t>(m) * out_stride + col];
            if (m >= rows || col >= n) {
                if (gv != 0x5555u) {
                    std::printf("FAIL 8a8_rb32 out-of-bounds write m=%u col=%u got=0x%04x\n", m, col, gv);
                    return false;
                }
            } else {
                const float gf = bf16_to_f32(gv);
                const float rf = bf16_to_f32(ref[static_cast<size_t>(m) * out_stride + col]);
                const double d = static_cast<double>(gf) - static_cast<double>(rf);
                err2 += d * d;
                ref2 += static_cast<double>(rf) * static_cast<double>(rf);
            }
        }
    }
    const double rel = std::sqrt(err2 / std::max(1e-30, ref2));
    if (!(rel < 1e-2)) {
        std::printf("FAIL 8a8_rb32 rel_l2=%.3e (rows=%u n=%u k=%u)\n", rel, rows, n, k);
        return false;
    }

    if (out_stride == n) {
        Dev<uint16_t> d_out_dual(static_cast<size_t>(padded_rows) * out_stride);
        Dev<uint16_t> d_peer_dual(static_cast<size_t>(padded_rows) * out_stride);
        HIP_OK(hipMemset(d_out_dual.p, 0x55, static_cast<size_t>(padded_rows) * out_stride * 2u));
        HIP_OK(hipMemset(d_peer_dual.p, 0x66, static_cast<size_t>(padded_rows) * out_stride * 2u));
        HIP_OK(shelf::kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
            d_codes.p, d_scales.p, code_stride, scale_stride_bytes,
            d_trellis.p, rate_x2 / 2u, d_dense.p, d_ctl.p, d_svh.p, d_out_dual.p, out_stride,
            rows, n, k, nullptr, false, rate_x2 & 1u, mixed ? d_blocks.p : nullptr, d_peer_dual.p));
        HIP_OK(hipDeviceSynchronize());
        std::vector<uint16_t> got_dual(static_cast<size_t>(rows) * out_stride);
        std::vector<uint16_t> got_peer(static_cast<size_t>(rows) * out_stride);
        HIP_OK(hipMemcpy(got_dual.data(), d_out_dual.p, got_dual.size() * 2u, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_peer.data(), d_peer_dual.p, got_peer.size() * 2u, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < got_dual.size(); ++i) {
            if (got_dual[i] != got[i] || got_peer[i] != got[i]) {
                std::printf("FAIL 8a8_rb32 peer_out mismatch at %zu\n", i);
                return false;
            }
        }
    }

    if (!mixed && rate_x2 == 8u && (n % 256u) == 0u && rows >= 128u) {
        Dev<float> d_rs(rows);
        Dev<int32_t> d_slots(rows);
        Dev<uint16_t> d_out_s(static_cast<size_t>(rows) * out_stride);
        Dev<uint16_t> d_out_g(static_cast<size_t>(rows) * out_stride);
        std::vector<float> rs(rows, 0.05f);
        std::vector<int32_t> slots(rows, -1);
        for (uint32_t m = 0u; m < rows; m += 9u) slots[m] = 0;
        HIP_OK(hipMemcpy(d_rs.p, rs.data(), rows * 4u, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_slots.p, slots.data(), rows * 4u, hipMemcpyHostToDevice));
        HIP_OK(hipMemset(d_out_s.p, 0x33, static_cast<size_t>(rows) * out_stride * 2u));
        HIP_OK(hipMemset(d_out_g.p, 0x33, static_cast<size_t>(rows) * out_stride * 2u));
        HIP_OK(hipMemset(d_ctl.p, 0, ctl_words * 4u));
        HIP_OK(shelf::kernel::launch_exl3_mul24_recon_super64(d_trellis.p, 4u, d_dense.p, n, k, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_prefill_super64_fused(
            d_codes.p, d_dense.p, d_rs.p, d_slots.p, d_svh.p, d_out_s.p, out_stride, rows, n, k, nullptr));
        HIP_OK(hipMemset(d_dense.p, 0, static_cast<size_t>(n) * k));
        HIP_OK(shelf::kernel::launch_exl3_mul24_prefill_super64_gemmd(
            d_codes.p, code_stride, d_trellis.p, 4u, d_dense.p, d_ctl.p,
            d_rs.p, d_slots.p, d_svh.p, d_out_g.p, out_stride, rows, n, k, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<uint16_t> vs(static_cast<size_t>(rows) * out_stride), vg(vs.size());
        HIP_OK(hipMemcpy(vs.data(), d_out_s.p, vs.size() * 2u, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(vg.data(), d_out_g.p, vg.size() * 2u, hipMemcpyDeviceToHost));
        if (vs != vg) {
            std::printf("FAIL super64_gemmd mismatch\n");
            return false;
        }
    }
    return true;
}

bool test_prefill_producers_exact() {
    constexpr uint32_t rows = 13u, k = 512u, groups = k / 128u;
    constexpr uint32_t code_stride = k, scale_stride = ((groups * 4u) + 15u) & ~15u;
    std::mt19937 rng(909u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> a(rows * k), b(rows * k), wt(k), suh0(k), suh1(k), suh2(k);
    std::vector<float> f32in(rows * k);
    for (auto& v : a) v = ::shelf::f32_to_bf16_rne(nd(rng));
    for (auto& v : b) v = ::shelf::f32_to_bf16_rne(nd(rng));
    for (auto& v : wt) v = ::shelf::f32_to_bf16_rne(nd(rng) * 0.1f);
    for (auto& v : f32in) v = nd(rng);
    auto rand_suh = [&](std::vector<uint16_t>& dst) {
        for (auto& v : dst) {
            const _Float16 h = static_cast<_Float16>((rng() & 1u) ? 1.0f : -1.0f);
            std::memcpy(&v, &h, sizeof(uint16_t));
        }
    };
    rand_suh(suh0); rand_suh(suh1); rand_suh(suh2);

    Dev<uint16_t> da(a.size()), db(b.size()), dres(a.size()), dnorm(a.size()), dwt(wt.size()), dsh0(k), dsh1(k), dsh2(k), dtmp(a.size());
    Dev<float> df32(f32in.size()), ds0(rows * scale_stride / 4u), ds1(rows * scale_stride / 4u), ds2(rows * scale_stride / 4u);
    Dev<float> dsr(rows * scale_stride / 4u);
    Dev<int8_t> dc0(rows * code_stride), dc1(rows * code_stride), dc2(rows * code_stride), dcr(rows * code_stride);
    Dev<uint32_t> dctl(32u);
    HIP_OK(hipMemcpy(da.p, a.data(), a.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(db.p, b.data(), b.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dwt.p, wt.data(), wt.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsh0.p, suh0.data(), k * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsh1.p, suh1.data(), k * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsh2.p, suh2.data(), k * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(df32.p, f32in.data(), f32in.size() * 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemset(dctl.p, 0x33, 32u * 4u));

    shelf::kernel::Exl3MultiRotatePlane planes[3] = {
        {dsh0.p, dc0.p, ds0.p},
        {dsh1.p, dc1.p, ds1.p},
        {dsh2.p, dc2.p, ds2.p},
    };
    HIP_OK(shelf::kernel::launch_exl3_norm_rotate_quantize_multi(
        reinterpret_cast<const shelf::bf16_t*>(da.p), k,
        reinterpret_cast<const shelf::bf16_t*>(db.p), k,
        reinterpret_cast<shelf::bf16_t*>(dres.p), k,
        reinterpret_cast<const shelf::bf16_t*>(dwt.p), 1e-6f, planes, 3u,
        rows, k, code_stride, scale_stride, nullptr, dctl.p, 32u));
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint16_t> hres(a.size());
    HIP_OK(hipMemcpy(hres.data(), dres.p, hres.size() * 2u, hipMemcpyDeviceToHost));
    std::vector<int8_t> gc0(rows * code_stride), gc1(rows * code_stride), gc2(rows * code_stride);
    std::vector<float> gs0(rows * scale_stride / 4u), gs1(rows * scale_stride / 4u), gs2(rows * scale_stride / 4u);
    HIP_OK(hipMemcpy(gc0.data(), dc0.p, gc0.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(gc1.data(), dc1.p, gc1.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(gc2.data(), dc2.p, gc2.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(gs0.data(), ds0.p, gs0.size() * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(gs1.data(), ds1.p, gs1.size() * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(gs2.data(), ds2.p, gs2.size() * 4u, hipMemcpyDeviceToHost));

    std::vector<uint16_t> norm_bf16(rows * k);
    for (uint32_t m = 0u; m < rows; ++m) {
        double ss = 0.0;
        std::vector<float> rrow(k);
        for (uint32_t i = 0u; i < k; ++i) {
            const uint16_t rb = ::shelf::f32_to_bf16_rne(bf16_to_f32(a[m * k + i]) + bf16_to_f32(b[m * k + i]));
            if (rb != hres[m * k + i]) {
                std::printf("FAIL norm_multi residual m=%u i=%u\n", m, i);
                return false;
            }
            rrow[i] = bf16_to_f32(rb);
            ss += static_cast<double>(rrow[i]) * rrow[i];
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / k) + 1e-6f);
        for (uint32_t i = 0u; i < k; ++i)
            norm_bf16[m * k + i] = ::shelf::f32_to_bf16_rne(rrow[i] * inv * (1.0f + bf16_to_f32(wt[i])));
    }
    HIP_OK(hipMemcpy(dtmp.p, norm_bf16.data(), norm_bf16.size() * 2u, hipMemcpyHostToDevice));
    for (int p = 0; p < 3; ++p) {
        const uint16_t* sh = p == 0 ? dsh0.p : (p == 1 ? dsh1.p : dsh2.p);
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
            reinterpret_cast<const shelf::bf16_t*>(dtmp.p), k, sh, dcr.p, dsr.p,
            rows, k, code_stride, scale_stride, nullptr));
        HIP_OK(hipDeviceSynchronize());
        std::vector<int8_t> rcodes(rows * code_stride);
        std::vector<float> rscales(rows * scale_stride / 4u);
        HIP_OK(hipMemcpy(rcodes.data(), dcr.p, rcodes.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(rscales.data(), dsr.p, rscales.size() * 4u, hipMemcpyDeviceToHost));
        const auto& gc = p == 0 ? gc0 : (p == 1 ? gc1 : gc2);
        const auto& gs = p == 0 ? gs0 : (p == 1 ? gs1 : gs2);
        size_t diff_c = 0;
        for (size_t i = 0; i < rcodes.size(); ++i) if (std::abs(int(rcodes[i]) - int(gc[i])) > 1) ++diff_c;
        if (diff_c > 0u) {
            std::printf("FAIL norm_multi codes p=%d diff=%zu\n", p, diff_c);
            return false;
        }
        for (size_t i = 0; i < rscales.size(); ++i)
            if (std::fabs(rscales[i] - gs[i]) > 1e-4f * std::max(1.0f, std::fabs(rscales[i]))) {
                std::printf("FAIL norm_multi scales p=%d\n", p);
                return false;
            }
    }

    HIP_OK(hipMemset(dnorm.p, 0, a.size() * 2u));
    HIP_OK(shelf::kernel::launch_exl3_norm_rotate_quantize_multi(
        reinterpret_cast<const shelf::bf16_t*>(da.p), k,
        reinterpret_cast<const shelf::bf16_t*>(db.p), k,
        reinterpret_cast<shelf::bf16_t*>(dres.p), k,
        reinterpret_cast<const shelf::bf16_t*>(dwt.p), 1e-6f, planes, 3u,
        rows, k, code_stride, scale_stride, nullptr, dctl.p, 32u,
        reinterpret_cast<shelf::bf16_t*>(dnorm.p), k));
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint16_t> hnorm(a.size());
    HIP_OK(hipMemcpy(hnorm.data(), dnorm.p, hnorm.size() * 2u, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < norm_bf16.size(); ++i) {
        if (hnorm[i] != norm_bf16[i]) {
            std::printf("FAIL norm_multi norm_out idx=%zu got=%u exp=%u\n", i, hnorm[i], norm_bf16[i]);
            return false;
        }
    }

    HIP_OK(shelf::kernel::launch_exl3_swiglu_rotate_quantize_f4(
        reinterpret_cast<const shelf::bf16_t*>(da.p), k,
        reinterpret_cast<const shelf::bf16_t*>(db.p), k,
        dsh0.p, dc0.p, ds0.p, rows, k, code_stride, scale_stride, false, nullptr));
    std::vector<uint16_t> sw_bf16(rows * k);
    for (size_t i = 0; i < sw_bf16.size(); ++i) {
        const float gf = bf16_to_f32(a[i]), uf = bf16_to_f32(b[i]);
        sw_bf16[i] = ::shelf::f32_to_bf16_rne(uf * (gf / (1.0f + std::exp(-gf))));
    }
    HIP_OK(hipMemcpy(dtmp.p, sw_bf16.data(), sw_bf16.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
        reinterpret_cast<const shelf::bf16_t*>(dtmp.p), k, dsh0.p, dcr.p, dsr.p,
        rows, k, code_stride, scale_stride, nullptr));
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(gc0.data(), dc0.p, gc0.size(), hipMemcpyDeviceToHost));
    std::vector<int8_t> rsw(rows * code_stride);
    HIP_OK(hipMemcpy(rsw.data(), dcr.p, rsw.size(), hipMemcpyDeviceToHost));
    size_t sw_bad = 0;
    for (size_t i = 0; i < rsw.size(); ++i) if (std::abs(int(rsw[i]) - int(gc0[i])) > 1) ++sw_bad;
    if (sw_bad > 0u) {
        std::printf("FAIL swiglu_rotate diff=%zu\n", sw_bad);
        return false;
    }

    HIP_OK(shelf::kernel::launch_exl3_gdn_norm_gate_rotate_quantize_f4(
        df32.p, k, reinterpret_cast<const shelf::bf16_t*>(dwt.p),
        reinterpret_cast<const shelf::bf16_t*>(da.p), k, dsh0.p, dc0.p, ds0.p, 1e-6f,
        rows, k, 128u, code_stride, scale_stride, nullptr));
    std::vector<uint16_t> gdn_bf16(rows * k);
    for (uint32_t m = 0u; m < rows; ++m) {
        for (uint32_t g = 0u; g < groups; ++g) {
            double ss = 0.0;
            for (uint32_t i = 0u; i < 128u; ++i) {
                const float v = f32in[m * k + g * 128u + i];
                ss += static_cast<double>(v) * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / 128.0) + 1e-6f);
            for (uint32_t i = 0u; i < 128u; ++i) {
                const float r = bf16_to_f32(::shelf::f32_to_bf16_rne(f32in[m * k + g * 128u + i] * inv));
                const float nrm = r * bf16_to_f32(wt[i]);
                const float z = bf16_to_f32(a[m * k + g * 128u + i]);
                gdn_bf16[m * k + g * 128u + i] = ::shelf::f32_to_bf16_rne(nrm * (z / (1.0f + std::exp(-z))));
            }
        }
    }
    HIP_OK(hipMemcpy(dtmp.p, gdn_bf16.data(), gdn_bf16.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
        reinterpret_cast<const shelf::bf16_t*>(dtmp.p), k, dsh0.p, dcr.p, dsr.p,
        rows, k, code_stride, scale_stride, nullptr));
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(gc0.data(), dc0.p, gc0.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(rsw.data(), dcr.p, rsw.size(), hipMemcpyDeviceToHost));
    size_t gdn_bad = 0;
    for (size_t i = 0; i < rsw.size(); ++i) if (std::abs(int(rsw[i]) - int(gc0[i])) > 1) ++gdn_bad;
    if (gdn_bad > 0u) {
        std::printf("FAIL gdn_norm_gate_rotate diff=%zu\n", gdn_bad);
        return false;
    }

    HIP_OK(shelf::kernel::launch_exl3_attn_sigmoid_mul_rotate_quantize_f4(
        df32.p, k, reinterpret_cast<const shelf::bf16_t*>(da.p), k,
        dsh0.p, dc0.p, ds0.p, rows, k, code_stride, scale_stride, nullptr));
    std::vector<uint16_t> att_bf16(rows * k);
    for (size_t i = 0; i < att_bf16.size(); ++i) {
        const float gf = bf16_to_f32(a[i]);
        const float sig = 1.0f / (1.0f + std::exp(-gf));
        att_bf16[i] = ::shelf::f32_to_bf16_rne(f32in[i] * sig);
    }
    HIP_OK(hipMemcpy(dtmp.p, att_bf16.data(), att_bf16.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
        reinterpret_cast<const shelf::bf16_t*>(dtmp.p), k, dsh0.p, dcr.p, dsr.p,
        rows, k, code_stride, scale_stride, nullptr));
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(gc0.data(), dc0.p, gc0.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(rsw.data(), dcr.p, rsw.size(), hipMemcpyDeviceToHost));
    size_t att_bad = 0;
    for (size_t i = 0; i < rsw.size(); ++i) if (std::abs(int(rsw[i]) - int(gc0[i])) > 1) ++att_bad;
    if (att_bad > 0u) {
        std::printf("FAIL attn_sigmoid_mul_rotate diff=%zu\n", att_bad);
        return false;
    }

    f32in[0] = 1.0e30f;
    HIP_OK(hipMemcpy(df32.p, f32in.data(), f32in.size() * sizeof(float), hipMemcpyHostToDevice));
    Dev<float> normalized(f32in.size());
    using namespace shelf::kernel;
    HIP_OK(launch_rmsnorm(df32.p, RmsNormDataType::F32, dwt.p, RmsNormDataType::BF16,
                          RmsNormWeightLayout::PER_GROUP, RmsNormWeightMode::DIRECT, normalized.p,
                          RmsNormDataType::F32, rows, k, 128u, k, k, 1e-6f, nullptr));
    const auto* gates = reinterpret_cast<const shelf::bf16_t*>(da.p);
    HIP_OK(launch_exl3_attn_sigmoid_mul_rotate_quantize_f4(
        normalized.p, k, gates, k, dsh0.p, dcr.p, dsr.p, rows, k, code_stride, scale_stride, nullptr));
    HIP_OK(launch_exl3_gdn_norm_gate_rotate_quantize_f4(
        df32.p, k, reinterpret_cast<const shelf::bf16_t*>(dwt.p), gates, k, dsh0.p, dc0.p, ds0.p,
        1e-6f, rows, k, 128u, code_stride, scale_stride, nullptr, nullptr, 0u, true));
    HIP_OK(hipMemcpy(gc0.data(), dc0.p, gc0.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(rsw.data(), dcr.p, rsw.size(), hipMemcpyDeviceToHost));
    std::vector<float> fused_scales(rows * groups), ref_scales(rows * groups);
    HIP_OK(hipMemcpy(fused_scales.data(), ds0.p, fused_scales.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ref_scales.data(), dsr.p, ref_scales.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (gc0 != rsw || fused_scales != ref_scales) {
        std::printf("FAIL GDN sigmoid codes or scales differ from separate RMSNorm and gate\n");
        return false;
    }
    return true;
}

}
