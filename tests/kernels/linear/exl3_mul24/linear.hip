#include "fixture.h"

namespace exl3_mul24_test {

void fwht128_f32(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int t = 0; t < 128; ++t)
            if (!(t & h)) {
                const float a = v[t], b = v[t | h];
                v[t] = a + b;
                v[t | h] = a - b;
            }
}

bool make_trellis(uint32_t k, uint32_t n, uint32_t rate_x2, bool mixed, std::mt19937& rng,
                  std::vector<uint16_t>& resident, std::vector<int8_t>& q,
                  std::vector<shelf::quantization::exl3::RateBlock>& table) {
    const uint64_t kt = k / 16u;
    q.resize(static_cast<size_t>(n) * k);
    const uint32_t block_rows = mixed ? 128u : n;
    for (uint32_t row = 0; row < n; row += block_rows) {
        const uint32_t rate = mixed ? 6u + (row / 128u) % 3u : rate_x2;
        table.push_back({resident.size() / 2u, rate});
        const size_t offset = resident.size();
        std::vector<uint16_t> trellis(kt * (block_rows / 16) * 8u * rate);
        for (auto& word : trellis) word = static_cast<uint16_t>(rng());
        resident.resize(offset + trellis.size());
        if (!shelf::quantization::exl3::exl3_decode_int8_rate_x2(
                trellis.data(), kt, block_rows / 16, rate, q.data() + size_t(row) * k, 4) ||
            !shelf::quantization::exl3::exl3_tiles_to_nmajor_rate_x2(
                trellis.data(), kt, block_rows / 16, rate, resident.data() + offset, 2)) return false;
    }
    table.push_back({resident.size() / 2u, 0});
    if (mixed) {
        std::vector<int8_t> decoded(q.size());
        if (!shelf::quantization::exl3::exl3_decode_int8_row_blocks(resident.data(), k, n, table.data(),
                table.size(), resident.size() / 2u, decoded.data(), 2) || decoded != q) return false;
    }
    return true;
}

bool run_case(uint32_t rows, uint32_t n, uint32_t k, uint32_t bits, uint32_t seed, uint32_t splits, bool half, bool mixed) {
    const uint32_t rate_x2 = 2u * bits + half;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> qd(-128, 127);
    std::vector<uint16_t> x(static_cast<size_t>(rows) * k);
    std::vector<float> xf(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = ::shelf::f32_to_bf16_rne(nd(rng) * (1.0f + 0.1f * static_cast<float>(i % 7)));
        xf[i] = bf16_to_f32(x[i]);
    }
    // Massive-activation rows: a few rows get one group 300x larger, so their group scales are far apart.
    if (k >= 256u) {
        for (uint32_t m = 1; m < rows; m += 3u)
            for (uint32_t c = 128; c < 256; ++c) {
                const size_t i = static_cast<size_t>(m) * k + c;
                x[i] = ::shelf::f32_to_bf16_rne(xf[i] * 300.0f);
                xf[i] = bf16_to_f32(x[i]);
            }
    }
    std::vector<float> suh(k), svh(n);
    for (auto& s : suh) s = (rng() & 1u) ? 1.0f : -1.0f;
    for (auto& s : svh) s = static_cast<float>(static_cast<_Float16>(0.5f + std::fabs(nd(rng))));  // fp16-exact, as stored
    // Random trellis words; the expected q comes from the CPU reference decoder (itself checked against
    // the real rocm_exl3 decoder in test_exl3_mul24_codec_decode).
    std::vector<uint16_t> resident;
    std::vector<int8_t> q;
    std::vector<shelf::quantization::exl3::RateBlock> table;
    if (!make_trellis(k, n, rate_x2, mixed, rng, resident, q, table)) return false;
    Dev<shelf::quantization::exl3::RateBlock> d_blocks(table.size());
    if (mixed) HIP_OK(hipMemcpy(d_blocks.p, table.data(), table.size() * sizeof(table[0]), hipMemcpyHostToDevice));
    (void)qd;

    const uint32_t code_stride = (k + 15u) & ~15u;
    const uint32_t groups = k / 128u;
    const uint32_t scale_stride_bytes = ((groups * 4u) + 15u) & ~15u;
    const uint32_t rows_padded = (rows + 15u) & ~15u;
    Dev<uint16_t> d_x(x.size());
    Dev<uint16_t> d_suh(k), d_svh(n);
    Dev<uint16_t> d_trellis(resident.size());
    Dev<int8_t> d_codes(static_cast<size_t>(rows_padded) * code_stride);
    Dev<float> d_scales(static_cast<size_t>(rows) * scale_stride_bytes / 4u), d_y(static_cast<size_t>(rows) * n * splits), d_out(static_cast<size_t>(rows) * n);
    HIP_OK(hipMemcpy(d_x.p, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    auto f16_bits = [](const std::vector<float>& v) {
        std::vector<uint16_t> out(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            const _Float16 h = static_cast<_Float16>(v[i]);
            std::memcpy(&out[i], &h, sizeof(uint16_t));
        }
        return out;
    };
    const std::vector<uint16_t> suh_bits = f16_bits(suh), svh_bits = f16_bits(svh);
    HIP_OK(hipMemcpy(d_suh.p, suh_bits.data(), k * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_svh.p, svh_bits.data(), n * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_trellis.p, resident.data(), resident.size() * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemset(d_codes.p, 0x55, static_cast<size_t>(rows_padded) * code_stride));

    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
        reinterpret_cast<const shelf::bf16_t*>(d_x.p), k, d_suh.p, d_codes.p, d_scales.p, rows, k,
        code_stride, scale_stride_bytes, nullptr));
    HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(d_codes.p, d_scales.p, code_stride, scale_stride_bytes,
                                               d_trellis.p, bits, d_y.p, rows, n, k, splits, nullptr, nullptr, half, mixed ? d_blocks.p : nullptr));
    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out(d_y.p, d_svh.p, d_out.p,
                                                     shelf::kernel::Exl3OutputDType::F32, rows, n, n, splits, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<int8_t> codes(static_cast<size_t>(rows_padded) * code_stride);
    std::vector<float> scales(static_cast<size_t>(rows) * scale_stride_bytes / 4u), y(static_cast<size_t>(rows) * n), out(y.size());
    std::vector<float> y_parts(y.size() * splits);
    HIP_OK(hipMemcpy(codes.data(), d_codes.p, codes.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(scales.data(), d_scales.p, scales.size() * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(y_parts.data(), d_y.p, y_parts.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < y.size(); ++i) { float a = 0.0f; for (uint32_t z = 0; z < splits; ++z) a += y_parts[z * y.size() + i]; y[i] = a; }
    HIP_OK(hipMemcpy(out.data(), d_out.p, out.size() * 4, hipMemcpyDeviceToHost));

    const uint32_t groups_per_split = (groups + splits - 1u) / splits;
    if ((splits - 1u) * groups_per_split >= groups) {
        const uint32_t active = rows - 1u;
        const size_t stride = static_cast<size_t>(active) * n;
        Dev<uint32_t> active_rows(1u);
        HIP_OK(hipMemcpy(active_rows.p, &active, sizeof(active), hipMemcpyHostToDevice));
        std::vector<float> expected(y_parts.size(), -12345.0f), got(expected);
        HIP_OK(hipMemcpy(d_y.p, got.data(), got.size() * sizeof(float), hipMemcpyHostToDevice));
        for (uint32_t z = 0; z < splits; ++z) {
            auto dst = expected.begin() + z * stride;
            if (z * groups_per_split >= groups) std::fill_n(dst, stride, 0.0f);
            else std::copy_n(y_parts.begin() + z * y.size(), stride, dst);
        }
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(d_codes.p, d_scales.p, code_stride, scale_stride_bytes,
            d_trellis.p, bits, d_y.p, rows, n, k, splits, nullptr, active_rows.p, half, mixed ? d_blocks.p : nullptr));
        HIP_OK(hipMemcpy(got.data(), d_y.p, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        if (got != expected) {
            std::printf("FAIL empty K split rows=%u active=%u splits=%u\n", rows, active, splits);
            return false;
        }
    }

    // Mirrored float32 reference of each stage.
    size_t code_mismatch = 0;
    double worst_scale = 0.0, max_y_diff = 0.0, max_y_ref = 0.0;
    std::vector<float> ref_codes_f(static_cast<size_t>(rows) * k);
    for (uint32_t m = 0; m < rows; ++m) {
        for (uint32_t g = 0; g < groups; ++g) {
            float v[128];
            for (int t = 0; t < 128; ++t) v[t] = xf[static_cast<size_t>(m) * k + g * 128 + t] * suh[g * 128 + t];
            fwht128_f32(v);
            float peak = 0.0f;
            for (int t = 0; t < 128; ++t) { v[t] *= kInvSqrt128; peak = std::max(peak, std::fabs(v[t])); }
            const float scale = peak / 127.0f;
            worst_scale = std::max(worst_scale, std::fabs(static_cast<double>(scale) - scales[static_cast<size_t>(m) * scale_stride_bytes / 4u + g]));
            for (int t = 0; t < 128; ++t) {
                float qq = 0.0f;
                if (scale > 0.0f) qq = std::min(std::max(std::nearbyintf(v[t] / scale), -128.0f), 127.0f);
                const int8_t got = codes[static_cast<size_t>(m) * code_stride + g * 128 + t];
                if (static_cast<int>(qq) != got) ++code_mismatch;
                ref_codes_f[static_cast<size_t>(m) * k + g * 128 + t] = static_cast<float>(got);
            }
        }
    }
    // GEMM reference from the GPU codes and scales (exact int32 per group, float accumulation in group order).
    for (uint32_t m = 0; m < rows; ++m) {
        for (uint32_t nn = 0; nn < n; ++nn) {
            float acc = 0.0f;
            for (uint32_t g = 0; g < groups; ++g) {
                int32_t gi = 0;
                for (int t = 0; t < 128; ++t)
                    gi += static_cast<int32_t>(codes[static_cast<size_t>(m) * code_stride + g * 128 + t]) *
                          static_cast<int32_t>(q[static_cast<size_t>(nn) * k + g * 128 + t]);
                acc += static_cast<float>(gi) * scales[static_cast<size_t>(m) * scale_stride_bytes / 4u + g];
            }
            const float ref = acc * shelf::quantization::exl3::kExl3Int8GridStep;
            max_y_diff = std::max(max_y_diff, std::fabs(static_cast<double>(ref) - y[static_cast<size_t>(m) * n + nn]));
            max_y_ref = std::max(max_y_ref, static_cast<double>(std::fabs(ref)));
        }
    }
    const double worst_y = max_y_diff / std::max(1e-30, max_y_ref);
    // Rotate-out reference from the GPU y' and compare end to end against the ideal math.
    double max_o_diff = 0.0, max_o_ref = 0.0, worst_ideal = 0.0, ideal_norm = 0.0;
    for (uint32_t m = 0; m < rows; ++m) {
        for (uint32_t b = 0; b < n / 128u; ++b) {
            float v[128];
            for (int t = 0; t < 128; ++t) v[t] = y[static_cast<size_t>(m) * n + b * 128 + t];
            fwht128_f32(v);
            for (int t = 0; t < 128; ++t) {
                const float ref = v[t] * kInvSqrt128 * svh[b * 128 + t];
                max_o_diff = std::max(max_o_diff, std::fabs(static_cast<double>(ref) - out[static_cast<size_t>(m) * n + b * 128 + t]));
                max_o_ref = std::max(max_o_ref, static_cast<double>(std::fabs(ref)));
            }
        }
    }
    const double worst_out = max_o_diff / std::max(1e-30, max_o_ref);
    // Ideal (float64, unquantised activations): y = svh * H( S * Q . H(suh * x) ).
    std::vector<double> ideal(static_cast<size_t>(rows) * n);
    for (uint32_t m = 0; m < rows; ++m) {
        std::vector<double> xh(k);
        for (uint32_t g = 0; g < groups; ++g) {
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                for (int j = 0; j < 128; ++j)
                    s += static_cast<double>(xf[static_cast<size_t>(m) * k + g * 128 + j]) * suh[g * 128 + j] *
                         ((__builtin_popcount(i & j) & 1) ? -1.0 : 1.0);
                xh[g * 128 + i] = s / std::sqrt(128.0);
            }
        }
        std::vector<double> yy(n);
        for (uint32_t nn = 0; nn < n; ++nn) {
            double s = 0.0;
            for (uint32_t kk = 0; kk < k; ++kk) s += xh[kk] * q[static_cast<size_t>(nn) * k + kk];
            yy[nn] = s * shelf::quantization::exl3::kExl3Int8GridStep;
        }
        for (uint32_t b = 0; b < n / 128u; ++b)
            for (int i = 0; i < 128; ++i) {
                double s = 0.0;
                for (int j = 0; j < 128; ++j) s += yy[b * 128 + j] * ((__builtin_popcount(i & j) & 1) ? -1.0 : 1.0);
                ideal[static_cast<size_t>(m) * n + b * 128 + i] = s / std::sqrt(128.0) * svh[b * 128 + i];
            }
    }
    double err2 = 0.0;
    for (size_t i = 0; i < ideal.size(); ++i) {
        const double d = ideal[i] - out[i];
        err2 += d * d;
        ideal_norm += ideal[i] * ideal[i];
    }
    worst_ideal = std::sqrt(err2 / std::max(1e-30, ideal_norm));


    // Prefill (dense) path: recon must reproduce the CPU decode exactly; for the rows without a slot the row-scale
    // re-rounding and the int32 GEMM must match the CPU integer math exactly; rows with a slot must give the
    // per-group result above; rotate_out_i32 must match the float reference. The whole result is also compared with
    // the per-group path (the row scale costs a little precision).
    bool dense_pass = true;
    if (!half && !mixed) {
        const uint32_t cap = static_cast<uint32_t>(shelf::kernel::exl3_mul24_flag_cap(rows));
        Dev<int8_t> d_dense(static_cast<size_t>(n) * k);
        Dev<int8_t> d_dense_s(static_cast<size_t>(n) * k);
        Dev<float> d_rs(rows);
        Dev<int32_t> d_slots(rows);
        Dev<uint32_t> d_count(1);
        Dev<int8_t> d_codes_f(static_cast<size_t>(cap) * code_stride);
        Dev<float> d_scales_f(static_cast<size_t>(cap) * scale_stride_bytes / 4u);
        Dev<int32_t> d_acc(static_cast<size_t>(rows) * n);
        Dev<int32_t> d_acc_s(static_cast<size_t>(rows) * n);
        Dev<uint16_t> d_out_bf(static_cast<size_t>(rows) * n);
        Dev<uint16_t> d_out_bf_ref(static_cast<size_t>(rows) * n);
        Dev<float> d_y2(static_cast<size_t>(cap) * n);
        Dev<float> d_out2(static_cast<size_t>(rows) * n);
        HIP_OK(shelf::kernel::launch_exl3_mul24_recon(d_trellis.p, bits, d_dense.p, n, k, nullptr));
        HIP_OK(hipMemset(d_count.p, 0, sizeof(uint32_t)));
        {
            const std::vector<int32_t> pending(rows, shelf::kernel::kExl3RowSlotPending);
            HIP_OK(hipMemcpy(d_slots.p, pending.data(), pending.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        }
        HIP_OK(shelf::kernel::launch_exl3_mul24_rowscale_fused(
            d_codes.p, d_scales.p, d_rs.p, d_slots.p, d_count.p, d_codes_f.p, d_scales_f.p,
            rows, cap, k, code_stride, scale_stride_bytes, 0.5f, nullptr));
        HIP_OK(hipDeviceSynchronize());
        // The reference int32 accumulator is the CPU integer math on the re-rounded codes and the
        // decoded weight plane.
        std::vector<int8_t> dense(static_cast<size_t>(n) * k), codes2(codes.size());
        std::vector<int32_t> acc_ref(static_cast<size_t>(rows) * n, 0), slots(rows);
        std::vector<float> rs(rows), y2(static_cast<size_t>(rows) * n);
        uint32_t count = 0;
        HIP_OK(hipMemcpy(dense.data(), d_dense.p, dense.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(codes2.data(), d_codes.p, codes2.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(rs.data(), d_rs.p, rs.size() * 4, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(slots.data(), d_slots.p, slots.size() * 4, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&count, d_count.p, 4, hipMemcpyDeviceToHost));
        const size_t recon_bad = (dense == q) ? 0 : 1;
        size_t code_bad = 0, slot_bad = 0;
        std::vector<int8_t> codes_f(static_cast<size_t>(cap) * code_stride);
        std::vector<float> scales_f(static_cast<size_t>(cap) * scale_stride_bytes / 4u);
        HIP_OK(hipMemcpy(codes_f.data(), d_codes_f.p, codes_f.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(scales_f.data(), d_scales_f.p, scales_f.size() * 4u, hipMemcpyDeviceToHost));
        auto row_peak = [&](uint32_t m, float& peak, float& sq) {
            peak = 0.0f;
            sq = 0.0f;
            for (uint32_t g = 0; g < groups; ++g) {
                const float sg = scales[static_cast<size_t>(m) * scale_stride_bytes / 4u + g];
                peak = std::max(peak, sg);
                sq += sg * sg;
            }
        };
        uint32_t flagged_total = 0;
        for (uint32_t m = 0; m < rows; ++m) {
            float peak = 0.0f, sq = 0.0f;
            row_peak(m, peak, sq);
            if (rs[m] != peak) ++code_bad;
            if (peak > 0.0f && peak * peak > 0.5f * sq) ++flagged_total;
        }
        const uint32_t want_count = std::min(flagged_total, cap);
        if (count != want_count) ++slot_bad;
        std::vector<uint8_t> seen(want_count, 0u);
        auto cpu_row = [&](uint32_t m) {
            for (uint32_t nn = 0; nn < n; ++nn) {
                int32_t a = 0;
                for (uint32_t i = 0; i < k; ++i)
                    a += static_cast<int32_t>(codes2[static_cast<size_t>(m) * code_stride + i]) *
                         q[static_cast<size_t>(nn) * k + i];
                acc_ref[static_cast<size_t>(m) * n + nn] = a;
                y2[static_cast<size_t>(m) * n + nn] =
                    static_cast<float>(a) * rs[m] * shelf::quantization::exl3::kExl3Int8GridStep;
            }
        };
        for (uint32_t m = 0; m < rows; ++m) {
            float peak = 0.0f, sq = 0.0f;
            row_peak(m, peak, sq);
            const bool want_flag = peak > 0.0f && peak * peak > 0.5f * sq;
            const int32_t slot = slots[m];
            if (slot >= 0) {
                if (!want_flag || static_cast<uint32_t>(slot) >= want_count || seen[slot]) {
                    ++slot_bad;
                } else {
                    seen[slot] = 1u;
                    if (std::memcmp(codes_f.data() + static_cast<size_t>(slot) * code_stride,
                                    codes.data() + static_cast<size_t>(m) * code_stride, k) != 0)
                        ++code_bad;
                    if (std::memcmp(scales_f.data() +
                                        static_cast<size_t>(slot) * scale_stride_bytes / 4u,
                                    scales.data() +
                                        static_cast<size_t>(m) * scale_stride_bytes / 4u,
                                    static_cast<size_t>(groups) * 4u) != 0)
                        ++code_bad;
                }
                cpu_row(m);
                continue;
            }
            if (want_flag && count < cap) ++slot_bad;
            if (!want_flag && slot != -1) ++slot_bad;
            for (uint32_t i = 0; i < k; ++i) {
                const int8_t c0 = codes[static_cast<size_t>(m) * code_stride + i];
                int8_t want = c0;
                if (peak > 0.0f) {
                    const float ratio = scales[static_cast<size_t>(m) * scale_stride_bytes / 4u + i / 128u] / peak;
                    if (ratio != 1.0f) want = static_cast<int8_t>(static_cast<int>(std::nearbyintf(static_cast<float>(c0) * ratio)));
                }
                // GPU codes were re-rounded in place; the reference must match them.
                if (codes2[static_cast<size_t>(m) * code_stride + i] != want) ++code_bad;
            }
            cpu_row(m);
        }
        for (uint32_t s = 0; s < want_count; ++s)
            if (!seen[s]) ++slot_bad;
        HIP_OK(hipMemcpy(d_acc.p, acc_ref.data(), acc_ref.size() * 4u, hipMemcpyHostToDevice));
        // The production tile (preshuffled 64-K weight plane) must reproduce the reference int32
        // accumulator exactly, and its fused epilogue must reproduce rotate_out_i32 + the flagged fixup.
        // The tile needs n % 256 and k % 64; the fused form is compared where the reference rotate-out
        // takes its float4 form (rows >= kRotateOutF4MinRows), i.e. the same epilogue.
        const bool super64_ok = (n % 256u) == 0u && (k % 64u) == 0u;
        const bool fused_cmp = super64_ok && rows >= 512u;
        if (super64_ok) {
            HIP_OK(shelf::kernel::launch_exl3_mul24_recon_super64(d_trellis.p, bits, d_dense_s.p, n, k, nullptr));
            HIP_OK(shelf::kernel::launch_exl3_mul24_prefill_super64(
                d_codes.p, d_dense_s.p, d_acc_s.p, rows, n, k, nullptr));
        }
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(d_codes_f.p, d_scales_f.p, code_stride, scale_stride_bytes,
                                                   d_trellis.p, bits, d_y2.p, cap, n, k, 1u, nullptr, d_count.p));
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out_i32(
            d_acc.p, d_rs.p, d_slots.p, d_y2.p, d_svh.p, d_out2.p, shelf::kernel::Exl3OutputDType::F32, rows, n, n,
            nullptr));
        if (fused_cmp) {
            HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out_i32(
                d_acc.p, d_rs.p, d_slots.p, d_y2.p, d_svh.p, d_out_bf_ref.p,
                shelf::kernel::Exl3OutputDType::BF16, rows, n, n, nullptr));
            HIP_OK(shelf::kernel::launch_exl3_mul24_prefill_super64_fused(
                d_codes.p, d_dense_s.p, d_rs.p, d_slots.p, d_svh.p, d_out_bf.p, n, rows, n, k, nullptr));
            HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out_i32_flagged(
                d_rs.p, d_slots.p, d_y2.p, d_svh.p, d_out_bf.p, rows, n, n, nullptr));
        }
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> out2(static_cast<size_t>(rows) * n);
        HIP_OK(hipMemcpy(out2.data(), d_out2.p, out2.size() * 4, hipMemcpyDeviceToHost));
        size_t acc_super_bad = 0, fused_bad = 0, flagged_bad = 0;
        if (super64_ok) {
            std::vector<int32_t> acc_s(static_cast<size_t>(rows) * n);
            HIP_OK(hipMemcpy(acc_s.data(), d_acc_s.p, acc_s.size() * 4, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < acc_ref.size(); ++i)
                if (acc_ref[i] != acc_s[i]) ++acc_super_bad;
        }
        if (fused_cmp) {
            std::vector<uint16_t> out_bf(static_cast<size_t>(rows) * n), out_bf_ref(out_bf.size());
            HIP_OK(hipMemcpy(out_bf.data(), d_out_bf.p, out_bf.size() * 2, hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(out_bf_ref.data(), d_out_bf_ref.p, out_bf_ref.size() * 2, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < out_bf.size(); ++i)
                if (out_bf[i] != out_bf_ref[i]) ++fused_bad;
        }
        for (uint32_t m = 0; m < rows; ++m) {
            if (slots[m] < 0) continue;
            float row_max = 0.0f;
            for (uint32_t nn = 0; nn < n; ++nn) row_max = std::max(row_max, std::fabs(out[static_cast<size_t>(m) * n + nn]));
            for (uint32_t nn = 0; nn < n; ++nn)
                if (std::fabs(out2[static_cast<size_t>(m) * n + nn] - out[static_cast<size_t>(m) * n + nn]) > 1e-4f * row_max) ++flagged_bad;
        }
        double d2 = 0.0, r2 = 0.0, g2 = 0.0, gn = 0.0;
        for (uint32_t m = 0; m < rows; ++m) {
            for (uint32_t b = 0; b < n / 128u; ++b) {
                float v[128];
                for (int t = 0; t < 128; ++t) v[t] = y2[static_cast<size_t>(m) * n + b * 128 + t];
                fwht128_f32(v);
                for (int t = 0; t < 128; ++t) {
                    const size_t idx = static_cast<size_t>(m) * n + b * 128 + t;
                    g2 += (out[idx] - out2[idx]) * static_cast<double>(out[idx] - out2[idx]);
                    gn += static_cast<double>(out[idx]) * out[idx];
                    if (slots[m] >= 0) continue;
                    const float ref = v[t] * kInvSqrt128 * svh[b * 128 + t];
                    d2 += (ref - out2[idx]) * static_cast<double>(ref - out2[idx]);
                    r2 += static_cast<double>(ref) * ref;
                }
            }
        }
        const double out_rel = std::sqrt(d2 / std::max(1e-30, r2));
        const double vs_group = std::sqrt(g2 / std::max(1e-30, gn));
        dense_pass = recon_bad == 0 && code_bad == 0 && slot_bad == 0 && flagged_bad == 0 &&
                     acc_super_bad == 0 && fused_bad == 0 && out_rel < 1e-5 && vs_group < 0.05;
        std::printf("  dense: recon_bad=%zu code_bad=%zu acc_super_bad=%zu fused_bad=%zu slot_bad=%zu flagged_bad=%zu flagged_rows=%u out_rel=%.3g vs_group_rel_l2=%.4f %s\n",
                    recon_bad, code_bad, acc_super_bad, fused_bad, slot_bad, flagged_bad, count, out_rel, vs_group, dense_pass ? "PASS" : "FAIL");
    }

    const bool ok = dense_pass && code_mismatch == 0 && worst_scale == 0.0 && worst_y < 1e-5 && worst_out < 1e-5 && worst_ideal < 0.02;
    std::printf("%s rows=%u n=%u k=%u: code_mismatch=%zu scale_err=%.3g gemm_rel=%.3g out_rel=%.3g ideal_rel_l2=%.4f\n",
                ok ? "PASS" : "FAIL", rows, n, k, code_mismatch, worst_scale, worst_y, worst_out, worst_ideal);
    return ok;
}

bool bench_case(uint32_t rows, uint32_t n, uint32_t k, uint32_t bits) {
    const uint32_t kt = k / 16u, nt = n / 16u;
    const uint32_t code_stride = k, groups = k / 128u;
    const uint32_t scale_stride_bytes = ((groups * 4u) + 15u) & ~15u;
    Dev<uint16_t> d_trellis(static_cast<size_t>(kt) * nt * 16u * bits);
    Dev<int8_t> d_codes(static_cast<size_t>(((rows + 15) / 16) * 16) * code_stride);
    Dev<float> d_scales(static_cast<size_t>(rows) * scale_stride_bytes / 4u), d_y(static_cast<size_t>(rows) * n * 16u);
    const uint32_t splits = shelf::kernel::exl3_mul24_gemm_splits(rows, n, k, 1u << 20, bits);
    HIP_OK(hipMemset(d_trellis.p, 0x5A, static_cast<size_t>(kt) * nt * 16u * bits * 2));
    HIP_OK(hipMemset(d_codes.p, 1, static_cast<size_t>(((rows + 15) / 16) * 16) * code_stride));
    HIP_OK(hipMemset(d_scales.p, 0, static_cast<size_t>(rows) * scale_stride_bytes));
    hipEvent_t a, b;
    (void)hipEventCreate(&a); (void)hipEventCreate(&b);
    for (int i = 0; i < 5; ++i)
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(d_codes.p, d_scales.p, code_stride, scale_stride_bytes, d_trellis.p, bits, d_y.p, rows, n, k, splits, nullptr));
    (void)hipEventRecord(a);
    const int iters = 50;
    for (int i = 0; i < iters; ++i)
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(d_codes.p, d_scales.p, code_stride, scale_stride_bytes, d_trellis.p, bits, d_y.p, rows, n, k, splits, nullptr));
    (void)hipEventRecord(b); (void)hipEventSynchronize(b);
    float ms = 0; (void)hipEventElapsedTime(&ms, a, b); ms /= iters;
    const double bytes = static_cast<double>(kt) * nt * 32.0 * bits;
    const double wps = static_cast<double>(n) * k;
    std::printf("BENCH splits=%u rows=%4u n=%6u k=%5u bits=%u: %.3f ms  weights %.1f GB/s  %.1f Gweights/s  %.2f TOPS(int8)\n",
                splits, rows, n, k, bits, ms, bytes / ms / 1e6, wps / ms / 1e6, 2.0 * wps * rows / ms / 1e9);
    return true;
}

bool checkpoint_gemm(const char* directory, const char* name) {
    namespace bundle = shelf::quantization::bundle;
    namespace codec = shelf::quantization::exl3;
    auto source = bundle::synthesize_hf_quantized_source(directory, {name}, true);
    if (!source.ok()) { std::fprintf(stderr, "%s\n", source.status().message().c_str()); return false; }
    auto reader = bundle::QuantizedModelReader::open_hf_source(source.release(), true);
    if (!reader.ok()) { std::fprintf(stderr, "%s\n", reader.status().message().c_str()); return false; }
    auto view = reader.value().resolve(name);
    if (!view.ok() || view.value().encoding != bundle::QuantizedEncoding::Exl3) return false;
    const auto& v = view.value();
    const uint32_t n = v.logical_shape[0], k = v.logical_shape[1];
    auto arena = shelf::gpu::GpuArena::create(0, v.codes.size + (k+n)*2u + v.row_blocks.size()*16u + 65536u);
    if (!arena.ok()) return false;
    auto loaded = shelf::weights::load_quantized_matrix(reader.value(), name, arena.value(), nullptr, {});
    if (!loaded.ok()) { std::fprintf(stderr, "%s\n", loaded.status().message().c_str()); return false; }
    const auto& w = loaded.value();
    const auto* data = static_cast<const uint16_t*>(v.codes.data);
    std::vector<int8_t> q(size_t(k)*n);
    const bool valid = v.row_blocks.empty() ?
        codec::exl3_decode_int8_rate_x2(data, k/16u, n/16u, 2*w.exl3_ka+w.exl3_half, q.data(), 4) :
        codec::exl3_decode_int8_row_blocks(data, k, n, v.row_blocks.data(), v.row_blocks.size(), v.codes.size/4u, q.data(), 4);
    if (!valid) return false;
    std::vector<int8_t> x(k);
    for (uint32_t i = 0; i < k; ++i) x[i] = static_cast<int>(i * 37u % 15u) - 7;
    std::vector<float> scale(k/128u, 1.0f), output(n);
    Dev<int8_t> dx(k);
    Dev<float> ds(scale.size()), dy(n);
    HIP_OK(hipMemcpy(dx.p, x.data(), k, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(ds.p, scale.data(), scale.size()*sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(dx.p, ds.p, k, scale.size()*sizeof(float),
        w.codes.data<uint16_t>(), w.exl3_ka, dy.p, 1, n, k, 1, nullptr, nullptr, w.exl3_half,
        w.exl3_rate_blocks.ndim() ? w.exl3_rate_blocks.data<codec::RateBlock>() : nullptr));
    HIP_OK(hipMemcpy(output.data(), dy.p, n*sizeof(float), hipMemcpyDeviceToHost));
    for (uint32_t r = 0; r < n; ++r) {
        int64_t dot = 0;
        for (uint32_t c = 0; c < k; ++c) dot += x[c] * q[size_t(r)*k+c];
        if (output[r] != float(dot)*codec::kExl3Int8GridStep) return false;
    }
    return arena.value().shutdown().ok();
}

}
