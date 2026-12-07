#include <shelf/kernels/fused/exl3/rotate_out.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/exl3/row_prepare.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/core/memory/types.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/weight_loader.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define HIP_OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("HIP error %d at %s:%d\n", static_cast<int>(e_), __FILE__, __LINE__); return false; } } while (0)

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void fwht128_f32(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int t = 0; t < 128; ++t)
            if (!(t & h)) {
                const float a = v[t], b = v[t | h];
                v[t] = a + b;
                v[t | h] = a - b;
            }
}

template <typename T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { (void)hipMalloc(&p, n * sizeof(T)); }
    ~Dev() { (void)hipFree(p); }
    Dev(const Dev&) = delete;
};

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

bool run_case(uint32_t rows, uint32_t n, uint32_t k, uint32_t bits, uint32_t seed, uint32_t splits = 1u, bool half = false, bool mixed = false) {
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



bool super64_tail_parity() {
    constexpr uint32_t padded = 2176, n = 512, k = 128, stride = n + 16;
    std::mt19937 rng(2401u);
    std::vector<int8_t> codes(padded * k), weights(n * k);
    std::vector<float> scales(padded);
    std::vector<int32_t> slots(padded);
    std::vector<uint16_t> svh(n, 0x3c00u);
    for (auto& v : codes) v = static_cast<int8_t>(rng());
    for (auto& v : weights) v = static_cast<int8_t>(rng());
    for (uint32_t m = 0; m < padded; ++m) {
        scales[m] = static_cast<float>(m + 1u) / padded;
        slots[m] = m % 7u == 1u ? 0 : -1;
    }
    Dev<int8_t> a(codes.size()), w(weights.size());
    Dev<float> rs(padded);
    Dev<int32_t> sl(padded), acc(padded * n);
    Dev<uint16_t> signs(n), out(padded * stride);
    HIP_OK(hipMemcpy(a.p, codes.data(), codes.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(w.p, weights.data(), weights.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(rs.p, scales.data(), padded * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(sl.p, slots.data(), padded * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(signs.p, svh.data(), n * sizeof(uint16_t), hipMemcpyHostToDevice));
    std::vector<int32_t> ref_acc(padded * n), got_acc(ref_acc.size());
    std::vector<uint16_t> ref_out(padded * stride), got_out(ref_out.size());
    auto run = [&](uint32_t rows, auto& host_acc, auto& host_out) {
        HIP_OK(hipMemset(acc.p, 0x55, host_acc.size() * sizeof(int32_t)));
        HIP_OK(hipMemset(out.p, 0x55, host_out.size() * sizeof(uint16_t)));
        HIP_OK(shelf::kernel::launch_exl3_mul24_prefill_super64(a.p, w.p, acc.p, rows, n, k, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_prefill_super64_fused(
            a.p, w.p, rs.p, sl.p, signs.p, out.p, stride, rows, n, k, nullptr));
        HIP_OK(hipMemcpy(host_acc.data(), acc.p, host_acc.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(host_out.data(), out.p, host_out.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        return true;
    };
    if (!run(padded, ref_acc, ref_out)) return false;
    for (uint32_t rows : {1u, 127u, 129u, 255u, 2156u}) {
        if (!run(rows, got_acc, got_out)) return false;
        for (size_t i = 0; i < got_acc.size(); ++i)
            if (got_acc[i] != (i / n < rows ? ref_acc[i] : 0x55555555)) {
                std::printf("FAIL super64 int32 rows=%u index=%zu\n", rows, i);
                return false;
            }
        for (size_t i = 0; i < got_out.size(); ++i) {
            const auto m = i / stride;
            const auto expected = m < rows && i % stride < n && slots[m] < 0 ? ref_out[i] : 0x5555;
            if (got_out[i] != expected) {
                std::printf("FAIL super64 BF16 rows=%u index=%zu\n", rows, i);
                return false;
            }
        }
    }
    return true;
}

bool row_parity(uint32_t bits, uint32_t n = 1024u, uint32_t k = 5120u, uint32_t capacity = 1024u) {
    constexpr uint32_t rows = 8u;
    for (uint32_t scratch_rows : {8u, 16u, 32u, 48u, 64u, 1024u}) {
        const uint32_t one = shelf::kernel::exl3_mul24_gemm_splits(1u, n, k, scratch_rows, bits);
        for (uint32_t count = 2u; count <= std::min(16u, scratch_rows); ++count) {
            if (one != shelf::kernel::exl3_mul24_gemm_splits(count, n, k, scratch_rows, bits)) return false;
        }
    }
    const uint32_t scale_stride = ((k / 128u * 4u) + 15u) & ~15u;
    std::mt19937 rng(123456u + bits);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<uint16_t> input(rows * k), suh(k), svh(n);
    for (auto& x : input) x = shelf::f32_to_bf16_rne(dist(rng));
    for (auto& x : suh) x = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    for (auto& x : svh) x = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    std::vector<uint16_t> weights(static_cast<size_t>(n) * k * bits / 16u);
    for (auto& x : weights) x = static_cast<uint16_t>(rng());
    const uint32_t splits = shelf::kernel::exl3_mul24_gemm_splits(rows, n, k, capacity, bits);
    if (splits != shelf::kernel::exl3_mul24_gemm_splits(1u, n, k, capacity, bits)) return false;
    Dev<uint16_t> dx(rows * k), dsuh(k), dsvh(n), dw(weights.size());
    Dev<int8_t> codes(rows * k);
    Dev<float> scales(rows * scale_stride / 4u), accum(static_cast<size_t>(splits) * rows * n), out(rows * n);
    HIP_OK(hipMemcpy(dx.p, input.data(), input.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsuh.p, suh.data(), k * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsvh.p, svh.data(), n * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dw.p, weights.data(), weights.size() * 2u, hipMemcpyHostToDevice));
    auto launch = [&](uint32_t count, const uint16_t* x) {
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(reinterpret_cast<const shelf::bf16_t*>(x), k, dsuh.p, codes.p, scales.p, count, k, k, scale_stride, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(codes.p, scales.p, k, scale_stride, dw.p, bits, accum.p, count, n, k, splits, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out(accum.p, dsvh.p, out.p, shelf::kernel::Exl3OutputDType::F32, count, n, n, splits, nullptr));
        return true;
    };
    if (!launch(rows, dx.p)) return false;
    std::vector<float> batch(rows * n), single(n);
    HIP_OK(hipMemcpy(batch.data(), out.p, batch.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (uint32_t row = 0; row < rows; ++row) {
        if (!launch(1u, dx.p + static_cast<size_t>(row) * k)) return false;
        HIP_OK(hipMemcpy(single.data(), out.p, n * sizeof(float), hipMemcpyDeviceToHost));
        if (std::memcmp(single.data(), batch.data() + static_cast<size_t>(row) * n, n * sizeof(float)) != 0) {
            std::printf("FAIL row parity bits=%u row=%u\n", bits, row);
            return false;
        }
    }
    std::printf("PASS row parity bits=%u splits=%u\n", bits, splits);
    return true;
}


__global__ void fill_head_trellis(uint32_t* words, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t x = static_cast<uint32_t>(i) * 747796405u + 2891336453u;
        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
        words[i] = (x >> 22u) ^ x;
    }
}

// Rows 17..64 share one split count per shape (so a row's K-sum order does not depend on how many rows are batched),
// the count fits the scratch, and wider launches stay unsplit.
bool mid_row_splits_constant(uint32_t bits, uint32_t n, uint32_t k) {
    const uint32_t first = shelf::kernel::exl3_mul24_gemm_splits(17u, n, k, 1u << 20, bits);
    if (first < 2u) return false;
    for (uint32_t rows = 18u; rows <= 64u; ++rows)
        if (shelf::kernel::exl3_mul24_gemm_splits(rows, n, k, 1u << 20, bits) != first) return false;
    for (uint32_t rows = 17u; rows <= 64u; ++rows) {
        const uint32_t fit = shelf::kernel::exl3_mul24_gemm_splits(rows, n, k, 3u * rows, bits);
        if (fit > 3u) return false;
    }
    if (shelf::kernel::exl3_mul24_gemm_splits(65u, n, k, 1u << 20, bits) != 1u) return false;
    std::printf("PASS mid-row splits n=%u k=%u splits=%u\n", n, k, first);
    return true;
}

bool head_row_parity() {
    constexpr uint32_t rows = 8u, n = 248320u, k = 5120u, bits = 6u, scale_stride = 160u;
    shelf::weights::MatrixWeight weight;
    weight.encoding = shelf::weights::MatrixEncoding::Exl3;
    weight.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    weight.rows = n;
    weight.cols = k;
    shelf::weights::Exl3LinearShape shape;
    shelf::weights::note_exl3_int8_decode_accum(weight, shape);
    const uint32_t scratch_rows = static_cast<uint32_t>(shape.max_int8_decode_accum_bytes / (n * sizeof(float)));
    const uint32_t splits = shelf::kernel::exl3_mul24_gemm_splits(1u, n, k, scratch_rows);
    if (splits != shelf::kernel::exl3_mul24_gemm_splits(rows, n, k, scratch_rows)) return false;
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<uint16_t> input(rows * k), ones(std::max(k, n), 0x3c00u);
    for (uint32_t i = 0; i < k; ++i) input[i] = shelf::f32_to_bf16_rne(dist(rng));
    for (uint32_t row = 1; row < rows; ++row)
        std::copy_n(input.data(), k, input.data() + static_cast<size_t>(row) * k);
    const size_t words = static_cast<size_t>(n) * k * bits / 32u;
    Dev<uint16_t> dx(input.size()), ds(ones.size());
    Dev<uint32_t> dw(words);
    Dev<int8_t> codes(rows * k);
    Dev<float> scales(rows * scale_stride / 4u), accum(static_cast<size_t>(rows) * n * splits), out(static_cast<size_t>(rows) * n);
    HIP_OK(hipMemcpy(dx.p, input.data(), input.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(ds.p, ones.data(), ones.size() * 2u, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(fill_head_trellis, dim3(4096), dim3(256), 0, nullptr, dw.p, words);
    HIP_OK(hipGetLastError());
    auto launch = [&](uint32_t count) {
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(reinterpret_cast<const shelf::bf16_t*>(dx.p), k, ds.p, codes.p, scales.p, count, k, k, scale_stride, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(codes.p, scales.p, k, scale_stride, reinterpret_cast<uint16_t*>(dw.p), bits, accum.p, count, n, k, splits, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out(accum.p, ds.p, out.p, shelf::kernel::Exl3OutputDType::F32, count, n, n, splits, nullptr));
        return true;
    };
    std::vector<float> one(n), batch(static_cast<size_t>(rows) * n);
    if (!launch(1u)) return false;
    HIP_OK(hipMemcpy(one.data(), out.p, n * sizeof(float), hipMemcpyDeviceToHost));
    if (!launch(rows)) return false;
    HIP_OK(hipMemcpy(batch.data(), out.p, batch.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (uint32_t row = 0; row < rows; ++row)
        if (std::memcmp(one.data(), batch.data() + static_cast<size_t>(row) * n, n * sizeof(float)) != 0) return false;
    std::printf("PASS head row parity splits=%u scratch_rows=%u\n", splits, scratch_rows);
    return true;
}

bool rowprepare_deterministic(uint32_t rows, uint32_t k, uint32_t flag_stride) {
    const uint32_t cap = static_cast<uint32_t>(shelf::kernel::exl3_mul24_flag_cap(rows));
    const uint32_t groups = k / 128u;
    const uint32_t code_stride = (k + 15u) & ~15u;
    const uint32_t scale_stride_bytes = ((groups * 4u) + 15u) & ~15u;
    const uint32_t scale_stride_floats = scale_stride_bytes / 4u;

    std::mt19937 rng(20261130u + rows + flag_stride);
    std::uniform_int_distribution<int> cd(-127, 127);
    std::vector<int8_t> codes_init(static_cast<size_t>(rows) * code_stride);
    for (auto& v : codes_init) v = static_cast<int8_t>(cd(rng));
    std::vector<float> scales(static_cast<size_t>(rows) * scale_stride_floats, 0.0f);
    std::vector<uint8_t> is_flagged(rows, 0u);
    uint32_t flagged_total = 0u;
    for (uint32_t m = 0u; m < rows; ++m) {
        for (uint32_t g = 0u; g < groups; ++g)
            scales[static_cast<size_t>(m) * scale_stride_floats + g] = 0.05f + 0.001f * static_cast<float>((m + g) % 17u);
        if ((m % flag_stride) == 1u) {
            const uint32_t spike_g = (m * 7u + 3u) % groups;
            scales[static_cast<size_t>(m) * scale_stride_floats + spike_g] = 10.0f;
            is_flagged[m] = 1u;
            ++flagged_total;
        }
    }
    const uint32_t want_count = std::min(flagged_total, cap);

    Dev<int8_t> d_codes(codes_init.size());
    Dev<float> d_scales(scales.size());
    Dev<float> d_rs(rows);
    Dev<int32_t> d_slots(rows);
    Dev<uint32_t> d_count(1);
    Dev<int8_t> d_codes_f(static_cast<size_t>(cap) * code_stride);
    Dev<float> d_scales_f(static_cast<size_t>(cap) * scale_stride_floats);
    auto validate = [&](uint32_t r, uint32_t c, uint32_t width, uint32_t cs, uint32_t ss) {
        return shelf::kernel::launch_exl3_mul24_rowscale_fused(
            d_codes.p, d_scales.p, d_rs.p, d_slots.p, d_count.p, d_codes_f.p, d_scales_f.p,
            r, c, width, cs, ss, 0.5f, nullptr);
    };
    if (validate(0, 0, 0, 0, 0) != hipSuccess || validate(rows, 0, k, code_stride, scale_stride_bytes) != hipErrorInvalidValue ||
        validate(rows, cap, k - 1, code_stride, scale_stride_bytes) != hipErrorInvalidValue ||
        validate(rows, cap, k, k - 16, scale_stride_bytes) != hipErrorInvalidValue ||
        validate(rows, cap, k, code_stride, (groups - 1) * 4) != hipErrorInvalidValue) return false;
    HIP_OK(hipMemcpy(d_scales.p, scales.data(), scales.size() * sizeof(float), hipMemcpyHostToDevice));

    std::vector<int8_t> ref_codes(codes_init.size());
    std::vector<float> ref_rs(rows);
    std::vector<int32_t> ref_slots(rows);
    std::vector<int8_t> ref_codes_f(static_cast<size_t>(cap) * code_stride);
    std::vector<float> ref_scales_f(static_cast<size_t>(cap) * scale_stride_floats);
    uint32_t ref_count = 0u;

    constexpr int kRepeats = 16;
    for (int rep = 0; rep < kRepeats; ++rep) {
        HIP_OK(hipMemcpy(d_codes.p, codes_init.data(), codes_init.size(), hipMemcpyHostToDevice));
        HIP_OK(hipMemset(d_count.p, 0, sizeof(uint32_t)));
        {
            const std::vector<int32_t> pending(rows, shelf::kernel::kExl3RowSlotPending);
            HIP_OK(hipMemcpy(d_slots.p, pending.data(), pending.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        }
        HIP_OK(hipMemset(d_codes_f.p, 0, static_cast<size_t>(cap) * code_stride));
        HIP_OK(hipMemset(d_scales_f.p, 0, static_cast<size_t>(cap) * scale_stride_floats * sizeof(float)));
        HIP_OK(shelf::kernel::launch_exl3_mul24_rowscale_fused(
            d_codes.p, d_scales.p, d_rs.p, d_slots.p, d_count.p, d_codes_f.p, d_scales_f.p,
            rows, cap, k, code_stride, scale_stride_bytes, 0.5f, nullptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<int8_t> got_codes(codes_init.size());
        std::vector<float> got_rs(rows);
        std::vector<int32_t> got_slots(rows);
        std::vector<int8_t> got_codes_f(static_cast<size_t>(cap) * code_stride);
        std::vector<float> got_scales_f(static_cast<size_t>(cap) * scale_stride_floats);
        uint32_t got_count = 0u;
        HIP_OK(hipMemcpy(got_codes.data(), d_codes.p, got_codes.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_rs.data(), d_rs.p, got_rs.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_slots.data(), d_slots.p, got_slots.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&got_count, d_count.p, sizeof(uint32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_codes_f.data(), d_codes_f.p, got_codes_f.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got_scales_f.data(), d_scales_f.p, got_scales_f.size() * sizeof(float), hipMemcpyDeviceToHost));

        if (rep == 0) {
            if (got_count != want_count) {
                std::printf("FAIL rowprepare_deterministic count=%u want=%u\n", got_count, want_count);
                return false;
            }
            uint32_t next_slot = 0u;
            for (uint32_t m = 0u; m < rows; ++m) {
                const int32_t want_slot = (is_flagged[m] && next_slot < cap)
                    ? static_cast<int32_t>(next_slot++)
                    : -1;
                if (got_slots[m] != want_slot) {
                    std::printf("FAIL rowprepare_deterministic row=%u slot=%d want=%d\n", m, got_slots[m], want_slot);
                    return false;
                }
                if (want_slot >= 0) {
                    if (std::memcmp(got_codes_f.data() + static_cast<size_t>(want_slot) * code_stride,
                                    codes_init.data() + static_cast<size_t>(m) * code_stride, k) != 0 ||
                        std::memcmp(got_scales_f.data() + static_cast<size_t>(want_slot) * scale_stride_floats,
                                    scales.data() + static_cast<size_t>(m) * scale_stride_floats,
                                    static_cast<size_t>(groups) * sizeof(float)) != 0) {
                        std::printf("FAIL rowprepare_deterministic payload mismatch row=%u slot=%d\n", m, want_slot);
                        return false;
                    }
                }
            }
            ref_count = got_count;
            ref_slots = std::move(got_slots);
            ref_rs = std::move(got_rs);
            ref_codes = std::move(got_codes);
            ref_codes_f = std::move(got_codes_f);
            ref_scales_f = std::move(got_scales_f);
        } else {
            if (got_count != ref_count || got_slots != ref_slots || got_rs != ref_rs ||
                got_codes != ref_codes || got_codes_f != ref_codes_f || got_scales_f != ref_scales_f) {
                std::printf("FAIL rowprepare_deterministic non-deterministic at rep=%d\n", rep);
                return false;
            }
        }
    }
    std::printf("PASS rowprepare_deterministic rows=%u k=%u flagged=%u cap=%u\n",
                rows, k, flagged_total, cap);
    return true;
}

bool test_fused_rotate_quantize_rowscale(uint32_t rows, uint32_t k, uint32_t seed) {
    const uint32_t groups = k / 128u;
    const uint32_t code_stride = k;
    const uint32_t scale_stride_bytes = ((groups * 4u) + 15u) & ~15u;
    const uint32_t scale_stride_floats = scale_stride_bytes / 4u;
    const uint32_t cap = static_cast<uint32_t>(shelf::kernel::exl3_mul24_flag_cap(rows));
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x(static_cast<size_t>(rows) * k), suh(k);
    for (auto& v : x) v = shelf::f32_to_bf16_rne(nd(rng));
    for (uint32_t m = 2u; m < rows; m += 3u) {
        for (uint32_t c = 128u; c < 256u; ++c) {
            x[static_cast<size_t>(m) * k + c] = shelf::f32_to_bf16_rne(nd(rng) * 300.0f);
        }
    }
    for (auto& s : suh) {
        const _Float16 h = static_cast<_Float16>((rng() & 1u) ? 1.0f : -1.0f);
        std::memcpy(&s, &h, sizeof(s));
    }

    Dev<uint16_t> d_x(x.size()), d_suh(k);
    HIP_OK(hipMemcpy(d_x.p, x.data(), x.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh.p, suh.data(), k * 2u, hipMemcpyHostToDevice));

    Dev<int8_t> c_ref(static_cast<size_t>(rows) * code_stride), c_fused(static_cast<size_t>(rows) * code_stride);
    Dev<float> s_ref(static_cast<size_t>(rows) * scale_stride_floats), s_fused(static_cast<size_t>(rows) * scale_stride_floats);
    Dev<float> rs_ref(rows), rs_fused(rows);
    Dev<int32_t> sl_ref(rows), sl_fused(rows);
    Dev<uint32_t> cnt_ref(1), cnt_fused(1);
    Dev<int8_t> cf_ref(static_cast<size_t>(cap) * code_stride), cf_fused(static_cast<size_t>(cap) * code_stride);
    Dev<float> sf_ref(static_cast<size_t>(cap) * scale_stride_floats), sf_fused(static_cast<size_t>(cap) * scale_stride_floats);

    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
        reinterpret_cast<const shelf::bf16_t*>(d_x.p), k, d_suh.p, c_ref.p, s_ref.p,
        rows, k, code_stride, scale_stride_bytes, nullptr, cnt_ref.p, sl_ref.p));
    HIP_OK(shelf::kernel::launch_exl3_mul24_rowscale_fused(
        c_ref.p, s_ref.p, rs_ref.p, sl_ref.p, cnt_ref.p, cf_ref.p, sf_ref.p,
        rows, cap, k, code_stride, scale_stride_bytes, 0.5f, nullptr));

    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize_rowscale(
        reinterpret_cast<const shelf::bf16_t*>(d_x.p), k, d_suh.p, c_fused.p, s_fused.p,
        rs_fused.p, sl_fused.p, cnt_fused.p, cf_fused.p, sf_fused.p,
        rows, cap, k, code_stride, scale_stride_bytes, 0.5f, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<int8_t> hc_ref(static_cast<size_t>(rows) * code_stride), hc_fused(static_cast<size_t>(rows) * code_stride);
    std::vector<float> hrs_ref(rows), hrs_fused(rows);
    std::vector<int32_t> hsl_ref(rows), hsl_fused(rows);
    uint32_t n_ref = 0, n_fused = 0;
    HIP_OK(hipMemcpy(hc_ref.data(), c_ref.p, hc_ref.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(hc_fused.data(), c_fused.p, hc_fused.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(hrs_ref.data(), rs_ref.p, rows * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(hrs_fused.data(), rs_fused.p, rows * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(hsl_ref.data(), sl_ref.p, rows * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(hsl_fused.data(), sl_fused.p, rows * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&n_ref, cnt_ref.p, 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&n_fused, cnt_fused.p, 4u, hipMemcpyDeviceToHost));

    std::vector<int8_t> hcf_ref(static_cast<size_t>(cap) * code_stride), hcf_fused(static_cast<size_t>(cap) * code_stride);
    std::vector<float> hsf_ref(static_cast<size_t>(cap) * scale_stride_floats), hsf_fused(static_cast<size_t>(cap) * scale_stride_floats);
    HIP_OK(hipMemcpy(hcf_ref.data(), cf_ref.p, hcf_ref.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(hcf_fused.data(), cf_fused.p, hcf_fused.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(hsf_ref.data(), sf_ref.p, hsf_ref.size() * 4u, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(hsf_fused.data(), sf_fused.p, hsf_fused.size() * 4u, hipMemcpyDeviceToHost));

    bool ok = hc_ref == hc_fused && hrs_ref == hrs_fused && hsl_ref == hsl_fused &&
              n_ref == cap && n_ref == n_fused;
    for (uint32_t m = 0; m < rows && ok; ++m) {
        if ((hsl_ref[m] >= 0) != (hsl_fused[m] >= 0)) { ok = false; break; }
        if (hsl_ref[m] >= 0) {
            const int32_t sr = hsl_ref[m], sf = hsl_fused[m];
            if (std::memcmp(hcf_ref.data() + static_cast<size_t>(sr) * code_stride,
                            hcf_fused.data() + static_cast<size_t>(sf) * code_stride, k) != 0 ||
                std::memcmp(hsf_ref.data() + static_cast<size_t>(sr) * scale_stride_floats,
                            hsf_fused.data() + static_cast<size_t>(sf) * scale_stride_floats,
                            static_cast<size_t>(groups) * 4u) != 0) {
                ok = false;
            }
        }
    }
    std::printf("fused_rotate_quantize_rowscale rows=%u k=%u count=%u: %s\n", rows, k, n_fused, ok ? "PASS" : "FAIL");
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

bool test_8a8_rb32_and_super64_gemmd(uint32_t rows, uint32_t n, uint32_t k, uint32_t out_stride, uint32_t seed, uint32_t rate_x2 = 8u, bool mixed = false) {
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

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--checkpoint") == 0)
        return checkpoint_gemm(argv[2], argv[3]) ? 0 : 1;
    if (argc != 1) return 1;
    bool ok = true;
    if (std::getenv("EXL3_BENCH")) {
        for (uint32_t rows : {1u, 4u, 16u, 64u, 256u, 600u}) { bench_case(rows, 17408, 5120, 4); }
        bench_case(1, 5120, 17408, 4); bench_case(600, 5120, 17408, 4); bench_case(1, 12288, 5120, 4); bench_case(1, 248320, 5120, 6);
        return 0;
    }
    ok &= super64_tail_parity();
    ok &= row_parity(4u);
    ok &= row_parity(6u);
    ok &= row_parity(4u, 5120u, 17408u);
    ok &= row_parity(4u, 17408u, 5120u);
    ok &= row_parity(4u, 17408u, 5120u, 16u);
    ok &= head_row_parity();
    for (uint32_t rows : {1u, 5u, 16u, 17u, 33u, 70u}) ok &= run_case(rows, 256, 256, 4, 1234u + rows);
    ok &= test_8a8_rb32_and_super64_gemmd(129, 384, 512, 400, 918, 0, true);
    ok &= run_case(19, 384, 256, 0, 917u, 2, false, true);
    for (uint32_t rate : {5u, 7u, 9u}) {
        ok &= run_case(1, 128, 256, rate / 2u, rate, 2, true);
        ok &= run_case(19, 128, 256, rate / 2u, rate, 1, true);
        ok &= test_8a8_rb32_and_super64_gemmd(129, 256, 512, 272, rate, rate);
    }
    for (uint32_t bits = 1; bits <= 8; ++bits) ok &= run_case(19, 128, 256, bits, 77u + bits);
    ok &= run_case(40, 384, 640, 6, 99u);
    // More flagged rows than slots (rows / 8 rounded up to 16): the surplus rows stay on the row-scale path.
    ok &= run_case(100, 128, 768, 4, 98u);
    // Full-row CTAs and the swizzled grid: 1024 rows is a multiple of the 128-row CTA, 129 is not.
    ok &= run_case(128, 128, 256, 4, 200u);
    ok &= run_case(129, 128, 256, 4, 201u);
    ok &= run_case(1024, 128, 256, 4, 202u);
    // Mid-size batches (17..64 rows) run K-split too: MT = 2, 3 and 4 row tiles, with even / uneven / tail splits.
    ok &= run_case(17, 256, 1024, 4, 11u, 3u);
    ok &= run_case(32, 384, 640, 3, 12u, 5u);
    ok &= run_case(33, 256, 1024, 4, 13u, 4u);
    ok &= run_case(48, 384, 896, 5, 14u, 7u);
    ok &= run_case(49, 256, 1280, 4, 15u, 5u);
    ok &= run_case(64, 384, 1024, 6, 16u, 2u);
    ok &= mid_row_splits_constant(4u, 17408u, 5120u);
    ok &= mid_row_splits_constant(4u, 5120u, 17408u);
    ok &= mid_row_splits_constant(4u, 5120u, 5120u);
    // split-K (decode-sized rows only): even and uneven splits, including a split that owns a short tail.
    ok &= run_case(1, 256, 256, 4, 5u, 2u);
    ok &= run_case(7, 384, 640, 4, 6u, 3u);
    ok &= run_case(16, 256, 1024, 6, 7u, 8u);
    ok &= run_case(5, 128, 896, 5, 8u, 4u);
    ok &= rowprepare_deterministic(1024u, 5120u, 3u);
    ok &= rowprepare_deterministic(512u, 5120u, 16u);
    ok &= rowprepare_deterministic(8192u, 640u, 5u);
    ok &= rowprepare_deterministic(4099u, 640u, 16u);
    ok &= rowprepare_deterministic(1025u, 640u, 1u);
    ok &= test_fused_rotate_quantize_rowscale(64u, 5120u, 301u);
    ok &= test_fused_rotate_quantize_rowscale(64u, 17408u, 302u);
    ok &= test_8a8_rb32_and_super64_gemmd(129u, 256u, 512u, 256u, 401u);
    ok &= test_8a8_rb32_and_super64_gemmd(255u, 512u, 256u, 528u, 402u);
    ok &= test_prefill_producers_exact();
    std::printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
