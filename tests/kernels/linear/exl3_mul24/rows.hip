#include "fixture.h"

#include <shelf/kernels/optimized/elementwise.h>

namespace exl3_mul24_test {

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

bool row_parity(uint32_t bits, uint32_t n, uint32_t k, uint32_t capacity) {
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

bool three_bit_mt2_bf16_parity(uint32_t n, uint32_t k, uint32_t seed) {
    constexpr uint32_t kRefRows = 33u;
    constexpr uint32_t kBits = 3u;
    const uint32_t scale_stride = ((k / 128u * 4u) + 15u) & ~15u;
    const uint32_t splits = shelf::kernel::exl3_mul24_gemm_splits(32u, n, k, 2048u, kBits);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<uint16_t> input(static_cast<size_t>(kRefRows) * k), suh(k), svh(n);
    for (auto& x : input) x = shelf::f32_to_bf16_rne(dist(rng));
    for (auto& x : suh) x = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    for (auto& x : svh) x = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    std::vector<uint16_t> weights(static_cast<size_t>(n) * k * kBits / 16u);
    for (auto& x : weights) x = static_cast<uint16_t>(rng());
    Dev<uint16_t> dx(input.size()), dsuh(k), dsvh(n), dw(weights.size());
    Dev<int8_t> codes(static_cast<size_t>(kRefRows) * k);
    Dev<float> scales(static_cast<size_t>(kRefRows) * (scale_stride / 4u));
    Dev<float> accum(static_cast<size_t>(splits) * kRefRows * n);
    Dev<uint16_t> out(static_cast<size_t>(kRefRows) * n);
    HIP_OK(hipMemcpy(dx.p, input.data(), input.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsuh.p, suh.data(), k * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsvh.p, svh.data(), n * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dw.p, weights.data(), weights.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
        reinterpret_cast<const shelf::bf16_t*>(dx.p), k, dsuh.p, codes.p, scales.p,
        kRefRows, k, k, scale_stride, nullptr));
    auto run_rows = [&](uint32_t rows, std::vector<uint16_t>& host_out) {
        HIP_OK(hipMemset(accum.p, 0x55, static_cast<size_t>(splits) * rows * n * sizeof(float)));
        HIP_OK(hipMemset(out.p, rows == kRefRows ? 0xaa : 0x55, static_cast<size_t>(rows) * n * sizeof(uint16_t)));
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(
            codes.p, scales.p, k, scale_stride, dw.p, kBits, accum.p, rows, n, k, splits, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out(
            accum.p, dsvh.p, out.p, shelf::kernel::Exl3OutputDType::BF16, rows, n, n, splits, nullptr));
        host_out.resize(static_cast<size_t>(rows) * n);
        HIP_OK(hipMemcpy(host_out.data(), out.p, host_out.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        return true;
    };
    std::vector<uint16_t> ref;
    if (!run_rows(kRefRows, ref)) return false;
    for (uint32_t rows : {8u, 16u, 17u, 24u, 31u, 32u}) {
        std::vector<uint16_t> got;
        if (!run_rows(rows, got)) return false;
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(uint16_t)) != 0) {
            std::printf("FAIL 3bit mt2 bf16 parity n=%u k=%u rows=%u splits=%u\n", n, k, rows, splits);
            return false;
        }
    }
    std::printf("PASS 3bit mt2 bf16 parity n=%u k=%u splits=%u\n", n, k, splits);
    return true;
}

bool test_fused_attn_gdn_rotate_quantize_rowscale(uint32_t rows, uint32_t k, uint32_t seed) {
    const uint32_t groups = k / 128u;
    const uint32_t code_stride = k;
    const uint32_t scale_stride_bytes = ((groups * 4u) + 15u) & ~15u;
    const uint32_t scale_stride_floats = scale_stride_bytes / 4u;
    const uint32_t cap = static_cast<uint32_t>(shelf::kernel::exl3_mul24_flag_cap(rows));
    constexpr uint32_t kHeadDim = 128u;
    constexpr float kEps = 1e-6f;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> gate(static_cast<size_t>(rows) * k), suh(k), gdn_w(kHeadDim);
    std::vector<float> attn_f32(static_cast<size_t>(rows) * k);
    for (size_t i = 0; i < attn_f32.size(); ++i) {
        attn_f32[i] = nd(rng);
        gate[i] = shelf::f32_to_bf16_rne(nd(rng));
    }
    for (uint32_t c = 0; c < kHeadDim; ++c) gdn_w[c] = shelf::f32_to_bf16_rne(0.8f + 0.2f * nd(rng));
    for (auto& s : suh) {
        const _Float16 h = static_cast<_Float16>((rng() & 1u) ? 1.0f : -1.0f);
        std::memcpy(&s, &h, sizeof(s));
    }

    using namespace shelf::kernel;
    for (uint32_t m = 1u; m < rows; m += 3u) {
        for (uint32_t c = kHeadDim; c < 2u * kHeadDim; ++c)
            gate[static_cast<size_t>(m) * k + c] = shelf::f32_to_bf16_rne(32.0f);
    }
    std::fill_n(attn_f32.begin(), k, 0.0f);
    Dev<float> norm(attn_f32.size()), activation(attn_f32.size());
    Dev<shelf::bf16_t> product(attn_f32.size());
    Dev<float> d_in(attn_f32.size());
    Dev<uint16_t> d_gate(gate.size()), d_suh(k), d_gdn_w(kHeadDim);
    HIP_OK(hipMemcpy(d_in.p, attn_f32.data(), attn_f32.size() * 4u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gate.p, gate.data(), gate.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh.p, suh.data(), k * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gdn_w.p, gdn_w.data(), kHeadDim * 2u, hipMemcpyHostToDevice));
    const auto* gates = reinterpret_cast<const shelf::bf16_t*>(d_gate.p);
    const auto* weights = reinterpret_cast<const shelf::bf16_t*>(d_gdn_w.p);
    HIP_OK(launch_rmsnorm(d_in.p, RmsNormDataType::F32, weights, RmsNormDataType::BF16,
                          RmsNormWeightLayout::PER_GROUP, RmsNormWeightMode::DIRECT,
                          norm.p, RmsNormDataType::F32, rows, k, kHeadDim, k, k, kEps, nullptr));
    auto check_pair = [&](const char* label, bool is_gdn, bool sigmoid) -> bool {
        Dev<int8_t> c_ref(static_cast<size_t>(rows) * code_stride), c_fus(static_cast<size_t>(rows) * code_stride);
        Dev<float> s_ref(static_cast<size_t>(rows) * scale_stride_floats), s_fus(static_cast<size_t>(rows) * scale_stride_floats);
        Dev<float> rs_ref(rows), rs_fus(rows);
        Dev<int32_t> sl_ref(rows), sl_fus(rows);
        Dev<uint32_t> cnt_ref(1), cnt_fus(1);
        Dev<int8_t> cf_ref(static_cast<size_t>(cap) * code_stride), cf_fus(static_cast<size_t>(cap) * code_stride);
        Dev<float> sf_ref(static_cast<size_t>(cap) * scale_stride_floats), sf_fus(static_cast<size_t>(cap) * scale_stride_floats);

        HIP_OK((sigmoid ? launch_sigmoid_bf16_f32 : launch_silu_bf16_f32)(
            gates, k, activation.p, k, rows, k, nullptr));
        HIP_OK(launch_mul_f32_f32_bf16(is_gdn ? norm.p : d_in.p, k, activation.p, k,
                                      product.p, k, rows, k, nullptr));
        HIP_OK(launch_exl3_mul24_rotate_quantize_rowscale(
            product.p, k, d_suh.p, c_ref.p, s_ref.p, rs_ref.p, sl_ref.p, cnt_ref.p,
            cf_ref.p, sf_ref.p, rows, cap, k, code_stride, scale_stride_bytes, 0.5f, nullptr));
        auto launch = [&](uint32_t xs, uint32_t gs, uint32_t cs, uint32_t ss) {
            if (is_gdn)
                return launch_exl3_mul24_gdn_norm_gate_rotate_quantize_rowscale(
                    d_in.p, xs, weights, gates, gs, d_suh.p, c_fus.p, s_fus.p, rs_fus.p,
                    sl_fus.p, cnt_fus.p, cf_fus.p, sf_fus.p, kEps, sigmoid, rows, cap, k,
                    cs, ss, 0.5f, nullptr);
            return launch_exl3_mul24_attn_sigmoid_mul_rotate_quantize_rowscale(
                d_in.p, xs, gates, gs, d_suh.p, c_fus.p, s_fus.p, rs_fus.p, sl_fus.p,
                cnt_fus.p, cf_fus.p, sf_fus.p, rows, cap, k, cs, ss, 0.5f, nullptr);
        };
        if (launch(k - 4u, k, k, scale_stride_bytes) != hipErrorInvalidValue ||
            launch(k, k - 4u, k, scale_stride_bytes) != hipErrorInvalidValue ||
            launch(k, k, k - 16u, scale_stride_bytes) != hipErrorInvalidValue ||
            launch(k, k, k, (groups - 1u) * 4u) != hipErrorInvalidValue) return false;
        HIP_OK(launch(k, k, code_stride, scale_stride_bytes));
        HIP_OK(hipDeviceSynchronize());

        auto equal = [](const auto* ref, const auto* got, size_t n) -> bool {
            std::vector<uint8_t> a(n * sizeof(*ref)), b(a.size());
            HIP_OK(hipMemcpy(a.data(), ref, a.size(), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(b.data(), got, b.size(), hipMemcpyDeviceToHost));
            return a == b;
        };
        uint32_t count = 0u;
        HIP_OK(hipMemcpy(&count, cnt_ref.p, sizeof(count), hipMemcpyDeviceToHost));
        bool ok = count <= cap && equal(cnt_ref.p, cnt_fus.p, 1u) &&
                  equal(c_ref.p, c_fus.p, static_cast<size_t>(rows) * k) &&
                  equal(rs_ref.p, rs_fus.p, rows) && equal(sl_ref.p, sl_fus.p, rows) &&
                  equal(cf_ref.p, cf_fus.p, static_cast<size_t>(count) * k);
        for (uint32_t m = 0u; ok && m < rows; ++m) {
            const size_t off = static_cast<size_t>(m) * scale_stride_floats;
            ok = equal(s_ref.p + off, s_fus.p + off, groups);
            if (ok && m < count) ok = equal(sf_ref.p + off, sf_fus.p + off, groups);
        }
        std::printf("fused_%s rows=%u k=%u flagged=%u bit-exact: %s\n",
                    label, rows, k, count, ok ? "PASS" : "FAIL");
        return ok;
    };
    return check_pair("attn_sigmoid_mul", false, true) &&
           check_pair("gdn_silu", true, false) && check_pair("gdn_sigmoid", true, true);
}

}
