#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/exl3/group_gemm.h>
#include <shelf/kernels/fused/exl3/rotate_out.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

namespace {

#define HIP_OK(expr)                                                                         \
    do {                                                                                     \
        const hipError_t err_ = (expr);                                                      \
        if (err_ != hipSuccess) {                                                            \
            std::printf("HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); \
            return false;                                                                    \
        }                                                                                    \
    } while (0)

template <class T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) {
        if (n && hipMalloc(&p, n * sizeof(T)) != hipSuccess) p = nullptr;
    }
    ~Dev() {
        if (p) (void)hipFree(p);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool make_trellis_nmajor(uint32_t k, uint32_t n, uint32_t rate_x2, bool mixed, std::mt19937& rng,
                         std::vector<uint16_t>& resident,
                         std::vector<shelf::quantization::exl3::RateBlock>& table) {
    resident.clear();
    table.clear();
    const uint32_t kt = k / 16u;
    const uint32_t blocks = n / 128u;
    constexpr uint32_t kMixRates[5] = {5u, 6u, 7u, 8u, 9u};
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint32_t r = mixed ? kMixRates[b % 5u] : rate_x2;
        const size_t block_words16 = static_cast<size_t>(kt) * 8u * 8u * r;
        std::vector<uint16_t> packed(block_words16);
        for (auto& w : packed) w = static_cast<uint16_t>(rng());
        const size_t cur = resident.size();
        resident.resize(cur + block_words16);
        if (!shelf::quantization::exl3::exl3_tiles_to_nmajor_rate_x2(
                packed.data(), kt, 8u, r, resident.data() + cur, 2u)) {
            return false;
        }
        table.push_back({static_cast<uint64_t>(cur / 2u), r});
    }
    table.push_back({static_cast<uint64_t>(resident.size() / 2u), 0u});
    return true;
}

bool check_decode_and_rb32_parity(uint32_t rate_x2, bool mixed, uint32_t n, uint32_t k, uint32_t seed) {
    constexpr uint32_t kMaxRows = 64u;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x(static_cast<size_t>(kMaxRows) * k);
    for (uint32_t i = 0u; i < k; ++i) x[i] = shelf::f32_to_bf16_rne(nd(rng));
    for (uint32_t m = 1u; m < kMaxRows; ++m) {
        if (m < 16u) {
            for (uint32_t i = 0u; i < k; ++i) x[static_cast<size_t>(m) * k + i] = x[i];
        } else {
            for (uint32_t i = 0u; i < k; ++i) x[static_cast<size_t>(m) * k + i] = shelf::f32_to_bf16_rne(nd(rng));
        }
    }
    std::vector<uint16_t> suh(k), svh(n);
    for (auto& s : suh) s = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    for (auto& s : svh) {
        const _Float16 h = static_cast<_Float16>(0.5f + std::fabs(nd(rng)));
        std::memcpy(&s, &h, sizeof(s));
    }
    std::vector<uint16_t> resident;
    std::vector<shelf::quantization::exl3::RateBlock> table;
    if (!make_trellis_nmajor(k, n, rate_x2, mixed, rng, resident, table)) return false;

    const uint32_t scale_stride = (((k / 128u) * 4u) + 15u) & ~15u;
    const uint32_t bits_arg = mixed ? 0u : (rate_x2 / 2u);
    const bool half_arg = mixed ? false : ((rate_x2 & 1u) != 0u);
    const uint32_t splits = shelf::kernel::exl3_mul24_gemm_splits(1u, n, k, 1024u, bits_arg);
    const uint32_t ctl_words = (n / 128u) * 3u;

    Dev<uint16_t> d_x(x.size()), d_suh(k), d_svh(n), d_trellis(resident.size());
    Dev<uint16_t> d_out_gemm(static_cast<size_t>(kMaxRows) * n), d_out_rb32(static_cast<size_t>(kMaxRows) * n);
    Dev<int8_t> d_codes(static_cast<size_t>(kMaxRows) * k), d_dense(static_cast<size_t>(n) * k);
    Dev<float> d_scales(static_cast<size_t>(kMaxRows) * scale_stride / 4u);
    Dev<float> d_accum(static_cast<size_t>(splits) * kMaxRows * n);
    Dev<uint32_t> d_ctl(ctl_words);
    Dev<shelf::quantization::exl3::RateBlock> d_blocks(table.size());
    if (!d_x.p || !d_trellis.p || !d_accum.p) return false;

    HIP_OK(hipMemcpy(d_x.p, x.data(), x.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_suh.p, suh.data(), k * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_svh.p, svh.data(), n * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_trellis.p, resident.data(), resident.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_blocks.p, table.data(), table.size() * sizeof(table[0]), hipMemcpyHostToDevice));
    HIP_OK(hipMemset(d_ctl.p, 0, ctl_words * 4u));

    const auto* rblocks_ptr = mixed ? d_blocks.p : nullptr;
    auto run_decode = [&](uint32_t rows, std::vector<uint16_t>& out_bf16) {
        const uint32_t sp = shelf::kernel::exl3_mul24_gemm_splits(rows, n, k, 1024u, bits_arg);
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
            reinterpret_cast<const shelf::bf16_t*>(d_x.p), k, d_suh.p, d_codes.p, d_scales.p,
            rows, k, k, scale_stride, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(
            d_codes.p, d_scales.p, k, scale_stride, d_trellis.p, bits_arg, d_accum.p,
            rows, n, k, sp, nullptr, nullptr, half_arg, rblocks_ptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out(
            d_accum.p, d_svh.p, d_out_gemm.p, shelf::kernel::Exl3OutputDType::BF16,
            rows, n, n, sp, nullptr));
        HIP_OK(hipDeviceSynchronize());
        out_bf16.resize(static_cast<size_t>(rows) * n);
        HIP_OK(hipMemcpy(out_bf16.data(), d_out_gemm.p, out_bf16.size() * 2u, hipMemcpyDeviceToHost));
        return true;
    };

    std::vector<uint16_t> row1, batch;
    if (!run_decode(1u, row1)) return false;
    for (uint32_t r : {2u, 8u, 16u}) {
        if (!run_decode(r, batch)) return false;
        for (uint32_t m = 0u; m < r; ++m) {
            if (std::memcmp(row1.data(), batch.data() + static_cast<size_t>(m) * n, n * 2u) != 0) {
                std::printf("FAIL row-parity rate_x2=%u mixed=%d rows=%u m=%u\n",
                            rate_x2, mixed ? 1 : 0, r, m);
                return false;
            }
        }
    }

    for (uint32_t r : {17u, 64u}) {
        std::vector<uint16_t> got_gemm, got_rb32(static_cast<size_t>(r) * n);
        if (!run_decode(r, got_gemm)) return false;
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
            reinterpret_cast<const shelf::bf16_t*>(d_x.p), k, d_suh.p, d_codes.p, d_scales.p,
            r, k, k, scale_stride, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
            d_codes.p, d_scales.p, k, scale_stride, d_trellis.p, bits_arg, d_dense.p, d_ctl.p,
            d_svh.p, d_out_rb32.p, n, r, n, k, nullptr, false, half_arg, rblocks_ptr));
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipMemcpy(got_rb32.data(), d_out_rb32.p, got_rb32.size() * 2u, hipMemcpyDeviceToHost));

        double err2 = 0.0, ref2 = 0.0;
        for (size_t idx = 0u; idx < got_gemm.size(); ++idx) {
            const float g = bf16_to_f32(got_gemm[idx]);
            const float rf = bf16_to_f32(got_rb32[idx]);
            const double d = static_cast<double>(g) - static_cast<double>(rf);
            err2 += d * d;
            ref2 += static_cast<double>(rf) * static_cast<double>(rf);
        }
        const double rel = std::sqrt(err2 / std::max(1e-30, ref2));
        if (!(rel < 1e-2)) {
            std::printf("FAIL rb32 parity rate_x2=%u mixed=%d rows=%u rel=%.6g\n",
                        rate_x2, mixed ? 1 : 0, r, rel);
            return false;
        }
        std::printf("PASS gemm vs rb32 rate_x2=%u mixed=%d rows=%u rel=%.3g\n",
                    rate_x2, mixed ? 1 : 0, r, rel);
    }
    return true;
}

bool check_grouped_projection_case(const char* label, const uint32_t* rates, const bool* is_mixed,
                                   const uint32_t* ns, uint32_t count, uint32_t k, uint32_t rows,
                                   uint32_t splits, bool allow_shape_fusion, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> input(static_cast<size_t>(rows) * k);
    for (auto& v : input) v = shelf::f32_to_bf16_rne(nd(rng));

    const uint32_t scale_stride = (((k / 128u) * 4u) + 15u) & ~15u;
    Dev<uint16_t> d_in(input.size());
    HIP_OK(hipMemcpy(d_in.p, input.data(), input.size() * 2u, hipMemcpyHostToDevice));

    std::vector<std::unique_ptr<Dev<uint16_t>>> d_trellis, d_suh, d_svh, d_out, d_ref;
    std::vector<std::unique_ptr<Dev<int8_t>>> d_codes;
    std::vector<std::unique_ptr<Dev<float>>> d_scales, d_yprime;
    std::vector<std::unique_ptr<Dev<shelf::quantization::exl3::RateBlock>>> d_blocks;

    shelf::kernel::PlamoExl3ProjectionGroup group{};
    shelf::kernel::PlamoExl3ProjectionRates proj_rates{};
    group.input = reinterpret_cast<const shelf::bf16_t*>(d_in.p);
    group.rows = rows;
    group.k = k;
    group.input_stride = k;
    group.scale_stride_bytes = scale_stride;
    group.count = count;

    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t n = ns[i];
        std::vector<uint16_t> resident, suh(k), svh(n);
        std::vector<shelf::quantization::exl3::RateBlock> table;
        if (!make_trellis_nmajor(k, n, rates[i], is_mixed[i], rng, resident, table)) return false;
        for (auto& s : suh) s = (rng() & 1u) ? 0x3c00u : 0xbc00u;
        for (auto& s : svh) {
            const _Float16 h = static_cast<_Float16>(0.5f + std::fabs(nd(rng)));
            std::memcpy(&s, &h, sizeof(s));
        }

        d_trellis.push_back(std::make_unique<Dev<uint16_t>>(resident.size()));
        d_suh.push_back(std::make_unique<Dev<uint16_t>>(k));
        d_svh.push_back(std::make_unique<Dev<uint16_t>>(n));
        d_out.push_back(std::make_unique<Dev<uint16_t>>(static_cast<size_t>(rows) * n));
        d_ref.push_back(std::make_unique<Dev<uint16_t>>(static_cast<size_t>(rows) * n));
        d_codes.push_back(std::make_unique<Dev<int8_t>>(static_cast<size_t>(rows) * k));
        d_scales.push_back(std::make_unique<Dev<float>>(static_cast<size_t>(rows) * scale_stride / 4u));
        d_yprime.push_back(std::make_unique<Dev<float>>(static_cast<size_t>(splits) * rows * n));
        d_blocks.push_back(std::make_unique<Dev<shelf::quantization::exl3::RateBlock>>(table.size()));

        HIP_OK(hipMemcpy(d_trellis.back()->p, resident.data(), resident.size() * 2u, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_suh.back()->p, suh.data(), k * 2u, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_svh.back()->p, svh.data(), n * 2u, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(d_blocks.back()->p, table.data(), table.size() * sizeof(table[0]), hipMemcpyHostToDevice));

        auto& p = group.p[i];
        p.trellis = d_trellis.back()->p;
        p.suh = d_suh.back()->p;
        p.svh = d_svh.back()->p;
        p.codes = d_codes.back()->p;
        p.scales = d_scales.back()->p;
        p.yprime = d_yprime.back()->p;
        p.out = reinterpret_cast<shelf::bf16_t*>(d_out.back()->p);
        p.n = n;
        p.out_stride = n;
        p.splits = splits;

        if (!is_mixed[i] && rates[i] == 6u) group.three_bit_mask |= 1u << i;
        proj_rates.rate_x2[i] = is_mixed[i] ? 0u : static_cast<uint8_t>(rates[i]);
        proj_rates.rate_blocks[i] = is_mixed[i] ? d_blocks.back()->p : nullptr;
    }

    uint32_t launches = 0u;
    const uint32_t bits_arg = is_mixed[0] ? 0u : (rates[0] / 2u);
    if (allow_shape_fusion) {
        for (uint32_t i = 0u; i < count; ++i) {
            HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
                reinterpret_cast<const shelf::bf16_t*>(d_in.p), k, d_suh[i]->p,
                d_codes[i]->p, d_scales[i]->p, rows, k, k, scale_stride, nullptr));
        }
        HIP_OK(shelf::kernel::launch_fused_output(group, bits_arg, nullptr, &proj_rates));
        launches = 1u;
    } else {
        HIP_OK(shelf::kernel::launch_plamo_exl3_projection(
            group, bits_arg, nullptr, &launches, false, false, nullptr, 0u, &proj_rates));
    }
    HIP_OK(hipDeviceSynchronize());

    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t n = ns[i];
        const uint32_t b_arg = is_mixed[i] ? 0u : (rates[i] / 2u);
        const bool h_arg = is_mixed[i] ? false : ((rates[i] & 1u) != 0u);
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_quantize(
            reinterpret_cast<const shelf::bf16_t*>(d_in.p), k, d_suh[i]->p,
            d_codes[i]->p, d_scales[i]->p, rows, k, k, scale_stride, nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(
            d_codes[i]->p, d_scales[i]->p, k, scale_stride, d_trellis[i]->p, b_arg,
            d_yprime[i]->p, rows, n, k, splits, nullptr, nullptr, h_arg,
            is_mixed[i] ? d_blocks[i]->p : nullptr));
        HIP_OK(shelf::kernel::launch_exl3_mul24_rotate_out(
            d_yprime[i]->p, d_svh[i]->p, d_ref[i]->p, shelf::kernel::Exl3OutputDType::BF16,
            rows, n, n, splits, nullptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<uint16_t> got(static_cast<size_t>(rows) * n), ref(static_cast<size_t>(rows) * n);
        HIP_OK(hipMemcpy(got.data(), d_out[i]->p, got.size() * 2u, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(ref.data(), d_ref[i]->p, ref.size() * 2u, hipMemcpyDeviceToHost));
        double err2 = 0.0, ref2 = 0.0;
        for (size_t j = 0u; j < got.size(); ++j) {
            const float gf = bf16_to_f32(got[j]);
            const float rf = bf16_to_f32(ref[j]);
            const double d = static_cast<double>(gf) - static_cast<double>(rf);
            err2 += d * d;
            ref2 += static_cast<double>(rf) * static_cast<double>(rf);
        }
        const double rel = std::sqrt(err2 / std::max(1e-30, ref2));
        if (!(rel < 1e-2)) {
            std::printf("FAIL proj %s p=%u rel=%.6g\n", label, i, rel);
            return false;
        }
        std::printf("PASS proj %s p=%u launches=%u rel=%.3g\n", label, i, launches, rel);
    }
    return true;
}

bool bench_gemv_shape(const char* label, uint32_t rate_x2, bool mixed, uint32_t n, uint32_t k, uint32_t splits_override = 0u) {
    std::mt19937 rng(777u + n + k + rate_x2);
    std::vector<uint16_t> resident;
    std::vector<shelf::quantization::exl3::RateBlock> table;
    if (!make_trellis_nmajor(k, n, rate_x2, mixed, rng, resident, table)) return false;

    const uint32_t scale_stride = (((k / 128u) * 4u) + 15u) & ~15u;
    const uint32_t bits_arg = mixed ? 0u : (rate_x2 / 2u);
    const bool half_arg = mixed ? false : ((rate_x2 & 1u) != 0u);
    const uint32_t splits = splits_override ? splits_override
                                            : shelf::kernel::exl3_mul24_gemm_splits(1u, n, k, 1024u, bits_arg);

    Dev<uint16_t> d_trellis(resident.size()), d_svh(n), d_out(n);
    Dev<int8_t> d_codes(k);
    Dev<float> d_scales(scale_stride / 4u), d_yprime(static_cast<size_t>(splits) * n);
    Dev<shelf::quantization::exl3::RateBlock> d_blocks(table.size());
    HIP_OK(hipMemcpy(d_trellis.p, resident.data(), resident.size() * 2u, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_blocks.p, table.data(), table.size() * sizeof(table[0]), hipMemcpyHostToDevice));
    HIP_OK(hipMemset(d_svh.p, 0x3c, n * 2u));
    HIP_OK(hipMemset(d_codes.p, 1, k));
    HIP_OK(hipMemset(d_scales.p, 0, scale_stride));

    const auto* rblocks_ptr = mixed ? d_blocks.p : nullptr;
    for (int i = 0; i < 20; ++i) {
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(
            d_codes.p, d_scales.p, k, scale_stride, d_trellis.p, bits_arg, d_yprime.p,
            1u, n, k, splits, nullptr, nullptr, half_arg, rblocks_ptr));
    }
    hipEvent_t ev0, ev1;
    HIP_OK(hipEventCreate(&ev0));
    HIP_OK(hipEventCreate(&ev1));
    HIP_OK(hipEventRecord(ev0));
    constexpr int kIters = 200;
    for (int i = 0; i < kIters; ++i) {
        HIP_OK(shelf::kernel::launch_exl3_mul24_gemm(
            d_codes.p, d_scales.p, k, scale_stride, d_trellis.p, bits_arg, d_yprime.p,
            1u, n, k, splits, nullptr, nullptr, half_arg, rblocks_ptr));
    }
    HIP_OK(hipEventRecord(ev1));
    HIP_OK(hipEventSynchronize(ev1));
    float ms = 0.0f;
    HIP_OK(hipEventElapsedTime(&ms, ev0, ev1));
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
    const double us = (ms * 1000.0) / kIters;
    const double bytes = static_cast<double>(resident.size()) * 2.0;
    const double gbps = bytes / (us * 1e3);
    std::printf("BENCH %-18s n=%5u k=%5u splits=%2u: %7.2f us  %6.1f GB/s\n",
                label, n, k, splits, us, gbps);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
    }
    bool ok = true;
    for (uint32_t r : {5u, 7u, 9u}) {
        ok &= check_decode_and_rb32_parity(r, false, 512u, 1024u, 100u + r);
    }
    ok &= check_decode_and_rb32_parity(0u, true, 640u, 1024u, 200u);

    {
        const uint32_t rates[3] = {7u, 7u, 7u};
        const bool mixed[3] = {false, false, false};
        const uint32_t ns[3] = {512u, 256u, 256u};
        ok &= check_grouped_projection_case("half35_qkv", rates, mixed, ns, 3u, 1024u, 8u, 2u, false, 301u);
    }
    {
        const uint32_t rates[2] = {5u, 5u};
        const bool mixed[2] = {false, false};
        const uint32_t ns[2] = {512u, 512u};
        ok &= check_grouped_projection_case("half25_gu", rates, mixed, ns, 2u, 1024u, 1u, 1u, false, 302u);
    }
    {
        const uint32_t rates[2] = {9u, 9u};
        const bool mixed[2] = {false, false};
        const uint32_t ns[2] = {512u, 512u};
        ok &= check_grouped_projection_case("half45_gu", rates, mixed, ns, 2u, 1024u, 1u, 1u, false, 303u);
    }
    {
        const uint32_t rates[3] = {6u, 7u, 8u};
        const bool mixed[3] = {false, false, false};
        const uint32_t ns[3] = {512u, 256u, 256u};
        ok &= check_grouped_projection_case("mix_3_35_4_qkv", rates, mixed, ns, 3u, 1024u, 8u, 2u, false, 304u);
    }
    {
        const uint32_t rates[2] = {6u, 8u};
        const bool mixed[2] = {false, false};
        const uint32_t ns[2] = {10240u, 10240u};
        ok &= check_grouped_projection_case("fused_out_mix_3_4", rates, mixed, ns, 2u, 1024u, 1u, 1u, true, 305u);
    }
    {
        const uint32_t rates[2] = {7u, 7u};
        const bool mixed[2] = {false, false};
        const uint32_t ns[2] = {10240u, 10240u};
        ok &= check_grouped_projection_case("fused_out_half35", rates, mixed, ns, 2u, 1024u, 1u, 1u, true, 306u);
    }
    {
        const uint32_t rates[2] = {0u, 7u};
        const bool mixed[2] = {true, false};
        const uint32_t ns[2] = {640u, 512u};
        ok &= check_grouped_projection_case("rblock_and_half35", rates, mixed, ns, 2u, 1024u, 8u, 1u, false, 307u);
    }
    {
        const uint32_t rates[2] = {7u, 7u};
        const bool mixed[2] = {false, false};
        const uint32_t ns[2] = {17408u, 17408u};
        ok &= check_grouped_projection_case("half35_gu_s4", rates, mixed, ns, 2u, 5120u, 1u, 4u, false, 308u);
    }
    {
        const uint32_t rates[3] = {6u, 7u, 8u};
        const bool mixed[3] = {false, false, false};
        const uint32_t ns[3] = {10240u, 6144u, 128u};
        ok &= check_grouped_projection_case("mix_3_35_4_gdn", rates, mixed, ns, 3u, 5120u, 1u, 1u, false, 309u);
    }
    for (uint32_t rows : {32u, 64u}) {
        // The dispatcher always passes rates; uniform 4 bpw must keep its rows > 16 grouped path.
        const uint32_t rates[2] = {8u, 8u};
        const bool mixed[2] = {false, false};
        const uint32_t ns[2] = {512u, 512u};
        ok &= check_grouped_projection_case("int4_gu_rows_gt16", rates, mixed, ns, 2u, 1024u, rows, 1u, false, 310u + rows);
    }

    if (run_bench && ok) {
        for (auto [name, rx2, mx] : std::vector<std::tuple<const char*, uint32_t, bool>>{
                 {"4.0bpw", 8u, false},
                 {"3.5bpw", 7u, false},
                 {"3.0bpw", 6u, false},
                 {"2.5bpw", 5u, false},
                 {"4.5bpw", 9u, false},
                 {"rblock_mix", 0u, true}}) {
            ok &= bench_gemv_shape(name, rx2, mx, 5120u, 17408u);
            ok &= bench_gemv_shape(name, rx2, mx, 17408u, 5120u);
            ok &= bench_gemv_shape(name, rx2, mx, 10240u, 5120u);
        }
    }

    return ok ? 0 : 1;
}
