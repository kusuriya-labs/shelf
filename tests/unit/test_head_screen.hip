#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace shelf::kernel;

template <typename T>
bool alloc_tensor(shelf::gpu::GpuArena& arena, std::size_t count, shelf::gpu::Tensor& out) {
    auto view = arena.allocate_aligned(count * sizeof(T), 256u);
    if (!view.ok()) return false;
    auto t = shelf::gpu::Tensor::create<T>(view.value(), {count}, {1u});
    if (!t.ok()) return false;
    out = t.release();
    return true;
}

bool check_parse_and_sizing() {
    for (const char* value : {"0", "off", "false"}) {
        if (parse_head_screen_mode(value, HeadScreenMode::Bit3) != HeadScreenMode::Off) return false;
    }
    for (const char* value : {"1", "on", "true", "3bit"}) {
        if (parse_head_screen_mode(value, HeadScreenMode::Off) != HeadScreenMode::Bit3) return false;
    }
    if (head_screen_codes_bytes(248320u, 2048u, HeadScreenMode::Bit3) != 190709760u) return false;
    if (head_screen_scales_bytes(248320u, 2048u) != 7946240u) return false;
    if (head_screen_table_bytes(248320u, 2048u, HeadScreenMode::Off) != 0u) return false;
    if (head_screen_table_bytes(129u, 2048u, HeadScreenMode::Bit3) != 0u) return false;
    return true;
}

bool test_case(uint32_t rows, uint32_t n, uint32_t k, uint32_t hot, uint32_t stride_pad,
               HeadScreenMode mode, uint32_t seed) {
    const uint32_t logits_stride = n + stride_pad;
    auto arena_res = shelf::gpu::GpuArena::create(0, 128u * 1024u * 1024u);
    if (!arena_res.ok()) return false;
    auto arena = arena_res.release();

    std::mt19937 rng(seed);
    std::vector<uint16_t> src((k / 16u) * (n / 16u) * 16u * 6u);
    for (auto& w : src) w = static_cast<uint16_t>(rng());
    std::vector<uint16_t> resident(src.size());
    if (!shelf::quantization::exl3::exl3_tiles_to_nmajor(
            src.data(), k / 16u, n / 16u, 6u, resident.data(), 1u)) {
        return false;
    }

    std::vector<uint16_t> suh(k), svh(n);
    for (auto& v : suh) v = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    for (auto& v : svh) v = (rng() & 1u) ? 0x3c00u : 0xbc00u;

    std::vector<shelf::bf16_t> input(static_cast<std::size_t>(rows) * k);
    for (auto& x : input) {
        const float f = static_cast<float>(static_cast<int>(rng() % 401u) - 200) / 100.0f;
        x = shelf::bf16_t{shelf::f32_to_bf16_rne(f)};
    }

    const uint32_t scale_stride = (((k / 128u) * 4u) + 15u) & ~15u;
    const std::size_t scratch_bytes = head_screen_scratch_bytes(rows, n, k, hot);
    const std::size_t codes_bytes = head_screen_codes_bytes(n, k, mode);
    const std::size_t scales_bytes = head_screen_scales_bytes(n, k);

    shelf::gpu::Tensor d_trellis, d_suh, d_svh, d_in, d_acodes, d_ascales;
    shelf::gpu::Tensor d_accum, d_ref, d_out, d_scodes, d_sscales, d_scratch;
    if (!alloc_tensor<uint16_t>(arena, resident.size(), d_trellis) ||
        !alloc_tensor<uint16_t>(arena, k, d_suh) ||
        !alloc_tensor<uint16_t>(arena, n, d_svh) ||
        !alloc_tensor<shelf::bf16_t>(arena, input.size(), d_in) ||
        !alloc_tensor<int8_t>(arena, static_cast<std::size_t>(rows) * k, d_acodes) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * (scale_stride / 4u), d_ascales) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_accum) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * logits_stride, d_ref) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * logits_stride, d_out) ||
        !alloc_tensor<uint32_t>(arena, codes_bytes / sizeof(uint32_t), d_scodes) ||
        !alloc_tensor<uint16_t>(arena, scales_bytes / sizeof(uint16_t), d_sscales) ||
        !alloc_tensor<uint8_t>(arena, scratch_bytes, d_scratch)) {
        return false;
    }

    if (hipMemcpy(d_trellis.data<void>(), resident.data(), resident.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_suh.data<void>(), suh.data(), k * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_svh.data<void>(), svh.data(), n * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_in.data<void>(), input.data(), input.size() * 2u, hipMemcpyHostToDevice) != hipSuccess) {
        return false;
    }

    if (launch_exl3_mul24_rotate_quantize(
            d_in.data<shelf::bf16_t>(), k, d_suh.data<uint16_t>(),
            d_acodes.data<int8_t>(), d_ascales.data<float>(),
            rows, k, k, scale_stride, nullptr) != hipSuccess) {
        return false;
    }
    if (launch_exl3_mul24_gemm(
            d_acodes.data<int8_t>(), d_ascales.data<float>(), k, scale_stride,
            d_trellis.data<uint16_t>(), 6u, d_accum.data<float>(),
            rows, n, k, 1u, nullptr) != hipSuccess) {
        return false;
    }
    if (launch_exl3_mul24_rotate_out(
            d_accum.data<float>(), d_svh.data<uint16_t>(), d_ref.data<void>(),
            Exl3OutputDType::F32, rows, n, logits_stride, 1u, nullptr) != hipSuccess) {
        return false;
    }
    if (build_head_screen_exl3_mul24(
            d_trellis.data<uint16_t>(), d_svh.data<uint16_t>(),
            d_scodes.data<void>(), d_sscales.data<uint16_t>(),
            n, k, mode, nullptr) != hipSuccess) {
        return false;
    }

    HeadScreenArgs args{
        d_scodes.data<void>(),
        d_sscales.data<uint16_t>(),
        d_trellis.data<uint16_t>(),
        d_svh.data<uint16_t>(),
        d_acodes.data<int8_t>(),
        d_ascales.data<float>(),
        d_out.data<float>(),
        d_scratch.data<void>(),
        rows, n, k, k, scale_stride / 4u, logits_stride, 0u, mode, false};

    if (launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return false;
    std::vector<float> ref(static_cast<std::size_t>(rows) * logits_stride);
    std::vector<float> screened_only(static_cast<std::size_t>(rows) * logits_stride);
    if (hipMemcpy(ref.data(), d_ref.data<void>(), ref.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(screened_only.data(), d_out.data<void>(), screened_only.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }

    double dot = 0.0, norm_ref = 0.0, norm_scr = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < n; ++c) {
            const double a = ref[r * logits_stride + c];
            const double b = screened_only[r * logits_stride + c];
            if (!std::isfinite(b)) return false;
            dot += a * b;
            norm_ref += a * a;
            norm_scr += b * b;
        }
    }
    const double cosine = dot / (std::sqrt(norm_ref * norm_scr) + 1e-12);
    const double min_cosine = 0.97;
    if (cosine < min_cosine) {
        std::fprintf(stderr, "mode=%u rows=%u n=%u k=%u cosine=%.6f < %.6f\n",
                     static_cast<unsigned>(mode), rows, n, k, cosine, min_cosine);
        return false;
    }

    args.hot = hot;
    args.mask_unselected_logits = false;
    if (launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return false;
    std::vector<float> refined(static_cast<std::size_t>(rows) * logits_stride);
    if (hipMemcpy(refined.data(), d_out.data<void>(), refined.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }

    const uint32_t nb = n / 128u;
    const uint32_t eff_hot = std::min(hot, nb);
    for (uint32_t r = 0u; r < rows; ++r) {
        std::vector<std::pair<float, uint32_t>> bmax(nb);
        for (uint32_t b = 0u; b < nb; ++b) {
            float m = -INFINITY;
            for (uint32_t c = 0u; c < 128u; ++c) {
                m = std::max(m, screened_only[r * logits_stride + b * 128u + c]);
            }
            bmax[b] = {m, b};
        }
        std::sort(bmax.begin(), bmax.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::vector<bool> picked(nb, false);
        for (uint32_t h = 0u; h < eff_hot; ++h) picked[bmax[h].second] = true;
        for (uint32_t b = 0u; b < nb; ++b) {
            for (uint32_t c = 0u; c < 128u; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * logits_stride + b * 128u + c;
                const float expected = picked[b] ? ref[idx] : screened_only[idx];
                const float tol = picked[b] ? 1e-4f : 0.0f;
                if (!(std::fabs(refined[idx] - expected) <= tol)) {
                    std::fprintf(stderr, "mismatch mode=%u rows=%u r=%u b=%u c=%u picked=%d got=%g exp=%g\n",
                                 static_cast<unsigned>(mode), rows, r, b, c, int(picked[b]), refined[idx], expected);
                    return false;
                }
            }
        }
    }

    args.mask_unselected_logits = true;
    if (launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return false;
    std::vector<float> masked(static_cast<std::size_t>(rows) * logits_stride);
    if (hipMemcpy(masked.data(), d_out.data<void>(), masked.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        uint32_t finite_blocks = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const float first = masked[static_cast<std::size_t>(r) * logits_stride + b * 128u];
            if (std::isfinite(first)) {
                ++finite_blocks;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(r) * logits_stride + b * 128u + c;
                    if (std::fabs(masked[idx] - ref[idx]) > 1e-4f) return false;
                }
            } else if (first != -INFINITY) {
                return false;
            }
        }
        if (finite_blocks != eff_hot) return false;
    }

    HeadScreenArgs bad = args;
    bad.rows = kHeadScreenMaxRows + 1u;
    if (launch_head_screen_exl3_mul24(bad, nullptr) != hipErrorInvalidValue) return false;
    bad = args;
    bad.mode = HeadScreenMode::Off;
    if (launch_head_screen_exl3_mul24(bad, nullptr) != hipErrorInvalidValue) return false;
    bad = args;
    bad.hot = kHeadScreenMaxHot + 1u;
    if (launch_head_screen_exl3_mul24(bad, nullptr) != hipErrorInvalidValue) return false;

    return arena.shutdown().ok();
}

}

int main() {
    if (!check_parse_and_sizing()) {
        std::fprintf(stderr, "parse/sizing check failed\n");
        return 1;
    }
    constexpr auto mode = HeadScreenMode::Bit3;
    const uint32_t row_counts[] = {1u, 2u, 3u, 4u, 5u, 8u};
    for (uint32_t r : row_counts) {
        if (!test_case(r, 8192u, 256u, 8u, 0u, mode, 100u + r * 17u + static_cast<uint32_t>(mode))) {
            std::fprintf(stderr, "failed rows=%u mode=%u\n", r, static_cast<unsigned>(mode));
            return 1;
        }
    }
    if (!test_case(1u, 4096u, 128u, 4u, 16u, mode, 777u + static_cast<uint32_t>(mode))) {
        std::fprintf(stderr, "failed odd-G K=128 mode=%u\n", static_cast<unsigned>(mode));
        return 1;
    }
    if (!test_case(3u, 512u, 256u, 4u, 0u, mode, 888u + static_cast<uint32_t>(mode))) {
        std::fprintf(stderr, "failed hot==nb mode=%u\n", static_cast<unsigned>(mode));
        return 1;
    }
    if (!test_case(3u, 32768u, 128u, 128u, 1u, mode, 92u)) return 1;
    std::printf("test_head_screen PASS\n");
    return 0;
}
