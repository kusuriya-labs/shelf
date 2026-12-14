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
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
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

bool check_parse_and_env() {
    if (parse_head_screen_mode("bit2", HeadScreenMode::Off) != HeadScreenMode::Bit2) return false;
    if (parse_head_screen_mode("2bit", HeadScreenMode::Off) != HeadScreenMode::Bit2) return false;
    if (parse_head_screen_mode("2", HeadScreenMode::Off) != HeadScreenMode::Bit2) return false;
    if (parse_head_screen_mode("bit3", HeadScreenMode::Off) != HeadScreenMode::Bit3) return false;
    if (parse_head_screen_mode("off", HeadScreenMode::Bit2) != HeadScreenMode::Off) return false;

    const std::size_t b3 = head_screen_codes_bytes(248320u, 2048u, HeadScreenMode::Bit3);
    const std::size_t b2 = head_screen_codes_bytes(248320u, 2048u, HeadScreenMode::Bit2);
    if (b3 == 0u || b2 == 0u || b2 * 3u != b3 * 2u) return false;

    unsetenv("SHELF_MTP_DRAFT_HEAD_SCREEN_MODE");
    unsetenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT");
    if (default_draft_head_screen_mode() != HeadScreenMode::Bit3) return false;
    if (default_draft_head_screen_hot() != 16u) return false;

    setenv("SHELF_MTP_DRAFT_HEAD_SCREEN_MODE", "bit2", 1);
    if (default_draft_head_screen_mode() != HeadScreenMode::Bit2) return false;
    setenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT", "8", 1);
    if (default_draft_head_screen_hot() != 8u) return false;
    setenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT", "4", 1);
    if (default_draft_head_screen_hot() != 8u) return false;
    setenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT", "96", 1);
    if (default_draft_head_screen_hot() != 64u) return false;
    setenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT", "24", 1);
    if (default_draft_head_screen_hot() != 24u) return false;

    unsetenv("SHELF_MTP_DRAFT_HEAD_SCREEN_MODE");
    unsetenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT");
    return true;
}

bool test_bit2_case(uint32_t rows, uint32_t n, uint32_t k, uint32_t hot, uint32_t seed) {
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
    const std::size_t codes_bytes = head_screen_codes_bytes(n, k, HeadScreenMode::Bit2);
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
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_ref) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_out) ||
        !alloc_tensor<uint32_t>(arena, codes_bytes / sizeof(uint32_t), d_scodes) ||
        !alloc_tensor<uint16_t>(arena, scales_bytes / sizeof(uint16_t), d_sscales) ||
        !alloc_tensor<uint8_t>(arena, scratch_bytes + 256u, d_scratch)) {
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
            rows, k, k, scale_stride, nullptr) != hipSuccess ||
        launch_exl3_mul24_gemm(
            d_acodes.data<int8_t>(), d_ascales.data<float>(), k, scale_stride,
            d_trellis.data<uint16_t>(), 6u, d_accum.data<float>(),
            rows, n, k, 1u, nullptr) != hipSuccess ||
        launch_exl3_mul24_rotate_out(
            d_accum.data<float>(), d_svh.data<uint16_t>(), d_ref.data<void>(),
            Exl3OutputDType::F32, rows, n, n, 1u, nullptr) != hipSuccess ||
        build_head_screen_exl3_mul24(
            d_trellis.data<uint16_t>(), d_svh.data<uint16_t>(),
            d_scodes.data<void>(), d_sscales.data<uint16_t>(),
            n, k, HeadScreenMode::Bit2, nullptr) != hipSuccess) {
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
        rows, n, k, k, scale_stride / 4u, n, 0u, HeadScreenMode::Bit2, false, false};

    if (launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return false;
    std::vector<float> ref(static_cast<std::size_t>(rows) * n);
    std::vector<float> coarse(static_cast<std::size_t>(rows) * n);
    if (hipMemcpy(ref.data(), d_ref.data<void>(), ref.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(coarse.data(), d_out.data<void>(), coarse.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }

    if (rows == 16u) {
        HeadScreenArgs single = args;
        single.rows = 1u;
        std::vector<float> row_out(n);
        for (uint32_t r = 0u; r < rows; ++r) {
            single.activations = args.activations + static_cast<std::size_t>(r) * args.code_stride;
            single.act_scales = args.act_scales + static_cast<std::size_t>(r) * args.scale_stride;
            if (launch_head_screen_exl3_mul24(single, nullptr) != hipSuccess ||
                hipMemcpy(row_out.data(), single.logits, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                return false;
            }
            for (uint32_t c = 0u; c < n; ++c) {
                const float diff = std::fabs(row_out[c] - coarse[static_cast<std::size_t>(r) * n + c]);
                if (!(diff <= 1e-4f)) {
                    std::fprintf(stderr, "bit2 scalar/wmma mismatch r=%u c=%u diff=%g\n", r, c, diff);
                    return false;
                }
            }
        }
    }

    double dot = 0.0, norm_ref = 0.0, norm_scr = 0.0;
    for (std::size_t i = 0u; i < ref.size(); ++i) {
        if (!std::isfinite(coarse[i])) return false;
        dot += static_cast<double>(ref[i]) * static_cast<double>(coarse[i]);
        norm_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        norm_scr += static_cast<double>(coarse[i]) * static_cast<double>(coarse[i]);
    }
    const double cosine = dot / (std::sqrt(norm_ref * norm_scr) + 1e-12);
    if (cosine < 0.90) {
        std::fprintf(stderr, "bit2 rows=%u n=%u k=%u cosine=%.6f < 0.90\n", rows, n, k, cosine);
        return false;
    }

    args.hot = hot;
    if (launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return false;
    std::vector<float> refined(static_cast<std::size_t>(rows) * n);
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
                m = std::max(m, coarse[static_cast<std::size_t>(r) * n + b * 128u + c]);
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
                const std::size_t idx = static_cast<std::size_t>(r) * n + b * 128u + c;
                const float expected = picked[b] ? ref[idx] : coarse[idx];
                const float tol = picked[b] ? 1e-4f : 0.0f;
                if (!(std::fabs(refined[idx] - expected) <= tol)) {
                    std::fprintf(stderr, "bit2 refine mismatch r=%u b=%u c=%u got=%g exp=%g\n",
                                 r, b, c, refined[idx], expected);
                    return false;
                }
            }
        }
    }
    return arena.shutdown().ok();
}

bool test_draft_isolation_and_auto_routing() {
    constexpr uint32_t rows = 8u;
    constexpr uint32_t n = 4096u;
    constexpr uint32_t k = 256u;
    constexpr uint32_t target_hot = 32u;
    constexpr uint32_t draft_hot = 16u;

    auto arena_res = shelf::gpu::GpuArena::create(0, 128u * 1024u * 1024u);
    if (!arena_res.ok()) return false;
    auto arena = arena_res.release();

    std::mt19937 rng(777u);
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
    const std::size_t scratch_bytes = head_screen_scratch_bytes(rows, n, k, target_hot);
    const std::size_t b3_codes_bytes = head_screen_codes_bytes(n, k, HeadScreenMode::Bit3);
    const std::size_t b2_codes_bytes = head_screen_codes_bytes(n, k, HeadScreenMode::Bit2);
    const std::size_t scales_bytes = head_screen_scales_bytes(n, k);

    shelf::gpu::Tensor d_trellis, d_suh, d_svh, d_in, d_acodes, d_ascales;
    shelf::gpu::Tensor d_b3_codes, d_b3_scales, d_b2_codes, d_b2_scales;
    shelf::gpu::Tensor d_target_logits, d_draft_logits, d_ref_b3, d_ref_b2, d_scratch;
    if (!alloc_tensor<uint16_t>(arena, resident.size(), d_trellis) ||
        !alloc_tensor<uint16_t>(arena, k, d_suh) ||
        !alloc_tensor<uint16_t>(arena, n, d_svh) ||
        !alloc_tensor<shelf::bf16_t>(arena, input.size(), d_in) ||
        !alloc_tensor<int8_t>(arena, static_cast<std::size_t>(rows) * k, d_acodes) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * (scale_stride / 4u), d_ascales) ||
        !alloc_tensor<uint32_t>(arena, b3_codes_bytes / sizeof(uint32_t), d_b3_codes) ||
        !alloc_tensor<uint16_t>(arena, scales_bytes / sizeof(uint16_t), d_b3_scales) ||
        !alloc_tensor<uint32_t>(arena, b2_codes_bytes / sizeof(uint32_t), d_b2_codes) ||
        !alloc_tensor<uint16_t>(arena, scales_bytes / sizeof(uint16_t), d_b2_scales) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_target_logits) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_draft_logits) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_ref_b3) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_ref_b2) ||
        !alloc_tensor<uint8_t>(arena, scratch_bytes + 256u, d_scratch)) {
        return false;
    }

    if (hipMemcpy(d_trellis.data<void>(), resident.data(), resident.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_suh.data<void>(), suh.data(), k * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_svh.data<void>(), svh.data(), n * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(d_in.data<void>(), input.data(), input.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        launch_exl3_mul24_rotate_quantize(
            d_in.data<shelf::bf16_t>(), k, d_suh.data<uint16_t>(),
            d_acodes.data<int8_t>(), d_ascales.data<float>(),
            rows, k, k, scale_stride, nullptr) != hipSuccess) {
        return false;
    }

    unsetenv("SHELF_MTP_DRAFT_HEAD_SCREEN_MODE");
    unsetenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT");
    release_head_screen_draft_cache();

    if (build_head_screen_exl3_mul24(
            d_trellis.data<uint16_t>(), d_svh.data<uint16_t>(),
            d_b3_codes.data<void>(), d_b3_scales.data<uint16_t>(),
            n, k, HeadScreenMode::Bit3, nullptr) != hipSuccess ||
        build_head_screen_exl3_mul24(
            d_trellis.data<uint16_t>(), d_svh.data<uint16_t>(),
            d_b2_codes.data<void>(), d_b2_scales.data<uint16_t>(),
            n, k, HeadScreenMode::Bit2, nullptr) != hipSuccess) {
        return false;
    }

    HeadScreenArgs ref_b3_args{
        d_b3_codes.data<void>(), d_b3_scales.data<uint16_t>(),
        d_trellis.data<uint16_t>(), d_svh.data<uint16_t>(),
        d_acodes.data<int8_t>(), d_ascales.data<float>(),
        d_ref_b3.data<float>(), d_scratch.data<void>(),
        rows, n, k, k, scale_stride / 4u, n, target_hot, HeadScreenMode::Bit3, false, false};
    HeadScreenArgs ref_b2_args = ref_b3_args;
    ref_b2_args.screen_codes = d_b2_codes.data<void>();
    ref_b2_args.screen_scales = d_b2_scales.data<uint16_t>();
    ref_b2_args.logits = d_ref_b2.data<float>();
    ref_b2_args.hot = draft_hot;
    ref_b2_args.mode = HeadScreenMode::Bit2;

    if (launch_head_screen_exl3_mul24(ref_b3_args, nullptr) != hipSuccess ||
        launch_head_screen_exl3_mul24(ref_b2_args, nullptr) != hipSuccess) {
        return false;
    }

    std::vector<float> h_ref_b3(static_cast<std::size_t>(rows) * n);
    std::vector<float> h_ref_b2(static_cast<std::size_t>(rows) * n);
    if (hipMemcpy(h_ref_b3.data(), d_ref_b3.data<void>(), h_ref_b3.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_ref_b2.data(), d_ref_b2.data<void>(), h_ref_b2.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }
    if (std::equal(h_ref_b3.begin(), h_ref_b3.end(), h_ref_b2.begin())) {
        std::fprintf(stderr, "bit3 and bit2 unexpectedly identical\n");
        return false;
    }

    setenv("SHELF_MTP_DRAFT_HEAD_SCREEN_MODE", "bit2", 1);
    setenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT", "16", 1);
    if (build_head_screen_exl3_mul24(
            d_trellis.data<uint16_t>(), d_svh.data<uint16_t>(),
            d_b3_codes.data<void>(), d_b3_scales.data<uint16_t>(),
            n, k, HeadScreenMode::Bit3, nullptr) != hipSuccess) {
        return false;
    }

    HeadScreenArgs target_args = ref_b3_args;
    target_args.logits = d_target_logits.data<float>();
    HeadScreenArgs draft_args = ref_b3_args;
    draft_args.logits = d_draft_logits.data<float>();

    if (launch_head_screen_exl3_mul24(target_args, nullptr) != hipSuccess ||
        launch_head_screen_exl3_mul24(draft_args, nullptr) != hipSuccess) {
        return false;
    }

    std::vector<float> h_target(h_ref_b3.size()), h_draft(h_ref_b3.size());
    if (hipMemcpy(h_target.data(), d_target_logits.data<void>(), h_target.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h_draft.data(), d_draft_logits.data<void>(), h_draft.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }
    if (!std::equal(h_target.begin(), h_target.end(), h_ref_b3.begin())) {
        std::fprintf(stderr, "target logits deviated from exact Bit3\n");
        return false;
    }
    if (!std::equal(h_draft.begin(), h_draft.end(), h_ref_b2.begin())) {
        std::fprintf(stderr, "draft logits did not route to Bit2 hot=16\n");
        return false;
    }

    if (hipMemset(d_target_logits.data<void>(), 0, h_target.size() * sizeof(float)) != hipSuccess ||
        launch_head_screen_exl3_mul24(target_args, nullptr) != hipSuccess ||
        hipMemcpy(h_target.data(), d_target_logits.data<void>(), h_target.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        !std::equal(h_target.begin(), h_target.end(), h_ref_b3.begin())) {
        std::fprintf(stderr, "target repeat call deviated from exact Bit3\n");
        return false;
    }

    {
        ScopedHeadScreenDraftOverride guard(true);
        if (hipMemset(d_target_logits.data<void>(), 0, h_target.size() * sizeof(float)) != hipSuccess ||
            launch_head_screen_exl3_mul24(target_args, nullptr) != hipSuccess ||
            hipMemcpy(h_target.data(), d_target_logits.data<void>(), h_target.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
            !std::equal(h_target.begin(), h_target.end(), h_ref_b2.begin())) {
            std::fprintf(stderr, "scoped draft override did not route to Bit2\n");
            return false;
        }
    }

    unsetenv("SHELF_MTP_DRAFT_HEAD_SCREEN_MODE");
    unsetenv("SHELF_MTP_DRAFT_HEAD_SCREEN_HOT");
    release_head_screen_draft_cache();
    return arena.shutdown().ok();
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
        std::fprintf(stderr, "SKIP: no HIP device\n");
        return 77;
    }
    if (!check_parse_and_env()) {
        std::fprintf(stderr, "FAIL: check_parse_and_env\n");
        return 1;
    }
    if (!test_bit2_case(1u, 4096u, 256u, 8u, 11u) ||
        !test_bit2_case(4u, 4096u, 256u, 16u, 22u) ||
        !test_bit2_case(16u, 4096u, 256u, 16u, 33u) ||
        !test_bit2_case(48u, 4096u, 256u, 8u, 44u)) {
        std::fprintf(stderr, "FAIL: test_bit2_case\n");
        return 1;
    }
    if (!test_draft_isolation_and_auto_routing()) {
        std::fprintf(stderr, "FAIL: test_draft_isolation_and_auto_routing\n");
        return 1;
    }
    std::fprintf(stderr, "PASS: test_head_screen_bit2_draft_gpu\n");
    return 0;
}
