#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/program_executor.h>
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
    if (kHeadScreenMaxRows != 64u) return false;
    if (head_screen_scratch_bytes(64u, 248320u, 2048u, 0u) != 4096u) return false;
    if (head_screen_scratch_bytes(64u, 248320u, 2048u, 32u) != 532736u) return false;
    if (head_screen_scratch_bytes(65u, 248320u, 2048u, 32u) != 0u) return false;
    return true;
}

bool test_dispatch_boundary(shelf::gpu::GpuArena& arena, HeadScreenArgs a, const void* input,
                            const uint16_t* suh, const float* exact, float* output, float* accum) {
    using namespace shelf::runtime;
    const uint32_t n = a.vocab, k = a.hidden, rows = a.rows;
    std::vector<float> reference(static_cast<size_t>(rows) * n);
    std::vector<float> coarse(static_cast<size_t>(rows - 1u) * n);
    std::vector<float> got(reference.size());
    if (hipMemcpy(reference.data(), exact, reference.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
    a.rows = rows - 1u;
    if (launch_head_screen_exl3_mul24(a, nullptr) != hipSuccess ||
        hipMemcpy(coarse.data(), a.logits, coarse.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        std::equal(coarse.begin(), coarse.end(), reference.begin())) return false;

    Program program;
    program.values = {
        {ValueId{0u}, ValueStorage::EXTERNAL_INPUT, ValueDType::BF16, ValueRowDomain::TOKEN_ROWS, 0u, k, k},
        {ValueId{1u}, ValueStorage::EXTERNAL_OUTPUT, ValueDType::F32, ValueRowDomain::TOKEN_ROWS, 0u, n, n}};
    DispatchBinding binding{};
    binding.input_count = binding.output_count = 1u;
    binding.input_slots[0] = 0u;
    binding.output_slots[0] = 1u;
    binding.weight_index = 0u;
    WeightSlot weight{};
    weight.format = shelf::quantization::WeightFormat::Exl3Mul24;
    weight.rows = n;
    weight.cols = weight.k_padded = k;
    weight.payload.exl3 = {};
    weight.payload.exl3.codes = a.trellis;
    weight.payload.exl3.suh = suh;
    weight.payload.exl3.svh = a.svh;
    weight.payload.exl3.ka = 6u;
    const size_t xrot_bytes = ((size_t(rows) * k + 255u) & ~size_t(255u)) + size_t(rows) * a.scale_stride * sizeof(float);
    shelf::gpu::Tensor xrot;
    if (!alloc_tensor<uint8_t>(arena, xrot_bytes, xrot)) return false;
    void* dst = output;
    shelf::execution::HostExecutionContext ctx{};
    ctx.weights = &weight;
    ctx.weight_count = 1u;
    ctx.external_inputs = &input;
    ctx.external_outputs = &dst;
    ctx.external_input_count = ctx.external_output_count = 1u;
    ctx.exl3_xrot = xrot.data<void>();
    ctx.exl3_xrot_bytes = xrot_bytes;
    ctx.exl3_accum = accum;
    ctx.head_screen_codes = a.screen_codes;
    ctx.head_screen_scales = a.screen_scales;
    ctx.head_screen_source = a.trellis;
    ctx.head_screen_hot = 0u;
    auto check = [&](HeadScreenMode mode, uint32_t count, size_t capacity, const std::vector<float>& expected) {
        ctx.head_screen_mode = mode;
        ctx.actual_rows = count;
        ctx.exl3_accum_bytes = capacity;
        if (hipMemset(dst, 0xff, got.size() * sizeof(float)) != hipSuccess) return false;
        const auto status = shelf::execution::try_launch_linear_exl3_mul24(program, binding, ctx, nullptr);
        return status.ok() && status.value().kind == shelf::execution::OptimizedLaunchKind::Launched &&
               hipMemcpy(got.data(), dst, size_t(count) * n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
               std::equal(got.begin(), got.begin() + size_t(count) * n, expected.begin());
    };
    const size_t compact = head_screen_scratch_bytes(a.rows, n, k, 0u);
    const size_t full = reference.size() * sizeof(float);
    return check(HeadScreenMode::Bit3, a.rows, compact, coarse) &&
           check(HeadScreenMode::Off, a.rows, full, reference) &&
           check(HeadScreenMode::Bit3, rows, full, reference);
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
    const std::size_t scratch_bytes = head_screen_scratch_bytes(std::min(rows, kHeadScreenMaxRows), n, k, hot);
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
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * logits_stride + 1u, d_out) ||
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

    if (hipMemset(d_scratch.data<uint8_t>() + scratch_bytes, 0xa5, 256u) != hipSuccess ||
        hipMemset(d_out.data<float>(), 0xa5, (static_cast<std::size_t>(rows) * logits_stride + 1u) * sizeof(float)) != hipSuccess) return false;

    HeadScreenArgs args{
        d_scodes.data<void>(),
        d_sscales.data<uint16_t>(),
        d_trellis.data<uint16_t>(),
        d_svh.data<uint16_t>(),
        d_acodes.data<int8_t>(),
        d_ascales.data<float>(),
        d_out.data<float>() + 1u,
        d_scratch.data<void>(),
        rows, n, k, k, scale_stride / 4u, logits_stride, 0u, mode, false};

    if (rows == kHeadScreenMaxRows + 1u) {
        return test_dispatch_boundary(arena, args, d_in.data<void>(), d_suh.data<uint16_t>(),
                                      d_ref.data<float>(), d_out.data<float>(), d_accum.data<float>()) &&
               arena.shutdown().ok();
    }
    shelf::gpu::Tensor shifted_activations;
    if (stride_pad == 1u) {
        const auto bytes = static_cast<std::size_t>(rows) * k;
        if (!alloc_tensor<int8_t>(arena, bytes + 1u, shifted_activations)) return false;
        auto* data = shifted_activations.data<int8_t>() + 1u;
        if (hipMemcpy(data, args.activations, bytes, hipMemcpyDeviceToDevice) != hipSuccess) return false;
        args.activations = data;
    }

    if (launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return false;
    std::vector<float> ref(static_cast<std::size_t>(rows) * logits_stride);
    std::vector<float> screened_only(static_cast<std::size_t>(rows) * logits_stride);
    if (hipMemcpy(ref.data(), d_ref.data<void>(), ref.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(screened_only.data(), args.logits, screened_only.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }

    if (rows == 64u && k == 256u && n == 8192u) {
        HeadScreenArgs single = args;
        single.rows = 1u;
        std::vector<float> expected(n);
        for (uint32_t r = 0u; r < rows; ++r) {
            single.activations = args.activations + static_cast<std::size_t>(r) * args.code_stride;
            single.act_scales = args.act_scales + static_cast<std::size_t>(r) * args.scale_stride;
            if (launch_head_screen_exl3_mul24(single, nullptr) != hipSuccess ||
                hipMemcpy(expected.data(), single.logits, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
            if (!std::equal(expected.begin(), expected.end(), screened_only.begin() + r * logits_stride)) {
                std::fprintf(stderr, "WMMA screening mismatch at row %u\n", r);
                return false;
            }
        }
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
    if (hipMemcpy(refined.data(), args.logits, refined.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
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
    if (hipMemcpy(masked.data(), args.logits, masked.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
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

    if (eff_hot > 0u) {
        const uint32_t topk_k = 8u;
        const uint32_t id_offset = 17u;
        shelf::gpu::Tensor d_topk_ids, d_topk_logits;
        if (!alloc_tensor<int32_t>(arena, static_cast<std::size_t>(rows) * topk_k, d_topk_ids) ||
            !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * topk_k, d_topk_logits)) {
            return false;
        }
        HeadScreenArgs topk_args = args;
        topk_args.mask_unselected_logits = false;
        topk_args.topk_ids = d_topk_ids.data<int32_t>();
        topk_args.topk_logits = d_topk_logits.data<float>();
        topk_args.topk_k = topk_k;
        topk_args.topk_id_offset = id_offset;
        if (launch_head_screen_exl3_mul24(topk_args, nullptr) != hipSuccess) return false;
        std::vector<int32_t> got_ids(static_cast<std::size_t>(rows) * topk_k);
        std::vector<float> got_logits(static_cast<std::size_t>(rows) * topk_k);
        if (hipMemcpy(got_ids.data(), d_topk_ids.data<void>(), got_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(got_logits.data(), d_topk_logits.data<void>(), got_logits.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            std::vector<std::pair<float, uint32_t>> cand;
            cand.reserve(n);
            for (uint32_t c = 0u; c < n; ++c) {
                const float v = masked[static_cast<std::size_t>(r) * logits_stride + c];
                if (std::isfinite(v)) cand.emplace_back(v, c);
            }
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (uint32_t j = 0u; j < topk_k; ++j) {
                const int32_t exp_id = static_cast<int32_t>(id_offset + cand[j].second);
                const float exp_v = cand[j].first;
                if (got_ids[r * topk_k + j] != exp_id ||
                    std::fabs(got_logits[r * topk_k + j] - exp_v) > 1e-4f) {
                    std::fprintf(stderr, "hot topk mismatch rows=%u r=%u j=%u got=(%d,%g) exp=(%d,%g)\n",
                                 rows, r, j, got_ids[r * topk_k + j], got_logits[r * topk_k + j],
                                 exp_id, exp_v);
                    return false;
                }
            }
        }
    }

    uint8_t guard[256];
    uint32_t prefix = 0u;
    if (hipMemcpy(guard, d_scratch.data<uint8_t>() + scratch_bytes, sizeof(guard), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(&prefix, d_out.data<float>(), sizeof(prefix), hipMemcpyDeviceToHost) != hipSuccess ||
        prefix != 0xa5a5a5a5u) return false;
    for (const auto byte : guard) if (byte != 0xa5u) return false;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = n; c < logits_stride; ++c) {
            uint32_t padding;
            std::memcpy(&padding, &masked[r * logits_stride + c], sizeof(padding));
            if (padding != 0xa5a5a5a5u) return false;
        }
    }

    HeadScreenArgs bad = args;
    bad.hidden -= 1u;
    if (launch_head_screen_exl3_mul24(bad, nullptr) != hipErrorInvalidValue) return false;
    bad = args;
    bad.vocab -= 1u;
    if (launch_head_screen_exl3_mul24(bad, nullptr) != hipErrorInvalidValue) return false;
    bad = args;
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

bool test_top1_parity(uint32_t rows, uint32_t n, uint32_t k, uint32_t hot, uint32_t seed) {
    auto arena_res = shelf::gpu::GpuArena::create(0, 128u * 1024u * 1024u);
    if (!arena_res.ok()) return false;
    auto arena = arena_res.release();

    std::mt19937 rng(seed);
    std::vector<uint16_t> src((k / 16u) * (n / 16u) * 16u * 6u);
    for (auto& w : src) w = static_cast<uint16_t>(rng());
    std::vector<uint16_t> resident(src.size());
    std::vector<int8_t> decoded(static_cast<std::size_t>(n) * k);
    if (!shelf::quantization::exl3::exl3_tiles_to_nmajor(
            src.data(), k / 16u, n / 16u, 6u, resident.data(), 1u) ||
        !shelf::quantization::exl3::exl3_decode_int8(
            src.data(), k / 16u, n / 16u, 6u, decoded.data(), 1u)) {
        return false;
    }

    std::vector<uint16_t> suh(k, 0x3c00u), svh(n, 0x3c00u);
    std::vector<shelf::bf16_t> input(static_cast<std::size_t>(rows) * k);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t target_col = (r * 128u + 13u) % n;
        const uint32_t blk = target_col / 128u;
        const uint32_t local = target_col % 128u;
        std::vector<float> col_w(k, 0.0f);
        for (uint32_t j = 0u; j < k; ++j) {
            float acc = 0.0f;
            for (uint32_t c = 0u; c < 128u; ++c) {
                const float sign = (__builtin_popcount(local & c) & 1) ? -1.0f : 1.0f;
                acc += sign * static_cast<float>(decoded[static_cast<std::size_t>(blk * 128u + c) * k + j]);
            }
            col_w[j] = acc / std::sqrt(128.0f);
        }
        for (uint32_t g = 0u; g < k / 128u; ++g) {
            for (uint32_t i = 0u; i < 128u; ++i) {
                float acc = 0.0f;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const float sign = (__builtin_popcount(i & j) & 1) ? -1.0f : 1.0f;
                    acc += sign * col_w[g * 128u + j];
                }
                const float f = acc / (std::sqrt(128.0f) * 64.0f);
                input[static_cast<std::size_t>(r) * k + g * 128u + i] =
                    shelf::bf16_t{shelf::f32_to_bf16_rne(f)};
            }
        }
    }

    const uint32_t scale_stride = (((k / 128u) * 4u) + 15u) & ~15u;
    const std::size_t scratch_bytes = head_screen_scratch_bytes(rows, n, k, hot);
    const std::size_t codes_bytes = head_screen_codes_bytes(n, k, HeadScreenMode::Bit3);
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
            n, k, HeadScreenMode::Bit3, nullptr) != hipSuccess) {
        return false;
    }

    HeadScreenArgs args{
        d_scodes.data<void>(), d_sscales.data<uint16_t>(),
        d_trellis.data<uint16_t>(), d_svh.data<uint16_t>(),
        d_acodes.data<int8_t>(), d_ascales.data<float>(),
        d_out.data<float>(), d_scratch.data<void>(),
        rows, n, k, k, scale_stride / 4u, n, hot, HeadScreenMode::Bit3, false};
    if (launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return false;

    std::vector<float> ref(static_cast<std::size_t>(rows) * n);
    std::vector<float> got(static_cast<std::size_t>(rows) * n);
    if (hipMemcpy(ref.data(), d_ref.data<void>(), ref.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(got.data(), d_out.data<void>(), got.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        uint32_t ref_top1 = 0u;
        uint32_t got_top1 = 0u;
        float ref_max = -INFINITY;
        float got_max = -INFINITY;
        for (uint32_t c = 0u; c < n; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * n + c;
            if (ref[idx] > ref_max) {
                ref_max = ref[idx];
                ref_top1 = c;
            }
            if (got[idx] > got_max) {
                got_max = got[idx];
                got_top1 = c;
            }
        }
        if (ref_top1 != (r * 128u + 13u) % n || ref_top1 != got_top1 || !(std::fabs(got_max - ref_max) <= 1e-4f)) {
            std::fprintf(stderr, "peaked top1 mismatch rows=%u r=%u ref=%u (%g) got=%u (%g)\n",
                         rows, r, ref_top1, ref_max, got_top1, got_max);
            return false;
        }
    }
    return arena.shutdown().ok();
}

bool test_nan_inf_safety(uint32_t rows, uint32_t n, uint32_t k, uint32_t hot, uint32_t seed) {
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
    const uint32_t scale_stride_f = scale_stride / 4u;
    const std::size_t scratch_bytes = head_screen_scratch_bytes(rows, n, k, hot);
    const std::size_t codes_bytes = head_screen_codes_bytes(n, k, HeadScreenMode::Bit3);
    const std::size_t scales_bytes = head_screen_scales_bytes(n, k);

    shelf::gpu::Tensor d_trellis, d_suh, d_svh, d_in, d_acodes, d_ascales;
    shelf::gpu::Tensor d_accum, d_ref, d_out, d_scodes, d_sscales, d_scratch;
    if (!alloc_tensor<uint16_t>(arena, resident.size(), d_trellis) ||
        !alloc_tensor<uint16_t>(arena, k, d_suh) ||
        !alloc_tensor<uint16_t>(arena, n, d_svh) ||
        !alloc_tensor<shelf::bf16_t>(arena, input.size(), d_in) ||
        !alloc_tensor<int8_t>(arena, static_cast<std::size_t>(rows) * k, d_acodes) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * scale_stride_f, d_ascales) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_accum) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_ref) ||
        !alloc_tensor<float>(arena, static_cast<std::size_t>(rows) * n, d_out) ||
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

    std::vector<float> h_scales(static_cast<std::size_t>(rows) * scale_stride_f);
    if (hipMemcpy(h_scales.data(), d_ascales.data<void>(), h_scales.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }
    h_scales[0u * scale_stride_f] = std::nanf("");
    h_scales[1u * scale_stride_f] = INFINITY;
    h_scales[2u * scale_stride_f] = -INFINITY;
    for (uint32_t g = 0u; g < k / 128u; ++g) h_scales[3u * scale_stride_f + g] = 0.0f;
    if (hipMemcpy(d_ascales.data<void>(), h_scales.data(), h_scales.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        return false;
    }

    if (launch_exl3_mul24_gemm(
            d_acodes.data<int8_t>(), d_ascales.data<float>(), k, scale_stride,
            d_trellis.data<uint16_t>(), 6u, d_accum.data<float>(),
            rows, n, k, 1u, nullptr) != hipSuccess ||
        launch_exl3_mul24_rotate_out(
            d_accum.data<float>(), d_svh.data<uint16_t>(), d_ref.data<void>(),
            Exl3OutputDType::F32, rows, n, n, 1u, nullptr) != hipSuccess ||
        build_head_screen_exl3_mul24(
            d_trellis.data<uint16_t>(), d_svh.data<uint16_t>(),
            d_scodes.data<void>(), d_sscales.data<uint16_t>(),
            n, k, HeadScreenMode::Bit3, nullptr) != hipSuccess) {
        return false;
    }

    HeadScreenArgs args{
        d_scodes.data<void>(), d_sscales.data<uint16_t>(),
        d_trellis.data<uint16_t>(), d_svh.data<uint16_t>(),
        d_acodes.data<int8_t>(), d_ascales.data<float>(),
        d_out.data<float>(), d_scratch.data<void>(),
        rows, n, k, k, scale_stride_f, n, hot, HeadScreenMode::Bit3, true};
    if (launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return false;

    std::vector<float> ref(static_cast<std::size_t>(rows) * n);
    std::vector<float> out(static_cast<std::size_t>(rows) * n);
    if (hipMemcpy(ref.data(), d_ref.data<void>(), ref.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(out.data(), d_out.data<void>(), out.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        return false;
    }

    args.hot = 0u;
    std::vector<float> coarse(out.size());
    if (launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess ||
        hipMemcpy(coarse.data(), args.logits, coarse.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
    const uint32_t nb = n / 128u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        std::vector<std::pair<float, uint32_t>> order;
        for (uint32_t b = 0u; b < nb; ++b) {
            float peak = -INFINITY;
            for (uint32_t c = 0u; c < 128u; ++c)
                peak = std::fmax(peak, coarse[r * n + b * 128u + c]);
            order.emplace_back(-peak, b);
        }
        std::sort(order.begin(), order.end());
        for (uint32_t rank = 0u; rank < nb; ++rank) {
            for (uint32_t c = 0u; c < 128u; ++c) {
                const auto idx = r * n + order[rank].second * 128u + c;
                const float expected = rank < hot ? ref[idx] : -INFINITY;
                if (out[idx] != expected && !(std::isnan(out[idx]) && std::isnan(expected))) return false;
            }
        }
    }
    for (uint32_t r = 4u; r < rows; ++r) {
        uint32_t finite_blocks = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const float v0 = out[static_cast<std::size_t>(r) * n + b * 128u];
            if (std::isfinite(v0)) {
                ++finite_blocks;
                for (uint32_t c = 0u; c < 128u; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(r) * n + b * 128u + c;
                    if (!(std::fabs(out[idx] - ref[idx]) <= 1e-4f)) return false;
                }
            } else if (v0 != -INFINITY) {
                return false;
            }
        }
        if (finite_blocks != hot) return false;
    }
    return arena.shutdown().ok();
}

}

int main() {
    if (!check_parse_and_sizing()) {
        std::fprintf(stderr, "parse/sizing check failed\n");
        return 1;
    }
    constexpr auto mode = HeadScreenMode::Bit3;
    const uint32_t row_counts[] = {1u, 2u, 3u, 4u, 5u, 8u, 9u, 12u, 15u, 16u, 17u, 24u, 31u, 32u, 33u, 48u, 63u, 64u};
    for (uint32_t r : row_counts) {
        if (!test_case(r, 8192u, 256u, 16u, 0u, mode, 100u + r * 17u + static_cast<uint32_t>(mode))) {
            std::fprintf(stderr, "failed rows=%u mode=%u\n", r, static_cast<unsigned>(mode));
            return 1;
        }
    }
    if (!test_case(1u, 4096u, 128u, 4u, 16u, mode, 777u + static_cast<uint32_t>(mode))) {
        std::fprintf(stderr, "failed odd-G K=128 mode=%u\n", static_cast<unsigned>(mode));
        return 1;
    }
    if (!test_case(19u, 640u, 128u, 3u, 1u, mode, 811u)) {
        std::fprintf(stderr, "failed odd-G non-tile vocab rows=19\n");
        return 1;
    }
    if (!test_case(3u, 512u, 256u, 4u, 0u, mode, 888u + static_cast<uint32_t>(mode))) {
        std::fprintf(stderr, "failed hot==nb mode=%u\n", static_cast<unsigned>(mode));
        return 1;
    }
    if (!test_case(64u, 512u, 256u, 4u, 16u, mode, 899u)) {
        std::fprintf(stderr, "failed hot==nb multi-pass refine rows=64\n");
        return 1;
    }
    if (!test_case(48u, 384u, 384u, 2u, 1u, mode, 905u)) {
        std::fprintf(stderr, "failed non-pow2 vocab/hidden rows=48\n");
        return 1;
    }
    if (!test_case(3u, 32768u, 128u, 128u, 1u, mode, 92u)) return 1;
    if (!test_case(65u, 4096u, 256u, 0u, 0u, mode, 144u)) {
        std::fprintf(stderr, "failed dispatch at screening boundary\n");
        return 1;
    }
    if (!test_case(5u, kHeadScreenMaxBlocks * 128u, 128u, kHeadScreenMaxHot, 0u, mode, 452u)) {
        std::fprintf(stderr, "failed maximum vocabulary and candidate count\n");
        return 1;
    }
    const uint32_t top1_rows[] = {1u, 3u, 8u, 12u, 16u, 24u, 48u, 64u};
    for (uint32_t r : top1_rows) {
        if (!test_top1_parity(r, 8192u, 256u, 1u, 500u + r * 31u)) {
            std::fprintf(stderr, "failed top1 parity rows=%u\n", r);
            return 1;
        }
    }
    if (!test_nan_inf_safety(17u, 32768u, 256u, 4u, 1024u)) {
        std::fprintf(stderr, "failed nan/inf safety rows=17\n");
        return 1;
    }
    if (!test_nan_inf_safety(48u, 2048u, 256u, 4u, 2048u)) {
        std::fprintf(stderr, "failed nan/inf safety rows=48\n");
        return 1;
    }
    std::printf("test_head_screen PASS\n");
    return 0;
}
