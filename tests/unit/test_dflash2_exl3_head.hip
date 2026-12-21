#include <shelf/core/memory/arena.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/core/memory/types.h>
#include <shelf/runtime/dflash2/executor.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

template <typename T>
bool allocate(shelf::gpu::GpuArena& arena, std::size_t count, shelf::gpu::Tensor& out) {
    auto view = arena.allocate_aligned(count * sizeof(T), 256);
    if (!view.ok()) return false;
    auto tensor = shelf::gpu::Tensor::create<T>(view.value(), {count}, {1u});
    if (!tensor.ok()) return false;
    out = tensor.release();
    return true;
}

template <uint32_t bits, uint32_t n, uint32_t rows = 3>
int check_head() {
    constexpr uint32_t k = 256, stride = n + 16;
    auto arena_result = shelf::gpu::GpuArena::create(0, 64u * 1024u * 1024u);
    if (!arena_result.ok()) return 1;
    auto arena = arena_result.release();
    std::mt19937 rng(193u);
    std::vector<uint16_t> source((k / 16u) * (n / 16u) * 16u * bits);
    for (auto& x : source) x = static_cast<uint16_t>(rng());
    std::vector<uint16_t> resident(source.size());
    std::vector<int8_t> decoded(n * k);
    if (!shelf::quantization::exl3::exl3_tiles_to_nmajor(source.data(), k / 16u, n / 16u, bits, resident.data(), 1u) ||
        !shelf::quantization::exl3::exl3_decode_int8(source.data(), k / 16u, n / 16u, bits, decoded.data(), 1u)) return 1;
    std::vector<uint16_t> scales(std::max(k, n), 0x3c00u);
    std::vector<shelf::bf16_t> input(rows * k);
    for (auto& x : input) {
        x = shelf::bf16_t{shelf::f32_to_bf16_rne(static_cast<float>(static_cast<int>(rng() % 201u) - 100) / 100.0f)};
    }
    shelf::weights::MatrixWeight weight;
    weight.encoding = shelf::weights::MatrixEncoding::Exl3;
    weight.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    weight.rows = n;
    weight.cols = k;
    weight.k_padded = k;
    weight.exl3_ka = bits;
    ::shelf::runtime::DFlash2Config config;
    config.hidden_size = k;
    config.vocab_size = n;
    ::shelf::runtime::dflash2::DFlash2Executor executor;
    executor.config = &config;
    executor.target_lm_head = &weight;
    executor.max_rows = rows;
    executor.local_vocab = n;
    executor.lm_head_rows = weight.rows;
    executor.draft_rows = rows;
    executor.initialized = true;
    auto layout = shelf::runtime::Int8ActivationWorkspaceLayout::make(k, rows);
    const std::size_t scratch_floats = std::max<std::size_t>(
        static_cast<std::size_t>(rows) * n,
        (shelf::kernel::head_screen_scratch_bytes(rows, n, k, 32u) + sizeof(float) - 1u) / sizeof(float));
    shelf::gpu::Tensor device_input, device_output;
    if (!allocate<uint16_t>(arena, resident.size(), weight.codes) ||
        !allocate<uint16_t>(arena, k, weight.exl3_suh) || !allocate<uint16_t>(arena, n, weight.exl3_svh) ||
        !allocate<int8_t>(arena, layout.codes_bytes(), executor.activation_codes) ||
        !allocate<float>(arena, layout.scales_bytes() / sizeof(float), executor.activation_scales) ||
        !allocate<float>(arena, scratch_floats, executor.exl3_lm_head_accum) ||
        !allocate<shelf::bf16_t>(arena, rows * k, device_input) || !allocate<float>(arena, rows * stride, device_output)) return 1;
    if (hipMemcpy(weight.codes.data<void>(), resident.data(), resident.size() * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(weight.exl3_suh.data<void>(), scales.data(), k * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(weight.exl3_svh.data<void>(), scales.data(), n * 2u, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(device_input.data<void>(), input.data(), input.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) != hipSuccess) return 1;
    auto st = ::shelf::runtime::dflash2::dflash2_compute_target_logits(
        executor, device_input.data<shelf::bf16_t>(), rows, device_output.data<float>(), stride, nullptr);
    if (!st.ok()) {
        std::printf("head: %s\n", st.message().c_str());
        return 1;
    }
    std::vector<float> output(rows * stride);
    if (hipMemcpy(output.data(), device_output.data<void>(), output.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return 1;

    if constexpr (bits == 6 && rows <= shelf::kernel::kHeadScreenMaxRows) {
        constexpr auto mode = shelf::kernel::HeadScreenMode::Bit3;
        shelf::gpu::Tensor screen_codes, screen_scales;
        const std::size_t cbytes = shelf::kernel::head_screen_codes_bytes(n, k, mode);
        const std::size_t sbytes = shelf::kernel::head_screen_scales_bytes(n, k);
        if (!allocate<uint32_t>(arena, cbytes / sizeof(uint32_t), screen_codes) ||
            !allocate<uint16_t>(arena, sbytes / sizeof(uint16_t), screen_scales)) return 1;
        if (shelf::kernel::build_head_screen_exl3_mul24(
                weight.codes.data<uint16_t>(), weight.exl3_svh.data<uint16_t>(),
                screen_codes.data<void>(), screen_scales.data<uint16_t>(),
                n, k, mode, nullptr) != hipSuccess) return 1;
        shelf::kernel::HeadScreenArgs args{
            screen_codes.data<void>(),
            screen_scales.data<uint16_t>(),
            weight.codes.data<uint16_t>(),
            weight.exl3_svh.data<uint16_t>(),
            executor.activation_codes.data<int8_t>(),
            executor.activation_scales.data<float>(),
            device_output.data<float>(),
            executor.exl3_lm_head_accum.data<void>(),
            rows, n, k, layout.code_row_stride_bytes,
            layout.scale_row_stride_bytes / 4u, stride, 2u, mode, true};
        if (shelf::kernel::launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return 1;
        std::vector<float> masked(rows * stride);
        if (hipMemcpy(masked.data(), device_output.data<void>(), masked.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return 1;
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t finite_blocks = 0;
            for (uint32_t b = 0; b < n / 128u; ++b) {
                const float v0 = masked[r * stride + b * 128u];
                if (std::isfinite(v0)) {
                    ++finite_blocks;
                    for (uint32_t c = 0; c < 128u; ++c) {
                        const float got = masked[r * stride + b * 128u + c];
                        const float ref = output[r * stride + b * 128u + c];
                        if (std::fabs(got - ref) > 1e-4f) return 1;
                    }
                }
            }
            if (finite_blocks != 2u) return 1;
        }
        args.hot = std::min<uint32_t>(n / 128u, shelf::kernel::kHeadScreenMaxHot);
        if (args.hot == n / 128u) {
            if (shelf::kernel::launch_head_screen_exl3_mul24(args, nullptr) != hipSuccess) return 1;
            if (hipMemcpy(masked.data(), device_output.data<void>(), masked.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return 1;
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = 0; c < n; ++c) {
                    if (std::fabs(masked[r * stride + c] - output[r * stride + c]) > 1e-4f) return 1;
                }
            }
        }
    }

    double error = 0.0, norm = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double rotated[k];
        for (uint32_t i = 0; i < k; ++i) {
            double sum = 0.0;
            for (uint32_t j = 0; j < 128u; ++j) {
                uint32_t u = static_cast<uint32_t>(input[r * k + (i / 128u) * 128u + j].data) << 16;
                float value;
                std::memcpy(&value, &u, sizeof(value));
                sum += value * ((__builtin_popcount((i % 128u) & j) & 1) ? -1.0 : 1.0);
            }
            rotated[i] = sum / std::sqrt(128.0);
        }
        double y[n];
        for (uint32_t i = 0; i < n; ++i) {
            y[i] = 0.0;
            for (uint32_t j = 0; j < k; ++j) y[i] += decoded[i * k + j] * rotated[j];
            y[i] *= shelf::quantization::exl3::kExl3Int8GridStep;
        }
        for (uint32_t i = 0; i < n; ++i) {
            double ref = 0.0;
            for (uint32_t j = 0; j < 128u; ++j) {
                ref += y[(i / 128u) * 128u + j] * ((__builtin_popcount((i % 128u) & j) & 1) ? -1.0 : 1.0);
            }
            ref /= std::sqrt(128.0);
            double delta = output[r * stride + i] - ref;
            error += delta * delta;
            norm += ref * ref;
        }
    }
    const double rel = std::sqrt(error / norm);
    std::printf("dflash2 mul24 head relative L2: %.6f\n", rel);
    return std::isfinite(rel) && rel < 0.02 && arena.shutdown().ok() ? 0 : 1;
}

int main() {
    return check_head<4, 256>() || check_head<6, 4096>() || check_head<6, 4096, 15>();
}
