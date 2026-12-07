#include "fixture.h"

namespace inkling2_gpu_test {

void check(bool passed, const char* message) {
    if (!passed) throw std::runtime_error(message);
}

void check(Status status) {
    if (!status.ok()) throw std::runtime_error(status.message());
}

float f16_value(std::uint16_t bits) { return static_cast<float>(std::bit_cast<_Float16>(bits)); }

void hip(hipError_t error) { check(error == hipSuccess, hipGetErrorString(error)); }

std::vector<bf16_t> encoded(const Row& input) {
    std::vector<bf16_t> result;
    for (const auto v : input) result.push_back({f32_to_bf16_rne(v)});
    return result;
}

float max_error(const Row& actual, const Row& expected) {
    check(actual.size() == expected.size(), "row size mismatch");
    const auto diff = shelf_test::compare_f32(actual.data(), expected.data(), actual.size());
    check(diff.non_finite == 0, "nonfinite row");
    return static_cast<float>(diff.max_abs);
}

gpu_ops::Packed load_packed(const HostCheckpoint& host, gpu::GpuArena& arena, const std::string& name) {
    const auto spec = host.plan().at(name);
    const bool nv = spec.scheme == Scheme::Nvfp4;
    auto raw = [&](const std::string& suffix) {
        return upload<std::byte>(arena, require(host.bytes(name + suffix)));
    };
    return {reinterpret_cast<const std::uint8_t*>(raw("")),
            reinterpret_cast<const std::uint8_t*>(raw("_scale")),
            nv ? reinterpret_cast<const float*>(raw("_amax")) : nullptr,
            nv ? reinterpret_cast<const float*>(raw("_outer_scale_denominator")) : nullptr,
            static_cast<int>(spec.shape[1]), static_cast<int>(spec.shape[2] * (nv ? 2 : 1))};
}

Row noise(std::size_t n, unsigned seed, float scale) {
    Row out(n);
    std::uint64_t state = 0x9e3779b97f4a7c15ull * (seed + 1);
    for (auto& x : out) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        x = scale * (static_cast<int>(state >> 40) / 8388608.f - 1.f);
    }
    return out;
}

double bf16_ulp(double x) { return x == 0 ? 0 : std::ldexp(1., std::ilogb(x) - 7); }

void match_bf16(const Row& actual, const std::vector<double>& expected, double flip_limit, const char* message) {
    check(actual.size() == expected.size(), message);
    std::size_t flips = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double rounded_expected = rounded(static_cast<float>(expected[i]));
        check(std::isfinite(actual[i]) &&
              std::abs(actual[i] - rounded_expected) <= 2 * bf16_ulp(rounded_expected) + 2e-6, message);
        flips += actual[i] != rounded_expected;
    }
    check(flips <= flip_limit * expected.size(), message);
}

Int8W32Host quantize_host_int8_w32(const Row& src, int rows, int cols) {
    Int8W32Host out;
    const int blocks = cols / 32;
    out.codes.resize(static_cast<std::size_t>(rows) * cols);
    out.scales.resize(static_cast<std::size_t>(rows) * blocks);
    out.dequant.resize(static_cast<std::size_t>(rows) * cols);
    out.dequant_bf16.resize(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(amax, std::abs(src[static_cast<std::size_t>(r) * cols + b * 32 + j]));
            }
            const float raw = amax > 0.f ? std::max(amax / 127.f, 0x1p-24f) : 1.f;
            const fp16_t s = f32_to_fp16(raw);
            const float sf = fp16_to_f32(s);
            out.scales[static_cast<std::size_t>(r) * blocks + b] = s;
            for (int j = 0; j < 32; ++j) {
                const std::size_t idx = static_cast<std::size_t>(r) * cols + b * 32 + j;
                const float qf = std::clamp(std::nearbyint(src[idx] / sf), -127.f, 127.f);
                const auto q = static_cast<std::int8_t>(qf);
                out.codes[idx] = q;
                out.dequant[idx] = static_cast<float>(q) * sf;
                out.dequant_bf16[idx] = rounded(out.dequant[idx]);
            }
        }
    }
    return out;
}

}
