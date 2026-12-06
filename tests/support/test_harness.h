#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace shelf_test {

struct TestContext {
    int passed = 0;
    int failed = 0;

    bool check(bool condition, std::string_view message) {
        if (condition) {
            ++passed;
            return true;
        }
        ++failed;
        std::printf("FAIL: %.*s\n", static_cast<int>(message.size()), message.data());
        return false;
    }

    bool check_close(double a, double b, double tol, std::string_view message) {
        const bool ok = std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
        if (ok) {
            ++passed;
            return true;
        }
        ++failed;
        std::printf("FAIL: %.*s (%.12g vs %.12g, tol=%.12g)\n",
                    static_cast<int>(message.size()), message.data(), a, b, tol);
        return false;
    }

    int finish(const char* name) const {
        std::printf("%s: passed=%d failed=%d\n", name, passed, failed);
        return failed == 0 ? 0 : 1;
    }
};

inline float bf16_to_f32(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline std::uint16_t f32_to_bf16_rne(float value) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(value);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    return static_cast<std::uint16_t>((u + 0x7fffu + lsb) >> 16);
}

struct TensorDiff {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double rel_l2 = 0.0;
    std::size_t non_finite = 0;
};

inline TensorDiff compare_f32(const float* got, const float* ref, std::size_t count) {
    TensorDiff diff{};
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++diff.non_finite;
            continue;
        }
        const double d = std::fabs(g - r);
        diff.max_abs = std::max(diff.max_abs, d);
        diff.max_rel = std::max(diff.max_rel, d / std::max(std::fabs(r), 1e-12));
        err_sq += d * d;
        ref_sq += r * r;
    }
    diff.rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
    return diff;
}

}
