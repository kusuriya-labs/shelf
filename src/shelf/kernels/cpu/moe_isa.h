#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <shelf/kernels/cpu/moe.h>

namespace shelf::cpu_moe::detail {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr unsigned kRowGroup = 8;
constexpr unsigned kPrefetchBytes = 4096;

inline unsigned effective_rate_x2(const Matrix& m) {
    return m.rate_x2 ? m.rate_x2 : m.bits * 2u;
}

struct Activation {
    std::vector<uint32_t> packed;
    std::vector<float> scales;
    std::vector<int32_t> bias128;
    void resize(unsigned k) {
        packed.resize(k / 4);
        scales.resize(k / 128);
        bias128.resize(k / 128);
    }
};

struct IsaOps {
    const char* name;
    void (*prepare)(Matrix m, const float* input, Activation& x, bool hy4);
    void (*project)(Matrix m, const Activation* x, unsigned rows, float* out, unsigned n, float* y, bool hy4);
};

const IsaOps& get_avx2_ops();
const IsaOps& get_avx512_ops();
const IsaOps& select_isa_ops();

} // namespace shelf::cpu_moe::detail
