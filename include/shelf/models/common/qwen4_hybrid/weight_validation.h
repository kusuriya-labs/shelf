#pragma once

#include <shelf/core/status.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/models/common/qwen4_hybrid/weights.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace shelf {
namespace qwen4_hybrid {

// The shape checks both Qwen4 checkpoint contracts apply identically. The routed expert
// plane and the per-encoding matrix checks are not here: a Qwen4-Exp plane may be EXL3,
// MXFP4 or per-channel FP8 while a Qwen4-MoE plane is block FP8, so those stay with the
// encoding-specific loader.

inline Status expect_qwen4_tensor_1d(const gpu::Tensor& tensor, std::size_t size,
                                     const char* what, const char* who) {
    if (tensor.ndim() != 1u || tensor.dim(0) != size) {
        return Status::invalid_argument(
            (std::string(who) + " tensor is not [size]: " + what).c_str(), __FILE__,
            __LINE__);
    }
    return Status::make_ok();
}

inline Status expect_qwen4_conv(const gpu::Tensor& tensor, std::size_t features,
                                std::size_t kernel, const char* what, const char* who) {
    if (tensor.ndim() != 3u || tensor.dim(0) != features || tensor.dim(1) != 1u ||
        tensor.dim(2) != kernel) {
        return Status::invalid_argument(
            (std::string(who) + " depthwise conv is not [features,1,kernel]: " + what)
                .c_str(),
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

// Shared hyper-connection shape check. `matrix_check` is the family's own matrix
// validator, because its accepted encodings differ between checkpoint contracts.
template <typename MatrixCheck>
Status expect_qwen4_hyper(const Qwen4HyperConnectionWeights& hc, std::uint32_t hidden,
                          std::uint32_t hc_count, std::uint32_t lowrank,
                          const char* what, const char* who, MatrixCheck matrix_check) {
    const std::uint32_t width = hc_count * hidden;
    Status st = matrix_check(hc.input_mix_down, lowrank, width, what);
    if (!st.ok()) return st;
    st = matrix_check(hc.input_mix_up, width, lowrank, what);
    if (!st.ok()) return st;
    st = matrix_check(hc.block_inject, hc_count, width, what);
    if (!st.ok()) return st;
    return expect_qwen4_tensor_1d(hc.hc_norm, width, what, who);
}

}  // namespace qwen4_hybrid
}  // namespace shelf
