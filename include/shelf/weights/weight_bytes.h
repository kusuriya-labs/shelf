#pragma once

#include <shelf/core/memory/tensor.h>
#include <shelf/weights/matrix_weight.h>

#include <cstddef>
#include <cstdint>

namespace shelf::weights {

inline std::uint64_t tensor_bytes(const gpu::Tensor& t) {
    if (t.ndim() == 0) return 0u;
    std::size_t bytes = 0u;
    if (!t.required_span_bytes(bytes).ok()) return 0u;
    return static_cast<std::uint64_t>(bytes);
}

inline void add_matrix_bytes(std::uint64_t& total, const MatrixWeight& w) {
    if (w.encoding == MatrixEncoding::Bf16) {
        total += static_cast<std::uint64_t>(w.rows) * w.cols * 2u;
        return;
    }
    total += tensor_bytes(w.codes);
    total += tensor_bytes(w.scales);
    total += tensor_bytes(w.row_ref);
    total += tensor_bytes(w.exl3_rate_blocks);
    total += tensor_bytes(w.exl3_suh);
    total += tensor_bytes(w.exl3_svh);
    total += tensor_bytes(w.exl3_marker);
    total += tensor_bytes(w.srd_dense_codes);
    total += tensor_bytes(w.srd_su);
    total += tensor_bytes(w.srd_sv);
    total += tensor_bytes(w.srd_act_mu);
    total += tensor_bytes(w.srd_mean_bias);
    total += tensor_bytes(w.srd_row_perm);
}

}
