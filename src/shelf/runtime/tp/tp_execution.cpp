#include <shelf/runtime/tp/tp_execution.h>
#include <shelf/runtime/cvec.h>

#include <algorithm>

namespace shelf::runtime {

bool tp_bf16_views_disjoint(const void* a, uint64_t a_rows, uint64_t a_stride,
                            const void* b, uint64_t b_rows, uint64_t b_stride) noexcept {
    if (a == nullptr || b == nullptr || !a_stride || !b_stride || !a_rows || !b_rows) return true;
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    return pa <= pb ? a_rows <= (pb - pa) / sizeof(uint16_t) / a_stride
                    : b_rows <= (pa - pb) / sizeof(uint16_t) / b_stride;
}

bool tp_norm_outputs_disjoint(const TpSumTarget& t) noexcept {
    auto separate = [&](const void* p, uint64_t rows, uint32_t stride) {
        return tp_bf16_views_disjoint(t.norm_output, t.rows, t.norm_output_row_stride,
                                      p, rows, stride);
    };
    return separate(t.ptr, t.rows, t.row_stride) &&
           separate(t.fusion_output, t.rows, t.output_row_stride) &&
           separate(t.residual, t.rows, t.residual_row_stride) &&
           separate(t.injection, t.rows, t.injection_row_stride) &&
           separate(t.norm_weight, t.hc, t.hidden) &&
           tp_bf16_views_disjoint(t.fusion_output, t.rows, t.output_row_stride,
                                  t.norm_weight, t.hc, t.hidden);
}

static bool tp_moe_inputs_disjoint(const TpSumTarget& t, const void* out,
                                   uint32_t out_stride) noexcept {
    const auto& m = t.moe_combine;
    const auto disjoint = [&](const void* input, uint32_t rows, uint64_t stride) {
        return tp_bf16_views_disjoint(out, t.rows, out_stride, input, rows, stride);
    };
    const uint32_t rows = static_cast<uint32_t>(t.rows);
    const uint64_t gate_stride = uint64_t{m.shared_gate_row_stride} * (m.gate_bf16 ? 1u : 2u);
    return disjoint(m.expert_output, m.expert_rows, m.expert_row_stride) &&
           disjoint(m.shared_output, rows, m.shared_row_stride) &&
           disjoint(m.shared_gate_weight, rows, gate_stride) &&
           disjoint(m.sel_weight, rows, 2u * m.top_k) &&
           disjoint(m.slot_row_of, rows, 2u * m.top_k);
}

static bool tp4_target_layout(const TpSumTarget& t) noexcept {
    if (t.dtype != ValueDType::BF16) return false;
    if (t.feature_count == 0u || (t.feature_count & 7u) != 0u) {
        return false;
    }
    const auto aligned16 = [](const void* p) noexcept {
        return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
    };
    if (t.moe_combine.active) {
        const auto& m = t.moe_combine;
        if (m.sel_weight == nullptr || m.slot_row_of == nullptr) return false;
        if (m.top_k == 0u || m.top_k > 16u) return false;
        if (m.include_experts) {
            if (!m.expert_rows || !aligned16(m.expert_output) || m.expert_row_stride < t.feature_count ||
                (m.expert_row_stride & 7u) != 0u) {
                return false;
            }
        }
        if ((m.shared_output == nullptr) != (m.shared_gate_weight == nullptr)) return false;
        if (m.shared_output != nullptr) {
            if (!aligned16(m.shared_output) || m.shared_row_stride < t.feature_count ||
                (m.shared_row_stride & 7u) != 0u || m.shared_gate_row_stride == 0u) {
                return false;
            }
        }
        if (t.rows > 1u) {
            const bool plain = t.fusion == TpCombineFusion::None;
            if (!tp_moe_inputs_disjoint(t, plain ? t.ptr : t.fusion_output,
                                       plain ? t.row_stride : t.output_row_stride) ||
                (t.fusion == TpCombineFusion::HyperApplyRmsNorm &&
                 !tp_moe_inputs_disjoint(t, t.norm_output, t.norm_output_row_stride)))
                return false;
        }
    } else {
        if (!aligned16(t.ptr) || t.row_stride < t.feature_count || (t.row_stride & 7u) != 0u) {
            return false;
        }
    }
    if (t.fusion == TpCombineFusion::None) {
        return aligned16(t.ptr) && t.row_stride >= t.feature_count && (t.row_stride & 7u) == 0u;
    }
    if (t.fusion == TpCombineFusion::ResidualAdd) {
        return aligned16(t.residual) && aligned16(t.fusion_output) &&
               t.residual_row_stride >= t.feature_count && (t.residual_row_stride & 7u) == 0u &&
               t.output_row_stride >= t.feature_count && (t.output_row_stride & 7u) == 0u;
    }
    if (t.fusion == TpCombineFusion::HyperApply ||
        t.fusion == TpCombineFusion::HyperApplyRmsNorm) {
        const uint64_t width = 4ull * t.hidden;
        if (t.hc != 4u || t.hidden != t.feature_count) return false;
        if (!aligned16(t.residual) || t.injection == nullptr || !aligned16(t.fusion_output)) {
            return false;
        }
        if (t.residual_row_stride < width || (t.residual_row_stride & 7u) != 0u ||
            t.injection_row_stride < 4u ||
            t.output_row_stride < width || (t.output_row_stride & 7u) != 0u) {
            return false;
        }
        if (t.fusion == TpCombineFusion::HyperApplyRmsNorm) {
            if (!aligned16(t.norm_weight) || !aligned16(t.norm_output) ||
                t.norm_output_row_stride < width || (t.norm_output_row_stride & 7u) != 0u) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool tp4_oneshot_target_eligible(const TpSumTarget& t) noexcept {
    return t.rows != 0u && t.rows <= 64u && t.feature_count <= 4096u && tp4_target_layout(t);
}

bool tp2_pair_moe_target_eligible(const TpSumTarget& t, std::size_t capacity) noexcept {
    return t.moe_combine.active &&
           (t.moe_combine.include_experts || t.moe_combine.shared_output != nullptr) &&
           tp4_twoshot_target_eligible(t, capacity) &&
           tp_moe_inputs_disjoint(t, t.ptr, t.row_stride);
}

bool tp4_twoshot_target_eligible(const TpSumTarget& t, std::size_t capacity) noexcept {
    if (t.rows <= 64u || t.rows > UINT32_MAX || !t.ptr ||
        (reinterpret_cast<uintptr_t>(t.ptr) & 15u) || (t.feature_count & 31u) ||
        t.row_stride < t.feature_count || (t.row_stride & 7u) ||
        !tp4_target_layout(t) || !tp_norm_outputs_disjoint(t)) return false;
    if (t.rows > capacity / sizeof(uint16_t) / t.row_stride ||
        (t.rows + 1u) / 2u > capacity / sizeof(float) / t.feature_count) return false;
    if (t.fusion == TpCombineFusion::None) return true;
    auto overlaps = [&](const void* p, uint64_t rows, uint32_t stride) {
        return !tp_bf16_views_disjoint(t.ptr, t.rows, t.row_stride, p, rows, stride);
    };
    return !overlaps(t.residual, t.rows, t.residual_row_stride) &&
           !overlaps(t.fusion_output, t.rows, t.output_row_stride) &&
           !overlaps(t.injection, t.rows, t.injection_row_stride) &&
           !overlaps(t.norm_weight, t.hc, t.hidden);
}

}  // namespace shelf::runtime
