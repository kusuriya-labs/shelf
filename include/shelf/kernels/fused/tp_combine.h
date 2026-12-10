#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

struct TpSumResidualArgs {
    void* out = nullptr;
    const void* own = nullptr;
    const void* const* peers = nullptr;
    uint32_t peer_count = 0;
    uint32_t self_rank = 0;
    const void* residual = nullptr;
    uint64_t rows = 0;
    uint32_t features = 0;
    uint32_t combine_stride = 0;
    uint32_t residual_stride = 0;
    uint32_t output_stride = 0;
};

struct TpSumHyperApplyArgs {
    void* out = nullptr;
    const void* own = nullptr;
    const void* const* peers = nullptr;
    uint32_t peer_count = 0;
    uint32_t self_rank = 0;
    const void* raw = nullptr;
    const void* injection = nullptr;
    uint64_t rows = 0;
    uint32_t hidden = 0;
    uint32_t hc = 0;
    uint32_t combine_stride = 0;
    uint32_t raw_stride = 0;
    uint32_t injection_stride = 0;
    uint32_t output_stride = 0;
};

struct TpSumHyperApplyRmsNormArgs {
    void* out = nullptr;
    void* norm_out = nullptr;
    const void* own = nullptr;
    const void* const* peers = nullptr;
    uint32_t peer_count = 0;
    uint32_t self_rank = 0;
    const void* raw = nullptr;
    const void* injection = nullptr;
    const void* norm_weight = nullptr;
    uint64_t rows = 0;
    uint32_t hidden = 0;
    uint32_t hc = 0;
    uint32_t combine_stride = 0;
    uint32_t raw_stride = 0;
    uint32_t injection_stride = 0;
    uint32_t output_stride = 0;
    uint32_t norm_output_stride = 0;
    float eps = 1e-6f;
};

struct TpSplitResidualArgs {
    void* out = nullptr;
    const void* src_lo = nullptr;
    const void* src_hi = nullptr;
    uint64_t split_row = 0;
    const void* residual = nullptr;
    uint64_t rows = 0;
    uint32_t features = 0;
    uint32_t lo_stride = 0;
    uint32_t hi_stride = 0;
    uint32_t residual_stride = 0;
    uint32_t output_stride = 0;
    bool src_is_f32 = false;
};

struct TpSplitHyperApplyArgs {
    void* out = nullptr;
    void* norm_out = nullptr;
    const void* src_lo = nullptr;
    const void* src_hi = nullptr;
    uint64_t split_row = 0;
    const void* raw = nullptr;
    const void* injection = nullptr;
    const void* norm_weight = nullptr;
    uint64_t rows = 0;
    uint32_t hidden = 0;
    uint32_t hc = 0;
    uint32_t lo_stride = 0;
    uint32_t hi_stride = 0;
    uint32_t raw_stride = 0;
    uint32_t injection_stride = 0;
    uint32_t output_stride = 0;
    uint32_t norm_output_stride = 0;
    float eps = 1e-6f;
    bool with_rmsnorm = false;
    bool src_is_f32 = false;
};

hipError_t launch_tp_sum_residual_bf16(const TpSumResidualArgs& args, hipStream_t stream);

hipError_t launch_tp_sum_hyper_apply_bf16(const TpSumHyperApplyArgs& args,
                                          hipStream_t stream);

hipError_t launch_tp_sum_hyper_apply_rmsnorm_bf16(const TpSumHyperApplyRmsNormArgs& args,
                                                  hipStream_t stream);

struct TpQuadResidualArgs {
    void* out = nullptr;
    const void* src_q[4] = {nullptr, nullptr, nullptr, nullptr};
    uint64_t q_bounds[4] = {0, 0, 0, 0};
    const void* residual = nullptr;
    uint64_t rows = 0;
    uint32_t features = 0;
    uint32_t src_stride = 0;
    uint32_t residual_stride = 0;
    uint32_t output_stride = 0;
    bool src_is_f32 = false;
};

struct TpQuadHyperApplyArgs {
    void* out = nullptr;
    void* norm_out = nullptr;
    const void* src_q[4] = {nullptr, nullptr, nullptr, nullptr};
    uint64_t q_bounds[4] = {0, 0, 0, 0};
    const void* raw = nullptr;
    const void* injection = nullptr;
    const void* norm_weight = nullptr;
    uint64_t rows = 0;
    uint32_t hidden = 0;
    uint32_t hc = 0;
    uint32_t src_stride = 0;
    uint32_t raw_stride = 0;
    uint32_t injection_stride = 0;
    uint32_t output_stride = 0;
    uint32_t norm_output_stride = 0;
    float eps = 1e-6f;
    bool with_rmsnorm = false;
    bool src_is_f32 = false;
};

hipError_t launch_tp_split_residual_bf16(const TpSplitResidualArgs& args,
                                         hipStream_t stream);

hipError_t launch_tp_split_hyper_apply_bf16(const TpSplitHyperApplyArgs& args,
                                            hipStream_t stream);

hipError_t launch_tp_quad_residual_bf16(const TpQuadResidualArgs& args,
                                        hipStream_t stream);

hipError_t launch_tp_quad_hyper_apply_bf16(const TpQuadHyperApplyArgs& args,
                                           hipStream_t stream);

enum class Tp4OneShotMode : uint32_t {
    Plain = 0,
    ResidualAdd = 1,
    HyperApply = 2,
    HyperApplyRmsNorm = 3,
};

struct Tp4OneShotArgs {
    uint32_t self_rank = 0;
    uint32_t rank_count = 4;
    Tp4OneShotMode mode = Tp4OneShotMode::Plain;
    bool has_moe_combine = false;
    bool moe_include_experts = false;
    bool moe_gate_sigmoid = false;
    bool moe_gate_bf16 = false;
    uint32_t rows = 0;
    uint32_t hidden = 0;
    uint32_t hc = 0;
    uint32_t own_stride = 0;
    uint32_t raw_stride = 0;
    uint32_t injection_stride = 0;
    uint32_t output_stride = 0;
    uint32_t norm_output_stride = 0;
    uint32_t inbox_slot_stride_u4 = 0;
    uint32_t inbox_rank_stride_u4 = 0;
    uint32_t inbox_row_stride_u4 = 0;
    uint32_t moe_top_k = 0;
    uint32_t moe_expert_row_stride = 0;
    uint32_t moe_shared_row_stride = 0;
    uint32_t moe_shared_gate_row_stride = 0;
    float eps = 1e-6f;
    void* my_inbox = nullptr;
    void* peer_inbox[3] = {nullptr, nullptr, nullptr};
    uint32_t* my_flags = nullptr;
    uint32_t* peer_flags[3] = {nullptr, nullptr, nullptr};
    uint32_t* my_seq = nullptr;
    const uint32_t* aborted = nullptr;
    const void* own = nullptr;
    void* plain_out = nullptr;
    const void* raw = nullptr;
    const void* injection = nullptr;
    void* out = nullptr;
    const void* norm_weight = nullptr;
    void* norm_out = nullptr;
    const void* moe_expert_output = nullptr;
    const float* moe_sel_weight = nullptr;
    const int32_t* moe_slot_row_of = nullptr;
    const void* moe_shared_output = nullptr;
    const void* moe_shared_gate_weight = nullptr;
};

hipError_t launch_tp4_oneshot_ar_bf16(const Tp4OneShotArgs& args, hipStream_t stream);

}  // namespace shelf::kernel
