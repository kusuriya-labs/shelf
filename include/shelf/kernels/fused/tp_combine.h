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

hipError_t launch_tp_split_residual_bf16(const TpSplitResidualArgs& args,
                                         hipStream_t stream);

hipError_t launch_tp_split_hyper_apply_bf16(const TpSplitHyperApplyArgs& args,
                                            hipStream_t stream);

}  // namespace shelf::kernel
