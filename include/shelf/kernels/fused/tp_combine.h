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

struct Tp2WideArArgs {
    uint32_t self_rank = 0u;
    uint32_t rows = 0u;
    uint32_t hidden = 0u;
    uint32_t stride = 0u;
    uint32_t max_rows = 0u;
    void* my_inbox = nullptr;
    void* peer_inbox = nullptr;
    uint32_t* my_flags = nullptr;
    uint32_t* peer_flags = nullptr;
    uint32_t* my_seq = nullptr;
    const uint32_t* aborted = nullptr;
    void* data = nullptr;
};

hipError_t launch_tp2_wide_ar_bf16(const Tp2WideArArgs& args, hipStream_t stream);

constexpr uint32_t kTpTi8GroupElems = 32u;
constexpr uint32_t kTpTi8GroupBytes = 48u;
constexpr uint32_t kTp4TwoShotMaxTiles = 64u;
constexpr uint32_t kTp4TwoShotFlagStride = 16u;

inline uint64_t tp_ti8_buffer_bytes(uint64_t groups) noexcept {
    return groups * 48ull;
}

struct Tp4TwoShotTi8Args {
    uint32_t self_rank = 0u;
    uint32_t intra_rank = 0u;
    uint32_t cross_rank = 0u;
    uint32_t half_owner = 0u;
    uint32_t is_sw0 = 0u;
    Tp4OneShotMode mode = Tp4OneShotMode::Plain;
    uint32_t rows = 0u;
    uint32_t hidden = 0u;
    uint32_t hc = 0u;
    uint32_t own_stride = 0u;
    uint32_t raw_stride = 0u;
    uint32_t injection_stride = 0u;
    uint32_t output_stride = 0u;
    uint32_t norm_output_stride = 0u;
    uint32_t seq = 0u;
    uint32_t parity = 0u;
    uint32_t done_epoch = 0u;
    float eps = 1e-6f;
    void* my_s1_recv = nullptr;
    void* intra_s1_recv = nullptr;
    void* my_s2_recv = nullptr;
    void* cross_s2_recv = nullptr;
    void* my_s2_self = nullptr;
    void* my_s3_recv = nullptr;
    void* intra_s3_recv = nullptr;
    uint32_t* my_flags = nullptr;
    uint32_t* intra_flags = nullptr;
    uint32_t* cross_flags = nullptr;
    uint32_t* my_done_counter = nullptr;
    uint32_t* done_slot = nullptr;
    uint32_t* aborted = nullptr;
    const void* own = nullptr;
    void* plain_out = nullptr;
    const void* raw = nullptr;
    const void* injection = nullptr;
    void* out = nullptr;
    const void* norm_weight = nullptr;
    void* norm_out = nullptr;
    bool has_moe_combine = false;
    bool moe_include_experts = false;
    bool moe_gate_sigmoid = false;
    bool moe_gate_bf16 = false;
    bool fp32_exchange = false;
    uint32_t moe_expert_rows = 0u;
    uint32_t moe_top_k = 0u;
    uint32_t moe_expert_row_stride = 0u;
    uint32_t moe_shared_row_stride = 0u;
    uint32_t moe_shared_gate_row_stride = 0u;
    const void* moe_expert_output = nullptr;
    const float* moe_sel_weight = nullptr;
    const int32_t* moe_slot_row_of = nullptr;
    const void* moe_shared_output = nullptr;
    const void* moe_shared_gate_weight = nullptr;
};

struct Tp2IntraArArgs {
    uint32_t self_rank = 0u;
    bool peer_written = false;
    Tp4OneShotMode mode = Tp4OneShotMode::Plain;
    uint32_t rows = 0u;
    uint32_t rs_split_row = 0u;
    uint32_t hidden = 0u;
    uint32_t hc = 0u;
    uint32_t own_stride = 0u;
    uint32_t raw_stride = 0u;
    uint32_t injection_stride = 0u;
    uint32_t output_stride = 0u;
    uint32_t norm_output_stride = 0u;
    uint32_t seq = 0u;
    uint32_t parity = 0u;
    uint32_t done_epoch = 0u;
    float eps = 1e-6f;
    void* my_recv = nullptr;
    void* peer_recv = nullptr;
    uint32_t* my_flags = nullptr;
    uint32_t* peer_flags = nullptr;
    uint32_t* my_done_counter = nullptr;
    uint32_t* done_slot = nullptr;
    uint32_t* aborted = nullptr;
    const void* own = nullptr;
    void* plain_out = nullptr;
    const void* raw = nullptr;
    const void* injection = nullptr;
    void* out = nullptr;
    const void* norm_weight = nullptr;
    void* norm_out = nullptr;
    bool has_moe_combine = false;
    bool moe_include_experts = false;
    bool moe_gate_sigmoid = false;
    bool moe_gate_bf16 = false;
    uint32_t moe_expert_rows = 0u;
    uint32_t moe_top_k = 0u;
    uint32_t moe_expert_row_stride = 0u;
    uint32_t moe_shared_row_stride = 0u;
    uint32_t moe_shared_gate_row_stride = 0u;
    const void* moe_expert_output = nullptr;
    const float* moe_sel_weight = nullptr;
    const int32_t* moe_slot_row_of = nullptr;
    const void* moe_shared_output = nullptr;
    const void* moe_shared_gate_weight = nullptr;
};

struct Tp2AllGatherArgs {
    uint32_t self_rank = 0u;
    uint32_t rows = 0u;
    uint32_t split_row = 0u;
    uint32_t features = 0u;
    uint32_t row_stride = 0u;
    uint32_t seq = 0u;
    uint32_t parity = 0u;
    void* my_buf = nullptr;
    void* peer_buf = nullptr;
    uint32_t* my_flags = nullptr;
    uint32_t* peer_flags = nullptr;
    uint32_t* aborted = nullptr;
};

hipError_t launch_tp4_twoshot_ti8_ar_bf16(const Tp4TwoShotTi8Args& args, hipStream_t stream);

hipError_t launch_tp2_intra_ar_bf16(const Tp2IntraArArgs& args, hipStream_t stream);

hipError_t launch_tp2_sp_allgather_bf16(const Tp2AllGatherArgs& args, hipStream_t stream);

hipError_t launch_tp_ti8_roundtrip_bf16(const void* src, void* wire, void* dst,
                                        uint64_t num_elements, hipStream_t stream);

}  // namespace shelf::kernel
