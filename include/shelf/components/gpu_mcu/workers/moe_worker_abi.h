#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/plan_arrays.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/linear/exl3_family/types.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h>

#include <cstdint>

namespace shelf::runtime::gpu_mcu {

inline constexpr const char* kGpuMcuMoeDecodePlan256Symbol =
    "shelf_gpu_mcu_moe_decode_plan_256";
inline constexpr const char* kGpuMcuMoeDecodePlan512Symbol =
    "shelf_gpu_mcu_moe_decode_plan_512";
inline constexpr const char* kGpuMcuBf16LinearPairR1Symbol =
    "shelf_gpu_mcu_bf16_exact_rows_pair_r1";
inline constexpr const char* kGpuMcuBf16LinearPairDynSymbol =
    "shelf_gpu_mcu_bf16_exact_rows_pair_dyn";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt1Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt1";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt1NMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt1_nmajor";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt2Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt2";
inline constexpr const char* kGpuMcuExl3GateUpSwigluSplitKR8Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_splitk_r8";
inline constexpr const char* kGpuMcuExl3GateUpSwigluSplitKR8NMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_splitk_r8_nmajor";
inline constexpr const char* kGpuMcuExl3GateUpSwigluReduceSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_reduce";
inline constexpr const char* kGpuMcuExl3DownR8Nt1Symbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt1";
inline constexpr const char* kGpuMcuExl3DownR8Nt1NMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt1_nmajor";
inline constexpr const char* kGpuMcuExl3LinearR8Nt1PkNMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_linear_r8_nt1_pk_nmajor";
inline constexpr const char* kGpuMcuExl3DownR8Nt2Symbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt2";
inline constexpr const char* kGpuMcuMoeCombineVec8Symbol =
    "shelf_gpu_mcu_moe_combine_vec8";
inline constexpr const char* kGpuMcuExl3B1RotatePairSymbol =
    "shelf_gpu_mcu_exl3_b1_rotate_pair";
inline constexpr const char* kGpuMcuExl3B1R8NMajorS1Symbol =
    "shelf_gpu_mcu_exl3_b1_r8_nmajor_s1";
inline constexpr const char* kGpuMcuExl3B1R8NMajorPairS1Symbol =
    "shelf_gpu_mcu_exl3_b1_r8_nmajor_pair_s1";
inline constexpr const char* kGpuMcuExl3B1R8NMajorSplitKSymbol =
    "shelf_gpu_mcu_exl3_b1_r8_nmajor_splitk";
inline constexpr const char* kGpuMcuExl3B1R8ReduceBf16Symbol =
    "shelf_gpu_mcu_exl3_b1_r8_reduce_bf16";
inline constexpr const char* kGpuMcuExl3B1RoutedDownR8Symbol =
    "shelf_gpu_mcu_exl3_b1_routed_down_r8";
inline constexpr const char* kGpuMcuExl3B1SharedDownR8Symbol =
    "shelf_gpu_mcu_exl3_b1_shared_down_r8";
inline constexpr const char* kGpuMcuExl3B1RotateQuadSymbol =
    "shelf_gpu_mcu_exl3_b1_rotate_quad";
inline constexpr const char* kGpuMcuExl3B1R8NMajorQuadS1Symbol =
    "shelf_gpu_mcu_exl3_b1_r8_nmajor_quad_s1";
inline constexpr const char* kGpuMcuHeadScreenRotatePrepSymbol =
    "shelf_gpu_mcu_head_screen_rotate_prep";
inline constexpr const char* kGpuMcuHeadScreenFwdR1Symbol =
    "shelf_gpu_mcu_head_screen_fwd_r1";
inline constexpr const char* kGpuMcuHeadScreenFwdR4Symbol =
    "shelf_gpu_mcu_head_screen_fwd_r4";
inline constexpr const char* kGpuMcuHeadScreenPickSymbol =
    "shelf_gpu_mcu_head_screen_pick";
inline constexpr const char* kGpuMcuHeadScreenDedupSymbol =
    "shelf_gpu_mcu_head_screen_dedup";
inline constexpr const char* kGpuMcuHeadScreenRefineArgmaxSymbol =
    "shelf_gpu_mcu_head_screen_refine_argmax";

struct alignas(16) McuHeadScreenVerifyArgs {
    const ::shelf::bf16_t* hidden = nullptr;
    const uint16_t* suh = nullptr;
    const void* screen_codes = nullptr;
    const uint16_t* screen_scales = nullptr;
    const uint16_t* trellis = nullptr;
    const uint16_t* svh = nullptr;
    int8_t* x_codes = nullptr;
    float* x_scales = nullptr;
    void* scratch = nullptr;
    float* refine_max_val = nullptr;
    int32_t* refine_max_id = nullptr;
    uint32_t rows = 0u;
    uint32_t vocab = 0u;
    uint32_t hidden_size = 0u;
    uint32_t input_stride = 0u;
    uint32_t code_stride = 0u;
    uint32_t scale_stride = 0u;
    uint32_t hot = 32u;
    uint32_t max_unique = 128u;
    float* full_logits = nullptr;
    const uint32_t* trace_offset = nullptr;
    uint32_t full_logits_use_screen = 0u;
    uint32_t prune_cfg = 0u;
};

inline uint32_t pack_head_screen_prune_cfg(uint32_t min_hot, float prune_gap) noexcept {
    if (min_hot == 0u || !(prune_gap > 0.0f)) return 0u;
    const uint32_t mh = min_hot > 0xFFFFu ? 0xFFFFu : min_hot;
    const float scaled = prune_gap * 256.0f;
    uint32_t q8 = scaled >= 65535.0f ? 65535u : static_cast<uint32_t>(scaled + 0.5f);
    if (q8 == 0u) q8 = 1u;
    return mh | (q8 << 16u);
}

static constexpr uint32_t kMcuShadowNgramRingCap = 16384u;
static constexpr uint32_t kMcuShadowNgramRingMask = kMcuShadowNgramRingCap - 1u;
static constexpr uint32_t kMcuShadowNgramBuckets = 16384u;
static constexpr uint32_t kMcuShadowNgramBucketMask = kMcuShadowNgramBuckets - 1u;
static constexpr uint32_t kMcuShadowNgramWays = 4u;

struct alignas(16) McuShadowNgramState {
    int32_t* ring = nullptr;
    uint32_t* buckets4 = nullptr;
    uint32_t* buckets3 = nullptr;
    uint32_t total_tokens = 0u;
    uint32_t pending_count = 0u;
    int32_t pending_tokens[16]{};
    uint32_t enabled = 0u;
    uint32_t min_match_replace = 6u;
    uint32_t min_match_extend = 5u;
    uint32_t min_match_full_skip = 8u;
    uint32_t copy_mode = 0u;
    uint32_t copy_streak = 0u;
    uint32_t fail_streak = 0u;
    uint32_t last_used_ngram = 0u;
    uint32_t bg_cand_valid = 0u;
    uint32_t bg_cand_mlen = 0u;
    uint32_t bg_pred_len = 0u;
    int32_t bg_pred[16]{};
    uint32_t hits_replace = 0u;
    uint32_t hits_extend = 0u;
    uint32_t hits_full_skip = 0u;
};

struct alignas(16) McuExl3B1RotateQuadArgs {
    const ::shelf::bf16_t* input = nullptr;
    const uint16_t* suh[4]{};
    int8_t* codes[4]{};
    float* scales[4]{};
    uint32_t k = 0u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuExl3B1LinearQuadArgs {
    const uint32_t* trellis[4]{};
    const uint16_t* svh[4]{};
    const int8_t* codes[4]{};
    const float* scales[4]{};
    ::shelf::bf16_t* output[4]{};
    uint32_t n[4]{};
    uint32_t block_end[4]{};
    uint32_t rate_x2[4]{};
    uint32_t k = 0u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuExl3B1ReduceGateRotateArgs {
    const float* partials = nullptr;
    const ::shelf::bf16_t* gate = nullptr;
    const uint16_t* suh = nullptr;
    int8_t* codes = nullptr;
    float* scales = nullptr;
    uint32_t q_heads = 16u;
    uint32_t kv_heads = 2u;
    uint32_t splits = 1u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuExl3B1LinearPairArgs {
    const uint32_t* trellis0 = nullptr;
    const uint16_t* svh0 = nullptr;
    const int8_t* codes0 = nullptr;
    const float* scales0 = nullptr;
    ::shelf::bf16_t* output0 = nullptr;
    uint32_t n0 = 0u;
    uint32_t blocks0 = 0u;
    const uint32_t* trellis1 = nullptr;
    const uint16_t* svh1 = nullptr;
    const int8_t* codes1 = nullptr;
    const float* scales1 = nullptr;
    ::shelf::bf16_t* output1 = nullptr;
    uint32_t n1 = 0u;
    uint32_t k = 0u;
};

struct alignas(16) McuExl3B1RotatePairArgs {
    const ::shelf::bf16_t* input = nullptr;
    const uint16_t* suh0 = nullptr;
    int8_t* codes0 = nullptr;
    float* scales0 = nullptr;
    const uint16_t* suh1 = nullptr;
    int8_t* codes1 = nullptr;
    float* scales1 = nullptr;
    uint32_t k = 0u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuExl3B1NormGateRotateArgs {
    const float* rec_out = nullptr;
    const ::shelf::bf16_t* norm_weight = nullptr;
    const ::shelf::bf16_t* z = nullptr;
    const uint16_t* suh = nullptr;
    int8_t* codes = nullptr;
    float* scales = nullptr;
    uint32_t num_heads = 32u;
    float eps = 1e-6f;
};

struct alignas(16) McuExl3B1LinearArgs {
    const uint32_t* trellis = nullptr;
    const uint16_t* svh = nullptr;
    const int8_t* codes = nullptr;
    const float* scales = nullptr;
    float* yprime = nullptr;
    ::shelf::bf16_t* output = nullptr;
    uint32_t n = 0u;
    uint32_t k = 0u;
    uint32_t splits = 1u;
    uint32_t rate_x2 = 8u;
};

struct alignas(16) McuBf16LinearPairArgs {
    const ::shelf::bf16_t* weight0 = nullptr;
    void* output0 = nullptr;
    uint32_t output_dtype0 = 1u;
    uint32_t n0 = 0u;
    uint32_t output_row_stride0 = 0u;
    uint32_t blocks0 = 0u;
    const ::shelf::bf16_t* weight1 = nullptr;
    void* output1 = nullptr;
    uint32_t output_dtype1 = 1u;
    uint32_t n1 = 0u;
    uint32_t output_row_stride1 = 0u;
    uint32_t rows = 1u;
    const ::shelf::bf16_t* input = nullptr;
    uint32_t k = 0u;
    uint32_t input_row_stride = 0u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuMoeDecodePlanArgs {
    const float* logits = nullptr;
    uint32_t stride = 0;
    uint32_t rows = 0;
    uint32_t capacity = 0;
    uint32_t reserved0 = 0;
    uint32_t* error_word = nullptr;
    uint32_t* route_freq = nullptr;
    ::shelf::kernel::MoePlanArrays plan{};
};

struct alignas(16) McuExl3GateUpSwigluArgs {
    ::shelf::kernel::Exl3GemmArgs gate{};
    ::shelf::kernel::Exl3GemmArgs up{};
    void* act_output = nullptr;
    float* split_partial = nullptr;
    uint32_t act_row_stride = 0;
    uint32_t bf16_intermediate = 0;
    uint32_t splits = 1;
    uint32_t row_stride_p = 1;
};

struct alignas(16) McuMoeCombineVec8Args {
    ::shelf::bf16_t* output = nullptr;
    const ::shelf::bf16_t* expert_output = nullptr;
    const float* sel_weight = nullptr;
    const int32_t* slot_row_of = nullptr;
    const ::shelf::bf16_t* shared_output = nullptr;
    const float* shared_gate_weight = nullptr;
    uint32_t rows = 0;
    uint32_t top_k = 0;
    uint32_t features = 0;
    uint32_t expert_row_stride = 0;
    uint32_t shared_row_stride = 0;
    uint32_t shared_gate_row_stride = 0;
    uint32_t include_experts = 1;
    uint32_t gate_sigmoid = 0;
    uint32_t gate_bf16 = 0;
    uint32_t reserved0 = 0;
};

struct alignas(8) McuPtrArg {
    uint64_t ptr = 0;
};

static_assert(sizeof(McuPtrArg) == 8);

GpuMcuWorkerImage gpu_mcu_moe_router_image();
GpuMcuWorkerImage gpu_mcu_exl3_grouped_image();
GpuMcuWorkerImage gpu_mcu_moe_combine_image();
GpuMcuWorkerImage gpu_mcu_bf16_linear_pair_image();
GpuMcuWorkerImage gpu_mcu_head_screen_image();

}
