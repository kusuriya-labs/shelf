#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/models/muse_glimmer/kernels/megakernel.h>

#include <cstddef>
#include <cstdint>

namespace shelf::muse_glimmer {

inline constexpr const char* kGpuMcuMuseDecodeRotG4K5Symbol =
    "shelf_gpu_mcu_muse_glimmer_decode_rotg4_k5";
inline constexpr const char* kGpuMcuMuseDecodeRotG4K4Symbol =
    "shelf_gpu_mcu_muse_glimmer_decode_rotg4_k4";
inline constexpr const char* kGpuMcuMuseDecodeBf16Symbol =
    "shelf_gpu_mcu_muse_glimmer_decode_bf16";
inline constexpr const char* kGpuMcuMuseLmHeadSampleSymbol =
    "shelf_gpu_mcu_muse_glimmer_lm_head_sample";

inline constexpr std::uint32_t kMuseMcuMaxGrid = 128u;
inline constexpr std::uint32_t kMuseMcuDefaultFullFallbackSteps = 8u;
inline constexpr std::uint32_t kMuseMcuHidden = 6656u;
inline constexpr std::uint32_t kMuseMcuQuery = 4096u;
inline constexpr std::uint32_t kMuseMcuKv = 256u;
inline constexpr std::uint32_t kMuseMcuInter = 19968u;
inline constexpr std::uint32_t kMuseMcuHeadDim = 128u;
inline constexpr std::uint32_t kMuseMcuQHeads = 32u;
inline constexpr std::uint32_t kMuseMcuKvHeads = 2u;
inline constexpr std::uint32_t kMuseMcuQPerKv = 16u;
inline constexpr std::uint32_t kMuseMcuMaxSplits = 64u;
inline constexpr std::uint32_t kMuseMcuRingCap = 2048u;
inline constexpr std::uint32_t kMuseMcuMaxCtrlPages = 65536u;

struct alignas(256) MuseMcuWorkspace {
    alignas(128) std::uint32_t arrival;
    alignas(128) std::uint32_t epoch;
    alignas(128) std::uint32_t lm_arrival;
    alignas(128) std::uint32_t lm_epoch;
    alignas(128) std::uint32_t ring_tail[kMuseMcuKvHeads];
    alignas(128) std::uint32_t ctrl_pass[kMuseMcuKvHeads];
    alignas(128) float ctrl_hi[kMuseMcuKvHeads];
    alignas(128) float base_lse[kMuseMcuKvHeads][kMuseMcuQPerKv];
    alignas(128) float tail_risk_max;
    alignas(128) std::uint32_t used_sparse_any;
    alignas(16) std::uint32_t ring_pages[kMuseMcuKvHeads][kMuseMcuRingCap];
    alignas(16) float ctrl_scores[kMuseMcuKvHeads][kMuseMcuMaxCtrlPages];
    alignas(16) bf16_t hidden[kMuseMcuHidden];
    alignas(16) bf16_t norm[kMuseMcuHidden];
    alignas(16) bf16_t ar[kMuseMcuHidden];
    alignas(16) bf16_t q[kMuseMcuQuery];
    alignas(16) bf16_t k[kMuseMcuKv];
    alignas(16) bf16_t v[kMuseMcuKv];
    alignas(16) bf16_t attn_gate[kMuseMcuQuery];
    alignas(16) bf16_t q_ready[kMuseMcuQuery];
    alignas(16) bf16_t k_ready[kMuseMcuKv];
    alignas(16) bf16_t gated_ctx[kMuseMcuQuery];
    alignas(16) bf16_t mlp_gate[kMuseMcuInter];
    alignas(16) bf16_t mlp_up[kMuseMcuInter];
    alignas(16) std::int8_t codes[4][kMuseMcuInter];
    alignas(16) float scales[4][kMuseMcuInter / 128u];
    alignas(16) float accum[163840];
    alignas(16) float attn_out_part[kMuseMcuQHeads][kMuseMcuMaxSplits][kMuseMcuHeadDim];
    alignas(16) float attn_m_part[kMuseMcuQHeads][kMuseMcuMaxSplits];
    alignas(16) float attn_l_part[kMuseMcuQHeads][kMuseMcuMaxSplits];
    alignas(16) float lm_top1_val[kMuseMcuMaxGrid];
    alignas(16) std::int32_t lm_top1_id[kMuseMcuMaxGrid];
    alignas(16) float lm_top2_val[kMuseMcuMaxGrid];
};

struct alignas(64) MuseGlimmerSparseFallbackState {
    std::uint32_t sparse_mode = 1u;
    std::uint32_t full_fallback_steps = 0u;
    std::uint32_t anchor_pos = 0u;
    std::uint32_t rewind_this_step = 0u;
    std::uint32_t used_sparse_this_step = 0u;
    std::uint32_t force_rewind_once = 0u;
    std::uint32_t fallback_enabled = 1u;
    std::uint32_t fallback_count = 0u;
    std::uint32_t rewind_count = 0u;
    std::uint32_t steps_executed = 0u;
    float tail_risk_thresh = 0.02f;
    float margin_thresh = 0.5f;
    float last_tail_risk = 0.0f;
    float last_margin = 0.0f;
    float last_top1_logit = 0.0f;
    std::int32_t last_token_id = -1;
};

struct alignas(64) MuseGlimmerMcuDecodeArgs {
    MuseGlimmerMegakernelArgs mk{};
    MuseGlimmerSparseFallbackState* fallback_state = nullptr;
    std::uint32_t active_grid = 0u;
    std::uint32_t reserved0 = 0u;
};

struct alignas(64) MuseGlimmerMcuLmHeadArgs {
    void* workspace = nullptr;
    const bf16_t* hidden_in = nullptr;
    const bf16_t* final_norm_param = nullptr;
    const std::uint16_t* lm_trellis = nullptr;
    const std::uint16_t* lm_suh = nullptr;
    const std::uint16_t* lm_svh = nullptr;
    std::uint32_t lm_bits = 6u;
    std::uint32_t lm_head_rows = 0u;
    std::uint32_t vocab_size = 0u;
    std::uint32_t active_grid = 0u;
    float rms_norm_eps = 1e-5f;
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 0.0f;
    std::uint32_t write_logits = 1u;
    bf16_t* selected_out = nullptr;
    float* logits_out = nullptr;
    std::int32_t* sampled_out = nullptr;
    MuseGlimmerSparseFallbackState* fallback_state = nullptr;
    std::uint32_t* rewind_flag = nullptr;
    std::uint32_t* error_word = nullptr;
};

}
