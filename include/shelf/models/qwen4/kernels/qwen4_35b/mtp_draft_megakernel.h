#pragma once

#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>

#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kQwen4_35bMtpMaxM = 16u;
inline constexpr uint32_t kQwen4_35bMtpAttnSplits = 8u;

inline constexpr size_t kQwen4_35bMtpOffHyperA = 0u;
inline constexpr size_t kQwen4_35bMtpOffHyperB = kQwen4_35bMtpOffHyperA + static_cast<size_t>(kQwen4_35bMtpMaxM) * 16u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffNormed = kQwen4_35bMtpOffHyperB + static_cast<size_t>(kQwen4_35bMtpMaxM) * 16u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffHcLow = kQwen4_35bMtpOffNormed + static_cast<size_t>(kQwen4_35bMtpMaxM) * 16u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffHcUp = kQwen4_35bMtpOffHcLow + static_cast<size_t>(kQwen4_35bMtpMaxM) * 1024u;
inline constexpr size_t kQwen4_35bMtpOffMixed = kQwen4_35bMtpOffHcUp + static_cast<size_t>(kQwen4_35bMtpMaxM) * 16u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffSublayer = kQwen4_35bMtpOffMixed + static_cast<size_t>(kQwen4_35bMtpMaxM) * 4u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffInject = kQwen4_35bMtpOffSublayer + static_cast<size_t>(kQwen4_35bMtpMaxM) * 4u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffEmbedNorm = kQwen4_35bMtpOffInject + static_cast<size_t>(kQwen4_35bMtpMaxM) * 1024u;
inline constexpr size_t kQwen4_35bMtpOffEmbedProj = kQwen4_35bMtpOffEmbedNorm + static_cast<size_t>(kQwen4_35bMtpMaxM) * 4u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffYprime = kQwen4_35bMtpOffEmbedProj + static_cast<size_t>(kQwen4_35bMtpMaxM) * 4u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffQCodes = kQwen4_35bMtpOffYprime + static_cast<size_t>(kQwen4_35bMtpMaxM) * 64u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffQScales = kQwen4_35bMtpOffQCodes + static_cast<size_t>(kQwen4_35bMtpMaxM) * 128u * 1024u;
inline constexpr size_t kQwen4_35bMtpOffUnion = kQwen4_35bMtpOffQScales + static_cast<size_t>(kQwen4_35bMtpMaxM) * 8u * 1024u;
inline constexpr uint32_t kQwen4_35bMtpInjectScaleOff = 8192u;

inline constexpr size_t kQwen4_35bMtpAttnOffQproj = kQwen4_35bMtpOffUnion;
inline constexpr size_t kQwen4_35bMtpAttnOffKraw = kQwen4_35bMtpAttnOffQproj + static_cast<size_t>(kQwen4_35bMtpMaxM) * 16u * 1024u;
inline constexpr size_t kQwen4_35bMtpAttnOffVraw = kQwen4_35bMtpAttnOffKraw + static_cast<size_t>(kQwen4_35bMtpMaxM) * 1024u;
inline constexpr size_t kQwen4_35bMtpAttnOffQrot = kQwen4_35bMtpAttnOffVraw + static_cast<size_t>(kQwen4_35bMtpMaxM) * 1024u;
inline constexpr size_t kQwen4_35bMtpAttnOffKrot = kQwen4_35bMtpAttnOffQrot + static_cast<size_t>(kQwen4_35bMtpMaxM) * 8u * 1024u;
inline constexpr size_t kQwen4_35bMtpAttnOffGated = kQwen4_35bMtpAttnOffKrot + static_cast<size_t>(kQwen4_35bMtpMaxM) * 1024u;
inline constexpr size_t kQwen4_35bMtpAttnOffPartials = kQwen4_35bMtpAttnOffGated + static_cast<size_t>(kQwen4_35bMtpMaxM) * 8u * 1024u;

inline constexpr size_t kQwen4_35bMtpMoeOffSharedGate = kQwen4_35bMtpOffUnion;
inline constexpr size_t kQwen4_35bMtpMoeOffSharedUp = kQwen4_35bMtpMoeOffSharedGate + static_cast<size_t>(kQwen4_35bMtpMaxM) * 1024u;
inline constexpr size_t kQwen4_35bMtpMoeOffSharedOut = kQwen4_35bMtpMoeOffSharedUp + static_cast<size_t>(kQwen4_35bMtpMaxM) * 1024u;
inline constexpr size_t kQwen4_35bMtpMoeOffRoutedGate = kQwen4_35bMtpMoeOffSharedOut + static_cast<size_t>(kQwen4_35bMtpMaxM) * 4u * 1024u;
inline constexpr size_t kQwen4_35bMtpMoeOffRoutedUp = kQwen4_35bMtpMoeOffRoutedGate + static_cast<size_t>(kQwen4_35bMtpMaxM) * 8u * 1024u;
inline constexpr size_t kQwen4_35bMtpMoeOffRoutedOut = kQwen4_35bMtpMoeOffRoutedUp + static_cast<size_t>(kQwen4_35bMtpMaxM) * 8u * 1024u;

inline constexpr size_t kQwen4_35bMtpScratchBytes = 8u * 1024u * 1024u;

static_assert(static_cast<size_t>(kQwen4_35bMtpMaxM) * (kQwen4_35bTopK * 32u + 4u) * 128u <=
              kQwen4_35bMtpOffQScales - kQwen4_35bMtpOffQCodes);
static_assert((static_cast<size_t>(kQwen4_35bMtpInjectScaleOff) +
               static_cast<size_t>(kQwen4_35bMtpMaxM) * 16u) * sizeof(float) <=
              kQwen4_35bMtpOffUnion - kQwen4_35bMtpOffQScales);
static_assert(kQwen4_35bMtpAttnOffPartials +
                  kQwen4_35bMtpMaxM * 16u * kQwen4_35bMtpAttnSplits * 258u * sizeof(float) <=
              kQwen4_35bMtpScratchBytes);
static_assert(kQwen4_35bMtpMoeOffRoutedOut + static_cast<size_t>(kQwen4_35bMtpMaxM) * 32u * 1024u <= kQwen4_35bMtpScratchBytes);

struct alignas(16) Qwen4_35bMtpDraftArgs {
    const ::shelf::runtime::WeightSlot* weights = nullptr;
    const ::shelf::runtime::StaticParameterSlot* params = nullptr;
    const int32_t* token_ids = nullptr;
    const bf16_t* hidden_in = nullptr;
    const uint32_t* positions = nullptr;
    bf16_t* wide_hidden_out = nullptr;
    bf16_t* final_hidden_out = nullptr;
    uint8_t* scratch = nullptr;
    Qwen4_35bCtrl* ctrl = nullptr;
    Qwen4_35bVerifyCtrl* verify_ctrl = nullptr;

    uint8_t* fp8_k_pool = nullptr;
    uint8_t* fp8_v_pool = nullptr;
    float* fp8_k_scale_pool = nullptr;
    float* fp8_v_scale_pool = nullptr;
    const uint32_t* block_table = nullptr;
    uint32_t block_table_stride = 0u;
    uint32_t num_pages = 0u;
    uint32_t page_tokens = 0u;
    uint32_t sink_tokens = 0u;
    uint32_t window_tokens = 0u;
    uint32_t kv_valid_from = 0u;
    uint32_t sink_valid = 1u;

    const double* rope_inv_freq = nullptr;
    uint32_t rope_has_inv_freq = 0u;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    float eps = 1e-6f;
    uint32_t rows = 1u;

    uint32_t w_embed = ::shelf::runtime::kNoWeight;
    uint32_t w_fc_embed = ::shelf::runtime::kNoWeight;
    uint32_t w_fc_hidden = ::shelf::runtime::kNoWeight;
    uint32_t w_attn_hc_down = ::shelf::runtime::kNoWeight;
    uint32_t w_attn_hc_up = ::shelf::runtime::kNoWeight;
    uint32_t w_attn_hc_inject = ::shelf::runtime::kNoWeight;
    uint32_t w_q = ::shelf::runtime::kNoWeight;
    uint32_t w_k = ::shelf::runtime::kNoWeight;
    uint32_t w_v = ::shelf::runtime::kNoWeight;
    uint32_t w_o = ::shelf::runtime::kNoWeight;
    uint32_t w_mlp_hc_down = ::shelf::runtime::kNoWeight;
    uint32_t w_mlp_hc_up = ::shelf::runtime::kNoWeight;
    uint32_t w_mlp_hc_inject = ::shelf::runtime::kNoWeight;
    uint32_t w_router = ::shelf::runtime::kNoWeight;
    uint32_t w_shared_gate = ::shelf::runtime::kNoWeight;
    uint32_t w_shared_gate_proj = ::shelf::runtime::kNoWeight;
    uint32_t w_shared_up_proj = ::shelf::runtime::kNoWeight;
    uint32_t w_shared_down_proj = ::shelf::runtime::kNoWeight;
    uint32_t w_gate_experts = ::shelf::runtime::kNoWeight;
    uint32_t w_up_experts = ::shelf::runtime::kNoWeight;
    uint32_t w_down_experts = ::shelf::runtime::kNoWeight;
    uint32_t w_mixer_down = ::shelf::runtime::kNoWeight;
    uint32_t w_mixer_up = ::shelf::runtime::kNoWeight;

    uint32_t p_enorm = ::shelf::runtime::kNoWeight;
    uint32_t p_hnorm = ::shelf::runtime::kNoWeight;
    uint32_t p_attn_hc_norm = ::shelf::runtime::kNoWeight;
    uint32_t p_q_norm = ::shelf::runtime::kNoWeight;
    uint32_t p_k_norm = ::shelf::runtime::kNoWeight;
    uint32_t p_mlp_hc_norm = ::shelf::runtime::kNoWeight;
    uint32_t p_mixer_norm = ::shelf::runtime::kNoWeight;
    uint32_t tree_d2_mode = 0u;

    const uint16_t* hs_suh = nullptr;
    int8_t* hs_x_codes = nullptr;
    float* hs_x_scales = nullptr;
    void* hs_scratch = nullptr;
};

}
