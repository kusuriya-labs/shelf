#pragma once

#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/runtime/gpu_mcu/p2p/p2p_barrier_abi.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace shelf::kernel {

inline constexpr uint32_t kQwen4FlashNextMcuLayers = kQwen4FlashNextLayers;
inline constexpr uint32_t kQwen4FlashNextMcuAllReducesPerLayer = 2u;
inline constexpr uint32_t kQwen4FlashNextMcuBarrierEpochsPerStep =
    kQwen4FlashNextMcuLayers * kQwen4FlashNextMcuAllReducesPerLayer;

inline constexpr uint32_t kQwen4FlashNextMcuCoreVariantCount = 18u;
inline constexpr uint32_t kQwen4FlashNextMcuVariantCount = 26u;

// Compact 20-node persistent FSM plan layout (uses runtime_node_bindings for dynamic variant/grid):
//   Path 0 (Backbone-only): PC 0 (decode/verify Sig) -> PC 1 (WaitChain) -> End
//   Path 1 (Chained 1-step): PC 2 (decode/verify) -> PC 3 (lm_head_int8) -> PC 4 (lm_head_exl3)
//                         -> PC 5 (tp_argmax_p2p Sig) -> PC 6 (WaitChain) -> End
//   Path 2 (Autonomous AR Burst Loop):
//        PC 7 (ple_gather) -> PC 8 (decode/verify) -> PC 9 (lm_head_int8) -> PC 10 (lm_head_exl3)
//     -> PC 11 (tp_argmax_p2p) -> PC 12 (ar_loop_step Sig) -> PC 13 (WaitChain)
//     -> PC 14 (MtpLoopBranch -> PC 8 if continue_flag != 0 else End)
//   Path 3 (Single & Batch MTP Commit, count = 1..16):
//        PC 15 (MtpBatchRollback) -> PC 16 (MtpBatchGdnCommit) -> PC 17 (MtpBatchCopyHidden Sig)
//     -> PC 18 (WaitChain) -> End
//   PC 19: End
inline constexpr uint32_t kQwen4FlashNextMcuBackbonePc = 0u;
inline constexpr uint32_t kQwen4FlashNextMcuChainedPc = 2u;
inline constexpr uint32_t kQwen4FlashNextMcuBurstStartPc = 7u;
inline constexpr uint32_t kQwen4FlashNextMcuBurstDecodePc = 8u;
inline constexpr uint32_t kQwen4FlashNextMcuMtpBatchCommitPartialPc = 15u;
inline constexpr uint32_t kQwen4FlashNextMcuMtpBatchCommitFullPc = 16u;
inline constexpr uint32_t kQwen4FlashNextMcuEndPc = 19u;
inline constexpr uint32_t kQwen4FlashNextMcuPlanNodes = 20u;
inline constexpr uint32_t kQwen4FlashNextMcuPlanId = 0x464e3838u;

inline constexpr uint32_t kQwen4FlashNextMcuFg4Slots = 4u;
inline constexpr uint32_t kQwen4FlashNextMcuArgmaxOffsetU4 = kQwen4FlashNextHidden / 8u;
static_assert(kQwen4FlashNextMcuArgmaxOffsetU4 % 16u == 0u &&
              kQwen4FlashNextMcuArgmaxOffsetU4 + kQwen4FlashNextVerifyMaxM <= 512u);

constexpr uint64_t qwen4_flashnext_mcu_inbox_bytes(uint32_t tp_size) noexcept {
    return kQwen4FlashNextMcuFg4Slots * static_cast<uint64_t>(tp_size) * 64u * 512u * 16u;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool qwen4_flashnext_mcu_better(float value, int32_t id,
                                          float best, int32_t best_id) noexcept {
    if (id < 0 || id == INT32_MAX || !(value == value)) return false;
    if (best_id < 0 || best_id == INT32_MAX || !(best == best)) return true;
    return value > best || (value == best && id < best_id);
}

constexpr bool qwen4_flashnext_mcu_vocab_valid(uint32_t offset, uint32_t rows) noexcept {
    return rows != 0u && offset < INT32_MAX && rows <= INT32_MAX - offset;
}

// Preferred cooperative grids on RDNA4 (runtime selects largest fitting grid: 128 -> 127 -> 124 -> 112).
inline constexpr uint32_t kQwen4FlashNextMcuGridSharedMaxGfx1201 = 128u;
inline constexpr uint32_t kQwen4FlashNextMcuGridSharedFullVgprGfx1201 = 127u;
inline constexpr uint32_t kQwen4FlashNextMcuGridIsolatedGfx1201 = 124u;
inline constexpr uint32_t kQwen4FlashNextMcuGridFallbackGfx1201 = 112u;
inline constexpr uint32_t kQwen4FlashNextMcuGridGfx1200 = 48u;

inline constexpr uint32_t kQwen4FlashNextMcuLmHeadBlocks = 216u;
inline constexpr uint32_t kQwen4FlashNextMcuBatchMaxEntries = 16u;
inline constexpr uint32_t kQwen4FlashNextMcuBurstMaxSteps = 64u;
inline constexpr uint16_t kQwen4FlashNextMcuInvalidVariant = 0xFFFFu;

enum class Qwen4FlashNextMcuVariant : uint16_t {
    DecodeBf16Tp1 = 0u,
    DecodeRotG4Tp1 = 1u,
    DecodeFp8Tp1 = 2u,
    DecodeBf16Tp2 = 3u,
    DecodeRotG4Tp2 = 4u,
    DecodeFp8Tp2 = 5u,
    DecodeBf16Tp4 = 6u,
    DecodeRotG4Tp4 = 7u,
    DecodeFp8Tp4 = 8u,
    VerifyBf16Tp1 = 9u,
    VerifyRotG4Tp1 = 10u,
    VerifyFp8Tp1 = 11u,
    VerifyBf16Tp2 = 12u,
    VerifyRotG4Tp2 = 13u,
    VerifyFp8Tp2 = 14u,
    VerifyBf16Tp4 = 15u,
    VerifyRotG4Tp4 = 16u,
    VerifyFp8Tp4 = 17u,
    LmHeadInt8W32 = 18u,
    TpArgmaxP2p = 19u,
    MtpBatchRollback = 20u,
    MtpBatchGdnCommit = 21u,
    MtpBatchCopyHidden = 22u,
    LmHeadExl3 = 23u,
    PleGather = 24u,
    ArLoopStep = 25u,
};

struct alignas(16) Qwen4FlashNextMcuLmHeadArgs {
    const uint16_t* hidden;
    uint16_t* output_hidden_out;
    const uint8_t* codes;
    const uint16_t* scales;
    const uint32_t* output_row_indices;
    float* block_max_val;
    int32_t* block_max_id;
    uint32_t rows;
    uint32_t max_input_rows;
    uint32_t hidden_size;
    uint32_t hidden_row_stride;
    uint32_t vocab;
    uint32_t vocab_offset;
    uint32_t num_blocks;
    uint32_t reserved0;
};
static_assert(sizeof(Qwen4FlashNextMcuLmHeadArgs) % 4u == 0u);

struct alignas(16) Qwen4FlashNextMcuLmHeadExl3Args {
    const uint16_t* hidden;
    uint16_t* output_hidden_out;
    const uint32_t* output_row_indices;
    const uint32_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    const void* rate_blocks;
    float* block_max_val;
    int32_t* block_max_id;
    uint32_t rows;
    uint32_t max_input_rows;
    uint32_t hidden_size;
    uint32_t hidden_row_stride;
    uint32_t vocab;
    uint32_t vocab_offset;
    uint32_t num_blocks;
    uint32_t rate_x2;
    uint32_t mul_scale_mode;
    uint32_t nmajor;
};
static_assert(sizeof(Qwen4FlashNextMcuLmHeadExl3Args) % 4u == 0u);

struct alignas(16) Qwen4FlashNextMcuTpArgmaxArgs {
    const float* block_max_val;
    const int32_t* block_max_id;
    int32_t* out_tokens;
    int32_t* out_tokens_host;
    void* fg4_inbox[4];
    uint32_t* fg4_flags[4];
    uint32_t* fg4_seq;
    uint32_t* fg4_aborted;
    uint32_t* error_word;
    uint32_t rows;
    uint32_t num_blocks;
    uint32_t tp_size;
    uint32_t tp_rank;
};
static_assert(sizeof(Qwen4FlashNextMcuTpArgmaxArgs) % 4u == 0u);

struct alignas(16) Qwen4FlashNextMcuArLoopStepArgs {
    const int32_t* sampled_tokens_in;
    int32_t* decode_tokens_dev;
    uint32_t* decode_positions_dev;
    uint32_t* decode_rope_positions_dev;
    int32_t* emitted_tokens;  // flat [step * rows + r]
    uint32_t* steps_executed_out;
    uint32_t* loop_continue_flag;
    ::shelf::runtime::gpu_mcu::McuMultiReqPleGatherArgs* ple_args;
    uint32_t* error_word;
    uint32_t* fg4_aborted;
    uint32_t rows;
    uint32_t max_steps;
    uint32_t stop_token_count;
    uint32_t has_ple;
    int32_t stop_tokens[::shelf::runtime::gpu_mcu::kMultiReqMaxStopTokens];
    uint32_t row_remaining_tokens[kQwen4FlashNextVerifyMaxM];
    uint32_t row_kv_steps_left[kQwen4FlashNextVerifyMaxM];
    uint8_t row_ignore_eos[kQwen4FlashNextVerifyMaxM];
};
static_assert(sizeof(Qwen4FlashNextMcuArLoopStepArgs) % 4u == 0u);

struct alignas(16) Qwen4FlashNextMcuBatchRollbackArgs {
    uint16_t* gdn_conv_base;
    const uint16_t* gdn_hist_conv_base;
    uint64_t gdn_conv_slot_stride;
    uint64_t gdn_hist_row_stride;
    uint16_t* qsa_partial_base;
    const uint16_t* qsa_hist_partial;
    uint32_t* qsa_pool_count_base;
    uint32_t* qsa_partial_count_base;
    const uint32_t* qsa_hist_counts;
    uint64_t qsa_partial_slot_stride;
    uint64_t qsa_partial_layer_stride;
    uint64_t qsa_hist_partial_state_stride;
    uint64_t qsa_count_slot_stride;
    uint64_t qsa_count_layer_stride;
    uint64_t qsa_hist_count_state_stride;
    uint16_t* ple_base;
    const uint16_t* ple_hist_store;
    uint64_t ple_slot_stride;
    uint64_t ple_layer_stride;
    uint64_t ple_hist_state_stride;
    uint32_t qsa_num_states;
    uint32_t qsa_partial_elems;
    uint32_t ple_num_states;
    uint32_t ple_history_elems;
    uint32_t count;
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
    uint32_t slots[kQwen4FlashNextMcuBatchMaxEntries];
    uint32_t gdn_conv_rows[kQwen4FlashNextMcuBatchMaxEntries];
    uint32_t qsa_rows[kQwen4FlashNextMcuBatchMaxEntries];
    uint32_t entry_flags[kQwen4FlashNextMcuBatchMaxEntries];
};
static_assert(sizeof(Qwen4FlashNextMcuBatchRollbackArgs) % 4u == 0u);

struct alignas(16) Qwen4FlashNextMcuBatchGdnCommitArgs {
    float* recurrent_state;
    const float* compact_delta;
    const float* compact_k;
    const float* compact_a;
    uint64_t recurrent_slot_stride;
    uint64_t recurrent_layer_stride;
    uint64_t compact_delta_layer_stride;
    uint64_t compact_k_layer_stride;
    uint64_t compact_a_layer_stride;
    uint64_t compact_row_capacity;
    uint32_t count;
    uint32_t max_sequences;
    uint32_t num_gdn_states;
    uint32_t num_v_heads;
    uint32_t head_k;
    uint32_t head_v;
    uint32_t anchor_write;
    uint32_t reserved0;
    uint32_t slots[kQwen4FlashNextMcuBatchMaxEntries];
    uint32_t row_begins[kQwen4FlashNextMcuBatchMaxEntries];
    uint32_t row_counts[kQwen4FlashNextMcuBatchMaxEntries];
};
static_assert(sizeof(Qwen4FlashNextMcuBatchGdnCommitArgs) % 4u == 0u);

struct alignas(16) Qwen4FlashNextMcuBatchCopyHiddenArgs {
    const uint8_t* srcs[kQwen4FlashNextMcuBatchMaxEntries];
    uint8_t* dsts[kQwen4FlashNextMcuBatchMaxEntries];
    uint32_t bytes[kQwen4FlashNextMcuBatchMaxEntries];
    uint32_t count;
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
};
static_assert(sizeof(Qwen4FlashNextMcuBatchCopyHiddenArgs) % 4u == 0u);

constexpr uint16_t qwen4_flashnext_mcu_select_variant(
    bool is_verify, KVCacheDType kv_dtype, uint32_t tp_size) noexcept {
    uint32_t kv_off = 0u;
    if (kv_dtype == KVCacheDType::BF16) kv_off = 0u;
    else if (kv_dtype == KVCacheDType::ROTG4) kv_off = 1u;
    else if (kv_dtype == KVCacheDType::FP8_E4M3) kv_off = 2u;
    else return kQwen4FlashNextMcuInvalidVariant;

    uint32_t tp_off = 0u;
    if (tp_size == 1u) tp_off = 0u;
    else if (tp_size == 2u) tp_off = 3u;
    else if (tp_size == 4u) tp_off = 6u;
    else return kQwen4FlashNextMcuInvalidVariant;

    const uint32_t base = is_verify ? 9u : 0u;
    return static_cast<uint16_t>(base + tp_off + kv_off);
}

constexpr bool qwen4_flashnext_mcu_variant_is_verify(uint16_t var_id) noexcept {
    return var_id >= 9u && var_id < kQwen4FlashNextMcuCoreVariantCount;
}

constexpr uint32_t qwen4_flashnext_mcu_variant_tp(uint16_t var_id) noexcept {
    if (var_id >= kQwen4FlashNextMcuCoreVariantCount) return 0u;
    const uint32_t local = var_id % 9u;
    if (local < 3u) return 1u;
    if (local < 6u) return 2u;
    return 4u;
}

constexpr bool qwen4_flashnext_mcu_args_valid(
    const Qwen4FlashNextMegakernelArgs& args, bool is_verify) noexcept {
    if (args.layer_count == 0u || args.layer_count > kQwen4FlashNextLayers ||
        args.layers == nullptr || args.weights == nullptr || args.params == nullptr ||
        args.token_ids == nullptr || args.final_hidden_out == nullptr ||
        args.ctrl == nullptr || args.scratch == nullptr) {
        return false;
    }
    if (args.kv_dtype != KVCacheDType::BF16 &&
        args.kv_dtype != KVCacheDType::ROTG4 &&
        args.kv_dtype != KVCacheDType::FP8_E4M3) {
        return false;
    }
    if (is_verify) {
        if (args.verify_ctrl == nullptr || args.rows < 2u ||
            args.rows > kQwen4FlashNextVerifyMaxM) {
            return false;
        }
    } else if (args.rows != 1u) {
        return false;
    }
    if (args.tp_size == 1u) return args.tp_rank == 0u;
    if ((args.tp_size != 2u && args.tp_size != 4u) || args.tp_rank >= args.tp_size ||
        args.fg4_seq == nullptr || args.fg4_aborted == nullptr) {
        return false;
    }
    for (uint32_t r = 0u; r < args.tp_size; ++r) {
        if (args.fg4_inbox[r] == nullptr || args.fg4_flags[r] == nullptr ||
            (reinterpret_cast<uintptr_t>(args.fg4_inbox[r]) & 15u) != 0u) {
            return false;
        }
    }
    return true;
}

constexpr uint32_t qwen4_flashnext_mcu_grid_for_wgps(
    uint32_t total_wgps, bool shared_wgp) noexcept {
    if (total_wgps == 32u) {
        return shared_wgp ? kQwen4FlashNextMcuGridSharedFullVgprGfx1201
                          : kQwen4FlashNextMcuGridIsolatedGfx1201;
    }
    if (total_wgps == 16u) return kQwen4FlashNextMcuGridGfx1200;
    return 0u;
}

constexpr uint32_t qwen4_flashnext_mcu_barrier_epochs(uint32_t layer_count) noexcept {
    return layer_count * kQwen4FlashNextMcuAllReducesPerLayer;
}

inline bool qwen4_flashnext_mcu_opt_in_enabled() noexcept {
    const char* env = std::getenv("SHELF_MCU_FLASHNEXT");
    if (env != nullptr && env[0] != '\0') {
        return env[0] != '0';
    }
    return false;
}

}
