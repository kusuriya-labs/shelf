#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/tp/p2p_protocol_contract.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace shelf::runtime::gpu_mcu {

#if defined(__HIPCC__)
#define SHELF_MCU_P2P_HD __host__ __device__ inline
#else
#define SHELF_MCU_P2P_HD inline
#endif

inline constexpr uint32_t kMcuP2pMaxRanks = 4u;
inline constexpr uint32_t kMcuP2pDefaultSlots = 2u;
inline constexpr uint32_t kMcuP2pMaxRows = 4u;
inline constexpr uint32_t kMcuP2pHidden = 2048u;
inline constexpr uint32_t kMcuP2pMaxSlotBytes = kMcuP2pMaxRows * kMcuP2pHidden * sizeof(uint16_t);
inline constexpr uint32_t kMcuP2pGenWrapHalf32 = ::shelf::runtime::kP2pGenerationWrapHalf;
inline constexpr uint64_t kMcuP2pGenWrapHalf64 = (1ull << 63u);
inline constexpr uint32_t kMcuP2pDefaultTimeoutPolls = 100000000u;
inline constexpr uint32_t kMcuP2pAbortCheckMask = 63u;
inline constexpr uint32_t kMcuP2pCacheLineWords = 16u;
inline constexpr uint32_t kMcuP2pCacheLineQwords = 8u;

enum class McuP2pRankPhase : uint32_t {
    LocalCompute = 0u,
    LocalDone = 1u,
    SignalWritten = 2u,
    ReduceDone = 3u,
    Aborted = 4u,
};

enum class McuP2pDType : uint32_t {
    BF16 = 0u,
    FP16 = 1u,
    F32 = 2u,
};

enum class McuP2pStatus : uint32_t {
    Ok = 0u,
    Aborted = 1u,
    Timeout = 2u,
    InvalidArgs = 3u,
};

enum class McuP2pFusionMode : uint32_t {
    Plain = 0u,
    ResidualAdd = 1u,
    HyperApply = 2u,
    HyperApplyRmsNorm = 3u,
};

SHELF_MCU_P2P_HD constexpr bool mcu_p2p_valid_tp_ranks(uint32_t tp_ranks) noexcept {
    return tp_ranks == 2u || tp_ranks == kMcuP2pMaxRanks;
}

SHELF_MCU_P2P_HD constexpr bool mcu_p2p_gen_reached32(
    uint32_t seen, uint32_t expected) noexcept {
    return ::shelf::runtime::p2p_generation_reached(seen, expected);
}

SHELF_MCU_P2P_HD constexpr bool mcu_p2p_gen_reached64(
    uint64_t seen, uint64_t expected) noexcept {
    return static_cast<uint64_t>(seen - expected) < kMcuP2pGenWrapHalf64;
}

SHELF_MCU_P2P_HD constexpr uint32_t mcu_p2p_slot_for_epoch(
    uint64_t epoch, uint32_t buffer_slots) noexcept {
    return buffer_slots == 2u
        ? static_cast<uint32_t>(epoch & 1ull)
        : static_cast<uint32_t>(epoch % static_cast<uint64_t>(buffer_slots));
}

SHELF_MCU_P2P_HD constexpr bool mcu_p2p_region_overflows(
    uint64_t base, uint64_t bytes) noexcept {
    return bytes > (UINT64_MAX - base);
}

SHELF_MCU_P2P_HD constexpr bool mcu_p2p_regions_disjoint(
    uint64_t a_base, uint64_t a_bytes,
    uint64_t b_base, uint64_t b_bytes) noexcept {
    if (mcu_p2p_region_overflows(a_base, a_bytes) ||
        mcu_p2p_region_overflows(b_base, b_bytes)) {
        return false;
    }
    return (a_base + a_bytes <= b_base) || (b_base + b_bytes <= a_base);
}

struct McuP2pPlanSpec {
    uint32_t tp_ranks = 2u;
    uint32_t epoch_bits = 32u;
    uint64_t barrier_epochs = 80u;
    uint32_t p2p_buffer_slots = kMcuP2pDefaultSlots;
    bool overlap_enabled = true;
    uint64_t local_branch_buf_base = 0u;
    uint64_t local_branch_buf_bytes = 0u;
    uint64_t p2p_comm_buf_base = 0u;
    uint64_t p2p_comm_buf_bytes = 0u;
    uint32_t timeout_poll_limit = kMcuP2pDefaultTimeoutPolls;
    uint32_t rank_ids[kMcuP2pMaxRanks] = {0u, 1u, 2u, 3u};
};

struct alignas(64) McuP2pRankControl {
    alignas(64) uint32_t signal_epoch32[kMcuP2pMaxRanks][kMcuP2pCacheLineWords];
    alignas(64) uint64_t signal_epoch64[kMcuP2pMaxRanks][kMcuP2pCacheLineQwords];
    alignas(64) uint32_t abort_flag;
    uint32_t abort_pad[15];
    alignas(64) uint32_t worker_ready_epoch;
    uint32_t worker_ready_pad[15];
    alignas(64) uint32_t mcu_reduce_done_epoch;
    uint32_t mcu_done_pad[15];
    alignas(64) uint32_t mcu_stop_flag;
    uint32_t mcu_started_flag;
    uint32_t phase;
    uint32_t status;
    uint32_t rounds_completed;
    uint32_t last_epoch32;
    uint32_t timeout_polls_observed;
    uint32_t active_elements;
    uint64_t last_epoch64;
    uint64_t total_comm_ticks;
    uint64_t total_wait_ticks;
    uint64_t total_overlap_ticks;
    uint32_t active_dtype;
    uint32_t reserved0;
    uint64_t worker_grid_arrival;
    uint64_t worker_grid_epoch;
};

static_assert(alignof(McuP2pRankControl) == 64u);
static_assert((sizeof(McuP2pRankControl) % 64u) == 0u);

struct alignas(64) McuP2pAllReduceArgs {
    uint32_t self_rank = 0u;
    uint32_t tp_ranks = 2u;
    uint32_t buffer_slots = kMcuP2pDefaultSlots;
    uint32_t dtype = static_cast<uint32_t>(McuP2pDType::BF16);
    uint32_t element_count = kMcuP2pHidden;
    uint32_t num_rounds = 1u;
    uint32_t start_epoch32 = 0u;
    uint32_t timeout_poll_limit = kMcuP2pDefaultTimeoutPolls;
    uint32_t slot_stride_bytes = kMcuP2pMaxSlotBytes;
    uint32_t epoch_bits = 32u;
    uint32_t iterative_inplace = 0u;
    uint32_t skip_peer_send_rank = 0xFFFFFFFFu;
    uint64_t start_epoch64 = 0ull;
    const void* local_src = nullptr;
    void* local_dst = nullptr;
    void* my_comm_buf = nullptr;
    void* peer_comm_buf[kMcuP2pMaxRanks] = {nullptr, nullptr, nullptr, nullptr};
    McuP2pRankControl* my_ctrl = nullptr;
    McuP2pRankControl* peer_ctrl[kMcuP2pMaxRanks] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* external_abort_flag = nullptr;
};

struct alignas(64) McuP2pOverlapWorkerArgs {
    uint32_t self_rank = 0u;
    uint32_t element_count = kMcuP2pHidden;
    uint32_t num_rounds = 80u;
    uint32_t start_epoch32 = 0u;
    uint32_t dtype = static_cast<uint32_t>(McuP2pDType::BF16);
    uint32_t branch_iters = 64u;
    uint32_t timeout_poll_limit = kMcuP2pDefaultTimeoutPolls;
    uint32_t overlap_enabled = 1u;
    const void* partial_init = nullptr;
    void* partial_buf = nullptr;
    void* reduced_buf = nullptr;
    void* local_branch_buf = nullptr;
    void* combined_out = nullptr;
    McuP2pRankControl* my_ctrl = nullptr;
    uint64_t* worker_branch_ticks_out = nullptr;
    uint64_t* worker_wait_ticks_out = nullptr;
    uint64_t* worker_total_ticks_out = nullptr;
};

struct alignas(64) McuP2pTp2FusedArgs {
    uint32_t self_rank = 0u;
    uint32_t mode = static_cast<uint32_t>(McuP2pFusionMode::Plain);
    uint32_t has_moe_combine = 0u;
    uint32_t moe_include_experts = 0u;
    uint32_t moe_gate_sigmoid = 0u;
    uint32_t moe_gate_bf16 = 0u;
    uint32_t rows = 1u;
    uint32_t hidden = kMcuP2pHidden;
    uint32_t hc = 4u;
    uint32_t own_stride = kMcuP2pHidden;
    uint32_t raw_stride = 0u;
    uint32_t injection_stride = 0u;
    uint32_t output_stride = 0u;
    uint32_t norm_output_stride = 0u;
    uint32_t inbox_slot_stride_u4 = 0u;
    uint32_t inbox_rank_stride_u4 = 0u;
    uint32_t inbox_row_stride_u4 = 0u;
    uint32_t moe_top_k = 0u;
    uint32_t moe_expert_row_stride = 0u;
    uint32_t moe_shared_row_stride = 0u;
    uint32_t moe_shared_gate_row_stride = 0u;
    uint32_t timeout_poll_limit = kMcuP2pDefaultTimeoutPolls;
    float eps = 1e-6f;
    uint32_t reserved0 = 0u;
    void* my_inbox = nullptr;
    void* peer_inbox = nullptr;
    uint32_t* my_flags = nullptr;
    uint32_t* peer_flags = nullptr;
    uint32_t* my_seq = nullptr;
    uint32_t* aborted = nullptr;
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

Status validate_mcu_p2p_plan_spec(const McuP2pPlanSpec& spec);
std::string mcu_p2p_plan_spec_to_json(const McuP2pPlanSpec& spec);
bool mcu_p2p_tp2_opt_in_enabled() noexcept;

#undef SHELF_MCU_P2P_HD

}
