#pragma once

#include <shelf/core/status.h>
#include <shelf/components/gpu_mcu/p2p/p2p_allreduce_mcu.h>

#include <cstdint>
#include <string>
#include <vector>

namespace shelf::qwen4 {

inline constexpr uint32_t kQwen4Tp2Layers = 40u;
inline constexpr uint32_t kQwen4Tp2BarriersPerLayer = 2u;
inline constexpr uint32_t kQwen4Tp2TotalBarriers = kQwen4Tp2Layers * kQwen4Tp2BarriersPerLayer;
inline constexpr uint32_t kQwen4Tp2Hidden = 2048u;

bool mcu_tp_p2p_enabled() noexcept;

struct McuTpP2pChainConfig {
    uint32_t rows = 1u;
    uint32_t hidden = kQwen4Tp2Hidden;
    uint32_t rounds = kQwen4Tp2TotalBarriers;
    uint32_t branch_iters = 48u;
    uint32_t worker_blocks = 62u;
    uint32_t timeout_poll_limit = ::shelf::runtime::gpu_mcu::kMcuP2pDefaultTimeoutPolls;
    bool overlap_enabled = true;
    ::shelf::runtime::gpu_mcu::McuP2pDType dtype = ::shelf::runtime::gpu_mcu::McuP2pDType::BF16;
};

struct McuTpP2pChainMetrics {
    double wall_us = 0.0;
    double per_round_us = 0.0;
    uint64_t mcu_comm_ticks[2] = {0ull, 0ull};
    uint64_t mcu_wait_ticks[2] = {0ull, 0ull};
    uint64_t worker_branch_ticks[2] = {0ull, 0ull};
    uint64_t worker_wait_ticks[2] = {0ull, 0ull};
    uint64_t worker_total_ticks[2] = {0ull, 0ull};
    uint32_t rounds_completed[2] = {0u, 0u};
    float max_abs_diff_rank0_vs_ref = 0.0f;
    float max_abs_diff_rank1_vs_ref = 0.0f;
    std::string plan_json_rank0;
    std::string plan_json_rank1;
};

Result<McuTpP2pChainMetrics> run_qwen4_tp2_mcu_overlap_chain(
    const std::vector<int>& devices,
    const McuTpP2pChainConfig& config);

}
