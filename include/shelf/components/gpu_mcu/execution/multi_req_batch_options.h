#pragma once

#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace shelf::runtime::gpu_mcu {

inline bool mcu_tp2_burst_matches(const McuMultiReqBurstContext& a,
                                  const McuMultiReqBurstContext& b,
                                  std::size_t rows) noexcept {
    if (rows == 0u || rows > kMultiReqPrimaryMaxConcurrency || a.executed != b.executed) return false;
    if (!a.executed) return true;
    if (a.steps_executed == 0u || a.steps_executed > kMultiReqMaxBurstSteps ||
        a.steps_executed > a.max_burst_steps || a.steps_executed > b.max_burst_steps ||
        a.steps_executed != b.steps_executed || a.stop_reason != b.stop_reason ||
        (a.eos_mask != 0u) != (b.eos_mask != 0u) || (a.max_tok_mask != 0u) != (b.max_tok_mask != 0u)) return false;
    for (uint32_t step = 0u; step < a.steps_executed; ++step) {
        for (std::size_t row = 0u; row < rows; ++row) {
            if (a.step_tokens[step][row] != b.step_tokens[step][row]) return false;
        }
    }
    return true;
}

inline bool mcu_batch_decode_enabled(bool tp2_fp8 = false) noexcept {
    if (tp2_fp8) {
        const char* opt = std::getenv("SHELF_MCU_BATCH_DECODE");
        if (!opt || !*opt) return false;
    }
    return mcu_batch_decode_resolved_enabled();
}

inline uint32_t mcu_batch_decode_hot(uint32_t tp_size, uint32_t configured, uint32_t blocks) noexcept {
    const uint32_t hot = tp_size == 2u && configured != 0u ? 64u : configured;
    return std::min(hot, blocks);
}

inline constexpr uint32_t mcu_batch_decode_min_rows() noexcept { return 2u; }

inline bool mcu_tp2_burst_ready(std::size_t active, uint32_t scheduled, bool decode_interrupt) noexcept {
    return !decode_interrupt && scheduled != 0u && active == scheduled;
}

inline constexpr uint32_t mcu_batch_decode_burst_cap() noexcept { return kMultiReqDefaultBurstSteps; }

inline constexpr bool mcu_batch_kv_freelist_enabled() noexcept { return true; }

}
