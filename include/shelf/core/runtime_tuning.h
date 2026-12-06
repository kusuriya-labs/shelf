#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace shelf::core {

struct MoeCacheTuning {
    std::optional<std::uint32_t> swap_budget;
    std::optional<std::uint32_t> min_gain;
    std::optional<std::uint32_t> rebalance_steps;
    std::optional<std::uint32_t> rebalance_routes;
    std::optional<bool> oracle;
    std::optional<std::uint32_t> decay;
    std::optional<std::uint32_t> log_interval;
};

struct RuntimeTuning {
    bool moe_cpu = false;
    std::uint32_t moe_host_experts = 0u;
    MoeCacheTuning moe_cache{};
    std::optional<std::uint32_t> ple_hot_cache_gib;
    std::optional<bool> ple_prefetch;
    std::optional<bool> ple_prefault;
    std::optional<bool> lm_head_int8;
    std::optional<double> pcie_frac;
    std::optional<double> pcie_gbps;
    std::optional<std::uint32_t> dflash2_prefill_rows;
    std::optional<std::uint32_t> dflash2_radix_topn;
    std::string tp_transport;
    std::optional<bool> mtp_fused_verify;
};

inline RuntimeTuning& mutable_process_runtime_tuning() noexcept {
    static RuntimeTuning tuning{};
    return tuning;
}

inline const RuntimeTuning& process_runtime_tuning() noexcept {
    return mutable_process_runtime_tuning();
}

inline void set_process_runtime_tuning(const RuntimeTuning& tuning) {
    mutable_process_runtime_tuning() = tuning;
}

}
