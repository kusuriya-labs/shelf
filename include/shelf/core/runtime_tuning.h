#pragma once

#include <cstdint>

namespace shelf::core {

struct RuntimeTuning {
    bool moe_cpu = false;
    std::uint32_t moe_host_experts = 0u;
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
