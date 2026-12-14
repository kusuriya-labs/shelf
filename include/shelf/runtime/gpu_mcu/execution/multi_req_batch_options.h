#pragma once

#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_abi.h>

#include <cstdlib>
#include <cstring>

namespace shelf::runtime::gpu_mcu {

inline bool mcu_batch_decode_enabled() noexcept {
    const char* env = std::getenv("SHELF_MCU_BATCH_DECODE");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

inline uint32_t mcu_batch_decode_min_rows() noexcept {
    const char* env = std::getenv("SHELF_MCU_BATCH_DECODE_MIN_ROWS");
    if (env != nullptr && std::strcmp(env, "1") == 0) return 1u;
    return 2u;
}

inline uint32_t mcu_batch_decode_burst_cap() noexcept {
    const char* env = std::getenv("SHELF_MCU_BATCH_BURST");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env, &end, 10);
        if (end != env && *end == '\0' && v >= 1ul && v <= kMultiReqMaxBurstSteps) {
            return static_cast<uint32_t>(v);
        }
    }
    return kMultiReqDefaultBurstSteps;
}

}
