#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

namespace shelf::kernel::detail {

inline bool device_supports_gfx12_wmma() {
    static std::atomic<int8_t> cache[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int8_t v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0) return v == 2;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        const size_t length = std::strcspn(prop.gcnArchName, ":");
        ok = length == 7u && (std::strncmp(prop.gcnArchName, "gfx1200", length) == 0 ||
                              std::strncmp(prop.gcnArchName, "gfx1201", length) == 0);
    }
    cache[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

}
