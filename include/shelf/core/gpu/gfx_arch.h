#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace shelf::gpu {

inline bool is_rdna4_arch_name(const char* name) noexcept {
    if (name == nullptr) return false;
    const std::size_t length = std::strcspn(name, ":");
    return length == 7u &&
           (std::strncmp(name, "gfx1200", length) == 0 ||
            std::strncmp(name, "gfx1201", length) == 0);
}

inline bool is_rdna4(uint32_t device = 0) {
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, static_cast<int>(device)) != hipSuccess) return false;
    return is_rdna4_arch_name(p.gcnArchName);
}

inline bool is_gfx1201(uint32_t device = 0) {
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, static_cast<int>(device)) != hipSuccess) return false;
    const std::size_t length = std::strcspn(p.gcnArchName, ":");
    return length == 7u && std::strncmp(p.gcnArchName, "gfx1201", length) == 0;
}

inline bool supports_128_cta_megakernel(const hipDeviceProp_t& prop) noexcept {
    return prop.cooperativeLaunch != 0 && prop.multiProcessorCount >= 32 &&
           prop.warpSize == 32 && is_rdna4_arch_name(prop.gcnArchName);
}

inline bool cooperative_grid_fits(const hipDeviceProp_t& prop,
                                  int blocks_per_mp,
                                  uint32_t grid_blocks) noexcept {
    return prop.cooperativeLaunch != 0 &&
           prop.multiProcessorCount > 0 &&
           blocks_per_mp > 0 &&
           grid_blocks > 0u &&
           static_cast<uint64_t>(blocks_per_mp) * static_cast<uint64_t>(prop.multiProcessorCount) >=
               static_cast<uint64_t>(grid_blocks);
}

}  // namespace shelf::gpu
