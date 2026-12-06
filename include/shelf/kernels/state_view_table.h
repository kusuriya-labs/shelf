#pragma once

#include <cstdint>

namespace shelf::kernel {

inline constexpr std::uint32_t kMaxBoundStates = 8u;

struct StateViewTable {
    const void* device_views[kMaxBoundStates] = {};
    const void* spec_history_views[kMaxBoundStates] = {};
    const void* prefix_capture_views[kMaxBoundStates] = {};
    std::uint32_t count = 0u;

    void bind_device_view(std::uint32_t state_id, const void* ptr) noexcept {
        if (state_id >= kMaxBoundStates) return;
        device_views[state_id] = ptr;
        if (ptr != nullptr && state_id + 1u > count) count = state_id + 1u;
    }

    void bind_spec_history_view(std::uint32_t state_id, const void* ptr) noexcept {
        if (state_id >= kMaxBoundStates) return;
        spec_history_views[state_id] = ptr;
        if (ptr != nullptr && state_id + 1u > count) count = state_id + 1u;
    }

    void bind_prefix_capture_view(std::uint32_t state_id, const void* ptr) noexcept {
        if (state_id >= kMaxBoundStates) return;
        prefix_capture_views[state_id] = ptr;
        if (ptr != nullptr && state_id + 1u > count) count = state_id + 1u;
    }

    template <typename T>
    const T* device_view_as(std::uint32_t state_id) const noexcept {
        return state_id < kMaxBoundStates
            ? static_cast<const T*>(device_views[state_id])
            : nullptr;
    }

    template <typename T>
    const T* spec_history_as(std::uint32_t state_id) const noexcept {
        return state_id < kMaxBoundStates
            ? static_cast<const T*>(spec_history_views[state_id])
            : nullptr;
    }

    template <typename T>
    const T* prefix_capture_as(std::uint32_t state_id) const noexcept {
        return state_id < kMaxBoundStates
            ? static_cast<const T*>(prefix_capture_views[state_id])
            : nullptr;
    }
};

}
