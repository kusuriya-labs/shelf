#pragma once

#include <shelf/core/memory/alignment.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/state/opaque_state_pool.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace shelf::qwen4 {

inline constexpr std::uint32_t kPleConvSlotHistory = 9u;
inline constexpr std::uint32_t kPleConvSlotAlignment = 256u;

struct PleConvSlotLayout {
    std::uint32_t num_ple_states = 0u;
    std::uint32_t channels = 0u;
    std::uint32_t history = kPleConvSlotHistory;

    static constexpr PleConvSlotLayout make(
        std::uint32_t layers,
        std::uint32_t channels_in,
        std::uint32_t history_in = kPleConvSlotHistory) noexcept {
        return PleConvSlotLayout{
            .num_ple_states = layers,
            .channels = channels_in,
            .history = history_in,
        };
    }

    constexpr std::uint64_t layer_elems() const noexcept {
        return static_cast<std::uint64_t>(history) * channels;
    }

    constexpr std::uint64_t total_bytes() const noexcept {
        if (num_ple_states == 0u || channels == 0u || history == 0u) {
            return 0u;
        }
        return static_cast<std::uint64_t>(gpu::align_up(
            static_cast<std::size_t>(
                static_cast<std::uint64_t>(num_ple_states) * layer_elems() * sizeof(bf16_t)),
            kPleConvSlotAlignment));
    }

    constexpr state::StateSlotSpec make_slot_spec(
        std::uint32_t channel_id,
        bool prefix_cache_serializable = true) const noexcept {
        return state::StateSlotSpec{
            .channel_id = channel_id,
            .bytes_per_slot = total_bytes(),
            .alignment = kPleConvSlotAlignment,
            .lifetime = state::StateLifetime::PerSequenceFixed,
            .prefix_cache_serializable = prefix_cache_serializable,
        };
    }
};

struct PleConvSlotView {
    bf16_t* base = nullptr;
    std::uint32_t num_ple_states = 0u;
    std::uint32_t channels = 0u;
    std::uint32_t history = 0u;
    std::uint64_t layer_stride = 0u;
    std::uint64_t history_stride = 0u;

    static PleConvSlotView from_handle(
        const state::OpaqueSlotHandle& handle,
        const PleConvSlotLayout& layout) noexcept {
        if (!handle.valid() || layout.total_bytes() == 0u ||
            handle.bytes < layout.total_bytes()) {
            return PleConvSlotView{};
        }
        return PleConvSlotView{
            .base = static_cast<bf16_t*>(handle.device_ptr),
            .num_ple_states = layout.num_ple_states,
            .channels = layout.channels,
            .history = layout.history,
            .layer_stride = layout.layer_elems(),
            .history_stride = layout.channels,
        };
    }

    constexpr bool valid() const noexcept {
        return base != nullptr && num_ple_states > 0u;
    }

    bf16_t* layer_ptr(std::uint32_t state_index) const noexcept {
        return base + static_cast<std::uint64_t>(state_index) * layer_stride;
    }
};

static_assert(std::is_trivially_copyable_v<PleConvSlotView>);

}
