#pragma once

#include <shelf/core/memory/alignment.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/state/opaque_state_pool.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace shelf::qwen35 {

inline constexpr std::uint32_t kGdnSlotSubplaneAlignment = 256u;

struct GdnSlotLayout {
    std::uint32_t num_gdn_states = 0u;
    std::uint32_t conv_dim = 0u;
    std::uint32_t conv_dim_padded = 0u;
    std::uint32_t conv_history = 0u;
    std::uint32_t conv_history_stride = 0u;
    std::uint32_t num_v_heads = 0u;
    std::uint32_t head_k = 0u;
    std::uint32_t head_v = 0u;

    static constexpr GdnSlotLayout make(
        std::uint32_t gdn_layers,
        std::uint32_t conv_dim_in,
        std::uint32_t conv_history_in,
        std::uint32_t num_v_heads_in,
        std::uint32_t head_k_in,
        std::uint32_t head_v_in) noexcept {
        const std::uint32_t padded = (conv_dim_in + 7u) & ~7u;
        return GdnSlotLayout{
            .num_gdn_states = gdn_layers,
            .conv_dim = conv_dim_in,
            .conv_dim_padded = padded,
            .conv_history = conv_history_in,
            .conv_history_stride = padded,
            .num_v_heads = num_v_heads_in,
            .head_k = head_k_in,
            .head_v = head_v_in,
        };
    }

    constexpr std::uint64_t conv_layer_elems() const noexcept {
        return static_cast<std::uint64_t>(conv_history) * conv_history_stride;
    }

    constexpr std::uint64_t conv_bytes() const noexcept {
        return static_cast<std::uint64_t>(num_gdn_states) * conv_layer_elems() * sizeof(bf16_t);
    }

    constexpr std::uint64_t recurrent_layer_elems() const noexcept {
        return static_cast<std::uint64_t>(num_v_heads) * head_k * head_v;
    }

    constexpr std::uint64_t recurrent_bytes() const noexcept {
        return static_cast<std::uint64_t>(num_gdn_states) * recurrent_layer_elems() * sizeof(float);
    }

    constexpr std::uint64_t recurrent_offset_bytes() const noexcept {
        return static_cast<std::uint64_t>(
            gpu::align_up(static_cast<std::size_t>(conv_bytes()), kGdnSlotSubplaneAlignment));
    }

    constexpr std::uint64_t total_bytes() const noexcept {
        if (num_gdn_states == 0u) {
            return 0u;
        }
        return static_cast<std::uint64_t>(gpu::align_up(
            static_cast<std::size_t>(recurrent_offset_bytes() + recurrent_bytes()),
            kGdnSlotSubplaneAlignment));
    }

    constexpr state::StateSlotSpec make_slot_spec(
        std::uint32_t channel_id,
        bool prefix_cache_serializable = true) const noexcept {
        return state::StateSlotSpec{
            .channel_id = channel_id,
            .bytes_per_slot = total_bytes(),
            .alignment = kGdnSlotSubplaneAlignment,
            .lifetime = state::StateLifetime::PerSequenceFixed,
            .prefix_cache_serializable = prefix_cache_serializable,
        };
    }
};

struct GdnSlotView {
    bf16_t* conv_base = nullptr;
    float* recurrent_base = nullptr;
    std::uint64_t conv_layer_stride = 0u;
    std::uint64_t conv_history_stride = 0u;
    std::uint64_t recurrent_layer_stride = 0u;
    std::uint32_t num_gdn_states = 0u;
    std::uint32_t conv_dim = 0u;
    std::uint32_t conv_dim_padded = 0u;
    std::uint32_t conv_history = 0u;
    std::uint32_t num_v_heads = 0u;
    std::uint32_t head_k = 0u;
    std::uint32_t head_v = 0u;

    static GdnSlotView from_handle(
        const state::OpaqueSlotHandle& handle,
        const GdnSlotLayout& layout) noexcept {
        if (!handle.valid() || layout.num_gdn_states == 0u ||
            handle.bytes < layout.total_bytes()) {
            return GdnSlotView{};
        }
        auto* base = static_cast<std::byte*>(handle.device_ptr);
        return GdnSlotView{
            .conv_base = reinterpret_cast<bf16_t*>(base),
            .recurrent_base = reinterpret_cast<float*>(base + layout.recurrent_offset_bytes()),
            .conv_layer_stride = layout.conv_layer_elems(),
            .conv_history_stride = layout.conv_history_stride,
            .recurrent_layer_stride = layout.recurrent_layer_elems(),
            .num_gdn_states = layout.num_gdn_states,
            .conv_dim = layout.conv_dim,
            .conv_dim_padded = layout.conv_dim_padded,
            .conv_history = layout.conv_history,
            .num_v_heads = layout.num_v_heads,
            .head_k = layout.head_k,
            .head_v = layout.head_v,
        };
    }

    constexpr bool valid() const noexcept {
        return conv_base != nullptr && recurrent_base != nullptr && num_gdn_states > 0u;
    }

    bf16_t* conv_layer_ptr(std::uint32_t state_index) const noexcept {
        return conv_base + static_cast<std::uint64_t>(state_index) * conv_layer_stride;
    }

    float* recurrent_layer_ptr(std::uint32_t state_index) const noexcept {
        return recurrent_base + static_cast<std::uint64_t>(state_index) * recurrent_layer_stride;
    }
};

static_assert(std::is_trivially_copyable_v<GdnSlotView>);

}
