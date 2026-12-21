#pragma once

#include <shelf/core/memory/alignment.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/state/opaque_state_pool.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace shelf::qwen4 {

inline constexpr std::uint32_t kQsaSlotSubplaneAlignment = 256u;

enum class QsaSlotIndexDType : std::uint32_t {
    BF16 = 0u,
    INT8_SCALED = 1u,
};

struct QsaSlotLayout {
    std::uint32_t num_qsa_states = 0u;
    std::uint32_t head_dim = 0u;
    std::uint32_t compress_ratio = 0u;
    std::uint32_t max_blocks = 0u;
    std::uint32_t coarse_group = 0u;
    QsaSlotIndexDType index_dtype = QsaSlotIndexDType::INT8_SCALED;
    bool include_pooled_index = true;

    constexpr std::uint32_t max_coarse_blocks() const noexcept {
        return coarse_group != 0u ? (max_blocks / coarse_group) : 0u;
    }

    constexpr std::uint32_t pooled_elem_bytes() const noexcept {
        return index_dtype == QsaSlotIndexDType::BF16 ? 2u : 1u;
    }

    constexpr bool has_pooled_scales() const noexcept {
        return include_pooled_index && index_dtype == QsaSlotIndexDType::INT8_SCALED;
    }

    constexpr std::uint64_t pooled_bytes() const noexcept {
        if (!include_pooled_index) return 0u;
        return static_cast<std::uint64_t>(num_qsa_states) * max_blocks * head_dim *
               pooled_elem_bytes();
    }

    constexpr std::uint64_t pooled_scales_bytes() const noexcept {
        if (!has_pooled_scales()) return 0u;
        return static_cast<std::uint64_t>(num_qsa_states) * max_blocks * sizeof(std::uint16_t);
    }

    constexpr std::uint64_t coarse_bytes() const noexcept {
        if (!include_pooled_index || max_coarse_blocks() == 0u) return 0u;
        return static_cast<std::uint64_t>(num_qsa_states) * max_coarse_blocks() * 2u * head_dim *
               sizeof(bf16_t);
    }

    constexpr std::uint64_t partial_bytes() const noexcept {
        return static_cast<std::uint64_t>(num_qsa_states) * compress_ratio * head_dim *
               sizeof(bf16_t);
    }

    constexpr std::uint64_t counts_bytes() const noexcept {
        return static_cast<std::uint64_t>(num_qsa_states) * 2u * sizeof(std::uint32_t);
    }

    constexpr std::uint64_t pooled_scales_offset_bytes() const noexcept {
        return static_cast<std::uint64_t>(
            gpu::align_up(static_cast<std::size_t>(pooled_bytes()), kQsaSlotSubplaneAlignment));
    }

    constexpr std::uint64_t coarse_offset_bytes() const noexcept {
        return static_cast<std::uint64_t>(gpu::align_up(
            static_cast<std::size_t>(pooled_scales_offset_bytes() + pooled_scales_bytes()),
            kQsaSlotSubplaneAlignment));
    }

    constexpr std::uint64_t partial_offset_bytes() const noexcept {
        return static_cast<std::uint64_t>(gpu::align_up(
            static_cast<std::size_t>(coarse_offset_bytes() + coarse_bytes()),
            kQsaSlotSubplaneAlignment));
    }

    constexpr std::uint64_t counts_offset_bytes() const noexcept {
        return static_cast<std::uint64_t>(gpu::align_up(
            static_cast<std::size_t>(partial_offset_bytes() + partial_bytes()),
            kQsaSlotSubplaneAlignment));
    }

    constexpr std::uint64_t total_bytes() const noexcept {
        if (num_qsa_states == 0u || head_dim == 0u || compress_ratio == 0u || max_blocks == 0u) {
            return 0u;
        }
        return static_cast<std::uint64_t>(gpu::align_up(
            static_cast<std::size_t>(counts_offset_bytes() + counts_bytes()),
            kQsaSlotSubplaneAlignment));
    }

    constexpr state::StateSlotSpec make_slot_spec(
        std::uint32_t channel_id,
        bool prefix_cache_serializable = true) const noexcept {
        return state::StateSlotSpec{
            .channel_id = channel_id,
            .bytes_per_slot = total_bytes(),
            .alignment = kQsaSlotSubplaneAlignment,
            .lifetime = state::StateLifetime::PerSequenceFixed,
            .prefix_cache_serializable = prefix_cache_serializable,
        };
    }
};

struct QsaSlotView {
    void* pooled_base = nullptr;
    std::uint16_t* pooled_scales_base = nullptr;
    bf16_t* coarse_base = nullptr;
    bf16_t* partial_base = nullptr;
    std::uint32_t* pool_count_base = nullptr;
    std::uint32_t* partial_count_base = nullptr;
    std::uint32_t num_qsa_states = 0u;
    std::uint32_t max_blocks = 0u;
    std::uint32_t max_coarse_blocks = 0u;
    std::uint32_t coarse_group = 0u;
    std::uint32_t compress_ratio = 0u;
    std::uint32_t head_dim = 0u;
    QsaSlotIndexDType index_dtype = QsaSlotIndexDType::INT8_SCALED;
    std::uint64_t pooled_layer_stride = 0u;
    std::uint64_t coarse_layer_stride = 0u;
    std::uint64_t partial_layer_stride = 0u;
    std::uint64_t count_layer_stride = 2u;

    static QsaSlotView from_handle(
        const state::OpaqueSlotHandle& handle,
        const QsaSlotLayout& layout) noexcept {
        if (!handle.valid() || layout.total_bytes() == 0u ||
            handle.bytes < layout.total_bytes()) {
            return QsaSlotView{};
        }
        auto* base = static_cast<std::byte*>(handle.device_ptr);
        const std::uint32_t coarse_blocks = layout.max_coarse_blocks();
        auto* counts = reinterpret_cast<std::uint32_t*>(base + layout.counts_offset_bytes());
        return QsaSlotView{
            .pooled_base = layout.pooled_bytes() != 0u ? static_cast<void*>(base) : nullptr,
            .pooled_scales_base = layout.pooled_scales_bytes() != 0u
                ? reinterpret_cast<std::uint16_t*>(base + layout.pooled_scales_offset_bytes())
                : nullptr,
            .coarse_base = layout.coarse_bytes() != 0u
                ? reinterpret_cast<bf16_t*>(base + layout.coarse_offset_bytes())
                : nullptr,
            .partial_base = reinterpret_cast<bf16_t*>(base + layout.partial_offset_bytes()),
            .pool_count_base = counts,
            .partial_count_base = counts + 1u,
            .num_qsa_states = layout.num_qsa_states,
            .max_blocks = layout.max_blocks,
            .max_coarse_blocks = coarse_blocks,
            .coarse_group = layout.coarse_bytes() != 0u ? layout.coarse_group : 0u,
            .compress_ratio = layout.compress_ratio,
            .head_dim = layout.head_dim,
            .index_dtype = layout.index_dtype,
            .pooled_layer_stride = static_cast<std::uint64_t>(layout.max_blocks) * layout.head_dim,
            .coarse_layer_stride =
                static_cast<std::uint64_t>(coarse_blocks) * 2u * layout.head_dim,
            .partial_layer_stride =
                static_cast<std::uint64_t>(layout.compress_ratio) * layout.head_dim,
            .count_layer_stride = 2u,
        };
    }

    constexpr bool valid() const noexcept {
        return partial_base != nullptr && pool_count_base != nullptr && num_qsa_states > 0u;
    }
};

static_assert(std::is_trivially_copyable_v<QsaSlotView>);

}
