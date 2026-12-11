#pragma once

#include <shelf/inference/state/paged_types.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf {
namespace state {

inline constexpr uint32_t kQsaCoarseGroup = 16u;
inline constexpr uint32_t kQsaTwoStageAutoMinBlocks = 147456u;

uint32_t default_qsa_coarse_group(uint32_t max_blocks) noexcept;

enum class QsaIndexDType : uint32_t {
    BF16 = 0u,
    INT8_SCALED = 1u,
};

constexpr uint32_t qsa_index_elem_bytes(QsaIndexDType dtype) noexcept {
    return dtype == QsaIndexDType::BF16 ? 2u : 1u;
}

constexpr bool qsa_index_has_scale(QsaIndexDType dtype) noexcept {
    return dtype == QsaIndexDType::INT8_SCALED;
}

constexpr bool qsa_index_dtype_valid(QsaIndexDType dtype) noexcept {
    return dtype == QsaIndexDType::BF16 || dtype == QsaIndexDType::INT8_SCALED;
}

Result<QsaIndexDType> resolve_qsa_index_dtype();
QsaIndexDType default_qsa_index_dtype() noexcept;

struct QsaKeyState {
    gpu::Tensor pooled;
    gpu::Tensor pooled_scales;
    gpu::Tensor coarse;
    gpu::Tensor partial;
    gpu::Tensor pool_count;
    gpu::Tensor partial_count;
};

struct QsaKeyStatePoolDeviceView {
    bool operator==(const QsaKeyStatePoolDeviceView&) const noexcept = default;
    bf16_t* pooled_base = nullptr;
    uint16_t* pooled_scales_base = nullptr;
    bf16_t* coarse_base = nullptr;
    bf16_t* partial_base = nullptr;
    uint32_t* pool_count_base = nullptr;
    uint32_t* partial_count_base = nullptr;

    uint32_t num_qsa_states = 0;
    uint32_t max_sequences = 0;
    uint32_t max_blocks = 0;
    uint32_t max_coarse_blocks = 0;
    uint32_t coarse_group = 0;
    uint32_t compress_ratio = 0;
    uint32_t head_dim = 0;
    QsaIndexDType index_dtype = QsaIndexDType::BF16;

    uint64_t pooled_slot_stride = 0;
    uint64_t pooled_layer_stride = 0;
    uint64_t coarse_slot_stride = 0;
    uint64_t coarse_layer_stride = 0;
    uint64_t partial_slot_stride = 0;
    uint64_t partial_layer_stride = 0;
    uint64_t count_slot_stride = 0;
    uint64_t count_layer_stride = 0;

    constexpr uint64_t token_capacity() const noexcept {
        return static_cast<uint64_t>(max_blocks) * compress_ratio;
    }
    constexpr uint64_t scale_layer_stride() const noexcept {
        return static_cast<uint64_t>(max_blocks);
    }
    constexpr uint64_t scale_slot_stride() const noexcept {
        return static_cast<uint64_t>(num_qsa_states) * max_blocks;
    }
};

struct QsaKeyStatePoolLayout {
    uint32_t num_qsa_states = 0;
    uint32_t head_dim = 0;
    uint32_t compress_ratio = 0;
    uint32_t max_blocks = 0;
    QsaIndexDType index_dtype = QsaIndexDType::INT8_SCALED;
    uint32_t coarse_group = 0;

    static QsaKeyStatePoolLayout make(
        uint32_t qsa_layers, uint32_t head_dim, uint32_t compress_ratio,
        uint32_t max_blocks,
        QsaIndexDType index_dtype = default_qsa_index_dtype(),
        uint32_t coarse_group = 0xFFFFFFFFu) {
        const uint32_t resolved_coarse =
            coarse_group == 0xFFFFFFFFu ? default_qsa_coarse_group(max_blocks) : coarse_group;
        return QsaKeyStatePoolLayout{
            .num_qsa_states = qsa_layers,
            .head_dim = head_dim,
            .compress_ratio = compress_ratio,
            .max_blocks = max_blocks,
            .index_dtype = index_dtype,
            .coarse_group = resolved_coarse,
        };
    }

    constexpr uint32_t max_coarse_blocks() const noexcept {
        return coarse_group != 0u ? (max_blocks / coarse_group) : 0u;
    }
};

struct QsaKeyStatePoolBytes {
    std::size_t pooled = 0;
    std::size_t pooled_scales = 0;
    std::size_t coarse = 0;
    std::size_t partial = 0;
    std::size_t counts = 0;

    std::size_t total() const noexcept {
        return pooled + pooled_scales + coarse + partial + counts;
    }
};

inline constexpr std::size_t kQsaKeyStatePoolAlignment = 256u;

enum class QsaPoolStorage { Active, PrefixCapture };

QsaKeyStatePoolBytes qsa_key_state_pool_bytes(
    uint32_t max_sequences, const QsaKeyStatePoolLayout& layout,
    QsaPoolStorage storage = QsaPoolStorage::Active) noexcept;

class QsaKeyStatePool {
 public:
    static Result<QsaKeyStatePool> create(
        gpu::GpuArena& arena,
        uint32_t max_sequences,
        const QsaKeyStatePoolLayout& layout,
        QsaPoolStorage storage = QsaPoolStorage::Active);

    Status initialize(SequenceSlotId slot, hipStream_t stream);
    Status reset(SequenceSlotId slot, hipStream_t stream);
    Status release(SequenceSlotId slot);
    Status copy_slot_from(SequenceSlotId dst_slot, const QsaKeyStatePool& src,
                          SequenceSlotId src_slot, hipStream_t stream);

    QsaKeyState qsa_state(SequenceSlotId slot, uint32_t state_index) const;

    uint32_t max_sequences() const noexcept { return max_slots_; }
    uint32_t num_qsa_states() const noexcept { return layout_.num_qsa_states; }
    uint32_t max_blocks() const noexcept { return layout_.max_blocks; }
    uint32_t compress_ratio() const noexcept { return layout_.compress_ratio; }
    uint32_t head_dim() const noexcept { return layout_.head_dim; }
    const QsaKeyStatePoolLayout& layout() const noexcept { return layout_; }

    QsaKeyStatePoolDeviceView device_view() const noexcept {
        bf16_t* pooled_ptr = nullptr;
        if (pooled_memory_.ndim() != 0u) {
            pooled_ptr = layout_.index_dtype == QsaIndexDType::BF16
                             ? pooled_memory_.data<bf16_t>()
                             : reinterpret_cast<bf16_t*>(pooled_memory_.data<uint8_t>());
        }
        const uint32_t coarse_blocks = layout_.max_coarse_blocks();
        return QsaKeyStatePoolDeviceView{
            .pooled_base = pooled_ptr,
            .pooled_scales_base = pooled_scales_memory_.ndim()
                                      ? pooled_scales_memory_.data<uint16_t>()
                                      : nullptr,
            .coarse_base = coarse_memory_.ndim() ? coarse_memory_.data<bf16_t>() : nullptr,
            .partial_base = partial_memory_.data<bf16_t>(),
            .pool_count_base = count_memory_.data<uint32_t>(),
            .partial_count_base = count_memory_.data<uint32_t>() + 1u,
            .num_qsa_states = layout_.num_qsa_states,
            .max_sequences = max_slots_,
            .max_blocks = layout_.max_blocks,
            .max_coarse_blocks = coarse_blocks,
            .coarse_group = coarse_memory_.ndim() ? layout_.coarse_group : 0u,
            .compress_ratio = layout_.compress_ratio,
            .head_dim = layout_.head_dim,
            .index_dtype = layout_.index_dtype,
            .pooled_slot_stride =
                static_cast<uint64_t>(layout_.num_qsa_states) * layout_.max_blocks *
                layout_.head_dim,
            .pooled_layer_stride =
                static_cast<uint64_t>(layout_.max_blocks) * layout_.head_dim,
            .coarse_slot_stride =
                static_cast<uint64_t>(layout_.num_qsa_states) * coarse_blocks * 2u *
                layout_.head_dim,
            .coarse_layer_stride =
                static_cast<uint64_t>(coarse_blocks) * 2u * layout_.head_dim,
            .partial_slot_stride =
                static_cast<uint64_t>(layout_.num_qsa_states) * layout_.compress_ratio *
                layout_.head_dim,
            .partial_layer_stride =
                static_cast<uint64_t>(layout_.compress_ratio) * layout_.head_dim,
            .count_slot_stride = static_cast<uint64_t>(layout_.num_qsa_states) * 2u,
            .count_layer_stride = 2u,
        };
    }

    std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }

    std::size_t bytes_per_slot() const noexcept {
        return reserved_bytes_ / static_cast<std::size_t>(max_slots_);
    }

    uint32_t num_used_slots() const noexcept { return used_count_; }
    uint32_t num_free_slots() const noexcept { return max_slots_ - used_count_; }

  private:
    gpu::Tensor pooled_memory_;
    gpu::Tensor pooled_scales_memory_;
    gpu::Tensor coarse_memory_;
    gpu::Tensor partial_memory_;
    gpu::Tensor count_memory_;
    int device_ = 0;
    uint32_t max_slots_ = 0;
    QsaKeyStatePoolLayout layout_;
    std::vector<bool> initialized_;
    std::size_t reserved_bytes_ = 0;
    uint32_t used_count_ = 0;

    QsaKeyStatePool() = default;
};

// Puts one slot's partial accumulation back to the state recorded before verify row
// `row`. A speculative verify advances the partial block over rows the target then
// rejects; without this the next completed block would average the rejected keys.
Status restore_qsa_spec_state(
    const QsaKeyStatePool& pool,
    SequenceSlotId slot,
    const ::shelf::execution::QsaSpecHistoryDeviceView& history,
    uint32_t row,
    hipStream_t stream);

}  // namespace state
}  // namespace shelf
