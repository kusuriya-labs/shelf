#include <shelf/inference/state/qsa_state_pool.h>

#include <shelf/core/memory/alignment.h>

#include <cassert>
#include <cstdlib>
#include <cstring>

namespace shelf {
namespace state {

uint32_t default_qsa_coarse_group(uint32_t max_blocks) noexcept {
    if (max_blocks < kQsaCoarseGroup) return 0u;
    const char* env = std::getenv("SHELF_QSA_TWO_STAGE");
    if (env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "0") == 0) return 0u;
        if (std::strcmp(env, "auto") != 0) return kQsaCoarseGroup;
    }
    uint32_t min_blocks = kQsaTwoStageAutoMinBlocks;
    if (const char* mb = std::getenv("SHELF_QSA_TWO_STAGE_MIN_BLOCKS");
        mb != nullptr && mb[0] != '\0') {
        const unsigned long v = std::strtoul(mb, nullptr, 10);
        if (v >= 512ul) min_blocks = static_cast<uint32_t>(v);
    }
    return max_blocks >= min_blocks ? kQsaCoarseGroup : 0u;
}

Result<QsaIndexDType> resolve_qsa_index_dtype() {
    const char* env = std::getenv("SHELF_QSA_INDEX_DTYPE");
    if (env == nullptr || std::strcmp(env, "int8") == 0) {
        return QsaIndexDType::INT8_SCALED;
    }
    if (std::strcmp(env, "bf16") == 0) {
        return QsaIndexDType::BF16;
    }
    return Status::invalid_argument("SHELF_QSA_INDEX_DTYPE requires int8 or bf16",
                                    __FILE__, __LINE__);
}

QsaIndexDType default_qsa_index_dtype() noexcept {
    const auto resolved = resolve_qsa_index_dtype();
    return resolved.ok() ? resolved.value() : QsaIndexDType::INT8_SCALED;
}

namespace {

std::size_t pooled_slot_elems(const QsaKeyStatePoolLayout& layout) {
    return static_cast<std::size_t>(layout.num_qsa_states) * layout.max_blocks *
           layout.head_dim;
}

std::size_t pooled_scale_slot_elems(const QsaKeyStatePoolLayout& layout) {
    return static_cast<std::size_t>(layout.num_qsa_states) * layout.max_blocks;
}

std::size_t coarse_slot_elems(const QsaKeyStatePoolLayout& layout) {
    return static_cast<std::size_t>(layout.num_qsa_states) * layout.max_coarse_blocks() *
           2u * layout.head_dim;
}

std::size_t partial_slot_elems(const QsaKeyStatePoolLayout& layout) {
    return static_cast<std::size_t>(layout.num_qsa_states) * layout.compress_ratio *
           layout.head_dim;
}

std::size_t count_slot_elems(const QsaKeyStatePoolLayout& layout) {
    return static_cast<std::size_t>(layout.num_qsa_states) * 2u;
}

}

QsaKeyStatePoolBytes qsa_key_state_pool_bytes(
    uint32_t max_sequences, const QsaKeyStatePoolLayout& layout, QsaPoolStorage storage) noexcept {
    const std::size_t slots = static_cast<std::size_t>(max_sequences);
    const std::size_t elem_bytes = qsa_index_elem_bytes(layout.index_dtype);
    const bool has_scales = qsa_index_has_scale(layout.index_dtype);
    const std::size_t coarse_elems = coarse_slot_elems(layout);
    return QsaKeyStatePoolBytes{
        .pooled = storage == QsaPoolStorage::PrefixCapture ? 0u :
            ::shelf::gpu::align_up(slots * pooled_slot_elems(layout) * elem_bytes,
                                   kQsaKeyStatePoolAlignment),
        .pooled_scales = (storage == QsaPoolStorage::PrefixCapture || !has_scales) ? 0u :
            ::shelf::gpu::align_up(slots * pooled_scale_slot_elems(layout) * sizeof(uint16_t),
                                   kQsaKeyStatePoolAlignment),
        .coarse = (storage == QsaPoolStorage::PrefixCapture || coarse_elems == 0u) ? 0u :
            ::shelf::gpu::align_up(slots * coarse_elems * sizeof(bf16_t),
                                   kQsaKeyStatePoolAlignment),
        .partial =
            ::shelf::gpu::align_up(slots * partial_slot_elems(layout) * sizeof(bf16_t),
                                   kQsaKeyStatePoolAlignment),
        .counts = ::shelf::gpu::align_up(slots * count_slot_elems(layout) * sizeof(uint32_t),
                                         kQsaKeyStatePoolAlignment),
    };
}

Status restore_qsa_spec_state(
    const QsaKeyStatePool& pool,
    SequenceSlotId slot,
    const ::shelf::execution::QsaSpecHistoryDeviceView& history,
    uint32_t row,
    hipStream_t stream) {
    if (history.partial == nullptr || history.counts == nullptr ||
        history.partial_state_stride == 0u || history.count_state_stride == 0u) {
        return Status::invalid_argument("restore_qsa_spec_state: history is empty",
                                        __FILE__, __LINE__);
    }
    if (row >= history.rows) {
        return Status::out_of_range("restore_qsa_spec_state: row out of range", __FILE__,
                                    __LINE__);
    }
    const QsaKeyStatePoolDeviceView view = pool.device_view();
    if (slot >= view.max_sequences) {
        return Status::out_of_range("restore_qsa_spec_state: slot out of range", __FILE__,
                                    __LINE__);
    }
    const std::size_t partial_elems =
        static_cast<std::size_t>(view.compress_ratio) * view.head_dim;
    for (uint32_t state = 0u; state < view.num_qsa_states; ++state) {
        const ::shelf::bf16_t* src_partial =
            history.partial +
            static_cast<std::uint64_t>(state) * history.partial_state_stride +
            static_cast<std::uint64_t>(row) * partial_elems;
        ::shelf::bf16_t* dst_partial =
            view.partial_base +
            static_cast<std::uint64_t>(slot) * view.partial_slot_stride +
            static_cast<std::uint64_t>(state) * view.partial_layer_stride;
        hipError_t err = hipMemcpyAsync(dst_partial, src_partial,
                                        partial_elems * sizeof(::shelf::bf16_t),
                                        hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("restore_qsa_spec_state partial",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        const std::uint32_t* src_counts =
            history.counts +
            static_cast<std::uint64_t>(state) * history.count_state_stride +
            static_cast<std::uint64_t>(row) * 2u;
        std::uint32_t* dst_pool =
            view.pool_count_base +
            static_cast<std::uint64_t>(slot) * view.count_slot_stride +
            static_cast<std::uint64_t>(state) * view.count_layer_stride;
        std::uint32_t* dst_partial_count =
            view.partial_count_base +
            static_cast<std::uint64_t>(slot) * view.count_slot_stride +
            static_cast<std::uint64_t>(state) * view.count_layer_stride;
        err = hipMemcpyAsync(dst_pool, src_counts, sizeof(std::uint32_t),
                             hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("restore_qsa_spec_state pool count",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipMemcpyAsync(dst_partial_count, src_counts + 1, sizeof(std::uint32_t),
                             hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("restore_qsa_spec_state partial count",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Result<QsaKeyStatePool> QsaKeyStatePool::create(
    gpu::GpuArena& arena,
    uint32_t max_sequences,
    const QsaKeyStatePoolLayout& layout, QsaPoolStorage storage) {
    if (max_sequences == 0u) {
        return Status::invalid_argument("max_sequences must be > 0", __FILE__, __LINE__);
    }
    if (layout.num_qsa_states == 0u || layout.head_dim == 0u ||
        layout.compress_ratio == 0u || layout.max_blocks == 0u) {
        return Status::invalid_argument("QsaKeyStatePoolLayout must be fully specified",
                                        __FILE__, __LINE__);
    }
    if (!qsa_index_dtype_valid(layout.index_dtype)) {
        return Status::invalid_argument("QsaKeyStatePoolLayout index_dtype is invalid",
                                        __FILE__, __LINE__);
    }

    QsaKeyStatePool pool;
    pool.device_ = arena.device();
    pool.max_slots_ = max_sequences;
    pool.layout_ = layout;
    pool.used_count_ = 0u;

    const auto pool_bytes = qsa_key_state_pool_bytes(max_sequences, layout, storage);
    const std::size_t pooled_bytes = pool_bytes.pooled;
    const std::size_t pooled_scale_bytes = pool_bytes.pooled_scales;
    const std::size_t coarse_bytes = pool_bytes.coarse;
    const std::size_t partial_bytes = pool_bytes.partial;
    const std::size_t count_bytes = pool_bytes.counts;

    if (pooled_bytes != 0u) {
        auto pooled_alloc = arena.allocate_aligned(pooled_bytes, kQsaKeyStatePoolAlignment);
        if (!pooled_alloc.ok()) return pooled_alloc.status();
        std::size_t pooled_shape[4] = {
            static_cast<std::size_t>(max_sequences),
            layout.num_qsa_states,
            layout.max_blocks,
            layout.head_dim,
        };
        std::size_t pooled_strides[4] = {
            pooled_slot_elems(layout),
            static_cast<std::size_t>(layout.max_blocks) * layout.head_dim,
            layout.head_dim,
            1,
        };
        if (layout.index_dtype == QsaIndexDType::BF16) {
            auto pooled = gpu::Tensor::create<bf16_t>(pooled_alloc.value(), pooled_shape, 4,
                                                      pooled_strides);
            if (!pooled.ok()) return pooled.status();
            pool.pooled_memory_ = pooled.value();
        } else {
            auto pooled = gpu::Tensor::create<uint8_t>(pooled_alloc.value(), pooled_shape, 4,
                                                       pooled_strides);
            if (!pooled.ok()) return pooled.status();
            pool.pooled_memory_ = pooled.value();
        }
    }
    if (pooled_scale_bytes != 0u) {
        auto scale_alloc = arena.allocate_aligned(pooled_scale_bytes, kQsaKeyStatePoolAlignment);
        if (!scale_alloc.ok()) return scale_alloc.status();
        std::size_t scale_shape[3] = {
            static_cast<std::size_t>(max_sequences),
            layout.num_qsa_states,
            layout.max_blocks,
        };
        std::size_t scale_strides[3] = {
            pooled_scale_slot_elems(layout),
            layout.max_blocks,
            1,
        };
        auto scales = gpu::Tensor::create<uint16_t>(scale_alloc.value(), scale_shape, 3,
                                                    scale_strides);
        if (!scales.ok()) return scales.status();
        pool.pooled_scales_memory_ = scales.value();
    }
    if (coarse_bytes != 0u) {
        auto coarse_alloc = arena.allocate_aligned(coarse_bytes, kQsaKeyStatePoolAlignment);
        if (!coarse_alloc.ok()) return coarse_alloc.status();
        const uint32_t coarse_blocks = layout.max_coarse_blocks();
        std::size_t coarse_shape[4] = {
            static_cast<std::size_t>(max_sequences),
            layout.num_qsa_states,
            coarse_blocks,
            static_cast<std::size_t>(2u) * layout.head_dim,
        };
        std::size_t coarse_strides[4] = {
            coarse_slot_elems(layout),
            static_cast<std::size_t>(coarse_blocks) * 2u * layout.head_dim,
            static_cast<std::size_t>(2u) * layout.head_dim,
            1,
        };
        auto coarse = gpu::Tensor::create<bf16_t>(coarse_alloc.value(), coarse_shape, 4,
                                                  coarse_strides);
        if (!coarse.ok()) return coarse.status();
        pool.coarse_memory_ = coarse.value();
    }
    auto partial_alloc = arena.allocate_aligned(partial_bytes, kQsaKeyStatePoolAlignment);
    if (!partial_alloc.ok()) return partial_alloc.status();
    auto count_alloc = arena.allocate_aligned(count_bytes, kQsaKeyStatePoolAlignment);
    if (!count_alloc.ok()) return count_alloc.status();

    std::size_t partial_shape[4] = {
        static_cast<std::size_t>(max_sequences),
        layout.num_qsa_states,
        layout.compress_ratio,
        layout.head_dim,
    };
    std::size_t partial_strides[4] = {
        partial_slot_elems(layout),
        static_cast<std::size_t>(layout.compress_ratio) * layout.head_dim,
        layout.head_dim,
        1,
    };
    auto partial = gpu::Tensor::create<bf16_t>(partial_alloc.value(), partial_shape, 4,
                                               partial_strides);
    if (!partial.ok()) return partial.status();

    std::size_t count_shape[3] = {
        static_cast<std::size_t>(max_sequences),
        layout.num_qsa_states,
        2,
    };
    std::size_t count_strides[3] = {
        count_slot_elems(layout),
        2,
        1,
    };
    auto counts = gpu::Tensor::create<uint32_t>(count_alloc.value(), count_shape, 3,
                                                count_strides);
    if (!counts.ok()) return counts.status();

    pool.partial_memory_ = partial.value();
    pool.count_memory_ = counts.value();
    pool.reserved_bytes_ = pooled_bytes + pooled_scale_bytes + coarse_bytes + partial_bytes + count_bytes;
    pool.initialized_.resize(max_sequences, false);
    return pool;
}

Status QsaKeyStatePool::initialize(SequenceSlotId slot, hipStream_t stream) {
    if (slot >= max_slots_) {
        return Status::out_of_range("slot out of range", __FILE__, __LINE__);
    }
    if (initialized_[slot]) {
        return Status::invalid_state("slot already initialized", __FILE__, __LINE__);
    }
    Status st = reset(slot, stream);
    if (!st.ok()) return st;
    initialized_[slot] = true;
    ++used_count_;
    return Status::make_ok();
}

Status QsaKeyStatePool::reset(SequenceSlotId slot, hipStream_t stream) {
    if (slot >= max_slots_) {
        return Status::out_of_range("slot out of range", __FILE__, __LINE__);
    }
    // reset is also the body of initialize, so it clears the slot directly.
    if (pooled_memory_.ndim() != 0u) {
        const std::size_t elem_bytes = qsa_index_elem_bytes(layout_.index_dtype);
        const std::size_t slot_bytes = pooled_slot_elems(layout_) * elem_bytes;
        uint8_t* pooled_base = layout_.index_dtype == QsaIndexDType::BF16
                                   ? reinterpret_cast<uint8_t*>(pooled_memory_.data<bf16_t>())
                                   : pooled_memory_.data<uint8_t>();
        uint8_t* pooled = pooled_base + static_cast<std::size_t>(slot) * slot_bytes;
        hipError_t err = hipMemsetAsync(pooled, 0, slot_bytes, stream);
        if (err != hipSuccess) {
            return Status::hip_error("reset pooled keys", hipGetErrorString(err), __FILE__,
                                     __LINE__);
        }
    }
    if (pooled_scales_memory_.ndim() != 0u) {
        const std::size_t scale_elems = pooled_scale_slot_elems(layout_);
        uint16_t* scales =
            pooled_scales_memory_.data<uint16_t>() + static_cast<std::size_t>(slot) * scale_elems;
        hipError_t err = hipMemsetAsync(scales, 0, scale_elems * sizeof(uint16_t), stream);
        if (err != hipSuccess) {
            return Status::hip_error("reset pooled scales", hipGetErrorString(err), __FILE__,
                                     __LINE__);
        }
    }
    if (coarse_memory_.ndim() != 0u) {
        bf16_t* coarse =
            coarse_memory_.data<bf16_t>() + static_cast<std::size_t>(slot) *
                                                coarse_slot_elems(layout_);
        const std::size_t coarse_bytes = coarse_slot_elems(layout_) * sizeof(bf16_t);
        hipError_t err = hipMemsetAsync(coarse, 0, coarse_bytes, stream);
        if (err != hipSuccess) {
            return Status::hip_error("reset coarse keys", hipGetErrorString(err), __FILE__,
                                     __LINE__);
        }
    }

    bf16_t* partial =
        partial_memory_.data<bf16_t>() + static_cast<std::size_t>(slot) *
                                             partial_slot_elems(layout_);
    const std::size_t partial_bytes = partial_slot_elems(layout_) * sizeof(bf16_t);
    hipError_t err = hipMemsetAsync(partial, 0, partial_bytes, stream);
    if (err != hipSuccess) {
        return Status::hip_error("reset partial keys", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }

    uint32_t* counts =
        count_memory_.data<uint32_t>() + static_cast<std::size_t>(slot) *
                                             count_slot_elems(layout_);
    const std::size_t count_bytes = count_slot_elems(layout_) * sizeof(uint32_t);
    err = hipMemsetAsync(counts, 0, count_bytes, stream);
    if (err != hipSuccess) {
        return Status::hip_error("reset counts", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status QsaKeyStatePool::release(SequenceSlotId slot) {
    if (slot >= max_slots_) {
        return Status::out_of_range("slot out of range", __FILE__, __LINE__);
    }
    if (!initialized_[slot]) {
        return Status::invalid_state("slot not initialized", __FILE__, __LINE__);
    }
    initialized_[slot] = false;
    --used_count_;
    return Status::make_ok();
}

Status QsaKeyStatePool::copy_slot_from(SequenceSlotId dst_slot,
                                       const QsaKeyStatePool& src,
                                       SequenceSlotId src_slot,
                                       hipStream_t stream) {
    if (dst_slot >= max_slots_) {
        return Status::out_of_range("copy_slot_from destination out of range", __FILE__,
                                    __LINE__);
    }
    if (src_slot >= src.max_slots_) {
        return Status::out_of_range("copy_slot_from source out of range", __FILE__,
                                    __LINE__);
    }
    const QsaKeyStatePoolLayout& a = layout_;
    const QsaKeyStatePoolLayout& b = src.layout_;
    if (a.num_qsa_states != b.num_qsa_states || a.head_dim != b.head_dim ||
        a.compress_ratio != b.compress_ratio || a.max_blocks != b.max_blocks ||
        a.index_dtype != b.index_dtype) {
        return Status::invalid_argument("QSA slot copy layout mismatch", __FILE__,
                                        __LINE__);
    }

    if (pooled_memory_.ndim() != 0u) {
        if (src.pooled_memory_.ndim() == 0u) {
            return Status::invalid_argument("QSA source has no pooled keys", __FILE__, __LINE__);
        }
        const std::size_t elem_bytes = qsa_index_elem_bytes(layout_.index_dtype);
        const std::size_t slot_bytes = pooled_slot_elems(layout_) * elem_bytes;
        uint8_t* dst_base = layout_.index_dtype == QsaIndexDType::BF16
                                ? reinterpret_cast<uint8_t*>(pooled_memory_.data<bf16_t>())
                                : pooled_memory_.data<uint8_t>();
        const uint8_t* src_base =
            layout_.index_dtype == QsaIndexDType::BF16
                ? reinterpret_cast<const uint8_t*>(src.pooled_memory_.data<bf16_t>())
                : src.pooled_memory_.data<uint8_t>();
        hipError_t err = hipMemcpyAsync(dst_base + static_cast<std::size_t>(dst_slot) * slot_bytes,
                                        src_base + static_cast<std::size_t>(src_slot) * slot_bytes,
                                        slot_bytes, hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("copy_slot_from pooled", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    if (pooled_scales_memory_.ndim() != 0u) {
        if (src.pooled_scales_memory_.ndim() == 0u) {
            return Status::invalid_argument("QSA source has no pooled scales", __FILE__, __LINE__);
        }
        const std::size_t scale_elems = pooled_scale_slot_elems(layout_);
        uint16_t* dst_scales = pooled_scales_memory_.data<uint16_t>() +
                               static_cast<std::size_t>(dst_slot) * scale_elems;
        const uint16_t* src_scales = src.pooled_scales_memory_.data<uint16_t>() +
                                     static_cast<std::size_t>(src_slot) * scale_elems;
        hipError_t err = hipMemcpyAsync(dst_scales, src_scales,
                                        scale_elems * sizeof(uint16_t),
                                        hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("copy_slot_from pooled scales", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    if (coarse_memory_.ndim() != 0u && src.coarse_memory_.ndim() != 0u &&
        a.coarse_group == b.coarse_group) {
        const std::size_t coarse_elems = coarse_slot_elems(layout_);
        bf16_t* dst_coarse = coarse_memory_.data<bf16_t>() +
                             static_cast<std::size_t>(dst_slot) * coarse_elems;
        const bf16_t* src_coarse = src.coarse_memory_.data<bf16_t>() +
                                   static_cast<std::size_t>(src_slot) * coarse_elems;
        hipError_t err = hipMemcpyAsync(dst_coarse, src_coarse,
                                        coarse_elems * sizeof(bf16_t),
                                        hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("copy_slot_from coarse", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }

    const std::size_t partial_elems = partial_slot_elems(layout_);
    bf16_t* dst_partial = partial_memory_.data<bf16_t>() +
                          static_cast<std::size_t>(dst_slot) * partial_elems;
    const bf16_t* src_partial = src.partial_memory_.data<bf16_t>() +
                                static_cast<std::size_t>(src_slot) * partial_elems;
    hipError_t err = hipMemcpyAsync(dst_partial, src_partial, partial_elems * sizeof(bf16_t),
                                    hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("copy_slot_from partial", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    const std::size_t count_elems = count_slot_elems(layout_);
    uint32_t* dst_counts = count_memory_.data<uint32_t>() +
                           static_cast<std::size_t>(dst_slot) * count_elems;
    const uint32_t* src_counts = src.count_memory_.data<uint32_t>() +
                                 static_cast<std::size_t>(src_slot) * count_elems;
    err = hipMemcpyAsync(dst_counts, src_counts, count_elems * sizeof(uint32_t),
                         hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("copy_slot_from counts", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

QsaKeyState QsaKeyStatePool::qsa_state(SequenceSlotId slot,
                                       uint32_t state_index) const {
    if (slot >= max_slots_ || state_index >= layout_.num_qsa_states) {
        return QsaKeyState{};
    }

    gpu::Tensor pooled_tensor;
    if (pooled_memory_.ndim() != 0u) {
        const std::size_t pooled_offset =
            static_cast<std::size_t>(slot) * pooled_slot_elems(layout_) +
            static_cast<std::size_t>(state_index) * layout_.max_blocks * layout_.head_dim;
        std::size_t pooled_shape[2] = {layout_.max_blocks, layout_.head_dim};
        std::size_t pooled_strides[2] = {layout_.head_dim, 1};
        if (layout_.index_dtype == QsaIndexDType::BF16) {
            gpu::DeviceAllocationView pooled_view = gpu::GpuArena::make_view(
                reinterpret_cast<std::byte*>(pooled_memory_.data<bf16_t>() + pooled_offset),
                static_cast<std::size_t>(layout_.max_blocks) * layout_.head_dim * sizeof(bf16_t),
                device_);
            auto pooled =
                gpu::Tensor::create<bf16_t>(pooled_view, pooled_shape, 2, pooled_strides);
            assert(pooled.ok());
            pooled_tensor = pooled.value();
        } else {
            gpu::DeviceAllocationView pooled_view = gpu::GpuArena::make_view(
                reinterpret_cast<std::byte*>(pooled_memory_.data<uint8_t>() + pooled_offset),
                static_cast<std::size_t>(layout_.max_blocks) * layout_.head_dim * sizeof(uint8_t),
                device_);
            auto pooled =
                gpu::Tensor::create<uint8_t>(pooled_view, pooled_shape, 2, pooled_strides);
            assert(pooled.ok());
            pooled_tensor = pooled.value();
        }
    }
    gpu::Tensor pooled_scales_tensor;
    if (pooled_scales_memory_.ndim() != 0u) {
        const std::size_t scale_offset =
            static_cast<std::size_t>(slot) * pooled_scale_slot_elems(layout_) +
            static_cast<std::size_t>(state_index) * layout_.max_blocks;
        std::size_t scale_shape[1] = {layout_.max_blocks};
        std::size_t scale_strides[1] = {1};
        gpu::DeviceAllocationView scale_view = gpu::GpuArena::make_view(
            reinterpret_cast<std::byte*>(pooled_scales_memory_.data<uint16_t>() + scale_offset),
            static_cast<std::size_t>(layout_.max_blocks) * sizeof(uint16_t),
            device_);
        auto scales =
            gpu::Tensor::create<uint16_t>(scale_view, scale_shape, 1, scale_strides);
        assert(scales.ok());
        pooled_scales_tensor = scales.value();
    }

    const std::size_t partial_offset =
        static_cast<std::size_t>(slot) * partial_slot_elems(layout_) +
        static_cast<std::size_t>(state_index) * layout_.compress_ratio * layout_.head_dim;
    std::size_t partial_shape[2] = {layout_.compress_ratio, layout_.head_dim};
    std::size_t partial_strides[2] = {layout_.head_dim, 1};
    gpu::DeviceAllocationView partial_view = gpu::GpuArena::make_view(
        reinterpret_cast<std::byte*>(partial_memory_.data<bf16_t>() + partial_offset),
        static_cast<std::size_t>(layout_.compress_ratio) * layout_.head_dim *
            sizeof(bf16_t),
        device_);
    auto partial =
        gpu::Tensor::create<bf16_t>(partial_view, partial_shape, 2, partial_strides);
    assert(partial.ok());
    (void)partial;

    const std::size_t count_offset = static_cast<std::size_t>(slot) *
                                         count_slot_elems(layout_) +
                                     static_cast<std::size_t>(state_index) * 2u;
    std::size_t count_shape[1] = {1};
    std::size_t count_strides[1] = {1};
    gpu::DeviceAllocationView pool_count_view = gpu::GpuArena::make_view(
        reinterpret_cast<std::byte*>(count_memory_.data<uint32_t>() + count_offset),
        sizeof(uint32_t), device_);
    auto pool_count =
        gpu::Tensor::create<uint32_t>(pool_count_view, count_shape, 1, count_strides);
    assert(pool_count.ok());
    (void)pool_count;
    gpu::DeviceAllocationView partial_count_view = gpu::GpuArena::make_view(
        reinterpret_cast<std::byte*>(count_memory_.data<uint32_t>() + count_offset + 1u),
        sizeof(uint32_t), device_);
    auto partial_count = gpu::Tensor::create<uint32_t>(partial_count_view, count_shape, 1,
                                                       count_strides);
    assert(partial_count.ok());
    (void)partial_count;

    return QsaKeyState{
        .pooled = pooled_tensor,
        .pooled_scales = pooled_scales_tensor,
        .coarse = gpu::Tensor{},
        .partial = partial.value(),
        .pool_count = pool_count.value(),
        .partial_count = partial_count.value(),
    };
}

}  // namespace state
}  // namespace shelf
