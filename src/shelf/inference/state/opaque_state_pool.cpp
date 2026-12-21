#include <shelf/inference/state/opaque_state_pool.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace shelf::state {

namespace {

bool is_power_of_two(std::uint64_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

Status checked_add_u64(
    std::uint64_t a,
    std::uint64_t b,
    std::uint64_t& out,
    const char* file,
    int line) {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return Status::overflow("opaque state pool uint64 addition overflow", file, line);
    }
    out = a + b;
    return Status::make_ok();
}

Status checked_mul_u64(
    std::uint64_t a,
    std::uint64_t b,
    std::uint64_t& out,
    const char* file,
    int line) {
    if (b != 0u && a > std::numeric_limits<std::uint64_t>::max() / b) {
        return Status::overflow("opaque state pool uint64 multiply overflow", file, line);
    }
    out = a * b;
    return Status::make_ok();
}

Status checked_align_up_u64(
    std::uint64_t value,
    std::uint64_t alignment,
    std::uint64_t& out,
    const char* file,
    int line) {
    if (!is_power_of_two(alignment)) {
        return Status::invalid_argument("opaque state alignment must be a power of two", file, line);
    }
    const std::uint64_t mask = alignment - 1u;
    if (value > std::numeric_limits<std::uint64_t>::max() - mask) {
        return Status::overflow("opaque state align_up overflow", file, line);
    }
    out = (value + mask) & ~mask;
    return Status::make_ok();
}

bool same_layout_shape(
    const OpaqueStatePoolLayout& a,
    const OpaqueStatePoolLayout& b) noexcept {
    if (a.channels.size() != b.channels.size()) {
        return false;
    }
    for (std::size_t i = 0u; i < a.channels.size(); ++i) {
        const auto& ca = a.channels[i].spec;
        const auto& cb = b.channels[i].spec;
        if (ca.channel_id != cb.channel_id ||
            ca.bytes_per_slot != cb.bytes_per_slot ||
            ca.alignment != cb.alignment ||
            ca.lifetime != cb.lifetime) {
            return false;
        }
    }
    return true;
}

}

Result<OpaqueStatePoolLayout> OpaqueStatePool::compute_layout(
    std::span<const StateSlotSpec> specs,
    std::uint32_t max_sequences) {
    if (max_sequences == 0u) {
        return Status::invalid_argument(
            "OpaqueStatePool max_sequences must be > 0", __FILE__, __LINE__);
    }

    OpaqueStatePoolLayout layout{};
    layout.max_sequences = max_sequences;
    layout.max_alignment = kDefaultOpaqueStateAlignment;
    layout.channels.reserve(specs.size());

    std::uint64_t cursor = 0u;
    std::uint64_t export_cursor = 0u;

    for (std::size_t i = 0u; i < specs.size(); ++i) {
        const StateSlotSpec& spec = specs[i];
        for (std::size_t j = 0u; j < i; ++j) {
            if (specs[j].channel_id == spec.channel_id) {
                return Status::invalid_argument(
                    "OpaqueStatePool duplicate channel_id", __FILE__, __LINE__);
            }
        }
        const std::uint64_t alignment =
            spec.alignment == 0u ? kDefaultOpaqueStateAlignment : spec.alignment;
        if (!is_power_of_two(alignment)) {
            return Status::invalid_argument(
                "OpaqueStatePool channel alignment must be power of 2", __FILE__, __LINE__);
        }

        layout.max_alignment = std::max(layout.max_alignment, alignment);

        OpaqueChannelLayout ch{};
        ch.spec = spec;
        ch.spec.alignment = static_cast<std::uint32_t>(alignment);

        if (spec.bytes_per_slot != 0u) {
            Status st = checked_align_up_u64(
                spec.bytes_per_slot, alignment, ch.slot_stride_bytes, __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = checked_align_up_u64(cursor, alignment, ch.channel_offset_bytes, __FILE__, __LINE__);
            if (!st.ok()) return st;

            st = checked_mul_u64(
                ch.slot_stride_bytes,
                static_cast<std::uint64_t>(max_sequences),
                ch.channel_total_bytes,
                __FILE__,
                __LINE__);
            if (!st.ok()) return st;

            st = checked_add_u64(
                ch.channel_offset_bytes, ch.channel_total_bytes, cursor, __FILE__, __LINE__);
            if (!st.ok()) return st;

            if (spec.prefix_cache_serializable) {
                st = checked_align_up_u64(
                    export_cursor, alignment, ch.export_offset_bytes, __FILE__, __LINE__);
                if (!st.ok()) return st;
                st = checked_add_u64(
                    ch.export_offset_bytes, spec.bytes_per_slot, export_cursor, __FILE__, __LINE__);
                if (!st.ok()) return st;
            }
        }

        layout.channels.push_back(ch);
    }

    if (cursor != 0u) {
        Status st = checked_align_up_u64(
            cursor, layout.max_alignment, layout.total_bytes, __FILE__, __LINE__);
        if (!st.ok()) return st;
    }
    if (export_cursor != 0u) {
        Status st = checked_align_up_u64(
            export_cursor,
            kDefaultOpaqueStateAlignment,
            layout.prefix_cache_export_bytes,
            __FILE__,
            __LINE__);
        if (!st.ok()) return st;
    }

    if (layout.total_bytes > std::numeric_limits<std::size_t>::max()) {
        return Status::overflow(
            "OpaqueStatePool total_bytes exceeds size_t", __FILE__, __LINE__);
    }

    return layout;
}

Result<OpaqueStatePool> OpaqueStatePool::create(
    gpu::GpuArena& arena,
    std::span<const StateSlotSpec> specs,
    std::uint32_t max_sequences) {
    auto layout_res = compute_layout(specs, max_sequences);
    if (!layout_res.ok()) {
        return layout_res.status();
    }

    OpaqueStatePool pool;
    pool.layout_ = layout_res.release();
    pool.device_ = arena.device();
    pool.max_sequences_ = max_sequences;
    pool.used_slots_ = 0u;
    pool.shutdown_ = false;
    pool.allocated_.assign(max_sequences, 0u);
    pool.fast_channel_lut_.fill(kInvalidChannelIndex);

    for (std::size_t i = 0u; i < pool.layout_.channels.size(); ++i) {
        const std::uint32_t cid = pool.layout_.channels[i].spec.channel_id;
        if (cid < kFastChannelLutSize) {
            pool.fast_channel_lut_[cid] = static_cast<std::uint32_t>(i);
        }
    }

    if (pool.layout_.total_bytes != 0u) {
        auto alloc_res = arena.allocate_aligned(
            static_cast<std::size_t>(pool.layout_.total_bytes),
            static_cast<std::size_t>(pool.layout_.max_alignment));
        if (!alloc_res.ok()) {
            return alloc_res.status();
        }
        const auto view = alloc_res.value();
        pool.base_ptr_ = static_cast<std::byte*>(view.data());
        pool.backing_bytes_ = view.bytes();
    }

    return pool;
}

OpaqueStatePool::OpaqueStatePool(OpaqueStatePool&& other) noexcept
    : base_ptr_(std::exchange(other.base_ptr_, nullptr)),
      backing_bytes_(std::exchange(other.backing_bytes_, 0u)),
      device_(std::exchange(other.device_, -1)),
      max_sequences_(std::exchange(other.max_sequences_, 0u)),
      used_slots_(std::exchange(other.used_slots_, 0u)),
      shutdown_(std::exchange(other.shutdown_, true)),
      layout_(std::move(other.layout_)),
      allocated_(std::move(other.allocated_)),
      fast_channel_lut_(other.fast_channel_lut_) {
    other.fast_channel_lut_.fill(kInvalidChannelIndex);
    other.layout_ = OpaqueStatePoolLayout{};
}

OpaqueStatePool& OpaqueStatePool::operator=(OpaqueStatePool&& other) noexcept {
    if (this != &other) {
        (void)shutdown();
        base_ptr_ = std::exchange(other.base_ptr_, nullptr);
        backing_bytes_ = std::exchange(other.backing_bytes_, 0u);
        device_ = std::exchange(other.device_, -1);
        max_sequences_ = std::exchange(other.max_sequences_, 0u);
        used_slots_ = std::exchange(other.used_slots_, 0u);
        shutdown_ = std::exchange(other.shutdown_, true);
        layout_ = std::move(other.layout_);
        allocated_ = std::move(other.allocated_);
        fast_channel_lut_ = other.fast_channel_lut_;
        other.fast_channel_lut_.fill(kInvalidChannelIndex);
        other.layout_ = OpaqueStatePoolLayout{};
    }
    return *this;
}

std::uint32_t OpaqueStatePool::channel_index(std::uint32_t channel_id) const noexcept {
    if (channel_id < kFastChannelLutSize) {
        return fast_channel_lut_[channel_id];
    }
    for (std::size_t i = 0u; i < layout_.channels.size(); ++i) {
        if (layout_.channels[i].spec.channel_id == channel_id) {
            return static_cast<std::uint32_t>(i);
        }
    }
    return kInvalidChannelIndex;
}

const OpaqueChannelLayout* OpaqueStatePool::find_channel(
    std::uint32_t channel_id) const noexcept {
    const std::uint32_t idx = channel_index(channel_id);
    if (idx == kInvalidChannelIndex || idx >= layout_.channels.size()) {
        return nullptr;
    }
    return &layout_.channels[idx];
}

std::byte* OpaqueStatePool::slot_ptr_unchecked(
    const OpaqueChannelLayout& channel,
    SequenceSlotId seq_id) const noexcept {
    if (base_ptr_ == nullptr || channel.spec.bytes_per_slot == 0u) {
        return nullptr;
    }
    const std::uint64_t byte_offset =
        channel.channel_offset_bytes +
        static_cast<std::uint64_t>(seq_id) * channel.slot_stride_bytes;
    return base_ptr_ + byte_offset;
}

Status OpaqueStatePool::allocate(SequenceSlotId seq_id) {
    if (shutdown_) {
        return Status::invalid_state("OpaqueStatePool is shutdown", __FILE__, __LINE__);
    }
    if (seq_id >= max_sequences_) {
        return Status::out_of_range("OpaqueStatePool seq_id out of range", __FILE__, __LINE__);
    }
    if (allocated_[seq_id] != 0u) {
        return Status::invalid_state("OpaqueStatePool slot already allocated", __FILE__, __LINE__);
    }
    allocated_[seq_id] = 1u;
    ++used_slots_;
    return Status::make_ok();
}

Status OpaqueStatePool::release(SequenceSlotId seq_id) {
    if (shutdown_) {
        return Status::invalid_state("OpaqueStatePool is shutdown", __FILE__, __LINE__);
    }
    if (seq_id >= max_sequences_) {
        return Status::out_of_range("OpaqueStatePool seq_id out of range", __FILE__, __LINE__);
    }
    if (allocated_[seq_id] == 0u) {
        return Status::invalid_state("OpaqueStatePool slot not allocated", __FILE__, __LINE__);
    }
    allocated_[seq_id] = 0u;
    --used_slots_;
    return Status::make_ok();
}

bool OpaqueStatePool::is_allocated(SequenceSlotId seq_id) const noexcept {
    if (shutdown_ || seq_id >= max_sequences_) {
        return false;
    }
    return allocated_[seq_id] != 0u;
}

OpaqueSlotHandle OpaqueStatePool::slot_handle(
    std::uint32_t channel_id,
    SequenceSlotId seq_id) const noexcept {
    if (shutdown_ || seq_id >= max_sequences_ || allocated_[seq_id] == 0u) {
        return OpaqueSlotHandle{};
    }
    const OpaqueChannelLayout* ch = find_channel(channel_id);
    if (ch == nullptr || ch->spec.bytes_per_slot == 0u) {
        return OpaqueSlotHandle{};
    }
    return OpaqueSlotHandle{
        .device_ptr = slot_ptr_unchecked(*ch, seq_id),
        .bytes = ch->spec.bytes_per_slot,
        .channel_id = channel_id,
        .seq_id = seq_id,
    };
}

Status OpaqueStatePool::reset_channel_slot(
    std::uint32_t channel_id,
    SequenceSlotId seq_id,
    hipStream_t stream) {
    if (shutdown_) {
        return Status::invalid_state("OpaqueStatePool is shutdown", __FILE__, __LINE__);
    }
    if (seq_id >= max_sequences_) {
        return Status::out_of_range("OpaqueStatePool seq_id out of range", __FILE__, __LINE__);
    }
    const OpaqueChannelLayout* ch = find_channel(channel_id);
    if (ch == nullptr) {
        return Status::invalid_argument("OpaqueStatePool unknown channel_id", __FILE__, __LINE__);
    }
    if (ch->spec.bytes_per_slot == 0u) {
        return Status::make_ok();
    }
    std::byte* ptr = slot_ptr_unchecked(*ch, seq_id);
    const hipError_t err = hipMemsetAsync(
        ptr, 0, static_cast<std::size_t>(ch->spec.bytes_per_slot), stream);
    if (err != hipSuccess) {
        return Status::hip_error(
            "OpaqueStatePool::reset_channel_slot", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status OpaqueStatePool::reset_slot(SequenceSlotId seq_id, hipStream_t stream) {
    if (shutdown_) {
        return Status::invalid_state("OpaqueStatePool is shutdown", __FILE__, __LINE__);
    }
    if (seq_id >= max_sequences_) {
        return Status::out_of_range("OpaqueStatePool seq_id out of range", __FILE__, __LINE__);
    }
    for (const auto& ch : layout_.channels) {
        if (ch.spec.bytes_per_slot == 0u) {
            continue;
        }
        std::byte* ptr = slot_ptr_unchecked(ch, seq_id);
        const hipError_t err = hipMemsetAsync(
            ptr, 0, static_cast<std::size_t>(ch.spec.bytes_per_slot), stream);
        if (err != hipSuccess) {
            return Status::hip_error(
                "OpaqueStatePool::reset_slot", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status OpaqueStatePool::copy_slot(
    SequenceSlotId dst_seq_id,
    SequenceSlotId src_seq_id,
    hipStream_t stream) {
    return copy_slot_from(dst_seq_id, *this, src_seq_id, stream);
}

Status OpaqueStatePool::copy_slot_from(
    SequenceSlotId dst_seq_id,
    const OpaqueStatePool& src,
    SequenceSlotId src_seq_id,
    hipStream_t stream) {
    if (shutdown_ || src.shutdown_) {
        return Status::invalid_state("OpaqueStatePool is shutdown", __FILE__, __LINE__);
    }
    if (dst_seq_id >= max_sequences_ || src_seq_id >= src.max_sequences_) {
        return Status::out_of_range("OpaqueStatePool copy slot out of range", __FILE__, __LINE__);
    }
    if (!same_layout_shape(layout_, src.layout_)) {
        return Status::invalid_argument(
            "OpaqueStatePool copy_slot_from layout mismatch", __FILE__, __LINE__);
    }
    if (this == &src && dst_seq_id == src_seq_id) {
        return Status::make_ok();
    }
    for (std::size_t i = 0u; i < layout_.channels.size(); ++i) {
        const auto& dst_ch = layout_.channels[i];
        const auto& src_ch = src.layout_.channels[i];
        if (dst_ch.spec.bytes_per_slot == 0u) {
            continue;
        }
        std::byte* dst_ptr = slot_ptr_unchecked(dst_ch, dst_seq_id);
        const std::byte* src_ptr = src.slot_ptr_unchecked(src_ch, src_seq_id);
        const hipError_t err = hipMemcpyAsync(
            dst_ptr,
            src_ptr,
            static_cast<std::size_t>(dst_ch.spec.bytes_per_slot),
            hipMemcpyDeviceToDevice,
            stream);
        if (err != hipSuccess) {
            return Status::hip_error(
                "OpaqueStatePool::copy_slot_from", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status OpaqueStatePool::copy_slot_range(
    std::uint32_t channel_id,
    SequenceSlotId dst_seq_id,
    std::uint64_t dst_offset_bytes,
    SequenceSlotId src_seq_id,
    std::uint64_t src_offset_bytes,
    std::uint64_t bytes,
    hipStream_t stream) {
    if (shutdown_) {
        return Status::invalid_state("OpaqueStatePool is shutdown", __FILE__, __LINE__);
    }
    if (dst_seq_id >= max_sequences_ || src_seq_id >= max_sequences_) {
        return Status::out_of_range("OpaqueStatePool copy_slot_range seq_id out of range", __FILE__, __LINE__);
    }
    const OpaqueChannelLayout* ch = find_channel(channel_id);
    if (ch == nullptr) {
        return Status::invalid_argument("OpaqueStatePool unknown channel_id", __FILE__, __LINE__);
    }
    std::uint64_t dst_end = 0u;
    std::uint64_t src_end = 0u;
    Status st = checked_add_u64(dst_offset_bytes, bytes, dst_end, __FILE__, __LINE__);
    if (!st.ok()) return st;
    st = checked_add_u64(src_offset_bytes, bytes, src_end, __FILE__, __LINE__);
    if (!st.ok()) return st;
    if (dst_end > ch->spec.bytes_per_slot || src_end > ch->spec.bytes_per_slot) {
        return Status::out_of_range(
            "OpaqueStatePool copy_slot_range exceeds slot bytes", __FILE__, __LINE__);
    }
    if (bytes == 0u) {
        return Status::make_ok();
    }
    std::byte* dst_ptr = slot_ptr_unchecked(*ch, dst_seq_id) + dst_offset_bytes;
    const std::byte* src_ptr = slot_ptr_unchecked(*ch, src_seq_id) + src_offset_bytes;
    const hipError_t err = hipMemcpyAsync(
        dst_ptr,
        src_ptr,
        static_cast<std::size_t>(bytes),
        hipMemcpyDeviceToDevice,
        stream);
    if (err != hipSuccess) {
        return Status::hip_error(
            "OpaqueStatePool::copy_slot_range", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status OpaqueStatePool::export_slot_to_host(
    SequenceSlotId seq_id,
    void* host_buf,
    std::size_t host_buf_bytes,
    hipStream_t stream) const {
    if (shutdown_) {
        return Status::invalid_state("OpaqueStatePool is shutdown", __FILE__, __LINE__);
    }
    if (seq_id >= max_sequences_) {
        return Status::out_of_range("OpaqueStatePool seq_id out of range", __FILE__, __LINE__);
    }
    if (layout_.prefix_cache_export_bytes == 0u) {
        return Status::make_ok();
    }
    if (host_buf == nullptr) {
        return Status::invalid_argument("OpaqueStatePool host_buf is null", __FILE__, __LINE__);
    }
    if (host_buf_bytes < layout_.prefix_cache_export_bytes) {
        return Status::invalid_argument(
            "OpaqueStatePool host_buf_bytes smaller than prefix_cache_export_bytes",
            __FILE__,
            __LINE__);
    }
    auto* dst_base = static_cast<std::byte*>(host_buf);
    for (const auto& ch : layout_.channels) {
        if (!ch.spec.prefix_cache_serializable || ch.spec.bytes_per_slot == 0u) {
            continue;
        }
        const std::byte* src_ptr = slot_ptr_unchecked(ch, seq_id);
        std::byte* dst_ptr = dst_base + ch.export_offset_bytes;
        const hipError_t err = hipMemcpyAsync(
            dst_ptr,
            src_ptr,
            static_cast<std::size_t>(ch.spec.bytes_per_slot),
            hipMemcpyDeviceToHost,
            stream);
        if (err != hipSuccess) {
            return Status::hip_error(
                "OpaqueStatePool::export_slot_to_host", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status OpaqueStatePool::import_slot_from_host(
    SequenceSlotId seq_id,
    const void* host_buf,
    std::size_t host_buf_bytes,
    hipStream_t stream) {
    if (shutdown_) {
        return Status::invalid_state("OpaqueStatePool is shutdown", __FILE__, __LINE__);
    }
    if (seq_id >= max_sequences_) {
        return Status::out_of_range("OpaqueStatePool seq_id out of range", __FILE__, __LINE__);
    }
    if (layout_.prefix_cache_export_bytes == 0u) {
        return Status::make_ok();
    }
    if (host_buf == nullptr) {
        return Status::invalid_argument("OpaqueStatePool host_buf is null", __FILE__, __LINE__);
    }
    if (host_buf_bytes < layout_.prefix_cache_export_bytes) {
        return Status::invalid_argument(
            "OpaqueStatePool host_buf_bytes smaller than prefix_cache_export_bytes",
            __FILE__,
            __LINE__);
    }
    const auto* src_base = static_cast<const std::byte*>(host_buf);
    for (const auto& ch : layout_.channels) {
        if (!ch.spec.prefix_cache_serializable || ch.spec.bytes_per_slot == 0u) {
            continue;
        }
        std::byte* dst_ptr = slot_ptr_unchecked(ch, seq_id);
        const std::byte* src_ptr = src_base + ch.export_offset_bytes;
        const hipError_t err = hipMemcpyAsync(
            dst_ptr,
            src_ptr,
            static_cast<std::size_t>(ch.spec.bytes_per_slot),
            hipMemcpyHostToDevice,
            stream);
        if (err != hipSuccess) {
            return Status::hip_error(
                "OpaqueStatePool::import_slot_from_host",
                hipGetErrorString(err),
                __FILE__,
                __LINE__);
        }
    }
    return Status::make_ok();
}

Status OpaqueStatePool::shutdown() noexcept {
    base_ptr_ = nullptr;
    backing_bytes_ = 0u;
    device_ = -1;
    max_sequences_ = 0u;
    used_slots_ = 0u;
    shutdown_ = true;
    allocated_.clear();
    layout_ = OpaqueStatePoolLayout{};
    fast_channel_lut_.fill(kInvalidChannelIndex);
    return Status::make_ok();
}

}
