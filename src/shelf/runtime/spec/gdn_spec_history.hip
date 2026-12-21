#include <shelf/runtime/spec/gdn_spec_history.h>
#include <shelf/kernels/optimized/gdn/recurrence.h>

#include <algorithm>
#include <vector>

namespace shelf::runtime {

std::size_t gdn_compact_log_bytes(const GdnStatePoolDeviceView& pool, uint32_t rows) noexcept {
    return static_cast<std::size_t>(pool.num_gdn_states) * rows * pool.num_v_heads *
        (pool.head_v + pool.head_k + 1u) * sizeof(float);
}

Result<GdnCompactLogDeviceView> create_gdn_compact_log(
    gpu::GpuArena& arena, const GdnStatePoolDeviceView& pool, uint32_t rows) {
    auto allocation = arena.allocate_aligned(gdn_compact_log_bytes(pool, rows), 256u);
    if (!allocation.ok()) return allocation.status();
    GdnCompactLogDeviceView log{};
    log.a_layer_stride = static_cast<uint64_t>(rows) * pool.num_v_heads;
    log.delta_layer_stride = log.a_layer_stride * pool.head_v;
    log.k_layer_stride = log.a_layer_stride * pool.head_k;
    log.delta = static_cast<float*>(allocation.release().data());
    log.k = log.delta + pool.num_gdn_states * log.delta_layer_stride;
    log.a = log.k + pool.num_gdn_states * log.k_layer_stride;
    log.defer_state_store = 1u;
    return log;
}

Result<GdnSpecHistory> create_gdn_spec_history(
    gpu::GpuArena& arena,
    const GdnStatePool& pool,
    uint32_t rows,
    bool with_recurrent) {
    if (rows == 0u) {
        return Status::invalid_argument("create_gdn_spec_history: rows is zero", __FILE__,
                                        __LINE__);
    }
    const GdnStatePoolDeviceView view = pool.device_view();
    if (pool.max_sequences() > 0u && view.num_gdn_states == 0u) {
        GdnSpecHistory empty;
        empty.rows = rows;
        empty.initialized = true;
        return empty;
    }
    if (view.conv_slot_stride == 0u || view.recurrent_slot_stride == 0u) {
        return Status::invalid_state("create_gdn_spec_history: pool geometry is zero", __FILE__,
                                     __LINE__);
    }

    GdnSpecHistory history;
    history.rows = rows;
    history.conv_state_bytes = static_cast<std::size_t>(view.conv_slot_stride) * sizeof(bf16_t);
    history.recurrent_state_bytes =
        with_recurrent ? static_cast<std::size_t>(view.recurrent_slot_stride) * sizeof(::shelf::state::GdnStateScalar)
                       : 0u;

    {
        const std::size_t count = static_cast<std::size_t>(rows) * view.conv_slot_stride;
        auto conv_view = arena.allocate_aligned(count * sizeof(bf16_t), 256u);
        if (!conv_view.ok()) return conv_view.status();
        auto backing = conv_view.release();
        auto tensor = gpu::Tensor::create<bf16_t>(
            backing, {rows, view.conv_slot_stride}, {view.conv_slot_stride, 1u});
        if (!tensor.ok()) return tensor.status();
        history.conv = tensor.release();
        if (hipMemset(history.conv.data<bf16_t>(), 0,
                      count * sizeof(bf16_t)) != hipSuccess)
            return Status::hip_error("gdn conv history zero", "hipMemset",
                                     __FILE__, __LINE__);
    }
    if (with_recurrent) {
        const std::size_t count = static_cast<std::size_t>(rows) * view.recurrent_slot_stride;
        auto rec_view = arena.allocate_aligned(count * sizeof(::shelf::state::GdnStateScalar), 256u);
        if (!rec_view.ok()) return rec_view.status();
        auto backing = rec_view.release();
        auto tensor = gpu::Tensor::create<::shelf::state::GdnStateScalar>(
            backing, {rows, view.recurrent_slot_stride},
            {view.recurrent_slot_stride, 1u});
        if (!tensor.ok()) return tensor.status();
        history.recurrent = tensor.release();
        if (hipMemset(history.recurrent.data<::shelf::state::GdnStateScalar>(), 0,
                      count * sizeof(::shelf::state::GdnStateScalar)) != hipSuccess)
            return Status::hip_error("gdn recurrent history zero", "hipMemset",
                                     __FILE__, __LINE__);
    }

    history.initialized = true;
    return history;
}

GdnSpecHistoryDeviceView gdn_spec_history_view(
    const GdnSpecHistory& history,
    uint32_t capture_rows) noexcept {
    GdnSpecHistoryDeviceView view;
    if (!history.initialized || capture_rows == 0u || capture_rows > history.rows ||
        history.conv_state_bytes == 0u) {
        return view;
    }
    view.conv_history = history.conv.data<bf16_t>();
    // Conv-only histories have no recurrent tensor. Avoid taking data() on an
    // empty tensor and make the absence explicit to the recurrence selector.
    if (history.recurrent_state_bytes != 0u) {
        view.recurrent_history = history.recurrent.data<::shelf::state::GdnStateScalar>();
    }
    view.capture_rows = capture_rows;
    view.conv_row_stride = static_cast<uint64_t>(history.conv.dim(1));
    view.recurrent_row_stride =
        history.recurrent_state_bytes != 0u
            ? static_cast<uint64_t>(history.recurrent.dim(1))
            : 0u;
    return view;
}

Status shutdown_gdn_spec_history(GdnSpecHistory& history) noexcept {
    history.conv = gpu::Tensor{};
    history.recurrent = gpu::Tensor{};
    history.rows = 0u;
    history.conv_state_bytes = 0u;
    history.recurrent_state_bytes = 0u;
    history.initialized = false;
    return Status::make_ok();
}

Status restore_gdn_spec_history(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    const GdnSpecHistory& history,
    uint32_t history_row,
    hipStream_t stream) {
    if (!history.initialized) {
        return Status::invalid_state("restore_gdn_spec_history: not initialized", __FILE__,
                                     __LINE__);
    }
    if (history_row >= history.rows) {
        return Status::out_of_range("restore_gdn_spec_history: history row out of range",
                                    __FILE__, __LINE__);
    }
    if (slot >= pool.max_sequences()) {
        return Status::out_of_range("restore_gdn_spec_history: slot out of range", __FILE__,
                                    __LINE__);
    }
    if (pool.num_gdn_states() == 0u) return Status::make_ok();
    const GdnStatePoolDeviceView view = pool.device_view();
    bf16_t* conv_dst = view.conv_base + static_cast<std::size_t>(slot) * view.conv_slot_stride;
    ::shelf::state::GdnStateScalar* rec_dst =
        view.recurrent_base + static_cast<std::size_t>(slot) * view.recurrent_slot_stride;
    const bf16_t* conv_src =
        history.conv.data<bf16_t>() +
        static_cast<std::size_t>(history_row) * history.conv.dim(1);

    hipError_t err = hipMemcpyAsync(conv_dst, conv_src, history.conv_state_bytes,
                                    hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("restore_gdn_spec_history conv copy", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    if (history.recurrent_state_bytes == 0u) return Status::make_ok();
    const ::shelf::state::GdnStateScalar* rec_src =
        history.recurrent.data<::shelf::state::GdnStateScalar>() +
        static_cast<std::size_t>(history_row) * history.recurrent.dim(1);
    err = hipMemcpyAsync(rec_dst, rec_src, history.recurrent_state_bytes,
                         hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("restore_gdn_spec_history recurrent copy",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status restore_gdn_spec_conv(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    const GdnSpecHistory& history,
    uint32_t history_row,
    hipStream_t stream) {
    if (!history.initialized) {
        return Status::invalid_state("restore_gdn_spec_conv: not initialized", __FILE__,
                                     __LINE__);
    }
    if (history_row >= history.rows) {
        return Status::out_of_range("restore_gdn_spec_conv: history row out of range", __FILE__,
                                    __LINE__);
    }
    if (slot >= pool.max_sequences()) {
        return Status::out_of_range("restore_gdn_spec_conv: slot out of range", __FILE__,
                                    __LINE__);
    }
    if (pool.num_gdn_states() == 0u) return Status::make_ok();
    const GdnStatePoolDeviceView view = pool.device_view();
    bf16_t* conv_dst = view.conv_base + static_cast<std::size_t>(slot) * view.conv_slot_stride;
    const bf16_t* conv_src =
        history.conv.data<bf16_t>() +
        static_cast<std::size_t>(history_row) * history.conv.dim(1);
    const hipError_t err = hipMemcpyAsync(conv_dst, conv_src, history.conv_state_bytes,
                                          hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("restore_gdn_spec_conv copy", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

namespace {

constexpr uint32_t kGdnConvRestoreBatchMax = 64u;

struct GdnConvRestoreBatchArgs {
    bf16_t* conv_base = nullptr;
    const bf16_t* history_base = nullptr;
    uint64_t conv_slot_stride = 0u;
    uint64_t history_row_stride = 0u;
    uint32_t count = 0u;
    uint32_t slots[kGdnConvRestoreBatchMax]{};
    uint32_t rows[kGdnConvRestoreBatchMax]{};
};

__global__ __launch_bounds__(256)
void shelf_gdn_restore_conv_batch_kernel(GdnConvRestoreBatchArgs a) {
    const uint32_t idx = blockIdx.y;
    if (idx >= a.count) return;
    const uint64_t n = a.conv_slot_stride;
    bf16_t* dst = a.conv_base + static_cast<uint64_t>(a.slots[idx]) * a.conv_slot_stride;
    const bf16_t* src = a.history_base + static_cast<uint64_t>(a.rows[idx]) * a.history_row_stride;
    const bool aligned16 =
        (n & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(src) & 15u) == 0u;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    if (aligned16) {
        const uint64_t n8 = n >> 3u;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (uint64_t i = tid; i < n8; i += stride) {
            dst4[i] = src4[i];
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            dst[i] = src[i];
        }
    }
}

}

Status restore_gdn_spec_conv_batch(
    const GdnStatePool& pool,
    const GdnSpecHistory& history,
    const GdnConvRestoreEntry* entries,
    uint32_t count,
    hipStream_t stream) {
    if (count == 0u) return Status::make_ok();
    if (entries == nullptr) {
        return Status::invalid_argument("restore_gdn_spec_conv_batch: entries is null",
                                        __FILE__, __LINE__);
    }
    if (!history.initialized) {
        return Status::invalid_state("restore_gdn_spec_conv_batch: not initialized",
                                     __FILE__, __LINE__);
    }
    if (pool.max_sequences() > 0u && pool.num_gdn_states() == 0u) return Status::make_ok();
    const GdnStatePoolDeviceView view = pool.device_view();
    if (view.conv_base == nullptr || view.conv_slot_stride == 0u) {
        return Status::invalid_state("restore_gdn_spec_conv_batch: pool not initialized",
                                     __FILE__, __LINE__);
    }
    if (count > pool.max_sequences() || history.conv.ndim() != 2 ||
        history.conv.dim(1) != view.conv_slot_stride || history.conv.dim(0) < history.rows) {
        return Status::invalid_argument("incompatible GDN conv history", __FILE__, __LINE__);
    }
    for (uint32_t i = 0u; i < count; ++i) {
        for (uint32_t j = 0u; j < i; ++j) {
            if (entries[j].slot == entries[i].slot)
                return Status::invalid_argument("duplicate GDN conv slot", __FILE__, __LINE__);
        }
        if (entries[i].history_row >= history.rows) {
            return Status::out_of_range("restore_gdn_spec_conv_batch: history row out of range",
                                        __FILE__, __LINE__);
        }
        if (entries[i].slot >= pool.max_sequences()) {
            return Status::out_of_range("restore_gdn_spec_conv_batch: slot out of range",
                                        __FILE__, __LINE__);
        }
    }
    const uint64_t work = (view.conv_slot_stride & 7u) == 0u
        ? (view.conv_slot_stride >> 3u)
        : view.conv_slot_stride;
    uint32_t grid_x = static_cast<uint32_t>((work + 255u) / 256u);
    if (grid_x == 0u) grid_x = 1u;
    if (grid_x > 256u) grid_x = 256u;
    for (size_t off = 0u; off < count; off += kGdnConvRestoreBatchMax) {
        const uint32_t n = (count - off < kGdnConvRestoreBatchMax)
            ? (count - off)
            : kGdnConvRestoreBatchMax;
        GdnConvRestoreBatchArgs args{};
        args.conv_base = view.conv_base;
        args.history_base = history.conv.data<bf16_t>();
        args.conv_slot_stride = view.conv_slot_stride;
        args.history_row_stride = static_cast<uint64_t>(history.conv.dim(1));
        args.count = n;
        for (uint32_t i = 0u; i < n; ++i) {
            args.slots[i] = entries[off + i].slot;
            args.rows[i] = entries[off + i].history_row;
        }
        shelf_gdn_restore_conv_batch_kernel<<<dim3(grid_x, n), 256u, 0, stream>>>(args);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return Status::hip_error("restore_gdn_spec_conv_batch launch",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status commit_gdn_compact_log(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    const GdnCompactLogDeviceView& log,
    const ::shelf::runtime::DeviceRequestDescriptor* requests,
    uint32_t rows,
    uint32_t key_heads,
    hipStream_t stream,
    const int32_t* row_indices,
    uint32_t log_row_capacity,
    bool exact_replay) {
    if (pool.max_sequences() > 0u && pool.num_gdn_states() == 0u) {
        if (slot >= pool.max_sequences()) {
            return Status::out_of_range("commit_gdn_compact_log: slot out of range", __FILE__,
                                        __LINE__);
        }
        return Status::make_ok();
    }
    if (log.delta == nullptr || log.k == nullptr || log.a == nullptr) {
        return Status::invalid_argument("commit_gdn_compact_log: log is null", __FILE__,
                                        __LINE__);
    }
    if (rows == 0u || requests == nullptr) {
        return Status::invalid_argument("commit_gdn_compact_log: args are null", __FILE__,
                                        __LINE__);
    }
    if (row_indices != nullptr && log_row_capacity == 0u) {
        return Status::invalid_argument("commit_gdn_compact_log: row capacity is zero",
                                        __FILE__, __LINE__);
    }
    if (slot >= pool.max_sequences()) {
        return Status::out_of_range("commit_gdn_compact_log: slot out of range", __FILE__,
                                    __LINE__);
    }
    const GdnStatePoolDeviceView view = pool.device_view();
    if (view.recurrent_base == nullptr || view.num_gdn_states == 0u) {
        return Status::invalid_state("commit_gdn_compact_log: pool not initialized", __FILE__,
                                     __LINE__);
    }
    ::shelf::kernel::GdnRecurrenceArgs a{};
    a.recurrent_state = view.recurrent_base;
    a.requests = requests;
    a.num_requests = 1u;
    a.actual_rows = rows;
    a.max_sequences = view.max_sequences;
    a.num_gdn_states = view.num_gdn_states;
    a.key_heads = key_heads;
    a.num_v_heads = view.num_v_heads;
    a.head_k = view.head_k;
    a.head_v = view.head_v;
    a.recurrent_slot_stride = view.recurrent_slot_stride;
    a.recurrent_layer_stride = view.recurrent_layer_stride;
    a.compact_delta = log.delta;
    a.compact_k = log.k;
    a.compact_a = log.a;
    a.compact_delta_layer_stride = log.delta_layer_stride;
    a.compact_k_layer_stride = log.k_layer_stride;
    a.compact_a_layer_stride = log.a_layer_stride;
    a.compact_rows = rows;
    a.compact_row_indices = row_indices;
    a.compact_row_capacity = log_row_capacity;
    a.compact_exact_replay = exact_replay ? 1u : 0u;
    const hipError_t err = ::shelf::kernel::launch_gdn_recurrence_f32_wmma_commit(a, stream);
    if (err != hipSuccess) {
        return Status::hip_error("commit_gdn_compact_log launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status commit_gdn_compact_log_batch(
    const GdnStatePool& pool,
    const GdnCompactLogDeviceView& log,
    const kernel::GdnCommitBatch& batch,
    uint32_t key_heads,
    hipStream_t stream,
    bool exact_replay) {
    if (batch.count == 0u) return Status::make_ok();
    if (pool.max_sequences() > 0u && pool.num_gdn_states() == 0u) return Status::make_ok();
    if (batch.anchor_write && !exact_replay)
        return Status::invalid_argument("GDN anchor commit requires exact replay", __FILE__, __LINE__);
    if (log.delta == nullptr || log.k == nullptr || log.a == nullptr) {
        return Status::invalid_argument("commit_gdn_compact_log_batch: log is null", __FILE__,
                                        __LINE__);
    }
    if (batch.count > batch.capacity || batch.count > pool.max_sequences()) {
        return Status::invalid_argument("commit_gdn_compact_log_batch: too many requests", __FILE__,
                                        __LINE__);
    }
    const GdnStatePoolDeviceView view = pool.device_view();
    if (view.recurrent_base == nullptr || view.num_gdn_states == 0u) {
        return Status::invalid_state("commit_gdn_compact_log_batch: pool not initialized",
                                     __FILE__, __LINE__);
    }
    ::shelf::kernel::GdnRecurrenceArgs a{};
    a.recurrent_state = view.recurrent_base;
    uint32_t max_rows = 0;
    const uint64_t capacity = std::min({log.delta_layer_stride / view.num_v_heads / view.head_v,
                                        log.k_layer_stride / view.num_v_heads / view.head_k,
                                        log.a_layer_stride / view.num_v_heads});
    for (uint32_t i = 0; i < batch.count; ++i) {
        const auto& entry = batch.entries[i];
        if (batch.anchor_write && entry.row_count == 0u)
            return Status::invalid_argument("GDN anchor commit requires a nonempty prefix", __FILE__, __LINE__);
        if (entry.slot >= view.max_sequences ||
            uint64_t(entry.row_begin) + entry.row_count > capacity) {
            return Status::out_of_range("GDN commit slot or rows out of range", __FILE__, __LINE__);
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (batch.entries[j].slot == entry.slot)
                return Status::invalid_argument("duplicate GDN commit slot", __FILE__, __LINE__);
        }
        max_rows = std::max(max_rows, entry.row_count);
    }
    if (max_rows == 0) return Status::make_ok();
    a.num_requests = batch.count;
    a.actual_rows = max_rows;
    a.max_sequences = view.max_sequences;
    a.num_gdn_states = view.num_gdn_states;
    a.key_heads = key_heads;
    a.num_v_heads = view.num_v_heads;
    a.head_k = view.head_k;
    a.head_v = view.head_v;
    a.recurrent_slot_stride = view.recurrent_slot_stride;
    a.recurrent_layer_stride = view.recurrent_layer_stride;
    a.compact_delta = log.delta;
    a.compact_k = log.k;
    a.compact_a = log.a;
    a.compact_delta_layer_stride = log.delta_layer_stride;
    a.compact_k_layer_stride = log.k_layer_stride;
    a.compact_a_layer_stride = log.a_layer_stride;
    a.compact_rows = max_rows;
    a.compact_exact_replay = exact_replay ? 1u : 0u;
    const hipError_t err = ::shelf::kernel::launch_gdn_recurrence_f32_wmma_commit(a, stream, batch);
    if (err != hipSuccess) {
        return Status::hip_error("commit_gdn_compact_log_batch launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

namespace {

constexpr uint32_t kDeviceCopyBatchMax = 32u;

struct DeviceCopyBatchArgs {
    uint32_t count = 0u;
    void* dst[kDeviceCopyBatchMax]{};
    const void* src[kDeviceCopyBatchMax]{};
    size_t bytes[kDeviceCopyBatchMax]{};
};

__global__ __launch_bounds__(256)
void shelf_copy_device_ranges_batch_kernel(DeviceCopyBatchArgs a) {
    const uint32_t idx = blockIdx.y;
    if (idx >= a.count) return;
    const size_t n = a.bytes[idx];
    if (n == 0u) return;
    uint8_t* dst = static_cast<uint8_t*>(a.dst[idx]);
    const uint8_t* src = static_cast<const uint8_t*>(a.src[idx]);
    const bool aligned16 =
        (n & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(src) & 15u) == 0u;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (aligned16) {
        const size_t n16 = n >> 4u;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n16; i += stride) {
            dst4[i] = src4[i];
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = src[i];
        }
    }
}

}

Status copy_device_ranges_batch(
    const DeviceCopyRange* ranges,
    uint32_t count,
    hipStream_t stream) {
    if (count == 0u) return Status::make_ok();
    if (ranges == nullptr) {
        return Status::invalid_argument("copy_device_ranges_batch: ranges is null",
                                        __FILE__, __LINE__);
    }
    auto overlaps = [](const void* p, size_t n, const void* q, size_t m) {
        const auto x = reinterpret_cast<uintptr_t>(p);
        const auto y = reinterpret_cast<uintptr_t>(q);
        return n && m && (x < y ? y - x < n : x - y < m);
    };
    for (uint32_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        if (!r.bytes) continue;
        if (!r.dst || !r.src || overlaps(r.dst, r.bytes, r.src, r.bytes))
            return Status::invalid_argument("invalid device copy range", __FILE__, __LINE__);
        for (uint32_t j = 0; j < i; ++j) {
            const auto& prev = ranges[j];
            if (overlaps(r.dst, r.bytes, prev.dst, prev.bytes) ||
                overlaps(r.dst, r.bytes, prev.src, prev.bytes) ||
                overlaps(r.src, r.bytes, prev.dst, prev.bytes))
                return Status::invalid_argument("overlapping device copy ranges", __FILE__, __LINE__);
        }
    }
    if (count == 1u) {
        if (!ranges[0].bytes) return Status::make_ok();
        const hipError_t err = hipMemcpyAsync(
            ranges[0].dst, ranges[0].src, ranges[0].bytes, hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("copy_device_ranges_batch memcpy", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    for (size_t off = 0u; off < count; off += kDeviceCopyBatchMax) {
        const uint32_t n = (count - off < kDeviceCopyBatchMax)
            ? (count - off)
            : kDeviceCopyBatchMax;
        DeviceCopyBatchArgs args{};
        args.count = n;
        size_t max_bytes = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            const DeviceCopyRange& r = ranges[off + i];
            args.dst[i] = r.dst;
            args.src[i] = r.src;
            args.bytes[i] = r.bytes;
            if (r.bytes > max_bytes) max_bytes = r.bytes;
        }
        if (max_bytes == 0u) continue;
        const size_t work = (max_bytes & 15u) == 0u ? (max_bytes >> 4u) : max_bytes;
        const uint32_t grid_x = std::min<size_t>((work - 1u) / 256u + 1u, 64u);
        shelf_copy_device_ranges_batch_kernel<<<dim3(grid_x, n), 256u, 0, stream>>>(args);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return Status::hip_error("copy_device_ranges_batch launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

}  // namespace shelf::runtime
