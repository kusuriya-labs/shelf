#include <shelf/core/gpu/staged_upload.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>

namespace shelf::gpu {
namespace {

thread_local ScopedStagedH2DUploader* top_scope = nullptr;

Status hip_status(hipError_t err, const char* operation) {
    return err == hipSuccess ? Status::make_ok()
                             : Status::hip_error(operation, hipGetErrorString(err), __FILE__, __LINE__);
}

template<class Operation>
Status on_device(int device, Operation operation) {
    int original;
    Status st = hip_status(hipGetDevice(&original), "hipGetDevice");
    if (!st.ok()) return st;
    if (device == original) return operation();
    st = hip_status(hipSetDevice(device), "hipSetDevice");
    if (!st.ok()) return st;
    st = operation();
    Status restore = hip_status(hipSetDevice(original), "hipSetDevice (restore)");
    return restore.ok() ? st : restore;
}

std::size_t one_shot_size(std::size_t width, std::size_t height) {
    constexpr std::size_t limit = StagedH2DUploader::kDefaultSlotBytes;
    return height > limit / width ? limit : width * height;
}

}

StagedH2DUploader::StagedH2DUploader(std::size_t slot_bytes) noexcept
    : slot_bytes_(slot_bytes ? slot_bytes : kDefaultSlotBytes) {}

StagedH2DUploader::~StagedH2DUploader() noexcept {
    (void)shutdown();
}

Status StagedH2DUploader::Slot::finish(bool release_event) {
    if (pending == Pending::none && !(release_event && event)) return Status::make_ok();
    return on_device(device, [&] {
        if (pending != Pending::none) {
            Status st = pending == Pending::event
                ? hip_status(hipEventSynchronize(event), "hipEventSynchronize")
                : hip_status(hipDeviceSynchronize(), "hipDeviceSynchronize");
            if (!st.ok()) return st;
            pending = Pending::none;
        }
        if (release_event && event) {
            Status st = hip_status(hipEventDestroy(event), "hipEventDestroy");
            if (!st.ok()) return st;
            event = nullptr;
        }
        return Status::make_ok();
    });
}

Status StagedH2DUploader::Slot::prepare(int target, std::size_t bytes) {
    Status st = finish(device != target);
    if (!st.ok()) return st;
    device = target;
    if (!host) {
        void* allocation = nullptr;
        hipError_t err = hipHostMalloc(&allocation, bytes, hipHostMallocPortable);
        if (err == hipSuccess) {
            host = static_cast<std::byte*>(allocation);
            pinned = true;
        } else if (err == hipErrorMemoryAllocation) {
            host = new (std::nothrow) std::byte[bytes];
            if (!host) return Status::insufficient_memory("staged upload", __FILE__, __LINE__);
        } else {
            return hip_status(err, "hipHostMalloc");
        }
    }
    if (pinned && !event) {
        return hip_status(hipEventCreateWithFlags(&event, hipEventDisableTiming),
                          "hipEventCreateWithFlags");
    }
    return Status::make_ok();
}

Status StagedH2DUploader::Slot::submit(void* dst, std::size_t dst_pitch, std::size_t width,
                                       std::size_t rows, hipStream_t stream) {
    pending = Pending::device;
    Status st = rows == 1
        ? hip_status(hipMemcpyAsync(dst, host, width, hipMemcpyHostToDevice, stream), "hipMemcpyAsync")
        : hip_status(hipMemcpy2DAsync(dst, dst_pitch, host, width, width, rows,
                                     hipMemcpyHostToDevice, stream), "hipMemcpy2DAsync");
    if (!st.ok()) return st;
    if (pinned) {
        st = hip_status(hipEventRecord(event, stream), "hipEventRecord");
        if (st.ok()) pending = Pending::event;
    } else {
        st = hip_status(hipStreamSynchronize(stream), "hipStreamSynchronize");
        if (st.ok()) pending = Pending::none;
    }
    return st;
}

Status StagedH2DUploader::Slot::shutdown() {
    Status st = finish(true);
    if (!st.ok()) return st;
    if (pinned) {
        st = hip_status(hipHostFree(host), "hipHostFree");
        if (!st.ok()) return st;
    } else {
        delete[] host;
    }
    *this = {};
    return st;
}

Status StagedH2DUploader::upload(void* dst, const void* src, std::size_t bytes,
                                 hipStream_t stream) {
    return upload_2d(dst, bytes, src, bytes, bytes, 1, stream);
}

Status StagedH2DUploader::upload_2d(void* dst, std::size_t dst_pitch, const void* src,
                                    std::size_t src_pitch, std::size_t width,
                                    std::size_t height, hipStream_t stream) {
    if (!width || !height) return Status::make_ok();
    if (!dst || !src || dst_pitch < width || src_pitch < width) {
        return Status::invalid_argument("invalid staged upload extent", __FILE__, __LINE__);
    }
    if (height - 1 > (std::numeric_limits<std::size_t>::max() - width) /
                     std::max(dst_pitch, src_pitch)) {
        return Status::overflow("staged upload pitch span", __FILE__, __LINE__);
    }
    if (dst_pitch == width && src_pitch == width) {
        width *= height;
        height = 1;
    }

    int device;
    Status st = stream && stream != hipStreamLegacy && stream != hipStreamPerThread
        ? hip_status(hipStreamGetDevice(stream, &device), "hipStreamGetDevice")
        : hip_status(hipGetDevice(&device), "hipGetDevice");
    if (!st.ok()) return st;
    const auto* source = static_cast<const std::byte*>(src);
    auto* destination = static_cast<std::byte*>(dst);
    std::lock_guard lock(mutex_);
    return on_device(device, [&] {
        std::size_t row = 0;
        while (row < height) {
            const std::size_t rows = std::min(height - row, std::max(std::size_t{1}, slot_bytes_ / width));
            std::size_t col = 0;
            while (col < width) {
                const std::size_t chunk = std::min(slot_bytes_, width - col);
                Slot& slot = slots_[next_];
                Status ready = slot.prepare(device, slot_bytes_);
                if (!ready.ok()) return ready;
                for (std::size_t i = 0; i < rows; ++i) {
                    std::memcpy(slot.host + i * chunk, source + (row + i) * src_pitch + col, chunk);
                }
                Status copied = slot.submit(destination + row * dst_pitch + col, dst_pitch,
                                            chunk, rows, stream);
                if (!copied.ok()) return copied;
                next_ = 1 - next_;
                col += chunk;
            }
            row += rows;
        }
        return Status::make_ok();
    });
}

Status StagedH2DUploader::drain() noexcept {
    std::lock_guard lock(mutex_);
    Status first = slots_[0].finish(false);
    Status second = slots_[1].finish(false);
    return first.ok() ? second : first;
}

Status StagedH2DUploader::shutdown() noexcept {
    std::lock_guard lock(mutex_);
    Status first = slots_[0].shutdown();
    Status second = slots_[1].shutdown();
    return first.ok() ? second : first;
}

ScopedStagedH2DUploader::ScopedStagedH2DUploader(std::size_t slot_bytes) noexcept
    : owned_(slot_bytes) {
    if (!top_scope) {
        top_scope = this;
        installed_ = &owned_;
        owns_ = true;
    }
}

ScopedStagedH2DUploader::ScopedStagedH2DUploader(StagedH2DUploader& external) noexcept {
    if (current_staged_uploader() != &external) {
        previous_ = top_scope;
        top_scope = this;
        installed_ = &external;
    }
}

ScopedStagedH2DUploader::~ScopedStagedH2DUploader() noexcept {
    (void)shutdown();
}

Status ScopedStagedH2DUploader::shutdown() noexcept {
    if (installed_) {
        auto** link = &top_scope;
        while (*link && *link != this) link = &(*link)->previous_;
        if (*link) *link = previous_;
        installed_ = nullptr;
    }
    if (!owns_) return Status::make_ok();
    Status st = owned_.shutdown();
    if (st.ok()) owns_ = false;
    return st;
}

StagedH2DUploader* current_staged_uploader() noexcept {
    return top_scope ? top_scope->installed_ : nullptr;
}

Status staged_upload_h2d_2d(void* dst, std::size_t dst_pitch, const void* src,
                            std::size_t src_pitch, std::size_t width, std::size_t height,
                            hipStream_t stream) {
    if (!width || !height) return Status::make_ok();
    if (auto* uploader = current_staged_uploader()) {
        return uploader->upload_2d(dst, dst_pitch, src, src_pitch, width, height, stream);
    }
    StagedH2DUploader local(one_shot_size(width, height));
    Status st = local.upload_2d(dst, dst_pitch, src, src_pitch, width, height, stream);
    Status cleanup = local.shutdown();
    return st.ok() ? cleanup : st;
}

Status staged_upload_h2d(void* dst, const void* src, std::size_t bytes, hipStream_t stream) {
    return staged_upload_h2d_2d(dst, bytes, src, bytes, bytes, 1, stream);
}

Status staged_upload_h2d_blocking(void* dst, const void* src, std::size_t bytes, hipStream_t stream) {
    Status st = staged_upload_h2d(dst, src, bytes, stream);
    if (!st.ok() || !bytes || !current_staged_uploader()) return st;
    return hip_status(hipStreamSynchronize(stream), "hipStreamSynchronize");
}

}
