#pragma once

#include <shelf/core/status.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <mutex>

namespace shelf::gpu {

class StagedH2DUploader {
public:
    static constexpr std::size_t kDefaultSlotBytes = 16u * 1024u * 1024u;

    explicit StagedH2DUploader(std::size_t slot_bytes = kDefaultSlotBytes) noexcept;
    ~StagedH2DUploader() noexcept;

    Status upload(void* dst, const void* src, std::size_t bytes, hipStream_t stream);
    Status upload_2d(void* dst, std::size_t dst_pitch, const void* src, std::size_t src_pitch,
                     std::size_t width_bytes, std::size_t height, hipStream_t stream);
    Status drain() noexcept;
    Status shutdown() noexcept;

private:
    enum class Pending { none, event, device };

    struct Slot {
        std::byte* host = nullptr;
        bool pinned = false;
        hipEvent_t event = nullptr;
        int device = -1;
        Pending pending = Pending::none;

        Status finish(bool release_event);
        Status prepare(int target, std::size_t bytes);
        Status submit(void* dst, std::size_t dst_pitch, std::size_t width, std::size_t rows,
                      hipStream_t stream);
        Status shutdown();
    };

    const std::size_t slot_bytes_;
    std::mutex mutex_;
    Slot slots_[2];
    std::size_t next_ = 0;
};

class ScopedStagedH2DUploader {
public:
    explicit ScopedStagedH2DUploader(
        std::size_t slot_bytes = StagedH2DUploader::kDefaultSlotBytes) noexcept;
    explicit ScopedStagedH2DUploader(StagedH2DUploader& external) noexcept;
    ~ScopedStagedH2DUploader() noexcept;

    Status shutdown() noexcept;

private:
    friend StagedH2DUploader* current_staged_uploader() noexcept;

    StagedH2DUploader owned_;
    StagedH2DUploader* installed_ = nullptr;
    ScopedStagedH2DUploader* previous_ = nullptr;
    bool owns_ = false;
};

StagedH2DUploader* current_staged_uploader() noexcept;

Status staged_upload_h2d(void* dst, const void* src, std::size_t bytes, hipStream_t stream);
Status staged_upload_h2d_blocking(void* dst, const void* src, std::size_t bytes,
                                  hipStream_t stream);
Status staged_upload_h2d_2d(void* dst, std::size_t dst_pitch, const void* src,
                            std::size_t src_pitch, std::size_t width_bytes, std::size_t height,
                            hipStream_t stream);

}
