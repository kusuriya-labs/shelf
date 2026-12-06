#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace shelf {
namespace state {

class ColdPageCodec {
 public:
    static std::size_t packed_page_bytes(const PagedKVPool& pool) noexcept;

    static Result<ColdPageCodec> create(uint32_t max_batch_pages = 64u);

    ColdPageCodec() = default;
    ColdPageCodec(ColdPageCodec&& other) noexcept;
    ColdPageCodec& operator=(ColdPageCodec&& other) noexcept;
    ColdPageCodec(const ColdPageCodec&) = delete;
    ColdPageCodec& operator=(const ColdPageCodec&) = delete;
    ~ColdPageCodec() noexcept;

    Status shutdown() noexcept;

    uint32_t max_batch_pages() const noexcept { return max_batch_pages_; }

    Status pack_pages_device(
        const PagedKVPool& pool,
        std::span<const PageId> page_ids,
        void* dst_device_packed,
        hipStream_t stream);

    Status unpack_pages_device(
        PagedKVPool& pool,
        std::span<const PageId> page_ids,
        const void* src_device_packed,
        hipStream_t stream);

    Status pack_pages_to_host(
        const PagedKVPool& pool,
        std::span<const PageId> page_ids,
        void* dst_host_packed,
        std::size_t dst_bytes,
        hipStream_t stream);

    Status unpack_pages_from_host(
        PagedKVPool& pool,
        std::span<const PageId> page_ids,
        const void* src_host_packed,
        std::size_t src_bytes,
        hipStream_t stream);

 private:
    Status ensure_staging(std::size_t required_bytes);

    Status launch_transfer(
        const PagedKVPool& pool,
        std::span<const PageId> page_ids,
        void* packed_device,
        bool pack,
        hipStream_t stream);

    uint32_t max_batch_pages_ = 0u;
    hipEvent_t ids_consumed_ = nullptr;
    PageId* d_page_ids_ = nullptr;
    PageId* h_page_ids_ = nullptr;
    void* d_staging_ = nullptr;
    std::size_t d_staging_bytes_ = 0u;
};

}
}
