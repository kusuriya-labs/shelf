#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/runtime/executor.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace shelf::muse_glimmer {

struct MuseKvBankChunk {
    std::uint64_t chunk_id = 0u;
    std::uint32_t num_pages = 0u;
    std::uint32_t page_tokens = 16u;
    std::uint32_t num_layers = 0u;
    std::uint32_t kv_heads = 0u;
    std::uint32_t head_dim = 0u;
    std::uint32_t k_bytes_per_page = 0u;
    std::uint32_t v_bytes_per_page = 0u;
    ::shelf::kernel::KVCacheDType dtype = ::shelf::kernel::KVCacheDType::ROTG4;
    ::shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    bool tombstone = false;
    bool has_qsa = false;
    std::vector<std::uint8_t> k_bytes;
    std::vector<std::uint8_t> v_bytes;
    std::vector<std::int8_t> qsa_k_i8;
    std::vector<float> qsa_k_scale;
};

struct MuseKvBankStepView {
    bool active = false;
    ::shelf::state::SequenceBlockTableDeviceView table{};
    const std::uint32_t* shifted_positions = nullptr;
    std::uint32_t pos_offset = 0u;
    std::uint32_t bank_pages = 0u;
};

struct MuseKvBankSnapshot {
    bool capture_armed = false;
    bool mounted = false;
    std::uint32_t total_chunks = 0u;
    std::uint32_t live_chunks = 0u;
    std::uint32_t mounted_pages = 0u;
    std::uint32_t mounted_tokens = 0u;
    std::uint64_t last_captured_chunk_id = 0u;
    std::uint64_t captures_completed = 0u;
};

class MuseKvBankRuntime {
public:
    MuseKvBankRuntime() = default;
    ~MuseKvBankRuntime() noexcept { (void)shutdown(); }

    bool mount_active() const noexcept {
        return mount_flag_.load(std::memory_order_acquire);
    }

    bool capture_armed() const noexcept {
        return capture_flag_.load(std::memory_order_acquire);
    }

    std::uint32_t mounted_tokens() const noexcept {
        return mounted_tokens_.load(std::memory_order_acquire);
    }

    void arm_capture(std::uint32_t start_page, std::uint32_t num_pages, bool append);
    void disarm_capture();
    bool set_tombstone(std::uint64_t chunk_id, bool tombstone);

    Status add_host_chunk_for_test(MuseKvBankChunk chunk, std::uint64_t& out_chunk_id);

    Status maybe_capture_prefill(
        const ::shelf::runtime::HostExecutionContext& ctx,
        int device_id,
        hipStream_t stream);

    Status mount(
        ::shelf::state::PagedKVPool& kv_pool,
        int device_id,
        hipStream_t stream);

    Status unmount(::shelf::state::PagedKVPool* kv_pool);
    Status clear(::shelf::state::PagedKVPool* kv_pool);
    Status shutdown() noexcept;

    Status prepare_step_view(
        const ::shelf::runtime::HostExecutionContext& ctx,
        int device_id,
        bool build_shifted_positions,
        hipStream_t stream,
        MuseKvBankStepView& out_view);

    MuseKvBankSnapshot snapshot() const;

private:
    struct DeviceScratch {
        std::uint32_t* d_bank_pages = nullptr;
        std::uint32_t bank_pages_cap = 0u;
        std::uint32_t* d_block_tables = nullptr;
        std::uint32_t bt_max_seq = 0u;
        std::uint32_t bt_stride = 0u;
        std::uint32_t* d_shifted_pos = nullptr;
        std::uint32_t pos_cap = 0u;
        std::int8_t* d_qsa_k_i8 = nullptr;
        float* d_qsa_k_scale = nullptr;
        std::uint32_t qsa_blocks_cap = 0u;
        bool qsa_uploaded = false;
    };

    Status release_device_scratch_locked() noexcept;

    mutable std::mutex mu_;
    std::atomic<bool> mount_flag_{false};
    std::atomic<bool> capture_flag_{false};
    std::atomic<std::uint32_t> mounted_tokens_{0u};

    bool capture_armed_ = false;
    bool capture_append_ = true;
    std::uint32_t capture_start_page_ = 0u;
    std::uint32_t capture_num_pages_ = 0u;
    std::uint64_t next_chunk_id_ = 1u;
    std::uint64_t last_captured_chunk_id_ = 0u;
    std::uint64_t captures_completed_ = 0u;

    std::vector<MuseKvBankChunk> chunks_;
    ::shelf::state::PagedKVPool* mounted_pool_ = nullptr;
    int mounted_device_ = -1;
    std::vector<::shelf::state::PageId> mounted_pages_;
    std::uint32_t mounted_qsa_blocks_ = 0u;
    DeviceScratch scratch_{};
};

MuseKvBankRuntime& global_muse_kv_bank() noexcept;

}
