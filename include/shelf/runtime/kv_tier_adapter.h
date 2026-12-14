#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/state/cold_page_codec.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

struct kv_tier_handle;

namespace shelf {
namespace runtime {

using ::shelf::state::ColdPageCodec;
using ::shelf::state::PageId;
using ::shelf::state::PagedKVPool;

struct KvTierAdapterConfig {
    std::string l3_dir;
    std::size_t page_size_bytes = 256u * 1024u;
    std::size_t l1_capacity_bytes = 256ull * 1024ull * 1024ull;
    std::size_t l2_capacity_bytes = 1024ull * 1024ull * 1024ull;
    std::size_t staging_pool_bytes = 256ull * 1024ull * 1024ull;
    uint64_t l3_capacity_bytes = 8ull * 1024ull * 1024ull * 1024ull;
    uint64_t l3_slab_size_bytes = 1024ull * 1024ull * 1024ull;
    uint32_t l3_queue_depth = 32u;
    uint32_t l3_ring_count = 2u;
    bool l3_o_direct = true;
    bool two_hit_admission = false;
    bool enable_crc32 = true;
    bool enable_prefetch_cost_cutoff = false;
    bool cleanup_l3_on_drop = false;
    bool l3_sync_io = false;
};

struct KvTierTenantScope {
    uint64_t tenant_id = 0u;
    uint64_t shared_namespace = 0u;
};

struct KvTierPrefixHit {
    std::size_t matched_chunks = 0u;
    std::size_t l1_chunks = 0u;
    std::size_t l2_chunks = 0u;
    std::size_t l3_chunks = 0u;
    bool has_state_hit = false;
    uint8_t state_tier = 0u;
};

struct KvTierStats {
    uint64_t l1_hits = 0u;
    uint64_t l2_hits = 0u;
    uint64_t l3_hits = 0u;
    uint64_t misses = 0u;
    uint64_t l1_entries = 0u;
    uint64_t l2_entries = 0u;
    uint64_t l3_entries = 0u;
    uint64_t l1_bytes_used = 0u;
    uint64_t l2_bytes_used = 0u;
    uint64_t l3_bytes_used = 0u;
    uint64_t l3_bytes_written = 0u;
    uint64_t l3_bytes_read = 0u;
    uint64_t lazy_spills = 0u;
    uint64_t two_hit_skipped_spills = 0u;
    uint64_t l2_evictions = 0u;
    uint64_t l3_evictions = 0u;
    uint64_t prefetch_aborted_deadline = 0u;
    uint64_t prefetch_aborted_cost = 0u;
    uint64_t crc_failures = 0u;
    uint64_t active_leases = 0u;
};

struct ExecutorConfig;
struct PrefixStateBindings;

uint64_t kv_tier_execution_tag(const ExecutorConfig& config) noexcept;
Result<uint64_t> kv_tier_model_namespace(uint64_t shared_namespace, uint64_t state_tag,
                                         uint64_t execution_tag, const std::string& model_dir,
                                         const std::string& adapter, const std::string& draft);

uint64_t compute_kv_tier_state_tag(
    const PagedKVPool& pool,
    std::size_t state_bytes, const PrefixStateBindings* bindings = nullptr,
    uint32_t ring_bytes = 0) noexcept;

enum class KvTierStateFormat : uint32_t { Fp32 = 1u, GdnInt8 = 2u };

inline constexpr uint32_t kKvTierStateBlobMagic = 0x534B5654u;

struct KvTierStateBlobHeader {
    uint32_t magic = kKvTierStateBlobMagic;
    uint32_t version = static_cast<uint32_t>(KvTierStateFormat::Fp32);
    uint32_t ring_length = 0u;
    uint32_t ring_next_position = 0u;
    uint64_t payload_bytes = 0u;
};

static_assert(sizeof(KvTierStateBlobHeader) == 24);

uint32_t kv_tier_payload_crc32(const void* data, std::size_t bytes) noexcept;
Status verify_kv_tier_payload_crc32(
    const void* data, std::size_t bytes, uint32_t expected_crc32);
Status encode_kv_tier_state_blob(
    std::span<const std::byte> state_bytes,
    uint32_t ring_length,
    uint32_t ring_next_position,
    KvTierStateFormat format,
    std::span<uint8_t> out_blob,
    std::size_t& out_written);
Status decode_kv_tier_state_blob(
    std::span<const uint8_t> blob,
    KvTierStateFormat expected_format,
    std::span<std::byte> out_state_bytes,
    uint32_t& out_ring_length,
    uint32_t& out_ring_next_position);

class KvTierAdapter {
 public:
    static bool is_compiled_in() noexcept;

    static Result<std::unique_ptr<KvTierAdapter>> create(
        const KvTierAdapterConfig& config,
        uint32_t page_tokens);

    KvTierAdapter(const KvTierAdapter&) = delete;
    KvTierAdapter& operator=(const KvTierAdapter&) = delete;
    ~KvTierAdapter() noexcept;

    Status shutdown() noexcept;

    uint32_t page_tokens() const noexcept { return page_tokens_; }

    const KvTierAdapterConfig& config() const noexcept { return config_; }

    Status compute_chunk_keys(
        KvTierTenantScope scope,
        std::span<const uint32_t> tokens,
        std::vector<std::array<uint8_t, 32>>& out_keys) const;

    Result<KvTierPrefixHit> lookup_prefix(
        KvTierTenantScope scope,
        std::span<const uint32_t> tokens,
        uint64_t state_tag,
        uint32_t max_position = 0xFFFFFFFFu,
        std::vector<std::array<uint8_t, 32>>* out_matched_keys = nullptr) const;

    Status put_pages_raw(
        KvTierTenantScope scope,
        std::span<const uint32_t> tokens,
        const void* packed_pages,
        std::size_t page_bytes,
        std::size_t num_pages);

    Status get_pages_raw(
        KvTierTenantScope scope,
        std::span<const uint32_t> tokens,
        std::size_t num_pages,
        void* out_packed_pages,
        std::size_t page_bytes,
        uint8_t* deepest_tier = nullptr);

    Status put_state_raw(
        KvTierTenantScope scope,
        std::span<const uint32_t> tokens,
        uint64_t state_tag,
        std::span<const std::byte> state_bytes,
        uint32_t ring_length,
        uint32_t ring_next_position,
        KvTierStateFormat format = KvTierStateFormat::Fp32);

    Status get_state_raw(
        KvTierTenantScope scope,
        std::span<const uint32_t> tokens,
        uint64_t state_tag,
        std::span<std::byte> out_state_bytes,
        uint32_t& out_ring_length,
        uint32_t& out_ring_next_position,
        KvTierStateFormat format = KvTierStateFormat::Fp32,
        uint8_t* deepest_tier = nullptr);

    Status offload_checkpoint(
        KvTierTenantScope scope,
        std::span<const uint32_t> tokens,
        uint64_t state_tag,
        const PagedKVPool& kv_pool,
        std::span<const PageId> page_ids,
        ColdPageCodec& codec,
        std::span<const std::byte> state_bytes,
        uint32_t ring_length,
        uint32_t ring_next_position,
        hipStream_t stream,
        KvTierStateFormat format = KvTierStateFormat::Fp32);

    Status restore_checkpoint(
        KvTierTenantScope scope,
        std::span<const uint32_t> tokens,
        uint32_t matched_pages,
        uint64_t state_tag,
        PagedKVPool& kv_pool,
        std::span<const PageId> dst_page_ids,
        ColdPageCodec& codec,
        std::span<std::byte> out_state_bytes,
        uint32_t& out_ring_length,
        uint32_t& out_ring_next_position,
        hipStream_t stream,
        KvTierStateFormat format = KvTierStateFormat::Fp32,
        uint8_t* deepest_tier = nullptr,
        std::span<const std::array<uint8_t, 32>> precomputed_keys = {});

    Result<std::size_t> drain_l2_to_l3();

    Result<KvTierStats> stats() const;

    uint64_t lookup_prefix_calls() const noexcept {
        return lookup_prefix_calls_.load(std::memory_order_relaxed);
    }

    uint64_t pinned_buffer_allocations() const noexcept {
        return pinned_buffer_allocations_.load(std::memory_order_relaxed);
    }

    std::size_t pinned_buffer_slot_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(io_mutex_);
        return pinned_slot_bytes_;
    }

 private:
    static constexpr uint32_t kPinnedSlots = 2u;

    KvTierAdapter() = default;

    Status ensure_state_staging_locked(std::size_t required_bytes);
    Status ensure_pinned_ring_locked(std::size_t required_bytes);
    Status sync_pinned_ring_locked() noexcept;
    Status release_pinned_ring_locked() noexcept;
    Status put_pages_with_keys(
        KvTierTenantScope scope,
        std::span<const std::array<uint8_t, 32>> keys,
        const void* packed_pages,
        std::size_t page_bytes);
    Status get_pages_with_keys(
        KvTierTenantScope scope,
        std::span<const std::array<uint8_t, 32>> keys,
        void* out_packed_pages,
        std::size_t page_bytes,
        uint8_t* deepest_tier);
    Status put_state_with_key_locked(
        KvTierTenantScope scope,
        const std::array<uint8_t, 32>& prefix_key,
        uint64_t state_tag,
        std::span<const std::byte> state_bytes,
        uint32_t ring_length,
        uint32_t ring_next_position,
        KvTierStateFormat format);
    Status get_state_with_key_locked(
        KvTierTenantScope scope,
        const std::array<uint8_t, 32>& prefix_key,
        uint64_t state_tag,
        std::span<std::byte> out_state_bytes,
        uint32_t& out_ring_length,
        uint32_t& out_ring_next_position,
        KvTierStateFormat format,
        uint8_t* deepest_tier);

    KvTierAdapterConfig config_;
    uint32_t page_tokens_ = 16u;
    [[maybe_unused]] kv_tier_handle* handle_ = nullptr;
    mutable std::mutex io_mutex_;
    [[maybe_unused]] uint8_t* state_staging_ = nullptr;
    [[maybe_unused]] std::size_t state_staging_cap_ = 0u;
    [[maybe_unused]] void* pinned_host_[kPinnedSlots]{};
    [[maybe_unused]] hipEvent_t pinned_events_[kPinnedSlots]{};
    [[maybe_unused]] bool pinned_event_recorded_[kPinnedSlots]{};
    [[maybe_unused]] std::size_t pinned_slot_bytes_ = 0u;
    [[maybe_unused]] int pinned_device_ = -1;
    [[maybe_unused]] std::vector<uint8_t*> batch_ptrs_;
    [[maybe_unused]] std::vector<std::size_t> batch_caps_;
    [[maybe_unused]] std::vector<std::size_t> batch_lens_;
    [[maybe_unused]] std::vector<uint8_t> batch_tiers_;
    [[maybe_unused]] std::unordered_set<uint64_t> l2_promoted_keys_;
    mutable std::atomic<uint64_t> lookup_prefix_calls_{0u};
    std::atomic<uint64_t> pinned_buffer_allocations_{0u};
};

}
}
