#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/runtime/executor.h>
#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace shelf::muse_glimmer {

enum class MuseKvBankRole : std::uint8_t {
    User = 0u,
    Tool = 1u,
};

const char* kv_bank_role_name(MuseKvBankRole role) noexcept;
MuseKvBankRole parse_kv_bank_role(const std::string& name) noexcept;
bool kv_bank_can_tombstone(MuseKvBankRole actor, MuseKvBankRole target) noexcept;
std::vector<std::string> normalize_kv_bank_entity_keys(const std::vector<std::string>& keys);
std::vector<std::string> extract_kv_bank_entity_keys(const std::string& text);

struct MuseKvBankIngestOptions {
    bool auto_tombstone_tag = false;
    float auto_tombstone_qsa_th = 0.0f;
    bool auto_tombstone_require_key_match = false;
};

struct MuseKvBankChunk {
    std::uint64_t chunk_id = 0u;
    std::uint64_t timestamp_unix = 0u;
    std::uint64_t hit_count = 0u;
    std::uint64_t last_hit_ts = 0u;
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
    MuseKvBankRole role = MuseKvBankRole::User;
    std::string tag;
    std::vector<std::string> entity_keys;
    std::vector<std::int32_t> token_ids;
    std::vector<std::uint8_t> k_bytes;
    std::vector<std::uint8_t> v_bytes;
    std::vector<std::int8_t> qsa_k_i8;
    std::vector<float> qsa_k_scale;
    std::vector<float> qsa_centroid;
};

struct MuseKvBankChunkSummary {
    std::uint64_t chunk_id = 0u;
    std::uint64_t timestamp_unix = 0u;
    std::uint64_t hit_count = 0u;
    std::uint64_t last_hit_ts = 0u;
    std::uint32_t num_pages = 0u;
    std::uint32_t token_count = 0u;
    bool tombstone = false;
    bool has_qsa = false;
    MuseKvBankRole role = MuseKvBankRole::User;
    std::string tag;
    std::vector<std::string> entity_keys;
};

struct MuseKvBankSelectResult {
    std::vector<std::uint64_t> chunk_ids;
    std::vector<float> scores;
    float best_score = 0.0f;
    std::uint32_t selected_pages = 0u;
    std::uint32_t selected_tool_chunks = 0u;
    bool zero_fired = false;
    double search_ms = 0.0;
};

struct MuseKvBankHotChunk {
    std::uint64_t chunk_id = 0u;
    std::uint64_t timestamp_unix = 0u;
    std::uint64_t hit_count = 0u;
    std::uint64_t last_hit_ts = 0u;
    std::uint32_t num_pages = 0u;
    MuseKvBankRole role = MuseKvBankRole::User;
    std::string tag;
    std::vector<std::int32_t> token_ids;
};

struct MuseKvBankCompactResult {
    std::uint32_t removed_tombstones = 0u;
    std::uint32_t evicted_redundant = 0u;
    std::uint32_t evicted_lru = 0u;
    std::uint32_t freed_pages = 0u;
    std::uint32_t remaining_chunks = 0u;
    std::uint32_t remaining_pages = 0u;
};

struct MuseKvBankStepView {
    bool active = false;
    ::shelf::state::SequenceBlockTableDeviceView table{};
    const std::uint32_t* shifted_positions = nullptr;
    std::uint32_t pos_offset = 0u;
    std::uint32_t bank_pages = 0u;
};

constexpr std::uint32_t kKvBankPreallocMaxPages = 512u;
constexpr std::size_t kKvBankStageKvBytes = 4u * 1024u * 1024u;

struct MuseKvBankMountTarget {
    ::shelf::state::PagedKVPool* kv_pool = nullptr;
    int device_id = 0;
    hipStream_t stream = nullptr;
    std::uint32_t tp_rank = 0u;
    std::uint32_t tp_size = 1u;
};

Status kv_bank_merge_rank_kv_bytes(
    const std::vector<const std::vector<std::uint8_t>*>& rank_bytes,
    std::uint32_t num_layers,
    std::uint32_t num_pages,
    std::uint32_t page_tokens,
    std::uint32_t rank_bytes_per_page,
    std::vector<std::uint8_t>& out_merged);

Status kv_bank_slice_rank_kv_page(
    const std::uint8_t* full_page,
    std::uint32_t page_tokens,
    std::uint32_t full_bytes_per_page,
    std::uint32_t tp_rank,
    std::uint32_t tp_size,
    std::uint8_t* out_rank_page);

struct MuseKvBankSnapshot {
    bool capture_armed = false;
    bool mounted = false;
    std::uint32_t total_chunks = 0u;
    std::uint32_t live_chunks = 0u;
    std::uint32_t live_pages = 0u;
    std::uint32_t mounted_pages = 0u;
    std::uint32_t mounted_tokens = 0u;
    std::uint64_t total_bytes = 0u;
    std::uint64_t last_captured_chunk_id = 0u;
    std::uint64_t captures_completed = 0u;
    std::vector<std::uint64_t> mounted_chunk_ids;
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

    static constexpr std::uint32_t kAutoMaxToolChunks = 0xFFFFFFFFu;
    static constexpr float kDefaultCompactRedundancyQsaTh = 0.92f;

    void arm_capture(
        std::uint32_t start_page,
        std::uint32_t num_pages,
        bool append,
        std::string tag = {},
        bool auto_tombstone_tag = false,
        float auto_tombstone_qsa_th = 0.0f,
        std::vector<std::int32_t> explicit_token_ids = {},
        MuseKvBankRole role = MuseKvBankRole::User,
        std::vector<std::string> entity_keys = {},
        bool auto_tombstone_require_key_match = false);
    void disarm_capture();
    bool set_tombstone(
        std::uint64_t chunk_id,
        bool tombstone,
        MuseKvBankRole actor_role = MuseKvBankRole::User);
    std::uint32_t set_tombstone_by_tag(
        const std::string& tag,
        bool tombstone,
        MuseKvBankRole actor_role = MuseKvBankRole::User);

    Status add_host_chunk_for_test(MuseKvBankChunk chunk, std::uint64_t& out_chunk_id);
    Status add_host_chunk_with_options(
        MuseKvBankChunk chunk,
        const MuseKvBankIngestOptions& options,
        std::uint64_t& out_chunk_id);
    Status save_file(const std::string& path) const;
    Status load_file(const std::string& path);

    MuseKvBankSelectResult select_chunks(
        const std::vector<std::int32_t>& query_token_ids,
        std::uint32_t top_k = 4u,
        float min_score = 1.25f,
        std::uint32_t max_pages = 64u,
        std::uint32_t max_tool_chunks = kAutoMaxToolChunks);

    MuseKvBankCompactResult compact(
        std::uint32_t max_live_pages = 0u,
        float redundancy_qsa_th = kDefaultCompactRedundancyQsaTh);
    std::vector<MuseKvBankChunkSummary> list_chunks() const;
    std::vector<MuseKvBankHotChunk> export_hot_chunks(
        std::uint64_t min_hits = 2u,
        std::uint32_t max_chunks = 64u) const;
    bool mounted_matches(const std::vector<std::uint64_t>& chunk_ids) const;

    Status preallocate_device(
        int device_id,
        std::uint32_t max_sequences,
        std::uint32_t block_table_stride,
        std::uint32_t max_batch_rows,
        std::uint32_t max_bank_pages = kKvBankPreallocMaxPages);

    Status maybe_capture_prefill(
        const ::shelf::runtime::HostExecutionContext& ctx,
        int device_id,
        hipStream_t stream,
        std::uint32_t tp_rank = 0u,
        std::uint32_t tp_size = 1u);

    Status mount(
        ::shelf::state::PagedKVPool& kv_pool,
        int device_id,
        hipStream_t stream,
        std::uint32_t prealloc_max_sequences = 0u,
        std::uint32_t prealloc_block_table_stride = 0u,
        std::uint32_t prealloc_max_batch_rows = 0u);

    Status mount_chunks(
        ::shelf::state::PagedKVPool& kv_pool,
        int device_id,
        hipStream_t stream,
        const std::vector<std::uint64_t>& chunk_ids,
        std::uint32_t prealloc_max_sequences = 0u,
        std::uint32_t prealloc_block_table_stride = 0u,
        std::uint32_t prealloc_max_batch_rows = 0u);

    Status mount_ranks(
        const std::vector<MuseKvBankMountTarget>& targets,
        std::uint32_t prealloc_max_sequences = 0u,
        std::uint32_t prealloc_block_table_stride = 0u,
        std::uint32_t prealloc_max_batch_rows = 0u);

    Status mount_chunks_ranks(
        const std::vector<MuseKvBankMountTarget>& targets,
        const std::vector<std::uint64_t>& chunk_ids,
        std::uint32_t prealloc_max_sequences = 0u,
        std::uint32_t prealloc_block_table_stride = 0u,
        std::uint32_t prealloc_max_batch_rows = 0u);

    Status unmount(::shelf::state::PagedKVPool* kv_pool);
    Status unmount_all();
    Status clear(::shelf::state::PagedKVPool* kv_pool);
    Status clear_all();
    Status shutdown() noexcept;

    Status prepare_step_view(
        const ::shelf::runtime::HostExecutionContext& ctx,
        int device_id,
        bool build_shifted_positions,
        hipStream_t stream,
        MuseKvBankStepView& out_view);

    MuseKvBankSnapshot snapshot() const;

private:
    static constexpr std::size_t kMaxDevices = 8u;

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
        std::uint8_t* h_stage_kv_pinned = nullptr;
        std::size_t h_stage_kv_bytes = 0u;
        std::uint32_t* h_stage_pages_pinned = nullptr;
        std::uint32_t h_stage_pages_cap = 0u;
        std::int8_t* h_stage_qsa_i8_pinned = nullptr;
        float* h_stage_qsa_sc_pinned = nullptr;
        std::uint32_t h_stage_qsa_blocks_cap = 0u;
        std::uint32_t* h_capture_meta_pinned = nullptr;
        std::uint32_t h_capture_meta_cap = 0u;
        std::int32_t* h_capture_tokens_pinned = nullptr;
        std::uint32_t h_capture_tokens_cap = 0u;
        bool qsa_uploaded = false;
    };

    struct DeviceMountState {
        ::shelf::state::PagedKVPool* pool = nullptr;
        int device_id = -1;
        std::uint32_t tp_rank = 0u;
        std::uint32_t tp_size = 1u;
        std::vector<::shelf::state::PageId> mounted_pages;
        DeviceScratch scratch{};
    };

    struct PendingRankCapture {
        bool captured = false;
        std::uint32_t num_pages = 0u;
        std::uint32_t page_tokens = 0u;
        std::uint32_t num_layers = 0u;
        std::uint32_t kv_heads = 0u;
        std::uint32_t head_dim = 0u;
        std::uint32_t k_bytes_per_page = 0u;
        std::uint32_t v_bytes_per_page = 0u;
        ::shelf::kernel::RotG4KVCacheFormat rotg4_format{};
        std::vector<std::uint8_t> k_bytes;
        std::vector<std::uint8_t> v_bytes;
    };

    struct PendingTpCapture {
        std::uint32_t tp_size = 0u;
        std::uint32_t captured_count = 0u;
        std::vector<PendingRankCapture> ranks;
        bool has_tokens = false;
        std::vector<std::int32_t> token_ids;
        bool has_qsa = false;
        std::vector<std::int8_t> qsa_k_i8;
        std::vector<float> qsa_k_scale;
    };

    static std::uint64_t now_unix_seconds() noexcept;
    static void compute_qsa_centroid(MuseKvBankChunk& chunk);
    static float cosine_qsa_centroid(const std::vector<float>& a, const std::vector<float>& b) noexcept;
    static bool has_shared_entity_key(
        const std::vector<std::string>& a,
        const std::vector<std::string>& b) noexcept;
    void reset_capture_state_locked();
    void apply_auto_tombstone_locked(
        const MuseKvBankChunk& incoming,
        bool auto_tombstone_tag,
        float auto_tombstone_qsa_th,
        bool auto_tombstone_require_key_match);
    void rebuild_index_locked();
    static Status release_single_scratch_locked(int device_id, DeviceScratch& scratch) noexcept;
    Status release_all_device_scratch_locked() noexcept;
    Status ensure_device_scratch_locked(
        int device_id,
        std::uint32_t min_bank_pages,
        std::uint32_t min_qsa_blocks,
        std::uint32_t min_max_seq,
        std::uint32_t min_bt_stride,
        std::uint32_t min_pos_rows);
    Status unmount_all_locked(::shelf::state::PagedKVPool* fallback_pool) noexcept;
    DeviceMountState* find_mount_by_device_locked(int device_id) noexcept;
    Status mount_selected_ranks_locked(
        const std::vector<MuseKvBankMountTarget>& targets,
        const std::vector<const MuseKvBankChunk*>& selected,
        std::uint32_t prealloc_max_sequences,
        std::uint32_t prealloc_block_table_stride,
        std::uint32_t prealloc_max_batch_rows);

    mutable std::mutex mu_;
    std::atomic<bool> mount_flag_{false};
    std::atomic<bool> capture_flag_{false};
    std::atomic<std::uint32_t> mounted_tokens_{0u};

    bool capture_armed_ = false;
    std::uint64_t capture_generation_ = 0u;
    bool capture_append_ = true;
    std::uint32_t capture_start_page_ = 0u;
    std::uint32_t capture_num_pages_ = 0u;
    std::string capture_tag_;
    bool capture_auto_tombstone_tag_ = false;
    float capture_auto_tombstone_qsa_th_ = 0.0f;
    bool capture_auto_tombstone_require_key_match_ = false;
    MuseKvBankRole capture_role_ = MuseKvBankRole::User;
    std::vector<std::string> capture_entity_keys_;
    std::vector<std::int32_t> capture_explicit_tokens_;
    PendingTpCapture pending_capture_{};

    std::uint64_t next_chunk_id_ = 1u;
    std::uint64_t last_captured_chunk_id_ = 0u;
    std::uint64_t captures_completed_ = 0u;

    std::vector<MuseKvBankChunk> chunks_;
    bool index_dirty_ = true;
    std::uint32_t indexed_live_chunks_ = 0u;
    std::unordered_map<std::int32_t, std::vector<std::uint32_t>> token_to_chunks_;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> bigram_to_chunks_;

    std::array<DeviceMountState, kMaxDevices> devices_{};
    std::vector<int> active_mount_devices_;
    std::vector<std::uint64_t> mounted_chunk_ids_;
    std::uint32_t mounted_qsa_blocks_ = 0u;
};

MuseKvBankRuntime& global_muse_kv_bank() noexcept;

}
