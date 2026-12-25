#pragma once

#include <shelf/inference/prefix/prefix_kv_cache.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/runtime/tp/tp_batch_hook.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/state_pool.h>
#include <shelf/runtime/kv_tier_adapter.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace shelf {
namespace runtime {

struct Executor;

using ::shelf::inference::prefix::CheckpointAutoBound;
using ::shelf::inference::prefix::CheckpointAutoPlan;
using ::shelf::inference::prefix::CheckpointAutoRequest;
using ::shelf::inference::prefix::PrefixCachePolicy;
using ::shelf::inference::prefix::PrefixKVStore;
using ::shelf::inference::prefix::checkpoint_auto_bound_name;
using ::shelf::inference::prefix::parse_prefix_cache_policy;
using ::shelf::inference::prefix::prefix_cache_policy_name;
using ::shelf::inference::prefix::resolve_prefix_cache_checkpoints;
using ::shelf::state::PageId;

enum class PrefixCacheStrategy : uint8_t {
    Radix = 0,
    Slot = 1,
};

struct PrefixCacheConfig {
    uint32_t checkpoints = 0;
    uint32_t capture_slots = 0;
    uint32_t min_prefix_tokens = 64;
    uint32_t save_interval = ::shelf::inference::prefix::kDefaultPrefixSaveInterval;
    uint32_t spec_ring_bytes = 0;
    PrefixCacheStrategy strategy = PrefixCacheStrategy::Radix;
    PrefixCachePolicy policy = PrefixCachePolicy::Geometric;
    uint32_t slot_count = 0;
    uint32_t auto_max_concurrent_requests = 1;
    uint32_t auto_max_seq_len = 32768;
    uint64_t auto_available_host_ram_bytes = 0;
    std::string kv_tier_dir;
    uint64_t kv_tier_l2_bytes = 1024ull * 1024ull * 1024ull;
    uint64_t kv_tier_l3_bytes = 8ull * 1024ull * 1024ull * 1024ull;
    uint64_t kv_tier_tenant_id = 0u;
    uint64_t kv_tier_shared_namespace = 0u;
    bool kv_tier_two_hit_admission = false;
    bool kv_tier_cleanup_l3_on_drop = false;
    std::shared_ptr<KvTierAdapter> shared_kv_tier;
    std::string model_dir;
    std::string draft_model_dir;
};

inline constexpr uint32_t kInvalidReuseSlot = 0xFFFFFFFFu;

struct PrefixCacheBytes {
    std::size_t state = 0;
    std::size_t extra_state = 0;
    std::size_t state_slot = 0;

    std::size_t total() const noexcept { return state + extra_state; }
};

PrefixCacheBytes prefix_cache_bytes(
    const PrefixCacheConfig& config,
    const GdnStatePoolLayout& layout,
    const ::shelf::state::QsaKeyStatePoolLayout* qsa = nullptr,
    const ::shelf::state::PleConvStatePoolLayout* ple_conv = nullptr) noexcept;

struct SpecRingRef {
    const bf16_t* k = nullptr;
    const bf16_t* v = nullptr;
    uint32_t length = 0;
    uint32_t next_position = 0;

    bool valid() const noexcept { return k != nullptr && v != nullptr; }
};

struct SpecRingOut {
    bf16_t* k = nullptr;
    bf16_t* v = nullptr;
    uint32_t length = 0;
    uint32_t next_position = 0;

    bool valid() const noexcept { return k != nullptr && v != nullptr; }
};

struct PrefixHit {
    uint64_t entry_id = 0;
    uint32_t state_position = 0;
    uint32_t match_tokens = 0;
    uint32_t ring_length = 0;
    uint32_t ring_next_position = 0;
    uint32_t slot = kInvalidReuseSlot;

    bool hit() const noexcept { return entry_id != 0; }

    uint32_t junction_position(const PrefixCacheConfig& config, uint32_t restored,
                               uint32_t input_len) const noexcept {
        if (config.strategy != PrefixCacheStrategy::Radix || match_tokens < config.min_prefix_tokens ||
            match_tokens <= restored || match_tokens >= input_len) return 0u;
        return match_tokens;
    }

    bool ring_covers_state() const noexcept {
        return ring_length != 0 && ring_next_position == state_position;
    }
};

struct PrefixCacheStats {
    uint64_t saves = 0;
    uint64_t input_boundary_saves = 0;
    uint64_t output_tail_saves = 0;
    uint64_t skipped_too_short = 0;
    uint64_t skipped_too_large = 0;
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t restores = 0;
    uint64_t captures_started = 0;
    uint64_t captures_cancelled = 0;
    uint64_t entries_evicted = 0;
    uint64_t entries_pruned = 0;
    uint64_t pages_evicted = 0;
    uint32_t entries = 0;
    uint32_t used_pages = 0;
    uint32_t radix_nodes = 0;
    uint32_t captures_active = 0;
    uint64_t tier_offloads = 0;
    uint64_t tier_hits = 0;
    uint64_t tier_restores = 0;
};

using CaptureId = uint32_t;

inline constexpr CaptureId kInvalidCapture = 0;

class PrefixCache;

struct PrefixCacheRankContext {
    PagedKVPool* active_kv = nullptr;
    GdnStatePool* active_state = nullptr;
    gpu::GpuArena* arena = nullptr;
    hipStream_t stream = nullptr;
    int device = 0;
    ::shelf::state::QsaKeyStatePool* active_qsa = nullptr;
    ::shelf::state::PleConvStatePool* active_ple_conv = nullptr;
    ::shelf::state::StatePoolSet* state_pools = nullptr;
};

class FamilyPrefixState;

struct PrefixStateBindings {
    PagedKVPool* kv = nullptr;
    GdnStatePool* gdn = nullptr;
    ::shelf::state::QsaKeyStatePool* qsa = nullptr;
    ::shelf::state::PleConvStatePool* ple = nullptr;
    bool model_uses_qsa = false;
    bool model_uses_ple_conv = false;
    bool needs_history_restore = false;
    uint64_t execution_tag = 0;
    ::shelf::state::StatePoolSet* state_pools = nullptr;
};

Result<PrefixStateBindings> make_prefix_state_bindings(const Executor& executor);

Status validate_prefix_state(const PrefixStateBindings& bindings);

class PrefixCache {
 public:
    static Result<PrefixCache> create(
        gpu::GpuArena& arena,
        const PrefixStateBindings& bindings,
        const PrefixCacheConfig& config,
        const std::vector<PrefixCacheRankContext>& extra_ranks = {});

    PrefixCache(PrefixCache&&) noexcept;
    PrefixCache& operator=(PrefixCache&&) noexcept;
    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;
    ~PrefixCache();

    Status set_tp_hook(TpBatchHook* hook) noexcept;

    Status shutdown() noexcept;

    PrefixHit lookup(const std::vector<uint32_t>& tokens,
                     uint32_t max_position = 0xFFFFFFFFu);

    PrefixCacheStrategy strategy() const noexcept { return config_.strategy; }

    PrefixCachePolicy policy() const noexcept { return config_.policy; }

    uint32_t checkpoints() const noexcept { return resolved_plan_.checkpoints; }

    bool checkpoints_auto() const noexcept { return resolved_plan_.is_auto; }

    const CheckpointAutoPlan& checkpoint_plan() const noexcept { return resolved_plan_; }

    uint32_t save_interval() const noexcept { return config_.save_interval; }

    uint32_t min_prefix_tokens() const noexcept { return config_.min_prefix_tokens; }

    uint32_t page_tokens() const noexcept { return page_tokens_; }

    uint32_t junction_position(const PrefixHit& hit, uint32_t restored, uint32_t input_len) const noexcept {
        return hit.junction_position(config_, restored, input_len);
    }

    uint32_t capture_slots() const noexcept;

    ::shelf::state::StatePoolSet* capture_state_pools(uint32_t rank) noexcept;

    Status capture_pools(
        uint32_t rank,
        GdnStatePool*& gdn,
        ::shelf::state::QsaKeyStatePool*& qsa,
        ::shelf::state::PleConvStatePool*& ple) noexcept;

    uint32_t reuse_slot_count() const noexcept {
        return slots_ ? static_cast<uint32_t>(slots_->slots.size()) : 0u;
    }

    uint32_t reserve_reuse_slot(uint64_t owner, const PrefixHit& hit) noexcept;

    void release_reuse_slot(uint64_t owner) noexcept;

    Status save_slot_boundary(uint64_t owner,
                              const PagedSequenceState& seq,
                              const std::vector<uint32_t>& tokens,
                              uint32_t input_len,
                              hipStream_t stream,
                              const SpecRingRef* ring = nullptr);

    // prompt_end: this is the last page boundary of the prompt.
    Status save_input_boundary(
        const PagedSequenceState& seq,
        const std::vector<uint32_t>& tokens,
        uint32_t input_len,
        hipStream_t stream,
        const SpecRingRef* ring = nullptr,
        bool prompt_end = false);

    Result<CaptureId> begin_capture(const PagedSequenceState& seq, hipStream_t stream = nullptr);

    Result<CaptureId> acquire_prefill_capture(const PagedSequenceState& seq);

    Result<uint32_t> capture_slot_for(CaptureId capture, const PagedSequenceState& seq) noexcept;

    void reset_capture_boundary(CaptureId capture, const PagedSequenceState& seq) noexcept;

    Status capture_boundary(
        CaptureId capture,
        const PagedSequenceState& seq,
        hipStream_t stream);

    Status cancel_capture(CaptureId capture);

    Status save_captured_boundary(
        CaptureId capture,
        const PagedSequenceState& seq,
        const std::vector<uint32_t>& tokens,
        uint32_t boundary,
        hipStream_t stream,
        const SpecRingRef* ring = nullptr);

    Status save_output_tail(
        CaptureId capture,
        const PagedSequenceState& seq,
        const std::vector<uint32_t>& tokens,
        uint32_t position,
        hipStream_t stream,
        const SpecRingRef* ring = nullptr);

    Status restore(
        uint64_t entry_id,
        PagedSequenceState& dst,
        hipStream_t stream,
        SpecRingOut* ring = nullptr,
        uint8_t* source_tier = nullptr);

    Result<bool> try_restore(
        uint64_t entry_id,
        PagedSequenceState& dst,
        hipStream_t stream,
        SpecRingOut* ring = nullptr,
        uint8_t* source_tier = nullptr);

    PrefixCacheStats stats() const noexcept;

    std::size_t reserved_bytes() const noexcept;

    bool kv_tier_active() const noexcept { return kv_tier_ != nullptr; }

    Result<std::size_t> drain_tier_l2_to_l3();

    Status evict_all_hot(hipStream_t stream = nullptr);

    Result<KvTierStats> kv_tier_stats() const;

    std::shared_ptr<KvTierAdapter> kv_tier_adapter() const noexcept { return kv_tier_; }

 private:
    PrefixCache() = default;

    struct TierHitRecord {
        bool exact = false;
        uint64_t entry_id = 0u;
        std::vector<uint32_t> tokens;
        std::vector<std::array<uint8_t, 32>> chunk_keys;
        uint32_t matched_pages = 0u;
        uint32_t state_position = 0u;
    };

    struct CaptureState {
        bool active = false;
        uint32_t generation = 0;
        SequenceSlotId seq_slot = ::shelf::state::kInvalidSlot;
        uint32_t seq_generation = 0;
        uint32_t state_slot = 0;
        uint32_t last_boundary = 0;
    };

    CaptureState* resolve_capture(CaptureId capture,
                                  const PagedSequenceState* seq);

    Result<bool> commit_captured_checkpoint(
        CaptureState& state,
        const PagedSequenceState& seq,
        std::span<const uint32_t> saved_tokens,
        uint32_t boundary,
        hipStream_t stream,
        const SpecRingRef* ring,
        bool ignore_short_prefix);

    Result<uint32_t> acquire_state_slot(hipStream_t stream);
    Result<uint32_t> acquire_state_slot_for_save(std::span<const uint32_t> tokens,
                                                 uint32_t position,
                                                 hipStream_t stream,
                                                 bool prompt_end);

    Status offload_to_tier(
        const PagedSequenceState& seq,
        std::span<const uint32_t> tokens,
        uint32_t position,
        uint32_t check_slot,
        hipStream_t stream);

    Result<bool> restore_from_tier(
        uint64_t entry_id,
        PagedSequenceState& dst,
        hipStream_t stream,
        SpecRingOut* ring,
        uint8_t* source_tier = nullptr);

    struct AuxSlot {
        uint32_t check_slot = 0;
        uint32_t reuse_slot = kInvalidReuseSlot;
    };

    struct ReuseSlot {
        uint64_t entry_id = 0;
        uint64_t payload = 0;
        uint64_t last_used = 0;
        uint64_t owner = 0;
        bool reserved = false;
    };

    struct SlotTable {
        std::vector<ReuseSlot> slots;
        uint64_t clock = 0;
    };

    std::shared_ptr<SlotTable> slots_;

    struct AuxTable {
        std::unordered_map<uint64_t, AuxSlot> slots;
        uint64_t next = 1;
    };

    std::unique_ptr<FamilyPrefixState> state_;
    std::unique_ptr<PrefixKVStore> kv_;
    std::shared_ptr<AuxTable> aux_;
    std::shared_ptr<KvTierAdapter> kv_tier_;
    ::shelf::state::ColdPageCodec cold_codec_;
    uint64_t exact_tier_namespace_ = 0;
    uint64_t exact_tier_tag_ = 0;
    uint64_t kv_tier_state_tag_ = 0u;
    std::vector<TierHitRecord> tier_hits_;
    uint64_t next_tier_entry_id_ = 1u;
    TpBatchHook* tp_hook_ = nullptr;
    PrefixCacheConfig config_;
    CheckpointAutoPlan resolved_plan_;
    uint32_t page_tokens_ = 16;
    std::vector<CaptureState> captures_;
    PrefixCacheStats stats_;
};

}  // namespace runtime
}  // namespace shelf
