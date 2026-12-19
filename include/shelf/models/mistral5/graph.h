#pragma once

#include <shelf/core/status.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/slot_pool.h>

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace shelf::mistral5 {

inline constexpr std::uint32_t kMistral5GraphMaxRows = 4u;
inline constexpr std::uint32_t kMistral5P2pRingSlots = 4u;
inline constexpr std::uint32_t kMistral5P2pMaxBarriers = 4096u;

// 最大の行位置は 0 起算。系列長 65536 以上では従来の転送形式を使う。
bool use_packed_dcp_topk(bool dcp_enabled, bool sparse, std::uint32_t max_row_pos) noexcept;

inline constexpr std::uint32_t kGraphModeAllLogitsBit = 1u << 0u;
inline constexpr std::uint32_t kGraphModeArgmaxBit = 1u << 1u;
inline constexpr std::uint32_t kGraphModeDcpSparseTopkBit = 1u << 2u;
inline constexpr std::uint32_t kGraphModeGdpSnapshotBit = 1u << 3u;
inline constexpr std::uint32_t kGraphModeMtpDraftBit = 1u << 4u;
inline constexpr std::uint32_t kGraphModeMtpTop2Bit = 1u << 5u;
inline constexpr std::uint32_t kGraphModeMtpGatherLastBit = 1u << 6u;
inline constexpr std::uint32_t kGraphModeSkipLogitsBit = 1u << 7u;
inline constexpr std::uint32_t kGraphModeDcpPackedTopkBit = 1u << 8u;

struct alignas(16) Mistral5BatchDescriptor {
    std::uint32_t num_rows = 0u;
    std::uint32_t num_lanes = 0u;
    std::uint32_t max_row_pos = 0u;
    std::uint32_t max_local_len = 0u;
    std::uint32_t graph_mode = 0u;
    std::uint32_t pad0 = 0u;
    std::uint32_t pad1 = 0u;
    std::uint32_t pad2 = 0u;
    std::int32_t token_ids[kMistral5MaxBatchRows] = {};
    std::uint32_t row_slot[kMistral5MaxBatchRows] = {};
    std::uint32_t row_pos[kMistral5MaxBatchRows] = {};
    std::uint32_t lane_slot[kMistral5MaxConcurrentRequests] = {};
    std::uint32_t lane_row_start[kMistral5MaxConcurrentRequests] = {};
    std::uint32_t lane_row_count[kMistral5MaxConcurrentRequests] = {};
    std::uint32_t lane_last_row[kMistral5MaxConcurrentRequests] = {};
    std::uint32_t lane_gdp_ring_idx[kMistral5MaxConcurrentRequests] = {};
};

struct alignas(16) Mistral5StepDescriptor {
    std::uint32_t base_pos = 0u;
    std::uint32_t seq_len = 0u;
    std::uint32_t active_batch = 0u;
    std::uint32_t dcp_owned_tokens = 0u;
    std::uint32_t dsa_need_topk = 0u;
    std::uint32_t graph_mode = 0u;
    std::uint32_t pad0 = 0u;
    std::uint32_t pad1 = 0u;
    std::int32_t token_ids[kMistral5GraphMaxRows] = {};
};

static_assert(sizeof(Mistral5StepDescriptor) == 48u, "Mistral5StepDescriptor must remain compact");

struct Mistral5SwitchTopology4 {
    bool symmetric = false;
    std::array<std::uint8_t, 4u> intra{1u, 0u, 3u, 2u};
    std::array<std::uint8_t, 4u> cross{2u, 3u, 0u, 1u};
    std::array<std::uint8_t, 4u> diag{3u, 2u, 1u, 0u};
    std::array<std::uint8_t, 4u> switch_id{0u, 0u, 1u, 1u};
    std::array<std::uint8_t, 4u> half_owner{0u, 1u, 0u, 1u};
};

Mistral5SwitchTopology4 resolve_switch_topology_4(
    const std::array<std::string, 4u>& sysfs_paths) noexcept;

Mistral5SwitchTopology4 detect_switch_topology_4(const std::vector<int>& devices);

Mistral5StepDescriptor make_step_descriptor(
    std::span<const std::int32_t> tokens,
    std::uint32_t base_pos,
    const DcpPagePlan& dcp,
    std::uint32_t dsa_topk,
    std::uint32_t graph_mode) noexcept;

struct Mistral5GraphKey {
    std::uint32_t rows = 0u;
    std::uint32_t graph_mode = 0u;
    bool dcp_enabled = false;
    std::uint32_t num_lanes = 1u;
    bool batched = false;

    bool operator==(const Mistral5GraphKey&) const noexcept = default;
};

Mistral5GraphKey make_graph_key(
    std::uint32_t rows,
    bool all_logits,
    bool include_argmax,
    bool dcp_enabled,
    bool dcp_sparse_topk,
    bool gdp_snapshot = false,
    bool mtp_draft = false,
    bool mtp_top2 = false,
    std::uint32_t num_lanes = 1u,
    bool batched = false,
    bool mtp_gather_last = false,
    bool skip_logits_store = false,
    bool dcp_packed_topk = false) noexcept;

struct Mistral5GraphEntry {
    Mistral5GraphKey key{};
    std::array<hipGraphExec_t, 4u> exec{};
    std::array<int, 4u> device_ids{};
    std::uint32_t tp_size = 0u;
    std::uint64_t last_use = 0u;
};

class Mistral5GraphCache {
public:
    Mistral5GraphCache() = default;
    ~Mistral5GraphCache();

    Mistral5GraphCache(const Mistral5GraphCache&) = delete;
    Mistral5GraphCache& operator=(const Mistral5GraphCache&) = delete;

    Mistral5GraphEntry* find(const Mistral5GraphKey& key) noexcept;
    const Mistral5GraphEntry* find(const Mistral5GraphKey& key) const noexcept;
    void prepare_insert() { entries_.reserve(entries_.size() + 1u); }
    Mistral5GraphEntry& insert(Mistral5GraphEntry&& entry);
    Status invalidate_and_destroy() noexcept;

    std::size_t size() const noexcept { return entries_.size(); }
    std::uint64_t captures() const noexcept { return captures_; }
    std::uint64_t replays() const noexcept { return replays_; }
    std::uint64_t fallbacks() const noexcept { return fallbacks_; }
    bool is_capture_disabled() const noexcept { return capture_disabled_; }

    void record_replay(Mistral5GraphEntry& entry) noexcept {
        ++replays_;
        entry.last_use = captures_ + replays_;
    }
    void record_fallback() noexcept { ++fallbacks_; }
    void disable_capture() noexcept { capture_disabled_ = true; }

private:
    std::vector<Mistral5GraphEntry> entries_;
    std::uint64_t captures_ = 0u;
    std::uint64_t replays_ = 0u;
    std::uint64_t fallbacks_ = 0u;
    bool capture_disabled_ = false;
};

}  // namespace shelf::mistral5
