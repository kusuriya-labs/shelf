#include <shelf/models/mistral5/graph.h>

#include <algorithm>
#include <cstdlib>
#include <utility>

namespace shelf::mistral5 {

bool use_packed_dcp_topk(bool dcp_enabled, bool sparse, std::uint32_t max_row_pos) noexcept {
    if (!dcp_enabled || !sparse || max_row_pos >= 65535u) return false;
    const char* value = std::getenv("SHELF_MISTRAL5_DCP_TOPK_PACKED");
    return value == nullptr || value[0] != '0' || value[1] != '\0';
}

Mistral5StepDescriptor make_step_descriptor(
    std::span<const std::int32_t> tokens,
    std::uint32_t base_pos,
    const DcpPagePlan& dcp,
    std::uint32_t dsa_topk,
    std::uint32_t graph_mode) noexcept {
    Mistral5StepDescriptor desc{};
    const std::uint32_t rows = static_cast<std::uint32_t>(
        std::min<std::size_t>(tokens.size(), kMistral5GraphMaxRows));
    desc.base_pos = base_pos;
    desc.seq_len = base_pos + rows;
    desc.active_batch = rows;
    desc.dcp_owned_tokens = dcp_local_valid_len(
        desc.seq_len, dcp.dcp_rank, dcp.dcp_world, dcp.page_size);
    desc.dsa_need_topk = (!dcp.enabled || (desc.seq_len > dsa_topk)) ? 1u : 0u;
    desc.graph_mode = graph_mode;
    for (std::uint32_t i = 0u; i < rows; ++i) {
        desc.token_ids[i] = tokens[i];
    }
    return desc;
}

Mistral5GraphKey make_graph_key(
    std::uint32_t rows,
    bool all_logits,
    bool include_argmax,
    bool dcp_enabled,
    bool dcp_sparse_topk,
    bool gdp_snapshot,
    bool mtp_draft,
    bool mtp_top2,
    std::uint32_t num_lanes,
    bool batched,
    bool mtp_gather_last,
    bool skip_logits_store,
    bool dcp_packed_topk) noexcept {
    Mistral5GraphKey k{};
    k.rows = rows;
    k.graph_mode = (all_logits ? kGraphModeAllLogitsBit : 0u) |
                   (include_argmax ? kGraphModeArgmaxBit : 0u) |
                   (dcp_sparse_topk ? kGraphModeDcpSparseTopkBit : 0u) |
                   (gdp_snapshot ? kGraphModeGdpSnapshotBit : 0u) |
                   (mtp_draft ? kGraphModeMtpDraftBit : 0u) |
                   (mtp_top2 ? kGraphModeMtpTop2Bit : 0u) |
                   (mtp_gather_last ? kGraphModeMtpGatherLastBit : 0u) |
                   (skip_logits_store ? kGraphModeSkipLogitsBit : 0u) |
                   ((dcp_enabled && dcp_sparse_topk && dcp_packed_topk) ? kGraphModeDcpPackedTopkBit : 0u);
    k.dcp_enabled = dcp_enabled;
    k.num_lanes = num_lanes;
    k.batched = batched;
    return k;
}

Mistral5GraphCache::~Mistral5GraphCache() {
    (void)invalidate_and_destroy();
}

Mistral5GraphEntry* Mistral5GraphCache::find(const Mistral5GraphKey& key) noexcept {
    for (auto& e : entries_) {
        if (e.key == key) return &e;
    }
    return nullptr;
}

const Mistral5GraphEntry* Mistral5GraphCache::find(const Mistral5GraphKey& key) const noexcept {
    for (const auto& e : entries_) {
        if (e.key == key) return &e;
    }
    return nullptr;
}

Mistral5GraphEntry& Mistral5GraphCache::insert(Mistral5GraphEntry&& entry) {
    constexpr std::size_t kMaxGraphEntries = 96u;
    entry.last_use = captures_ + replays_ + 1u;
    for (auto& e : entries_) {
        if (e.key == entry.key) {
            for (std::uint32_t r = 0u; r < e.tp_size && r < 4u; ++r) {
                if (e.exec[r] != nullptr) {
                    (void)hipSetDevice(e.device_ids[r]);
                    (void)hipGraphExecDestroy(e.exec[r]);
                    e.exec[r] = nullptr;
                }
            }
            e = std::move(entry);
            ++captures_;
            return e;
        }
    }
    if (entries_.size() >= kMaxGraphEntries) {
        std::size_t victim = 0u;
        for (std::size_t i = 1u; i < entries_.size(); ++i) {
            if (entries_[i].last_use < entries_[victim].last_use) victim = i;
        }
        auto& e = entries_[victim];
        for (std::uint32_t r = 0u; r < e.tp_size && r < 4u; ++r) {
            if (e.exec[r] != nullptr) {
                (void)hipSetDevice(e.device_ids[r]);
                (void)hipGraphExecDestroy(e.exec[r]);
                e.exec[r] = nullptr;
            }
        }
        e = std::move(entry);
        ++captures_;
        return e;
    }
    entries_.push_back(std::move(entry));
    ++captures_;
    return entries_.back();
}

Status Mistral5GraphCache::invalidate_and_destroy() noexcept {
    Status first_err = Status::make_ok();
    for (auto& e : entries_) {
        for (std::uint32_t r = 0u; r < e.tp_size && r < 4u; ++r) {
            if (e.exec[r] != nullptr) {
                (void)hipSetDevice(e.device_ids[r]);
                const hipError_t err = hipGraphExecDestroy(e.exec[r]);
                if (err != hipSuccess && first_err.ok()) {
                    first_err = Status::hip_error(
                        "mistral5: hipGraphExecDestroy failed",
                        hipGetErrorString(err), __FILE__, __LINE__);
                }
                e.exec[r] = nullptr;
            }
        }
    }
    entries_.clear();
    return first_err;
}

}  // namespace shelf::mistral5
