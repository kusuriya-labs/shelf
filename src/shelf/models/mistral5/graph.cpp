#include <shelf/models/mistral5/graph.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <utility>

namespace shelf::mistral5 {
namespace {

std::size_t pcie_common_prefix_depth(const std::string& a, const std::string& b) noexcept {
    if (a.empty() || b.empty()) return 0u;
    const std::size_t lim = std::min(a.size(), b.size());
    std::size_t depth = 0u;
    std::size_t i = 0u;
    while (i < lim && a[i] == b[i]) {
        if (a[i] == '/') ++depth;
        ++i;
    }
    return depth;
}

}  // namespace

bool use_packed_dcp_topk(bool dcp_enabled, bool sparse, std::uint32_t max_row_pos) noexcept {
    if (!dcp_enabled || !sparse || max_row_pos >= 65535u) return false;
    const char* value = std::getenv("SHELF_MISTRAL5_DCP_TOPK_PACKED");
    return value == nullptr || value[0] != '0' || value[1] != '\0';
}

Mistral5SwitchTopology4 resolve_switch_topology_4(
    const std::array<std::string, 4u>& sysfs_paths) noexcept {
    const std::array<std::array<std::uint8_t, 4u>, 3u> matchings{{
        {{0u, 1u, 2u, 3u}},
        {{0u, 2u, 1u, 3u}},
        {{0u, 3u, 1u, 2u}},
    }};
    std::size_t best_idx = 0u;
    std::size_t best_score = 0u;
    for (std::size_t m = 0u; m < 3u; ++m) {
        const auto& p = matchings[m];
        const std::size_t score =
            pcie_common_prefix_depth(sysfs_paths[p[0]], sysfs_paths[p[1]]) +
            pcie_common_prefix_depth(sysfs_paths[p[2]], sysfs_paths[p[3]]);
        if (score > best_score) {
            best_score = score;
            best_idx = m;
        }
    }
    const auto& chosen = matchings[best_idx];
    const std::uint8_t p0 = chosen[0];
    const std::uint8_t p1 = chosen[1];
    const std::uint8_t q0 = chosen[2];
    const std::uint8_t q1 = chosen[3];

    Mistral5SwitchTopology4 topo{};
    const auto depth = [&](std::uint8_t a, std::uint8_t b) {
        return pcie_common_prefix_depth(sysfs_paths[a], sysfs_paths[b]);
    };
    const std::size_t across =
        std::max({depth(p0, q0), depth(p0, q1), depth(p1, q0), depth(p1, q1)});
    topo.symmetric =
        depth(p0, p1) == depth(q0, q1) && depth(p0, p1) > across &&
        sysfs_paths[p0] != sysfs_paths[p1] && sysfs_paths[q0] != sysfs_paths[q1];
    topo.intra[p0] = p1;
    topo.intra[p1] = p0;
    topo.intra[q0] = q1;
    topo.intra[q1] = q0;
    topo.cross[p0] = q0;
    topo.cross[q0] = p0;
    topo.cross[p1] = q1;
    topo.cross[q1] = p1;
    topo.diag[p0] = q1;
    topo.diag[q1] = p0;
    topo.diag[p1] = q0;
    topo.diag[q0] = p1;
    topo.switch_id[p0] = 0u;
    topo.switch_id[p1] = 0u;
    topo.switch_id[q0] = 1u;
    topo.switch_id[q1] = 1u;
    topo.half_owner[p0] = 0u;
    topo.half_owner[q0] = 0u;
    topo.half_owner[p1] = 1u;
    topo.half_owner[q1] = 1u;
    return topo;
}

Mistral5SwitchTopology4 detect_switch_topology_4(const std::vector<int>& devices) {
    if (devices.size() != 4u) return Mistral5SwitchTopology4{};
    std::array<std::string, 4u> paths{};
    for (std::size_t r = 0u; r < 4u; ++r) {
        char bdf[64]{};
        if (hipDeviceGetPCIBusId(bdf, static_cast<int>(sizeof(bdf)), devices[r]) != hipSuccess) {
            continue;
        }
        std::string lower(bdf);
        for (char& ch : lower) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        const std::string sysfs = "/sys/bus/pci/devices/" + lower;
        char resolved[PATH_MAX]{};
        if (realpath(sysfs.c_str(), resolved) != nullptr) {
            paths[r] = resolved;
        }
    }
    return resolve_switch_topology_4(paths);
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
