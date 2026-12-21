#include <shelf/models/mistral5/state/graph.h>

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

}
