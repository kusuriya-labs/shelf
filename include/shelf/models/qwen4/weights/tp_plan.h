#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/logical_names.h>
#include <shelf/models/common/qwen_hybrid/tensor_partition.h>
#include <shelf/weights/tensor_partition.h>

#include <cstdint>

namespace shelf {
namespace qwen4 {

// The tensor-parallel layout of one Qwen4 checkpoint. Both checkpoint contracts share the
// backbone partition and the per-layer tensor names; the routed expert plane is handled by
// the encoding-specific loader and does not change the plan.
//
// `shard_mtp` and `shard_lm_head` stay explicit because the two contracts enable them from
// different call sites; the caller passes the already-resolved flags.

struct Qwen4TpPlanRequest {
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
    std::uint32_t backbone_tp_size = 0;
    std::uint32_t backbone_tp_rank = 0;
    std::uint32_t lm_head_tp_size = 0;
    std::uint32_t lm_head_tp_rank = 0;
    bool shard_lm_head = false;
    bool shard_mtp = false;
};

inline Result<::shelf::weights::TensorPartitionPlan> build_qwen4_tp_plan(
    const Qwen4TextConfig& config, const Qwen4TpPlanRequest& request) {
    std::uint32_t backbone_tp_size = request.backbone_tp_size;
    std::uint32_t backbone_tp_rank = request.backbone_tp_rank;
    if (backbone_tp_size == 0u) {
        backbone_tp_size = request.tp_size;
        backbone_tp_rank = request.tp_rank;
    }
    std::uint32_t lm_head_tp_size = request.lm_head_tp_size;
    std::uint32_t lm_head_tp_rank = request.lm_head_tp_rank;
    if (lm_head_tp_size == 0u) {
        lm_head_tp_size = backbone_tp_size;
        lm_head_tp_rank = backbone_tp_rank;
    }
    ::shelf::weights::TensorPartitionPlan plan;
    plan.tp_size = backbone_tp_size;
    plan.tp_rank = backbone_tp_rank;
    if (request.tp_size != 1u && request.tp_size != 2u && request.tp_size != 4u) {
        return Status::unsupported("Qwen4 routed expert TP supports 1, 2 or 4", __FILE__,
                                   __LINE__);
    }
    if (backbone_tp_size != 1u && backbone_tp_size != 2u && backbone_tp_size != 4u) {
        return Status::unsupported("Qwen4 backbone TP supports 1, 2 or 4", __FILE__,
                                   __LINE__);
    }
    if (request.tp_rank >= request.tp_size || backbone_tp_rank >= backbone_tp_size)
        return Status::invalid_argument("Qwen4 TP rank out of range", __FILE__, __LINE__);
    if (lm_head_tp_size != 1u && lm_head_tp_size != 2u && lm_head_tp_size != 4u) {
        return Status::unsupported("Qwen4 lm_head TP supports 1, 2 or 4", __FILE__,
                                   __LINE__);
    }
    if (lm_head_tp_rank >= lm_head_tp_size) {
        return Status::invalid_argument("Qwen4 lm_head tp_rank out of range", __FILE__,
                                        __LINE__);
    }
    if (backbone_tp_size == 1u && (!request.shard_lm_head || lm_head_tp_size == 1u)) {
        return plan;
    }
    if (backbone_tp_size > 1u) {
        auto body_result =
            qwen_hybrid::build_hybrid_partition(config, backbone_tp_size, backbone_tp_rank);
        if (!body_result.ok()) return body_result.status();
        const qwen_hybrid::HybridPartition& body = body_result.value();
        for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
            Status st = qwen_hybrid::add_hybrid_layer_partitions(
                plan, body, layer_prefix(layer), qwen_hybrid::layer_is_gdn(config, layer));
            if (!st.ok()) return st;
        }
        if (request.shard_mtp) {
            Status st =
                qwen_hybrid::add_hybrid_layer_partitions(plan, body, "mtp.layers.0.", false);
            if (!st.ok()) return st;
        }
    }
    if (request.shard_lm_head && lm_head_tp_size > 1u) {
        Status st = qwen_hybrid::add_lm_head_partitions(
            plan, config, lm_head_tp_size, lm_head_tp_rank);
        if (!st.ok()) return st;
    }
    return plan;
}

}  // namespace qwen4
}  // namespace shelf
