#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/logical_names.h>
#include <shelf/models/common/qwen_hybrid/tensor_partition.h>
#include <shelf/weights/tensor_partition.h>

#include <cstdint>
#include <string>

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
    bool shard_shared_expert = false;
};

inline bool qwen4_shared_expert_shardable(std::uint64_t shared_intermediate,
                                          std::uint32_t tp_size) noexcept {
    return tp_size > 1u && shared_intermediate >= 128ull * tp_size &&
           (shared_intermediate % 128ull) == 0u;
}

inline bool qwen4_should_shard_shared_expert(std::uint32_t tp_size,
                                             std::uint32_t ep_size,
                                             std::uint32_t backbone_tp_size) noexcept {
    const std::uint32_t eff_ep = ep_size == 0u ? 1u : ep_size;
    const std::uint32_t eff_bb = backbone_tp_size != 0u ? backbone_tp_size : tp_size;
    return (tp_size > 1u && eff_ep == 1u) ||
           (tp_size == 1u && eff_ep > 1u && eff_bb == eff_ep);
}

inline bool qwen4_layer_owns_shared_expert(std::size_t layer_index,
                                           bool shared_sharded,
                                           std::uint32_t tp_rank,
                                           bool ep_enabled,
                                           std::uint32_t ep_size,
                                           std::uint32_t ep_rank,
                                           std::uint32_t expert_tp_size) noexcept {
    if (shared_sharded) return true;
    const std::uint32_t eff_ep = ep_size == 0u ? 1u : ep_size;
    if (ep_enabled && eff_ep >= 2u && expert_tp_size == 1u) {
        return (static_cast<std::uint32_t>(layer_index) % eff_ep) == ep_rank;
    }
    return tp_rank == 0u;
}

inline void qwen4_shared_expert_slice(std::uint64_t shared_intermediate,
                                      std::uint32_t tp_size,
                                      std::uint32_t tp_rank,
                                      std::size_t layer_index,
                                      std::uint64_t& out_offset,
                                      std::uint64_t& out_extent) noexcept {
    const std::uint64_t total_blocks = shared_intermediate / 128ull;
    const std::uint64_t base = total_blocks / tp_size;
    const std::uint64_t rem = total_blocks % tp_size;
    const std::uint64_t rot =
        (tp_rank + tp_size - static_cast<std::uint32_t>(layer_index % tp_size)) % tp_size;
    const std::uint64_t before = rot * base + (rot < rem ? rot : rem);
    const std::uint64_t here = base + (rot < rem ? 1ull : 0ull);
    out_offset = before * 128ull;
    out_extent = here * 128ull;
}

inline Status add_qwen4_shared_expert_partitions(
    ::shelf::weights::TensorPartitionPlan& plan,
    const Qwen4TextConfig& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    const std::string& prefix,
    std::size_t layer_index) {
    std::uint64_t offset = 0u;
    std::uint64_t extent = 0u;
    qwen4_shared_expert_slice(config.ffn.shared_expert_intermediate_size,
                              tp_size, tp_rank, layer_index, offset, extent);
    const std::int64_t hidden = static_cast<std::int64_t>(config.hidden_size);
    const std::int64_t shared =
        static_cast<std::int64_t>(config.ffn.shared_expert_intermediate_size);
    const auto add_one = [&](const std::string& name, std::int32_t axis,
                             std::int64_t rows, std::int64_t cols) -> Status {
        ::shelf::weights::TensorPartitionDesc desc;
        desc.axis = axis;
        desc.index = tp_rank;
        desc.count = tp_size;
        desc.global_shape = {rows, cols};
        desc.ranges = {::shelf::weights::TensorPartitionRange{offset, extent}};
        Status valid = ::shelf::weights::validate_tensor_partition(desc);
        if (!valid.ok()) return valid;
        plan.tensors.emplace(name, std::move(desc));
        return Status::make_ok();
    };
    Status st = add_one(prefix + "mlp.shared_expert.gate_proj.weight", 0, shared, hidden);
    if (!st.ok()) return st;
    st = add_one(prefix + "mlp.shared_expert.up_proj.weight", 0, shared, hidden);
    if (!st.ok()) return st;
    return add_one(prefix + "mlp.shared_expert.down_proj.weight", 1, hidden, shared);
}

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
    const bool shard_shared =
        request.shard_shared_expert && backbone_tp_size > 1u &&
        qwen4_shared_expert_shardable(config.ffn.shared_expert_intermediate_size,
                                      backbone_tp_size);
    if (backbone_tp_size > 1u) {
        auto body_result =
            qwen_hybrid::build_hybrid_partition(config, backbone_tp_size, backbone_tp_rank);
        if (!body_result.ok()) return body_result.status();
        const qwen_hybrid::HybridPartition& body = body_result.value();
        for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
            Status st = qwen_hybrid::add_hybrid_layer_partitions(
                plan, body, layer_prefix(layer), qwen_hybrid::layer_is_gdn(config, layer));
            if (!st.ok()) return st;
            if (shard_shared) {
                st = add_qwen4_shared_expert_partitions(
                    plan, config, backbone_tp_size, backbone_tp_rank,
                    layer_prefix(layer), layer);
                if (!st.ok()) return st;
            }
        }
        if (request.shard_mtp) {
            Status st =
                qwen_hybrid::add_hybrid_layer_partitions(plan, body, "mtp.layers.0.", false);
            if (!st.ok()) return st;
            if (shard_shared) {
                st = add_qwen4_shared_expert_partitions(
                    plan, config, backbone_tp_size, backbone_tp_rank,
                    "mtp.layers.0.", 0u);
                if (!st.ok()) return st;
            }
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
