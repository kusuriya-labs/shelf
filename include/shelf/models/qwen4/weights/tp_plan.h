#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/tensor_partition.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/logical_names.h>
#include <shelf/runtime/tp/parallel_topology.h>
#include <shelf/weights/tensor_partition.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4 {

struct Qwen4TpPlanRequest {
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
    std::uint32_t lm_head_tp_size = 0;
    std::uint32_t lm_head_tp_rank = 0;
    bool shard_lm_head = false;
    bool shard_mtp = false;
    bool shard_shared_expert = false;
};

struct Qwen4BodyPartition {
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
    std::uint32_t kv_replication = 1;
    std::uint32_t kv_rank = 0;

    std::uint64_t hidden = 0;
    std::uint64_t attention_head_dim = 0;

    std::uint64_t query_heads = 0;
    std::uint64_t key_value_heads = 0;
    std::uint64_t query_features = 0;
    std::uint64_t key_value_features = 0;
    std::uint64_t local_query_heads = 0;
    std::uint64_t local_key_value_heads = 0;
    std::uint64_t local_query_features = 0;
    std::uint64_t local_key_value_features = 0;

    std::uint64_t gdn_key_heads = 0;
    std::uint64_t gdn_value_heads = 0;
    std::uint64_t gdn_key_head_dim = 0;
    std::uint64_t gdn_value_head_dim = 0;
    std::uint64_t gdn_conv_kernel = 0;
    std::uint64_t gdn_key_features = 0;
    std::uint64_t gdn_value_features = 0;
    std::uint64_t gdn_conv_features = 0;
    std::uint64_t local_gdn_key_heads = 0;
    std::uint64_t local_gdn_value_heads = 0;
    std::uint64_t local_gdn_key_features = 0;
    std::uint64_t local_gdn_value_features = 0;

    bool has_gdn = false;
    bool has_full_attention = false;
};

inline Result<Qwen4BodyPartition> build_qwen4_body_partition(
    const Qwen4TextConfig& config, std::uint32_t tp_size, std::uint32_t tp_rank) {
    if (!::shelf::runtime::is_power_of_two_degree(tp_size)) {
        return Status::unsupported(
            "tp_size must be a power of two (1, 2, 4, 8, ...)", __FILE__, __LINE__);
    }
    if (tp_rank >= tp_size) {
        return Status::invalid_argument("tp_rank out of range", __FILE__, __LINE__);
    }
    if (config.num_hidden_layers == 0 || config.hidden_size == 0) {
        return Status::invalid_argument("invalid qwen4 config geometry", __FILE__, __LINE__);
    }

    Qwen4BodyPartition p;
    p.tp_size = tp_size;
    p.tp_rank = tp_rank;
    for (std::size_t l = 0; l < config.num_hidden_layers; ++l) {
        if (layer_is_gdn(config, l)) p.has_gdn = true;
        else p.has_full_attention = true;
    }

    p.hidden = config.hidden_size;
    p.attention_head_dim = config.attention_head_dim;
    p.query_heads = config.num_attention_heads;
    p.key_value_heads = config.num_key_value_heads;
    p.gdn_key_heads = config.linear_num_key_heads;
    p.gdn_value_heads = config.linear_num_value_heads;
    p.gdn_key_head_dim = config.linear_key_head_dim;
    p.gdn_value_head_dim = config.linear_value_head_dim;
    p.gdn_conv_kernel = config.linear_conv_kernel_dim;

    if (p.has_full_attention &&
        (p.query_heads == 0 || p.key_value_heads == 0 || p.attention_head_dim == 0)) {
        return Status::invalid_argument("invalid qwen4 attention geometry", __FILE__, __LINE__);
    }
    if (p.has_gdn && (p.gdn_key_heads == 0 || p.gdn_value_heads == 0 ||
                      p.gdn_key_head_dim == 0 || p.gdn_value_head_dim == 0 ||
                      p.gdn_conv_kernel == 0)) {
        return Status::invalid_argument("invalid qwen4 GDN geometry", __FILE__, __LINE__);
    }

    if (p.has_full_attention) {
        Status st = models::require_tp_divisible(
            p.query_heads, tp_size,
            "qwen4 tp requires num_attention_heads divisible by tp_size");
        if (!st.ok()) return st;
        st = models::resolve_kv_head_replication(p.key_value_heads, tp_size, tp_rank,
                                                 p.kv_replication, p.kv_rank);
        if (!st.ok()) return st;
    }
    if (p.has_gdn) {
        Status st = models::require_tp_divisible(
            p.gdn_key_heads, tp_size,
            "qwen4 tp requires linear_num_key_heads divisible by tp_size");
        if (!st.ok()) return st;
        st = models::require_tp_divisible(
            p.gdn_value_heads, tp_size,
            "qwen4 tp requires linear_num_value_heads divisible by tp_size");
        if (!st.ok()) return st;
    }

    Status st = models::checked_dim_mul(p.query_heads, p.attention_head_dim,
                                        p.query_features, "qwen4 query feature overflow");
    if (!st.ok()) return st;
    st = models::checked_dim_mul(p.key_value_heads, p.attention_head_dim,
                                 p.key_value_features, "qwen4 kv feature overflow");
    if (!st.ok()) return st;
    st = models::checked_dim_mul(p.gdn_key_heads, p.gdn_key_head_dim,
                                 p.gdn_key_features, "qwen4 GDN key feature overflow");
    if (!st.ok()) return st;
    st = models::checked_dim_mul(p.gdn_value_heads, p.gdn_value_head_dim,
                                 p.gdn_value_features, "qwen4 GDN value feature overflow");
    if (!st.ok()) return st;
    if (p.gdn_key_features > std::numeric_limits<std::uint64_t>::max() / 2) {
        return Status::overflow("qwen4 GDN conv feature overflow", __FILE__, __LINE__);
    }
    const std::uint64_t twice_qk = 2 * p.gdn_key_features;
    if (twice_qk > std::numeric_limits<std::uint64_t>::max() - p.gdn_value_features) {
        return Status::overflow("qwen4 GDN conv feature overflow", __FILE__, __LINE__);
    }
    p.gdn_conv_features = twice_qk + p.gdn_value_features;

    p.local_query_heads = p.query_heads / tp_size;
    p.local_key_value_heads = (p.key_value_heads * p.kv_replication) / tp_size;
    p.local_gdn_value_heads = p.gdn_value_heads / tp_size;
    p.local_gdn_key_heads = p.gdn_key_heads / tp_size;
    p.local_query_features = p.local_query_heads * p.attention_head_dim;
    p.local_key_value_features = p.local_key_value_heads * p.attention_head_dim;
    p.local_gdn_key_features = p.local_gdn_key_heads * p.gdn_key_head_dim;
    p.local_gdn_value_features = p.local_gdn_value_heads * p.gdn_value_head_dim;
    return p;
}

inline Status add_qwen4_layer_body_partitions(::shelf::weights::TensorPartitionPlan& plan,
                                              const Qwen4BodyPartition& p,
                                              const std::string& prefix,
                                              bool is_gdn) {
    auto shape1 = [](std::uint64_t a) {
        return std::vector<std::int64_t>{static_cast<std::int64_t>(a)};
    };
    auto shape2 = [](std::uint64_t a, std::uint64_t b) {
        return std::vector<std::int64_t>{static_cast<std::int64_t>(a), static_cast<std::int64_t>(b)};
    };
    auto shape3 = [](std::uint64_t a, std::uint64_t b, std::uint64_t c) {
        return std::vector<std::int64_t>{static_cast<std::int64_t>(a), static_cast<std::int64_t>(b),
                                         static_cast<std::int64_t>(c)};
    };

    Status st = Status::make_ok();
    if (is_gdn) {
        const std::uint64_t qk = p.gdn_key_features;
        const std::uint64_t local_qk = p.local_gdn_key_features;
        const std::uint64_t local_value = p.local_gdn_value_features;
        const std::uint64_t q_offset = static_cast<std::uint64_t>(p.tp_rank) * local_qk;
        const std::uint64_t k_offset = qk + q_offset;
        const std::uint64_t v_offset =
            2 * qk + static_cast<std::uint64_t>(p.tp_rank) * local_value;
        const std::uint64_t value_offset = static_cast<std::uint64_t>(p.tp_rank) * local_value;
        const std::uint64_t value_head_offset =
            static_cast<std::uint64_t>(p.tp_rank) * p.local_gdn_value_heads;
        const std::vector<weights::TensorPartitionRange> qkv_ranges = {
            models::make_partition_range(q_offset, local_qk),
            models::make_partition_range(k_offset, local_qk),
            models::make_partition_range(v_offset, local_value),
        };

        st = models::add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                          prefix + "linear_attn.in_proj_qkv.weight", 0,
                                          shape2(p.gdn_conv_features, p.hidden), qkv_ranges);
        if (!st.ok()) return st;
        st = models::add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                          prefix + "linear_attn.in_proj_z.weight", 0,
                                          shape2(p.gdn_value_features, p.hidden),
                                          {models::make_partition_range(value_offset, local_value)});
        if (!st.ok()) return st;
        st = models::add_tensor_partition(
            plan, p.tp_rank, p.tp_size, prefix + "linear_attn.in_proj_a.weight", 0,
            shape2(p.gdn_value_heads, p.hidden),
            {models::make_partition_range(value_head_offset, p.local_gdn_value_heads)});
        if (!st.ok()) return st;
        st = models::add_tensor_partition(
            plan, p.tp_rank, p.tp_size, prefix + "linear_attn.in_proj_b.weight", 0,
            shape2(p.gdn_value_heads, p.hidden),
            {models::make_partition_range(value_head_offset, p.local_gdn_value_heads)});
        if (!st.ok()) return st;
        st = models::add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                          prefix + "linear_attn.out_proj.weight", 1,
                                          shape2(p.hidden, p.gdn_value_features),
                                          {models::make_partition_range(value_offset, local_value)});
        if (!st.ok()) return st;
        st = models::add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                          prefix + "linear_attn.conv1d.weight", 0,
                                          shape3(p.gdn_conv_features, 1, p.gdn_conv_kernel), qkv_ranges);
        if (!st.ok()) return st;
        st = models::add_tensor_partition(
            plan, p.tp_rank, p.tp_size, prefix + "linear_attn.dt_bias", 0,
            shape1(p.gdn_value_heads),
            {models::make_partition_range(value_head_offset, p.local_gdn_value_heads)});
        if (!st.ok()) return st;
        return models::add_tensor_partition(
            plan, p.tp_rank, p.tp_size, prefix + "linear_attn.A_log", 0,
            shape1(p.gdn_value_heads),
            {models::make_partition_range(value_head_offset, p.local_gdn_value_heads)});
    }

    const std::uint64_t head_pair = 2 * p.attention_head_dim;
    const std::uint64_t q_row_offset =
        static_cast<std::uint64_t>(p.tp_rank) * p.local_query_heads * head_pair;
    const std::uint64_t kv_offset =
        static_cast<std::uint64_t>(p.kv_rank) * p.local_key_value_features;
    const std::uint64_t query_offset =
        static_cast<std::uint64_t>(p.tp_rank) * p.local_query_features;

    st = models::add_tensor_partition(
        plan, p.tp_rank, p.tp_size, prefix + "self_attn.q_proj.weight", 0,
        shape2(2 * p.query_features, p.hidden),
        {models::make_partition_range(q_row_offset, p.local_query_heads * head_pair)});
    if (!st.ok()) return st;
    st = models::add_tensor_partition(
        plan, p.tp_rank, p.tp_size, prefix + "self_attn.k_proj.weight", 0,
        shape2(p.key_value_features, p.hidden),
        {models::make_partition_range(kv_offset, p.local_key_value_features)});
    if (!st.ok()) return st;
    st = models::add_tensor_partition(
        plan, p.tp_rank, p.tp_size, prefix + "self_attn.v_proj.weight", 0,
        shape2(p.key_value_features, p.hidden),
        {models::make_partition_range(kv_offset, p.local_key_value_features)});
    if (!st.ok()) return st;
    return models::add_tensor_partition(
        plan, p.tp_rank, p.tp_size, prefix + "self_attn.o_proj.weight", 1,
        shape2(p.hidden, p.query_features),
        {models::make_partition_range(query_offset, p.local_query_features)});
}

inline bool qwen4_shared_expert_shardable(std::uint64_t shared_intermediate,
                                          std::uint32_t tp_size) noexcept {
    return tp_size > 1u && shared_intermediate >= 128ull * tp_size &&
           (shared_intermediate % 128ull) == 0u;
}

inline bool qwen4_layer_owns_shared_expert(bool shared_sharded, std::uint32_t tp_rank) noexcept {
    return shared_sharded || tp_rank == 0u;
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
    const std::vector<weights::TensorPartitionRange> range = {
        models::make_partition_range(offset, extent)};
    Status st = models::add_tensor_partition(
        plan, tp_rank, tp_size, prefix + "mlp.shared_expert.gate_proj.weight", 0,
        {shared, hidden}, range);
    if (!st.ok()) return st;
    st = models::add_tensor_partition(
        plan, tp_rank, tp_size, prefix + "mlp.shared_expert.up_proj.weight", 0,
        {shared, hidden}, range);
    if (!st.ok()) return st;
    return models::add_tensor_partition(
        plan, tp_rank, tp_size, prefix + "mlp.shared_expert.down_proj.weight", 1,
        {hidden, shared}, range);
}

inline Result<::shelf::weights::TensorPartitionPlan> build_qwen4_tp_plan(
    const Qwen4TextConfig& config, const Qwen4TpPlanRequest& request) {
    const auto tp_size = request.tp_size;
    const auto tp_rank = request.tp_rank;
    std::uint32_t lm_head_tp_size = request.lm_head_tp_size;
    std::uint32_t lm_head_tp_rank = request.lm_head_tp_rank;
    if (lm_head_tp_size == 0u) {
        lm_head_tp_size = tp_size;
        lm_head_tp_rank = tp_rank;
    }
    ::shelf::weights::TensorPartitionPlan plan;
    plan.tp_size = tp_size;
    plan.tp_rank = tp_rank;
    if (!::shelf::runtime::is_power_of_two_degree(request.tp_size)) {
        return Status::unsupported(
            "Qwen4 routed expert TP must be a power of two (1, 2, 4, 8, ...)", __FILE__,
            __LINE__);
    }
    if (request.tp_rank >= request.tp_size)
        return Status::invalid_argument("Qwen4 TP rank out of range", __FILE__, __LINE__);
    if (!::shelf::runtime::is_power_of_two_degree(lm_head_tp_size)) {
        return Status::unsupported(
            "Qwen4 lm_head TP must be a power of two (1, 2, 4, 8, ...)", __FILE__, __LINE__);
    }
    if (lm_head_tp_rank >= lm_head_tp_size) {
        return Status::invalid_argument("Qwen4 lm_head tp_rank out of range", __FILE__,
                                        __LINE__);
    }
    if (tp_size == 1u && (!request.shard_lm_head || lm_head_tp_size == 1u)) {
        return plan;
    }
    const bool shard_shared =
        request.shard_shared_expert && tp_size > 1u &&
        qwen4_shared_expert_shardable(config.ffn.shared_expert_intermediate_size,
                                      tp_size);
    if (tp_size > 1u) {
        auto body_result = build_qwen4_body_partition(config, tp_size, tp_rank);
        if (!body_result.ok()) return body_result.status();
        const Qwen4BodyPartition& body = body_result.value();
        for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
            Status st = add_qwen4_layer_body_partitions(
                plan, body, layer_prefix(layer), layer_is_gdn(config, layer));
            if (!st.ok()) return st;
            if (shard_shared) {
                st = add_qwen4_shared_expert_partitions(
                    plan, config, tp_size, tp_rank,
                    layer_prefix(layer), layer);
                if (!st.ok()) return st;
            }
        }
        if (request.shard_mtp) {
            Status st = add_qwen4_layer_body_partitions(plan, body, "mtp.layers.0.", false);
            if (!st.ok()) return st;
            if (shard_shared) {
                st = add_qwen4_shared_expert_partitions(
                    plan, config, tp_size, tp_rank,
                    "mtp.layers.0.", 0u);
                if (!st.ok()) return st;
            }
        }
    }
    if (request.shard_lm_head && lm_head_tp_size > 1u) {
        Status st = models::add_vocab_head_partitions(
            plan, config.vocab_size, config.hidden_size, config.tie_word_embeddings,
            lm_head_tp_size, lm_head_tp_rank);
        if (!st.ok()) return st;
    }
    return plan;
}

}
}
