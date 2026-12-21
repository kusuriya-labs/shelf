#include <shelf/models/qwen35/weights/tensor_parallel_plan.h>
#include <shelf/models/common/tensor_partition.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/runtime/tp/parallel_topology.h>

#include <limits>
#include <string>
#include <vector>

namespace shelf {
namespace qwen35 {

namespace {

using shelf::models::add_tensor_partition;
using shelf::models::checked_dim_mul;
using shelf::models::make_partition_range;
using shelf::models::require_tp_divisible;
using shelf::models::resolve_kv_head_replication;
using shelf::weights::TensorPartitionPlan;
using shelf::weights::TensorPartitionRange;
using shelf::weights::validate_tensor_partition_plan;

struct Qwen35BodyPartition {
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

std::vector<std::int64_t> shape1(std::uint64_t a) {
    return {static_cast<std::int64_t>(a)};
}

std::vector<std::int64_t> shape2(std::uint64_t a, std::uint64_t b) {
    return {static_cast<std::int64_t>(a), static_cast<std::int64_t>(b)};
}

std::vector<std::int64_t> shape3(std::uint64_t a, std::uint64_t b, std::uint64_t c) {
    return {static_cast<std::int64_t>(a), static_cast<std::int64_t>(b), static_cast<std::int64_t>(c)};
}

Result<Qwen35BodyPartition> build_body_partition(const Qwen35TextConfig& config,
                                                 std::uint32_t tp_size,
                                                 std::uint32_t tp_rank) {
    if (config.num_hidden_layers == 0 || config.hidden_size == 0) {
        return Status::invalid_argument("invalid qwen35 config geometry", __FILE__, __LINE__);
    }

    Qwen35BodyPartition p;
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
        return Status::invalid_argument("invalid qwen35 attention geometry", __FILE__, __LINE__);
    }
    if (p.has_gdn && (p.gdn_key_heads == 0 || p.gdn_value_heads == 0 ||
                      p.gdn_key_head_dim == 0 || p.gdn_value_head_dim == 0 ||
                      p.gdn_conv_kernel == 0)) {
        return Status::invalid_argument("invalid qwen35 GDN geometry", __FILE__, __LINE__);
    }

    if (p.has_full_attention) {
        Status st = require_tp_divisible(
            p.query_heads, tp_size,
            "qwen35 tp requires num_attention_heads divisible by tp_size");
        if (!st.ok()) return st;
        st = resolve_kv_head_replication(p.key_value_heads, tp_size, tp_rank,
                                         p.kv_replication, p.kv_rank);
        if (!st.ok()) return st;
    }
    if (p.has_gdn) {
        Status st = require_tp_divisible(
            p.gdn_key_heads, tp_size,
            "qwen35 tp requires linear_num_key_heads divisible by tp_size");
        if (!st.ok()) return st;
        st = require_tp_divisible(
            p.gdn_value_heads, tp_size,
            "qwen35 tp requires linear_num_value_heads divisible by tp_size");
        if (!st.ok()) return st;
    }

    Status st = checked_dim_mul(p.query_heads, p.attention_head_dim,
                                p.query_features, "qwen35 query feature overflow");
    if (!st.ok()) return st;
    st = checked_dim_mul(p.key_value_heads, p.attention_head_dim,
                         p.key_value_features, "qwen35 kv feature overflow");
    if (!st.ok()) return st;
    st = checked_dim_mul(p.gdn_key_heads, p.gdn_key_head_dim,
                         p.gdn_key_features, "qwen35 GDN key feature overflow");
    if (!st.ok()) return st;
    st = checked_dim_mul(p.gdn_value_heads, p.gdn_value_head_dim,
                         p.gdn_value_features, "qwen35 GDN value feature overflow");
    if (!st.ok()) return st;
    if (p.gdn_key_features > std::numeric_limits<std::uint64_t>::max() / 2) {
        return Status::overflow("qwen35 GDN conv feature overflow", __FILE__, __LINE__);
    }
    const std::uint64_t twice_qk = 2 * p.gdn_key_features;
    if (twice_qk > std::numeric_limits<std::uint64_t>::max() - p.gdn_value_features) {
        return Status::overflow("qwen35 GDN conv feature overflow", __FILE__, __LINE__);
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

Status add_layer_body_partitions(TensorPartitionPlan& plan,
                                 const Qwen35BodyPartition& p,
                                 const std::string& prefix,
                                 bool is_gdn) {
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
        const std::vector<TensorPartitionRange> qkv_ranges = {
            make_partition_range(q_offset, local_qk),
            make_partition_range(k_offset, local_qk),
            make_partition_range(v_offset, local_value),
        };

        st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                  prefix + "linear_attn.in_proj_qkv.weight", 0,
                                  shape2(p.gdn_conv_features, p.hidden), qkv_ranges);
        if (!st.ok()) return st;
        st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                  prefix + "linear_attn.in_proj_z.weight", 0,
                                  shape2(p.gdn_value_features, p.hidden),
                                  {make_partition_range(value_offset, local_value)});
        if (!st.ok()) return st;
        st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                  prefix + "linear_attn.in_proj_a.weight", 0,
                                  shape2(p.gdn_value_heads, p.hidden),
                                  {make_partition_range(value_head_offset, p.local_gdn_value_heads)});
        if (!st.ok()) return st;
        st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                  prefix + "linear_attn.in_proj_b.weight", 0,
                                  shape2(p.gdn_value_heads, p.hidden),
                                  {make_partition_range(value_head_offset, p.local_gdn_value_heads)});
        if (!st.ok()) return st;
        st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                  prefix + "linear_attn.out_proj.weight", 1,
                                  shape2(p.hidden, p.gdn_value_features),
                                  {make_partition_range(value_offset, local_value)});
        if (!st.ok()) return st;
        st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                  prefix + "linear_attn.conv1d.weight", 0,
                                  shape3(p.gdn_conv_features, 1, p.gdn_conv_kernel), qkv_ranges);
        if (!st.ok()) return st;
        st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                  prefix + "linear_attn.dt_bias", 0,
                                  shape1(p.gdn_value_heads),
                                  {make_partition_range(value_head_offset, p.local_gdn_value_heads)});
        if (!st.ok()) return st;
        return add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                    prefix + "linear_attn.A_log", 0,
                                    shape1(p.gdn_value_heads),
                                    {make_partition_range(value_head_offset, p.local_gdn_value_heads)});
    }

    const std::uint64_t head_pair = 2 * p.attention_head_dim;
    const std::uint64_t q_row_offset =
        static_cast<std::uint64_t>(p.tp_rank) * p.local_query_heads * head_pair;
    const std::uint64_t kv_offset =
        static_cast<std::uint64_t>(p.kv_rank) * p.local_key_value_features;
    const std::uint64_t query_offset =
        static_cast<std::uint64_t>(p.tp_rank) * p.local_query_features;

    st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                              prefix + "self_attn.q_proj.weight", 0,
                              shape2(2 * p.query_features, p.hidden),
                              {make_partition_range(q_row_offset, p.local_query_heads * head_pair)});
    if (!st.ok()) return st;
    st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                              prefix + "self_attn.k_proj.weight", 0,
                              shape2(p.key_value_features, p.hidden),
                              {make_partition_range(kv_offset, p.local_key_value_features)});
    if (!st.ok()) return st;
    st = add_tensor_partition(plan, p.tp_rank, p.tp_size,
                              prefix + "self_attn.v_proj.weight", 0,
                              shape2(p.key_value_features, p.hidden),
                              {make_partition_range(kv_offset, p.local_key_value_features)});
    if (!st.ok()) return st;
    return add_tensor_partition(plan, p.tp_rank, p.tp_size,
                                prefix + "self_attn.o_proj.weight", 1,
                                shape2(p.hidden, p.query_features),
                                {make_partition_range(query_offset, p.local_query_features)});
}

Status add_dense_ffn_partitions(TensorPartitionPlan& plan,
                                const Qwen35BodyPartition& body,
                                const std::string& prefix, std::uint64_t intermediate,
                                std::uint64_t local_intermediate, std::uint64_t offset) {
    const std::vector<std::int64_t> up_shape = shape2(intermediate, body.hidden);
    const std::vector<std::int64_t> down_shape = shape2(body.hidden, intermediate);
    const std::vector<TensorPartitionRange> rows{make_partition_range(offset, local_intermediate)};

    Status st = add_tensor_partition(plan, body.tp_rank, body.tp_size,
                                     prefix + "mlp.gate_proj.weight", 0, up_shape, rows);
    if (!st.ok()) return st;
    st = add_tensor_partition(plan, body.tp_rank, body.tp_size,
                              prefix + "mlp.up_proj.weight", 0, up_shape, rows);
    if (!st.ok()) return st;
    return add_tensor_partition(plan, body.tp_rank, body.tp_size,
                                prefix + "mlp.down_proj.weight", 1, down_shape, rows);
}

}

Result<TensorPartitionPlan> build_qwen35_tensor_partition_plan(
    const Qwen35TextConfig& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    bool shard_lm_head) {
    if (!::shelf::runtime::is_power_of_two_degree(tp_size)) {
        return Status::unsupported(
            "tp_size must be a power of two (1, 2, 4, 8, ...)", __FILE__, __LINE__);
    }
    if (tp_rank >= tp_size) {
        return Status::invalid_argument("tp_rank out of range", __FILE__, __LINE__);
    }

    TensorPartitionPlan plan;
    plan.tp_size = tp_size;
    plan.tp_rank = tp_rank;
    if (tp_size == 1u) {
        return plan;
    }
    if (config.ffn.intermediate_size == 0u) {
        return Status::invalid_argument("invalid qwen35 config geometry", __FILE__, __LINE__);
    }

    auto partition = build_body_partition(config, tp_size, tp_rank);
    if (!partition.ok()) return partition.status();
    const Qwen35BodyPartition& body = partition.value();

    const std::uint64_t intermediate = config.ffn.intermediate_size;
    Status st = require_tp_divisible(
        intermediate, tp_size, "qwen35 tp requires intermediate_size divisible by tp_size");
    if (!st.ok()) return st;
    const std::uint64_t local_intermediate = intermediate / tp_size;
    const std::uint64_t mlp_offset = static_cast<std::uint64_t>(tp_rank) * local_intermediate;

    for (std::size_t l = 0; l < config.num_hidden_layers; ++l) {
        const std::string prefix = layer_tensor_prefix(l);

        st = add_layer_body_partitions(plan, body, prefix, layer_is_gdn(config, l));
        if (!st.ok()) return st;

        st = add_dense_ffn_partitions(plan, body, prefix, intermediate, local_intermediate,
                                      mlp_offset);
        if (!st.ok()) return st;
    }

    if (!config.tie_word_embeddings) {
        st = models::add_vocab_embedding_partitions(
            plan, config.vocab_size, config.hidden_size, config.tie_word_embeddings,
            body.tp_size, body.tp_rank);
        if (!st.ok()) return st;
    }
    if (shard_lm_head && !config.tie_word_embeddings) {
        st = models::add_vocab_head_partitions(
            plan, config.vocab_size, config.hidden_size, config.tie_word_embeddings,
            body.tp_size, body.tp_rank);
        if (!st.ok()) return st;
    }

    Status valid = validate_tensor_partition_plan(plan);
    if (!valid.ok()) return valid;
    return plan;
}

}
}
