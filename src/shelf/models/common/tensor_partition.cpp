#include <shelf/models/common/tensor_partition.h>

#include <limits>
#include <utility>

namespace shelf::models {

using shelf::weights::TensorPartitionDesc;
using shelf::weights::TensorPartitionPlan;
using shelf::weights::TensorPartitionRange;

Status checked_dim_mul(std::uint64_t left, std::uint64_t right, std::uint64_t& out,
                       const char* what) {
    if (right != 0u && left > std::numeric_limits<std::uint64_t>::max() / right) {
        return Status::overflow(what, __FILE__, __LINE__);
    }
    out = left * right;
    return Status::make_ok();
}

Status require_tp_divisible(std::uint64_t value, std::uint32_t tp_size, const char* what) {
    if ((value % tp_size) != 0u) {
        return Status::unsupported(what, __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status resolve_kv_head_replication(std::uint64_t key_value_heads,
                                   std::uint32_t tp_size,
                                   std::uint32_t tp_rank,
                                   std::uint32_t& out_kv_replication,
                                   std::uint32_t& out_kv_rank) {
    if (key_value_heads == 0u) {
        return Status::invalid_argument("num_key_value_heads must be non-zero",
                                        __FILE__, __LINE__);
    }
    if ((key_value_heads % tp_size) == 0u) {
        out_kv_replication = 1u;
    } else if (key_value_heads < tp_size && (tp_size % key_value_heads) == 0u) {
        out_kv_replication = static_cast<std::uint32_t>(tp_size / key_value_heads);
    } else {
        return Status::unsupported(
            "tp requires num_key_value_heads divisible by tp_size or tp_size divisible by num_key_value_heads",
            __FILE__, __LINE__);
    }
    out_kv_rank = tp_rank / out_kv_replication;
    return Status::make_ok();
}

TensorPartitionRange make_partition_range(std::uint64_t offset, std::uint64_t extent) {
    TensorPartitionRange r;
    r.global_offset = offset;
    r.extent = extent;
    return r;
}

Status add_tensor_partition(TensorPartitionPlan& plan,
                            std::uint32_t tp_rank,
                            std::uint32_t tp_size,
                            const std::string& name,
                            std::int32_t axis,
                            std::vector<std::int64_t> global_shape,
                            std::vector<TensorPartitionRange> ranges) {
    TensorPartitionDesc desc;
    desc.axis = axis;
    desc.index = tp_rank;
    desc.count = tp_size;
    desc.global_shape = std::move(global_shape);
    desc.ranges = std::move(ranges);
    Status valid = weights::validate_tensor_partition(desc);
    if (!valid.ok()) return valid;
    plan.tensors.emplace(name, std::move(desc));
    return Status::make_ok();
}

Status add_vocab_head_partitions(TensorPartitionPlan& plan,
                                 std::uint64_t vocab_size,
                                 std::uint64_t hidden_size,
                                 bool tie_word_embeddings,
                                 std::uint32_t lm_head_tp_size,
                                 std::uint32_t lm_head_tp_rank) {
    if (tie_word_embeddings) {
        return Status::invalid_argument("lm_head partition requires untied embeddings",
                                        __FILE__, __LINE__);
    }
    if (lm_head_tp_size < 2u) {
        return Status::invalid_argument("lm_head partition requires tp_size >= 2",
                                        __FILE__, __LINE__);
    }
    if (lm_head_tp_rank >= lm_head_tp_size) {
        return Status::invalid_argument("lm_head tp_rank out of range", __FILE__, __LINE__);
    }
    Status st = require_tp_divisible(vocab_size, lm_head_tp_size,
                                     "tp requires vocab_size divisible by tp_size");
    if (!st.ok()) return st;
    plan.head_tp_size = lm_head_tp_size;
    plan.head_tp_rank = lm_head_tp_rank;
    const std::uint64_t local_vocab = vocab_size / lm_head_tp_size;
    const std::uint64_t vocab_offset = static_cast<std::uint64_t>(lm_head_tp_rank) * local_vocab;
    const std::vector<TensorPartitionRange> vocab_range = {
        make_partition_range(vocab_offset, local_vocab)};
    const std::vector<std::int64_t> shape = {
        static_cast<std::int64_t>(vocab_size), static_cast<std::int64_t>(hidden_size)};
    st = add_tensor_partition(plan, lm_head_tp_rank, lm_head_tp_size,
                              "model.language_model.lm_head.weight", 0, shape, vocab_range);
    if (!st.ok()) return st;
    return add_tensor_partition(plan, lm_head_tp_rank, lm_head_tp_size,
                                "lm_head.weight", 0, shape, vocab_range);
}

Status add_vocab_embedding_partitions(TensorPartitionPlan& plan,
                                      std::uint64_t vocab_size,
                                      std::uint64_t hidden_size,
                                      bool tie_word_embeddings,
                                      std::uint32_t tp_size,
                                      std::uint32_t tp_rank) {
    if (tie_word_embeddings) {
        return Status::invalid_argument("embedding partition requires untied embeddings",
                                        __FILE__, __LINE__);
    }
    Status st = require_tp_divisible(vocab_size, tp_size,
                                     "tp requires vocab_size divisible by tp_size");
    if (!st.ok()) return st;
    const std::uint64_t local_vocab = vocab_size / tp_size;
    const std::uint64_t vocab_offset = static_cast<std::uint64_t>(tp_rank) * local_vocab;
    const std::vector<TensorPartitionRange> vocab_range = {
        make_partition_range(vocab_offset, local_vocab)};
    const std::vector<std::int64_t> shape = {
        static_cast<std::int64_t>(vocab_size), static_cast<std::int64_t>(hidden_size)};
    return add_tensor_partition(plan, tp_rank, tp_size,
                                "model.language_model.embed_tokens.weight", 0, shape, vocab_range);
}

}
