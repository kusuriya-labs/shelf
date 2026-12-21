#pragma once

#include <shelf/core/status.h>
#include <shelf/weights/tensor_partition.h>

#include <cstdint>
#include <string>
#include <vector>

namespace shelf::models {

Status checked_dim_mul(std::uint64_t left, std::uint64_t right, std::uint64_t& out,
                       const char* what);

Status require_tp_divisible(std::uint64_t value, std::uint32_t tp_size, const char* what);

Status resolve_kv_head_replication(std::uint64_t key_value_heads,
                                   std::uint32_t tp_size,
                                   std::uint32_t tp_rank,
                                   std::uint32_t& out_kv_replication,
                                   std::uint32_t& out_kv_rank);

weights::TensorPartitionRange make_partition_range(std::uint64_t offset, std::uint64_t extent);

Status add_tensor_partition(weights::TensorPartitionPlan& plan,
                            std::uint32_t tp_rank,
                            std::uint32_t tp_size,
                            const std::string& name,
                            std::int32_t axis,
                            std::vector<std::int64_t> global_shape,
                            std::vector<weights::TensorPartitionRange> ranges);

Status add_vocab_head_partitions(weights::TensorPartitionPlan& plan,
                                 std::uint64_t vocab_size,
                                 std::uint64_t hidden_size,
                                 bool tie_word_embeddings,
                                 std::uint32_t lm_head_tp_size,
                                 std::uint32_t lm_head_tp_rank);

Status add_vocab_embedding_partitions(weights::TensorPartitionPlan& plan,
                                      std::uint64_t vocab_size,
                                      std::uint64_t hidden_size,
                                      bool tie_word_embeddings,
                                      std::uint32_t tp_size,
                                      std::uint32_t tp_rank);

}
