#pragma once
#include <shelf/core/status.h>
#include <shelf/models/qwen35/moe/model/qwen35moe_config.h>
#include <shelf/weights/tensor_partition.h>

#include <cstdint>

namespace shelf::qwen35::moe {

Result<::shelf::weights::TensorPartitionPlan> build_qwen35moe_tensor_partition_plan(
    const Qwen35MoeTextConfig& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    bool shard_lm_head = true);

}  // namespace ::shelf::qwen35::moe
