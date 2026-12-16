#pragma once

#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kSamplingTopKPathFlag = 4u;
inline constexpr uint32_t kSamplingPreFilterGumbelFlag = 8u;
inline constexpr uint32_t kSamplingMaxTopK = 128u;
inline constexpr uint32_t kStochasticPartitionedTopKMaxK = 64u;

uint32_t stochastic_partitioned_topk_partitions(
    uint32_t vocab_size,
    uint32_t outputs,
    uint32_t top_k,
    std::size_t scratch_bytes) noexcept;

}
