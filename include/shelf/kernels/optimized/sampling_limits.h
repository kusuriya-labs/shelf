#pragma once

#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kSamplingTopKPathFlag = 4u;
inline constexpr uint32_t kSamplingPreFilterGumbelFlag = 8u;
inline constexpr uint32_t kSamplingMaxTopK = 128u;
inline constexpr uint32_t kStochasticPartitionedTopKMaxK = 64u;

}
