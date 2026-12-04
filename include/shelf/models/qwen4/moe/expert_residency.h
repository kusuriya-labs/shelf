#pragma once

#include <shelf/models/common/moe/expert_cache.h>
#include <shelf/models/qwen4/moe/weights.h>

namespace shelf {
namespace qwen4 {

::shelf::moe::ExpertResidency expert_residency(const moe::Qwen4MoeRankWeights& weights);

}  // namespace qwen4
}  // namespace shelf
