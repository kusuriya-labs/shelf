#pragma once

#include <shelf/models/common/moe/expert_cache.h>
#include <shelf/models/qwen4/model/weights.h>

namespace shelf {
namespace qwen4 {

::shelf::moe::ExpertResidency expert_residency(const Qwen4RankWeights& weights);

}  // namespace qwen4
}  // namespace shelf
