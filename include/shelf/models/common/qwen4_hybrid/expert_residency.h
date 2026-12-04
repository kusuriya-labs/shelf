#pragma once

#include <shelf/models/common/moe/expert_cache.h>
#include <shelf/models/common/qwen4_hybrid/weights.h>

namespace shelf {
namespace qwen4_hybrid {

moe::ExpertResidency expert_residency(const Qwen4RankWeights& weights);

}  // namespace qwen4_hybrid
}  // namespace shelf
