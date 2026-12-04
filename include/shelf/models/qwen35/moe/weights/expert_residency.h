#pragma once

#include <shelf/models/common/moe/expert_cache.h>
#include <shelf/models/qwen35/moe/weights/qwen35moe_model_load.h>

namespace shelf {
namespace qwen35 {
namespace moe {

::shelf::moe::ExpertResidency expert_residency(const Qwen35MoeModelWeights& weights);

}  // namespace moe
}  // namespace qwen35
}  // namespace shelf
