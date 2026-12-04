#pragma once

#include <shelf/models/common/moe/expert_cache.h>
#include <shelf/models/qwen35moe/weights/qwen35moe_model_load.h>

namespace shelf {
namespace qwen35moe {

moe::ExpertResidency expert_residency(const Qwen35MoeModelWeights& weights);

}  // namespace qwen35moe
}  // namespace shelf
