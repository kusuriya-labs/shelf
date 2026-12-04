#include <shelf/models/qwen4/moe/expert_residency.h>

#include <utility>

namespace shelf {
namespace qwen4 {

::shelf::moe::ExpertResidency expert_residency(const Qwen4RankWeights& weights) {
    ::shelf::moe::ExpertResidency residency;
    residency.vram_experts = weights.vram_experts;
    residency.host_experts = weights.host_experts;
    residency.slot_map = &weights.expert_slot_map;
    residency.route_freq = &weights.expert_route_freq;
    residency.layers.reserve(weights.layers.size());
    for (const Qwen4LayerWeights& layer : weights.layers) {
        ::shelf::moe::ExpertLayer entry;
        entry.planes.push_back(::shelf::moe::ExpertPlane{&layer.mlp.gate_experts,
                                                &layer.mlp.gate_experts_host});
        entry.planes.push_back(::shelf::moe::ExpertPlane{&layer.mlp.up_experts,
                                                &layer.mlp.up_experts_host});
        entry.planes.push_back(::shelf::moe::ExpertPlane{&layer.mlp.down_experts,
                                                &layer.mlp.down_experts_host});
        residency.layers.push_back(std::move(entry));
    }
    return residency;
}

}  // namespace qwen4
}  // namespace shelf
