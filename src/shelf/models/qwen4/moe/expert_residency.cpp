#include <shelf/models/qwen4/moe/expert_residency.h>

#include <utility>

namespace shelf {
namespace qwen4 {

::shelf::moe::ExpertResidency expert_residency(const moe::Qwen4MoeRankWeights& weights) {
    ::shelf::moe::ExpertResidency residency;
    residency.vram_experts = weights.vram_experts;
    residency.host_experts = weights.host_experts;
    residency.slot_map = &weights.expert_slot_map;
    residency.route_freq = &weights.expert_route_freq;
    residency.layers.reserve(weights.layers.size());
    for (const moe::Qwen4MoeWeights& layer : weights.ffn) {
        ::shelf::moe::ExpertLayer entry;
        entry.planes.push_back(::shelf::moe::ExpertPlane{&layer.gate_experts,
                                                &layer.gate_experts_host});
        entry.planes.push_back(::shelf::moe::ExpertPlane{&layer.up_experts,
                                                &layer.up_experts_host});
        entry.planes.push_back(::shelf::moe::ExpertPlane{&layer.down_experts,
                                                &layer.down_experts_host});
        residency.layers.push_back(std::move(entry));
    }
    return residency;
}

}  // namespace qwen4
}  // namespace shelf
