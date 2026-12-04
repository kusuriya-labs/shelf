#include <shelf/models/qwen35moe/weights/expert_residency.h>

#include <utility>

namespace shelf {
namespace qwen35moe {

moe::ExpertResidency expert_residency(const Qwen35MoeModelWeights& weights) {
    moe::ExpertResidency residency;
    residency.vram_experts = weights.vram_experts_per_layer;
    residency.host_experts = weights.host_experts_per_layer;
    residency.slot_map = &weights.expert_slot_map;
    residency.route_freq = &weights.expert_route_freq;
    residency.layers.reserve(weights.layers.size());
    for (const Qwen35MoeLayerWeights& layer : weights.layers) {
        moe::ExpertLayer entry;
        if (layer.ffn.expert_gate_host.host_codes != nullptr) {
            entry.planes.push_back(moe::ExpertPlane{&layer.ffn.expert_gate,
                                                    &layer.ffn.expert_gate_host});
            entry.planes.push_back(moe::ExpertPlane{&layer.ffn.expert_up,
                                                    &layer.ffn.expert_up_host});
            entry.planes.push_back(moe::ExpertPlane{&layer.ffn.expert_w2,
                                                    &layer.ffn.expert_w2_host});
        } else {
            entry.planes.push_back(moe::ExpertPlane{&layer.ffn.expert_w13,
                                                    &layer.ffn.expert_w13_host});
            entry.planes.push_back(moe::ExpertPlane{&layer.ffn.expert_w2,
                                                    &layer.ffn.expert_w2_host});
        }
        residency.layers.push_back(std::move(entry));
    }
    return residency;
}

}  // namespace qwen35moe
}  // namespace shelf
