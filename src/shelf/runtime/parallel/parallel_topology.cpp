#include <shelf/runtime/parallel/parallel_topology.h>

#include <algorithm>

namespace shelf {
namespace runtime {

Result<ParallelTopology> ParallelTopology::create(ParallelShape shape,
                                                  std::vector<int> devices) {
    if (!is_power_of_two_degree(shape.tp)) {
        return Status::invalid_argument(
            "tensor parallel degree must be a power of two", __FILE__, __LINE__);
    }
    if (devices.size() != shape.tp) {
        return Status::invalid_argument("device count must equal tensor_parallel", __FILE__,
                                        __LINE__);
    }
    std::vector<int> sorted = devices;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        return Status::invalid_argument("duplicate device in parallel topology", __FILE__,
                                        __LINE__);
    }
    ParallelTopology topology;
    topology.shape_ = shape;
    topology.devices_ = std::move(devices);
    return topology;
}

std::uint32_t ParallelTopology::world_size() const noexcept {
    return static_cast<std::uint32_t>(devices_.size());
}

int ParallelTopology::device(std::uint32_t rank) const noexcept {
    return rank < devices_.size() ? devices_[rank] : -1;
}

RankGroup ParallelTopology::tp_group() const {
    RankGroup group;
    group.ranks.reserve(shape_.tp);
    for (std::uint32_t rank = 0; rank < shape_.tp; ++rank) {
        group.ranks.push_back(rank);
    }
    return group;
}

}  // namespace runtime
}  // namespace shelf
