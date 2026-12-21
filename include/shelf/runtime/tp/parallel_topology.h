#pragma once

#include <shelf/core/status.h>

#include <cstdint>
#include <vector>

namespace shelf {
namespace runtime {

inline bool is_power_of_two_degree(std::uint32_t value) noexcept {
    return value != 0u && (value & (value - 1u)) == 0u;
}

struct ParallelShape {
    std::uint32_t tp = 1;
};

struct RankGroup {
    std::vector<std::uint32_t> ranks;
};

// Pure rank geometry: coordinate <-> rank <-> device, and the rank groups the collective
// scopes are built from. It performs no GPU work.
class ParallelTopology {
public:
    static Result<ParallelTopology> create(ParallelShape shape,
                                           std::vector<int> devices);

    const ParallelShape& shape() const noexcept { return shape_; }
    std::uint32_t world_size() const noexcept;
    int device(std::uint32_t rank) const noexcept;
    RankGroup tp_group() const;

private:
    ParallelTopology() = default;

    ParallelShape shape_;
    std::vector<int> devices_;
};

}  // namespace runtime
}  // namespace shelf
