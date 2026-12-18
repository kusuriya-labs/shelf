#pragma once

#include <shelf/core/status.h>

#include <cstdint>
#include <vector>

namespace shelf {
namespace runtime {

struct ParallelShape {
    std::uint32_t pp = 1;
    std::uint32_t tp = 1;
};

struct ParallelCoord {
    std::uint32_t pp = 0;
    std::uint32_t tp = 0;
};

enum class ParallelAxis : std::uint8_t {
    Pipeline,
    Tensor,
};

struct RankGroup {
    ParallelAxis axis = ParallelAxis::Tensor;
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
    std::size_t stage_size() const noexcept;

    std::uint32_t rank(ParallelCoord coord) const noexcept;
    ParallelCoord coord(std::uint32_t rank) const noexcept;
    int device(std::uint32_t rank) const noexcept;

    std::vector<std::uint32_t> stage_ranks(std::uint32_t pp) const;
    RankGroup tp_group(std::uint32_t pp) const;
    // Every rank of one pipeline stage.
    RankGroup stage_group(std::uint32_t pp) const;

private:
    ParallelTopology() = default;

    ParallelShape shape_;
    std::vector<int> devices_;
};

}  // namespace runtime
}  // namespace shelf
