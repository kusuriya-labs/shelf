#include <shelf/runtime/parallel/parallel_topology.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using shelf::runtime::ParallelAxis;
using shelf::runtime::ParallelCoord;
using shelf::runtime::ParallelShape;
using shelf::runtime::ParallelTopology;
using shelf::runtime::RankGroup;

int passed = 0;
int failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        passed++;
        std::printf("PASS: %s\n", name);
    } else {
        failed++;
        std::printf("FAIL: %s\n", name);
    }
}

bool same(const RankGroup& group, const std::vector<std::uint32_t>& want) {
    return group.ranks == want;
}

bool same(const std::vector<std::uint32_t>& got,
          const std::vector<std::uint32_t>& want) {
    return got == want;
}

ParallelTopology must_create(ParallelShape shape, std::vector<int> devices) {
    auto result = ParallelTopology::create(shape, std::move(devices));
    if (!result.ok()) {
        std::printf("create failed: %s\n", result.status().message().c_str());
        std::exit(1);
    }
    return result.release();
}

}  // namespace

int main() {
    std::printf("=== ParallelTopology Tests ===\n");

    {
        auto bad = ParallelTopology::create(ParallelShape{1, 1}, {0, 1});
        check(!bad.ok(), "device count mismatch rejected");
    }
    {
        auto bad = ParallelTopology::create(ParallelShape{1, 2}, {0, 0});
        check(!bad.ok(), "duplicate device rejected");
    }
    {
        auto bad = ParallelTopology::create(ParallelShape{0, 1}, {0});
        check(!bad.ok(), "zero axis rejected");
    }

    for (const auto shape : {ParallelShape{1, 4}, ParallelShape{2, 2}, ParallelShape{3, 1}}) {
        std::vector<int> devices;
        for (unsigned r = 0; r < shape.pp * shape.tp; ++r) devices.push_back(7 - r);
        auto topology = must_create(shape, devices);
        check(topology.world_size() == devices.size(), "world size");
        check(topology.stage_size() == shape.tp, "stage width");
        for (unsigned p = 0; p < shape.pp; ++p) {
            std::vector<unsigned> ranks;
            for (unsigned t = 0; t < shape.tp; ++t) {
                const auto r = p * shape.tp + t;
                ranks.push_back(r);
                check(topology.rank(ParallelCoord{p, t}) == r, "rank order");
                check(topology.coord(r).pp == p && topology.coord(r).tp == t, "rank coordinates");
                check(topology.device(r) == devices[r], "device order");
            }
            check(same(topology.stage_ranks(p), ranks), "pipeline stage ranks");
            check(same(topology.stage_group(p), ranks), "pipeline group");
            check(same(topology.tp_group(p), ranks), "tensor group");
            check(topology.tp_group(p).axis == ParallelAxis::Tensor, "tensor axis");
        }
        check(topology.tp_group(shape.pp).ranks.empty(), "invalid stage");
    }

    std::printf("\nResults: %d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
