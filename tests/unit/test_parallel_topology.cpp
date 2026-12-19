#include <shelf/runtime/parallel/parallel_topology.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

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

    for (const std::uint32_t degree : {1u, 2u, 4u, 8u, 16u, 32u}) {
        check(shelf::runtime::is_power_of_two_degree(degree), "power-of-two degree accepted");
    }
    for (const std::uint32_t degree : {0u, 3u, 5u, 6u, 7u, 9u, 12u}) {
        check(!shelf::runtime::is_power_of_two_degree(degree), "non-power-of-two degree rejected");
    }

    {
        auto bad = ParallelTopology::create(ParallelShape{1}, {0, 1});
        check(!bad.ok(), "device count mismatch rejected");
    }
    {
        auto bad = ParallelTopology::create(ParallelShape{2}, {0, 0});
        check(!bad.ok(), "duplicate device rejected");
    }
    {
        auto bad = ParallelTopology::create(ParallelShape{0}, {0});
        check(!bad.ok(), "zero tensor degree rejected");
    }
    {
        auto bad = ParallelTopology::create(ParallelShape{3}, {0, 1, 2});
        check(!bad.ok(), "non-power-of-two tensor degree rejected");
    }

    for (const auto shape : {ParallelShape{1}, ParallelShape{2}, ParallelShape{4}, ParallelShape{8}}) {
        std::vector<int> devices;
        for (unsigned r = 0; r < shape.tp; ++r) devices.push_back(7 - r);
        auto topology = must_create(shape, devices);
        check(topology.world_size() == devices.size(), "world size");
        check(topology.shape().tp == shape.tp, "tensor degree");
        std::vector<std::uint32_t> ranks;
        for (unsigned r = 0; r < shape.tp; ++r) {
            ranks.push_back(r);
            check(topology.device(r) == devices[r], "device order");
        }
        check(same(topology.tp_group(), ranks), "tensor group");
    }

    std::printf("\nResults: %d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
