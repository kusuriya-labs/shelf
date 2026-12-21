#include <shelf/models/hy4_flash/generate.h>

#include <array>
#include <cstdio>
#include <stdexcept>

namespace {

int failed = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failed;
    }
}

void test_shared_engram_failure() {
    shelf::hy4::Checkpoint model;
    model.ranks = 2;
    shelf::hy4::Residency gpu(model, 32, 2);
    gpu.ranks = 2;
    gpu.prefetch_shared_engram({1}, {});
    for (int rank : {1, 0}) {
        bool rejected = false;
        try {
            (void)gpu.take_shared_engram(rank, 3);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        expect(rejected, "missing Engram weights must fail on every consuming rank");
    }
    gpu.wait_shared_engram();
    for (const auto& rank : gpu.shared_engram_futures)
        for (const auto& group : rank) expect(!group.valid(), "all rank futures released after failure");
}

}

int main() {
    test_shared_engram_failure();
    std::array<std::array<bool, 4>, 4> peer{};
    peer[0][1] = peer[1][0] = true;
    expect(shelf::hy4::graph_topology(2, true, true, peer), "ignore links outside active TP ranks");
    peer[1][0] = false;
    expect(!shelf::hy4::graph_topology(2, true, true, peer), "reject one-way TP connectivity");
    if (failed != 0) {
        std::fprintf(stderr, "test_hy4_backend: %d failures\n", failed);
        return 1;
    }
    std::printf("test_hy4_backend: PASS\n");
    return 0;
}
