#include <shelf/core/gpu/hip_graph_cache.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

struct MockHipGraphOps {
    static inline int last_device = -1;
    static inline std::vector<std::pair<int, std::uintptr_t>> destroyed_execs;
    static inline std::vector<std::uintptr_t> destroyed_graphs;
    static inline hipError_t next_destroy_err = hipSuccess;
    static inline hipError_t next_end_err = hipSuccess;
    static inline hipError_t next_inst_err = hipSuccess;
    static inline std::uintptr_t fail_exec_handle = 0u;
    static inline std::uintptr_t next_graph_id = 100u;
    static inline std::uintptr_t next_exec_id = 1000u;

    static void reset() {
        last_device = -1;
        destroyed_execs.clear();
        destroyed_graphs.clear();
        next_destroy_err = hipSuccess;
        next_end_err = hipSuccess;
        next_inst_err = hipSuccess;
        fail_exec_handle = 0u;
        next_graph_id = 100u;
        next_exec_id = 1000u;
    }

    static hipError_t set_device(int device_id) noexcept {
        last_device = device_id;
        return hipSuccess;
    }

    static hipError_t destroy_exec(hipGraphExec_t exec) noexcept {
        const auto h = reinterpret_cast<std::uintptr_t>(exec);
        destroyed_execs.emplace_back(last_device, h);
        if (fail_exec_handle != 0u && h == fail_exec_handle) {
            return hipErrorInvalidValue;
        }
        return next_destroy_err;
    }

    static hipError_t begin_capture(hipStream_t, hipStreamCaptureMode) noexcept {
        return hipSuccess;
    }

    static hipError_t end_capture(hipStream_t, hipGraph_t* graph) noexcept {
        if (next_end_err == hipErrorStreamCaptureInvalidated) {
            *graph = nullptr;
            return hipErrorStreamCaptureInvalidated;
        }
        *graph = reinterpret_cast<hipGraph_t>(next_graph_id++);
        return next_end_err;
    }

    static hipError_t instantiate(hipGraphExec_t* exec, hipGraph_t) noexcept {
        if (next_inst_err != hipSuccess) return next_inst_err;
        *exec = reinterpret_cast<hipGraphExec_t>(next_exec_id++);
        return hipSuccess;
    }

    static hipError_t destroy_graph(hipGraph_t graph) noexcept {
        destroyed_graphs.push_back(reinterpret_cast<std::uintptr_t>(graph));
        return hipSuccess;
    }
};

hipGraphExec_t fake_exec(std::uintptr_t id) {
    return reinterpret_cast<hipGraphExec_t>(id);
}

void test_lru_cache_eviction_and_error_aggregation() {
    MockHipGraphOps::reset();
    shelf::gpu::HipGraphLruCache<int, 4u, MockHipGraphOps> cache(2u);

    shelf::gpu::HipGraphCacheEntry<int, 4u> e1{};
    e1.key = 1;
    e1.tp_size = 2u;
    e1.device_ids = {0, 1, 0, 0};
    e1.exec = {fake_exec(11), fake_exec(12), nullptr, nullptr};
    cache.insert(std::move(e1));

    shelf::gpu::HipGraphCacheEntry<int, 4u> e2{};
    e2.key = 2;
    e2.tp_size = 2u;
    e2.device_ids = {0, 1, 0, 0};
    e2.exec = {fake_exec(21), fake_exec(22), nullptr, nullptr};
    cache.insert(std::move(e2));

    auto* ref1 = cache.find(1);
    check(ref1 != nullptr, "key 1 present before replay");
    if (ref1 != nullptr) cache.record_replay(*ref1);

    shelf::gpu::HipGraphCacheEntry<int, 4u> e3{};
    e3.key = 3;
    e3.tp_size = 1u;
    e3.device_ids = {2, 0, 0, 0};
    e3.exec = {fake_exec(31), nullptr, nullptr, nullptr};
    cache.insert(std::move(e3));

    check(cache.size() == 2u && cache.evictions() == 1u, "LRU cache capped at 2 with 1 eviction");
    check(cache.find(1) != nullptr && cache.find(3) != nullptr && cache.find(2) == nullptr,
          "replayed key 1 kept while oldest key 2 evicted");
    check(MockHipGraphOps::destroyed_execs.size() == 2u &&
              MockHipGraphOps::destroyed_execs[0] == std::pair<int, std::uintptr_t>{0, 21u} &&
              MockHipGraphOps::destroyed_execs[1] == std::pair<int, std::uintptr_t>{1, 22u},
          "evicted multi-rank handles destroyed on owning devices");

    MockHipGraphOps::destroyed_execs.clear();
    MockHipGraphOps::fail_exec_handle = 11u;
    auto st = cache.invalidate_and_destroy();
    check(!st.ok(), "invalidate_and_destroy reports first failure");
    check(cache.size() == 0u, "cache cleared even after error");
    check(MockHipGraphOps::destroyed_execs.size() == 3u,
          "all remaining handles destroyed despite first error");
}

void test_scoped_capture_and_owned_exec() {
    MockHipGraphOps::reset();
    {
        shelf::gpu::ScopedGraphCapture<MockHipGraphOps> cap;
        check(cap.begin(1, nullptr).ok() && cap.active(), "capture begun");
        hipGraphExec_t exec = nullptr;
        check(cap.finish(exec).ok() && !cap.active() && exec != nullptr, "capture finished");
        check(MockHipGraphOps::destroyed_graphs.size() == 1u, "intermediate graph destroyed");
        shelf::gpu::OwnedGraphExec<MockHipGraphOps> owned(1, exec);
        check(static_cast<bool>(owned), "owned exec valid");
    }
    check(MockHipGraphOps::destroyed_execs.size() == 1u &&
              MockHipGraphOps::destroyed_execs[0].first == 1,
          "OwnedGraphExec destructor destroys handle on owning device");

    MockHipGraphOps::reset();
    MockHipGraphOps::next_end_err = hipErrorStreamCaptureInvalidated;
    {
        shelf::gpu::ScopedGraphCapture<MockHipGraphOps> cap;
        check(cap.begin(0, nullptr).ok(), "capture begun for invalidated cancel");
        check(cap.cancel().ok() && !cap.active(), "invalidated capture cancel succeeds cleanly");
    }
}

}

int main() {
    test_lru_cache_eviction_and_error_aggregation();
    test_scoped_capture_and_owned_exec();
    if (g_fail != 0) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS test_hip_graph_cache_cpu\n");
    return 0;
}
