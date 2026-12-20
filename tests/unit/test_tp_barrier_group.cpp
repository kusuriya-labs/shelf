#include <shelf/runtime/tp/tp_barrier_group.h>

#include "shelf/runtime/tp/tp_transport_internal.h"
#include "shelf/runtime/tp/tp_worker_start.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <string>
#include <thread>

using shelf::Status;
using shelf::runtime::TpBarrierGroup;
using shelf::runtime::TpSumInvocation;
using shelf::runtime::TpSumTarget;
using shelf::runtime::TpTransport;

static int g_fail = 0;

static void fail(const std::string& msg) {
    g_fail++;
    std::printf("FAIL %s\n", msg.c_str());
}

static void check(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

static Status make_reason() {
    return Status::invalid_state("root cause", __FILE__, __LINE__);
}

class ValidatingTransport final : public TpTransport {
public:
    bool stream_signal_ready() const noexcept override { return true; }
    std::size_t inbox_capacity() const noexcept override { return 4096; }
    const char* name() const noexcept override { return "validating"; }

    Status sum_hidden(const TpSumInvocation& invocation) override {
        calls.fetch_add(1);
        std::size_t bytes = 0;
        return shelf::runtime::validate_tp_sum_invocation(
            invocation, static_cast<std::size_t>(invocation.targets.size()), bytes);
    }

    std::atomic<int> calls{0};
};

static TpSumTarget empty_target() { return TpSumTarget{}; }

static TpSumTarget filled_target(void* ptr) {
    TpSumTarget target;
    target.ptr = ptr;
    target.rows = 1;
    target.row_stride = 16;
    target.feature_count = 4;
    target.dtype = shelf::runtime::ValueDType::F32;
    return target;
}

static void arrive_both(TpBarrierGroup& group, const TpSumTarget& rank0,
                        const TpSumTarget& rank1, Status& out0, Status& out1) {
    std::thread t0([&] { out0 = group.arrive(0, rank0, nullptr, false); });
    std::thread t1([&] { out1 = group.arrive(1, rank1, nullptr, false); });
    t0.join();
    t1.join();
}

static void test_abort_reports_reason() {
    TpBarrierGroup group(2, {0, 1}, nullptr);

    check(group.rank_count() == 2u, "pair barrier exposes two ranks");
    check(!group.aborted(), "fresh barrier group is not aborted");
    check(group.abort_status().ok(), "fresh barrier group has no abort reason");

    const Status reason = make_reason();
    group.abort(reason);

    check(group.aborted(), "abort sets aborted");
    const Status stored = group.abort_status();
    check(stored.code() == reason.code(), "abort status keeps code");
    check(stored.message() == reason.message(), "abort status keeps message");

    TpSumTarget target;
    const Status arrived = group.arrive(0, target, nullptr, false);
    check(arrived.message() == reason.message(), "arrive reports abort reason");

    group.abort(Status::invalid_state("second abort", __FILE__, __LINE__));
    check(group.abort_status().message() == reason.message(),
          "abort keeps first reason");
}

static void test_empty_targets_skip_sum() {
    ValidatingTransport transport;
    TpBarrierGroup group(2, {0, 1}, &transport);
    Status out0 = Status::make_ok();
    Status out1 = Status::make_ok();
    arrive_both(group, empty_target(), empty_target(), out0, out1);

    check(out0.ok() && out1.ok(), "all-empty barrier returns ok on both ranks");
    check(transport.calls.load() == 0, "all-empty barrier skips the sum");
    check(!group.aborted(), "all-empty barrier does not abort");
}

static void test_filled_targets_sum_once() {
    int storage = 0;
    ValidatingTransport transport;
    TpBarrierGroup group(2, {0, 1}, &transport);
    Status out0 = Status::make_ok();
    Status out1 = Status::make_ok();
    arrive_both(group, filled_target(&storage), filled_target(&storage), out0, out1);

    check(out0.ok() && out1.ok(), "filled barrier returns ok on both ranks");
    check(transport.calls.load() == 1, "filled barrier sums once");
    check(!group.aborted(), "filled barrier does not abort");
}

static void test_partial_empty_keeps_guard() {
    int storage = 0;
    ValidatingTransport transport;
    TpBarrierGroup group(2, {0, 1}, &transport);
    Status out0 = Status::make_ok();
    Status out1 = Status::make_ok();
    arrive_both(group, empty_target(), filled_target(&storage), out0, out1);

    check(transport.calls.load() == 1, "partially empty barrier still validates");
    check(!out0.ok() && !out1.ok(), "partially empty barrier fails on both ranks");
    check(out0.message().find("tp sum target is empty") != std::string::npos,
          "partially empty barrier reports the empty target");
    check(group.aborted(), "partially empty barrier aborts");
}

static void test_collective_megakernel_choice() {
    TpBarrierGroup group(2, {0, 1}, nullptr);
    auto run = [&](bool first_rank) {
        for (bool peer_eligible : {true, false, true}) {
            auto result = group.agree_on_megakernel(first_rank || peer_eligible);
            check(result.ok() && result.value() == peer_eligible, "collective kernel choice");
        }
        using Plan = shelf::runtime::TpMegakernelPlan;
        const Plan expected{124u, 16u, true, true};
        for (auto plan : {Plan{}, Plan{128u, 16u, true, true}, Plan{124u, 1u, true, true},
                          Plan{124u, 16u, false, true}, Plan{124u, 16u, true, false}, expected}) {
            auto result = group.agree_on_megakernel(true, first_rank ? expected : plan);
            check(result.ok() && result.value() == (plan == expected), "collective MCU plan agreement");
        }
    };
    std::thread peer(run, false);
    run(true);
    peer.join();
}

static void test_collective_continuous_graph_choice() {
    TpBarrierGroup group(4, {0, 1, 2, 3}, nullptr);
    check(group.rank_count() == 4u, "quad barrier exposes four ranks");
    auto run = [&](int r) {
        auto r1 = group.agree_on_continuous_graph(true);
        check(r1.ok() && r1.value(), "continuous graph agreement all-true");
        auto r2 = group.agree_on_continuous_graph(r != 2);
        check(r2.ok() && !r2.value(), "continuous graph agreement single-false rejects");
    };
    std::vector<std::thread> threads;
    for (int r = 1; r < 4; ++r) threads.emplace_back(run, r);
    run(0);
    for (auto& t : threads) t.join();
}

static void test_continuous_graph_abort_cancels() {
    TpBarrierGroup group(2, {0, 1}, nullptr);
    shelf::Result<bool> res = false;
    std::thread rank([&] { res = group.agree_on_continuous_graph(true); });
    group.abort(make_reason());
    rank.join();
    check(!res.ok() && res.status().message() == make_reason().message(),
          "abort unblocks continuous graph agreement with root reason");
}

class ParityTrackingTransport final : public TpTransport {
public:
    bool stream_signal_ready() const noexcept override { return true; }
    std::size_t inbox_capacity() const noexcept override { return 4096; }
    const char* name() const noexcept override { return "parity-tracking"; }

    Status sum_hidden(const TpSumInvocation& invocation) override {
        last_peer_written_0.store(invocation.peer_written.size() > 0 && invocation.peer_written[0],
                                  std::memory_order_relaxed);
        last_peer_written_1.store(invocation.peer_written.size() > 1 && invocation.peer_written[1],
                                  std::memory_order_relaxed);
        std::size_t bytes = 0;
        return shelf::runtime::validate_tp_sum_invocation(
            invocation, static_cast<std::size_t>(invocation.targets.size()), bytes);
    }

    void advance_barrier(int rank) noexcept override {
        if (rank >= 0 && rank < 2) {
            advances[rank].fetch_add(1, std::memory_order_release);
        }
    }

    std::atomic<int> advances[2]{0, 0};
    std::atomic<bool> last_peer_written_0{false};
    std::atomic<bool> last_peer_written_1{false};
};

static void test_advance_barrier_before_wake() {
    int storage = 0;
    ParityTrackingTransport transport;
    TpBarrierGroup group(2, {0, 1}, &transport);
    std::atomic<bool> parity_ok{true};
    constexpr int kRounds = 64;
    auto worker = [&](int rank) {
        for (int round = 0; round < kRounds; ++round) {
            const bool pw = ((round + rank) & 1) == 0;
            const Status st = group.arrive(rank, filled_target(&storage), nullptr, pw);
            if (!st.ok()) {
                parity_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if (transport.advances[rank].load(std::memory_order_acquire) != round + 1) {
                parity_ok.store(false, std::memory_order_relaxed);
            }
        }
    };
    std::thread t0(worker, 0);
    std::thread t1(worker, 1);
    t0.join();
    t1.join();
    check(parity_ok.load(), "advance_barrier completes before arrive wakes any rank");
    check(transport.advances[0].load() == kRounds && transport.advances[1].load() == kRounds,
          "advance_barrier runs once per barrier per rank");
    check(!transport.last_peer_written_0.load() && transport.last_peer_written_1.load(),
          "arrive forwards per-rank peer_written flags to TpSumInvocation");
}

int main() {
    struct Worker { std::thread thread; };
    std::vector<std::unique_ptr<Worker>> workers;
    for (int r = 0; r < 4; ++r) workers.push_back(std::make_unique<Worker>());
    std::atomic<int> entered{0}, running{0};
    auto startup = shelf::runtime::start_tp_workers(workers, [&](std::size_t r) -> shelf::Result<int> {
        ++entered;
        if (r == 2) return make_reason();
        return int(r);
    }, [&](std::size_t) { ++running; });
    check(startup.message() == make_reason().message() && entered == 4, "all rank startup results collected");
    for (auto& w : workers) w->thread.join();
    check(running == 3, "failed rank never enters the job loop");
    test_collective_megakernel_choice();
    test_collective_continuous_graph_choice();
    test_continuous_graph_abort_cancels();
    test_abort_reports_reason();
    {
        ValidatingTransport transport;
        TpBarrierGroup group(2, {0, 1}, &transport);
        int storage;
        Status result = Status::make_ok();
        std::thread rank([&] { result = group.arrive(0, filled_target(&storage), nullptr, false); });
        group.abort(make_reason());
        rank.join();
        check(result.message() == make_reason().message() && transport.calls == 0,
              "peer failure cancels signal collective before device submission");
    }
    test_empty_targets_skip_sum();
    test_filled_targets_sum_once();
    test_partial_empty_keeps_guard();
    test_advance_barrier_before_wake();
    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
