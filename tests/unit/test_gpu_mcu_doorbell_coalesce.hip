#include "support/gpu_mcu_test_rig.h"
#include "support/test_harness.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;
using shelf_gpu_mcu_test::ProbeRig;

void test_first_packet_immediate_doorbell(shelf_test::TestContext& ctx) {
    constexpr uint32_t kDispatches = 9u;
    constexpr uint32_t kBatch = 4u;
    ProbeRig rig;
    if (!ctx.check(rig.open(0, 16u, 2u, 8u, 0u, 32u), "first-packet rig opened")) return;

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<uint32_t> pcs;
    for (uint32_t i = 0; i < kDispatches; ++i) {
        mcu::McuPlanNode n{};
        n.variant_id = 0u;
        n.completion_slot = 0u;
        n.value = 1u;
        n.element_count = 1u;
        n.input_slot = i == 0u ? mcu::kMcuNoInput : static_cast<uint16_t>(i - 1u);
        n.work = 64u;
        n.flags = mcu::kMcuNodeDispatch;
        n.next = static_cast<uint16_t>(i + 1u);
        nodes.push_back(n);
        pcs.push_back(i);
    }
    mcu::McuPlanNode wait{};
    wait.completion_slot = 0u;
    wait.flags = mcu::kMcuNodeWait;
    wait.next = static_cast<uint16_t>(kDispatches + 1u);
    nodes.push_back(wait);
    mcu::McuPlanNode end{};
    end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(end);

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_probe_variant(0u, rig.fsm_meta, 64u, 1u)};
    if (!ctx.check(rig.upload_plan(nodes, vars), "first-packet plan uploaded")) return;

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
    cfg.doorbell_batch = kBatch;
    cfg.queue_ahead_depth = 16u;
    if (!ctx.check(rig.start_fsm(cfg), "first-packet fsm started")) return;

    ctx.check(rig.fsm.request_run().ok(), "first-packet run requested");
    ctx.check(rig.fsm.wait_plans(1u, 15000u).ok(), "first-packet plan completed");
    ctx.check(rig.fsm.fault_code() == mcu::McuFaultCode::none, "first-packet no fault");
    ctx.check(rig.drain_queue(10000u), "first-packet queue drained");

    const auto recs = rig.read_records(kDispatches);
    ctx.check((recs[0].flags & mcu::kMcuRecordDoorbell) != 0u,
              "first packet rings doorbell immediately in coalesce mode");
    ctx.check((recs[4].flags & mcu::kMcuRecordDoorbell) != 0u,
              "5th packet rings doorbell at batch=4 boundary");
    ctx.check((recs[8].flags & mcu::kMcuRecordDoorbell) != 0u,
              "9th packet rings doorbell at batch=4 boundary");
    ctx.check(rig.fsm.doorbell_count() == 3u, "total doorbells == 3 for 9 packets (0, 4, 8)");

    const auto got = rig.read_outputs(pcs);
    bool match = true;
    for (uint32_t i = 0; i < kDispatches; ++i) {
        if (got[i] != i + 1u) match = false;
    }
    ctx.check(match, "first-packet coalesce outputs match");
}

void test_deadlock_resilience_1000_iters(shelf_test::TestContext& ctx,
                                         uint32_t prepared_enabled,
                                         uint32_t chain_enabled) {
    constexpr uint32_t kDispatches = 12u;
    constexpr uint32_t kIterations = 1000u;
    ProbeRig rig;
    if (!ctx.check(rig.open(0, 32u, 2u, 8u, 0u, 64u, 1024u), "deadlock rig opened")) return;

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<uint32_t> pcs;
    for (uint32_t i = 0; i < kDispatches; ++i) {
        mcu::McuPlanNode n{};
        n.variant_id = 0u;
        n.completion_slot = 0u;
        n.value = 1u;
        n.element_count = 1u;
        n.input_slot = i == 0u ? mcu::kMcuNoInput : static_cast<uint16_t>(i - 1u);
        n.work = 8u;
        n.flags = mcu::kMcuNodeDispatch |
                  (chain_enabled != 0u ? mcu::kMcuNodeChainCapable : 0u);
        n.next = static_cast<uint16_t>(i + 1u);
        nodes.push_back(n);
        pcs.push_back(i);
    }
    mcu::McuPlanNode wait{};
    wait.completion_slot = 0u;
    wait.flags = mcu::kMcuNodeWait;
    wait.next = static_cast<uint16_t>(kDispatches + 1u);
    nodes.push_back(wait);
    mcu::McuPlanNode end{};
    end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(end);

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_probe_variant(
            0u, chain_enabled != 0u ? rig.chained_meta : rig.fsm_meta, 64u, 1u)};
    if (!ctx.check(rig.upload_plan(nodes, vars), "deadlock plan uploaded")) return;

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.prepared_enabled = prepared_enabled;
    cfg.chain_enabled = chain_enabled;
    cfg.chain_counter = chain_enabled != 0u ? rig.chain_counter : nullptr;
    cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
    cfg.doorbell_batch = 8u;
    cfg.queue_ahead_depth = 4u;
    if (!ctx.check(rig.start_fsm(cfg), "deadlock fsm started")) return;

    bool all_ok = true;
    for (uint32_t it = 1u; it <= kIterations; ++it) {
        if (!rig.fsm.request_run().ok() || !rig.fsm.wait_plans(it, 15000u).ok()) {
            std::printf("FAIL: deadlock test stalled at iter=%u (prepared=%u chain=%u)\n",
                        it, prepared_enabled, chain_enabled);
            all_ok = false;
            break;
        }
    }
    ctx.check(all_ok, prepared_enabled ? "1000 iters depth=4 batch=8 prepared+chain no deadlock"
                                       : "1000 iters depth=4 batch=8 normal no deadlock");
    ctx.check(rig.fsm.fault_code() == mcu::McuFaultCode::none, "deadlock test no fault");
    ctx.check(rig.fsm.dispatches() == static_cast<uint64_t>(kIterations) * kDispatches,
              "deadlock test total dispatches exact");
    ctx.check(rig.drain_queue(10000u), "deadlock test queue drained");

    const auto got = rig.read_outputs(pcs);
    bool match = true;
    for (uint32_t i = 0; i < kDispatches; ++i) {
        if (got[i] != i + 1u) match = false;
    }
    ctx.check(match, "deadlock test outputs exact");
    if (chain_enabled != 0u) {
        ctx.check(rig.read_chain_counter() ==
                      static_cast<uint64_t>(kIterations) * kDispatches,
                  "deadlock test chain_counter matches total dispatches");
    }
}

void test_end_flush_before_done_signal(shelf_test::TestContext& ctx) {
    constexpr uint32_t kDispatches = 5u;
    ProbeRig rig;
    if (!ctx.check(rig.open(0, 16u, 2u, 8u, 0u, 32u), "end-flush rig opened")) return;

    void* signals_host = nullptr;
    void* signals_dev = nullptr;
    if (!ctx.check(hipHostMalloc(&signals_host, 3u * sizeof(uint32_t),
                                 hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess,
                   "external signals allocated")) {
        return;
    }
    if (!ctx.check(hipHostGetDevicePointer(&signals_dev, signals_host, 0) == hipSuccess,
                   "external signals mapped")) {
        (void)hipFreeHost(signals_host);
        return;
    }
    auto* sig_h = static_cast<uint32_t*>(signals_host);
    auto* sig_d = static_cast<uint32_t*>(signals_dev);
    sig_h[0] = 0u;
    sig_h[1] = 0u;
    sig_h[2] = 0xffffffffu;

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<uint32_t> pcs;
    for (uint32_t i = 0; i < kDispatches; ++i) {
        mcu::McuPlanNode n{};
        n.variant_id = 0u;
        n.completion_slot = 0u;
        n.value = 7u;
        n.element_count = 1u;
        n.input_slot = i == 0u ? mcu::kMcuNoInput : static_cast<uint16_t>(i - 1u);
        n.work = 32u;
        n.flags = mcu::kMcuNodeDispatch;
        n.next = static_cast<uint16_t>(i + 1u);
        nodes.push_back(n);
        pcs.push_back(i);
    }
    mcu::McuPlanNode end{};
    end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(end);

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_probe_variant(0u, rig.fsm_meta, 64u, 1u)};
    if (!ctx.check(rig.upload_plan(nodes, vars), "end-flush plan uploaded")) {
        (void)hipFreeHost(signals_host);
        return;
    }

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
    cfg.doorbell_batch = 8u;
    cfg.queue_ahead_depth = 16u;
    cfg.start_signal = sig_d + 0;
    cfg.done_signal = sig_d + 1;
    cfg.result_code = sig_d + 2;
    if (!ctx.check(rig.start_fsm(cfg), "end-flush fsm started")) {
        (void)hipFreeHost(signals_host);
        return;
    }

    std::atomic_ref<uint32_t>(sig_h[0]).store(UINT32_MAX, std::memory_order_release);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    bool done_seen = false;
    while (std::chrono::steady_clock::now() < deadline) {
        if (std::atomic_ref<uint32_t>(sig_h[1]).load(std::memory_order_acquire) == UINT32_MAX) {
            done_seen = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
    ctx.check(done_seen, "external done signal observed");
    ctx.check(std::atomic_ref<uint32_t>(sig_h[2]).load(std::memory_order_acquire) == 0u,
              "external result code is 0");

    const auto recs = rig.read_records(kDispatches);
    const uint64_t end_ts = rig.fsm.region_end_ts();
    ctx.check((recs[kDispatches - 1u].flags & mcu::kMcuRecordDoorbell) != 0u,
              "tail packet flushed doorbell before done signal");
    ctx.check(recs[kDispatches - 1u].doorbell_ts != 0ull &&
                  recs[kDispatches - 1u].doorbell_ts <= end_ts,
              "tail doorbell timestamp precedes region_end_ts and done signal");

    ctx.check(rig.drain_queue(10000u), "end-flush queue drains without hang");
    const auto got = rig.read_outputs(pcs);
    bool match = true;
    for (uint32_t i = 0; i < kDispatches; ++i) {
        if (got[i] != 7u * (i + 1u)) match = false;
    }
    ctx.check(match, "end-flush outputs match");
    std::atomic_ref<uint32_t>(sig_h[0]).store(0u, std::memory_order_release);
    const auto wrap_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::atomic_ref<uint32_t>(sig_h[1]).load(std::memory_order_acquire) != 0u &&
           std::chrono::steady_clock::now() < wrap_deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
    ctx.check(std::atomic_ref<uint32_t>(sig_h[1]).load(std::memory_order_acquire) == 0u,
              "external epoch wraps to zero");
    ctx.check(rig.drain_queue(10000u), "wrapped queue drains");

    (void)rig.close();
    (void)hipFreeHost(signals_host);
}

}

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("FAIL: hipSetDevice\n");
        return 1;
    }

    shelf_test::TestContext ctx;
    test_first_packet_immediate_doorbell(ctx);
    test_deadlock_resilience_1000_iters(ctx, 0u, 0u);
    test_deadlock_resilience_1000_iters(ctx, 1u, 1u);
    test_end_flush_before_done_signal(ctx);
    return ctx.finish("test_gpu_mcu_doorbell_coalesce");
}
