#include "support/gpu_mcu_test_rig.h"
#include "support/test_harness.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;
using shelf_gpu_mcu_test::ProbeRig;

void test_configure_validation(shelf_test::TestContext& ctx) {
    ProbeRig rig;
    if (!ctx.check(rig.open(0, 16u, 4u, 8u), "validation rig opened")) return;

    std::vector<mcu::McuPlanNode> nodes(2);
    nodes[0].variant_id = 0u;
    nodes[0].completion_slot = 0u;
    nodes[0].element_count = 1u;
    nodes[0].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
    nodes[0].next = 1u;
    nodes[1].flags = mcu::kMcuNodeEnd;

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_probe_variant(0u, rig.chained_meta, 64u, 1u)};
    if (!ctx.check(rig.upload_plan(nodes, vars), "validation plan uploaded")) return;

    {
        auto f = mcu::GpuMcuFsm::create(0, rig.partition.control_stream());
        ctx.check(f.ok(), "fsm created for queue depth check");
        if (f.ok()) {
            auto fsm = f.release();
            auto cfg = rig.make_config({});
            cfg.queue_ahead_depth = cfg.queue.size + 1u;
            ctx.check(!fsm.configure(cfg).ok(), "queue depth larger than ring rejected");
            (void)fsm.shutdown();
        }
    }

    {
        auto f = mcu::GpuMcuFsm::create(0, rig.partition.control_stream());
        ctx.check(f.ok(), "fsm created for null counter check");
        if (f.ok()) {
            auto fsm = f.release();
            mcu::GpuMcuFsmConfig ov{};
            ov.chain_enabled = 1u;
            ov.chain_counter = nullptr;
            const shelf::Status st = fsm.configure(rig.make_config(ov));
            ctx.check(!st.ok(), "chain_enabled with null chain_counter rejected");
            (void)fsm.shutdown();
        }
    }

    {
        auto f = mcu::GpuMcuFsm::create(0, rig.partition.control_stream());
        ctx.check(f.ok(), "fsm created for short stride check");
        if (f.ok()) {
            auto fsm = f.release();
            mcu::GpuMcuFsmConfig ov{};
            ov.chain_enabled = 1u;
            ov.chain_counter = rig.chain_counter;
            ov.kernarg_slot_stride = mcu::kMcuChainRecOffset + sizeof(mcu::McuChainRec) - 16u;
            const shelf::Status st = fsm.configure(rig.make_config(ov));
            ctx.check(!st.ok(), "kernarg_slot_stride smaller than chain tail rejected");
            (void)fsm.shutdown();
        }
    }

    {
        std::vector<mcu::McuKernelVariantDesc> bad_vars = vars;
        bad_vars[0].kernarg_size = mcu::kMcuChainRecOffset;
        auto f = mcu::GpuMcuFsm::create(0, rig.partition.control_stream());
        ctx.check(f.ok(), "fsm created for variant overlap check");
        if (f.ok()) {
            auto fsm = f.release();
            mcu::GpuMcuFsmConfig cfg = rig.make_config(mcu::GpuMcuFsmConfig{});
            cfg.variants = bad_vars.data();
            cfg.chain_enabled = 1u;
            cfg.chain_counter = rig.chain_counter;
            const shelf::Status st = fsm.configure(cfg);
            ctx.check(!st.ok(), "variant kernarg+metadata overlapping kMcuChainRecOffset rejected");
            (void)fsm.shutdown();
        }
    }
}

void test_backward_compat_barrier1(shelf_test::TestContext& ctx) {
    ProbeRig rig;
    constexpr uint32_t kSteps = 8u;
    if (!ctx.check(rig.open(0, 16u, 2u, 8u, 0u, 32u), "compat rig opened")) return;

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<uint32_t> pcs;
    for (uint32_t i = 0; i < kSteps; ++i) {
        mcu::McuPlanNode n{};
        n.variant_id = (i % 2u == 0u) ? 0u : 1u;
        n.completion_slot = 0u;
        n.value = 10u + i;
        n.element_count = 1u;
        n.input_slot = i == 0u ? mcu::kMcuNoInput : static_cast<uint16_t>(i - 1u);
        n.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        n.next = static_cast<uint16_t>(i + 1u);
        nodes.push_back(n);
        pcs.push_back(i);
    }
    mcu::McuPlanNode wait{};
    wait.completion_slot = 0u;
    wait.flags = mcu::kMcuNodeWait;
    wait.next = static_cast<uint16_t>(kSteps + 1u);
    nodes.push_back(wait);
    mcu::McuPlanNode end{};
    end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(end);

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_probe_variant(0u, rig.fsm_meta, 64u, 1u),
        mcu::make_probe_variant(1u, rig.chained_meta, 64u, 1u),
    };
    if (!ctx.check(rig.upload_plan(nodes, vars), "compat plan uploaded")) return;

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.chain_enabled = 0u;
    if (!ctx.check(rig.start_fsm(cfg), "compat fsm started")) return;

    ctx.check(rig.fsm.request_run().ok(), "compat run requested");
    ctx.check(rig.fsm.wait_plans(1u, 15000u).ok(), "compat plan completed");
    ctx.check(rig.fsm.fault_code() == mcu::McuFaultCode::none, "compat no fault");
    ctx.check(rig.drain_queue(10000u), "compat queue drained");

    const std::vector<uint32_t> got = rig.read_outputs(pcs);
    uint32_t acc = 0u;
    bool match = true;
    for (uint32_t i = 0; i < kSteps; ++i) {
        acc += 10u + i;
        if (got[i] != acc) match = false;
    }
    ctx.check(match, "compat barrier=1 outputs match with chained_worker no-op");
    ctx.check(rig.read_chain_counter() == 0ull, "compat chain_counter stays zero");

    const auto recs = rig.read_records(kSteps);
    bool any_chained = false;
    for (uint32_t i = 0; i < kSteps; ++i) {
        if ((recs[i].flags & mcu::kMcuRecordChained) != 0u) any_chained = true;
    }
    ctx.check(!any_chained, "compat emits zero kMcuRecordChained records");
}

void test_chain_transitions(shelf_test::TestContext& ctx, uint32_t prepared_enabled) {
    constexpr uint32_t kBlocks = 4u;
    ProbeRig rig;
    if (!ctx.check(rig.open(0, 32u, 4u, 8u, 0u, 64u), "transition rig opened")) return;

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<uint32_t> dispatch_pcs;
    std::vector<bool> expected_chained;
    std::vector<uint32_t> values;
    uint32_t prev_pc = mcu::kMcuNoInput;

    auto push_dispatch = [&](uint16_t var_id, uint32_t extra_flags, uint32_t val,
                             bool expect_b0) {
        const uint32_t pc = static_cast<uint32_t>(nodes.size());
        mcu::McuPlanNode n{};
        n.variant_id = var_id;
        n.completion_slot = 0u;
        n.value = val;
        n.element_count = 1u;
        n.input_slot = static_cast<uint16_t>(prev_pc);
        n.work = 64u;
        n.flags = mcu::kMcuNodeDispatch | extra_flags;
        n.next = static_cast<uint16_t>(pc + 1u);
        nodes.push_back(n);
        dispatch_pcs.push_back(pc);
        expected_chained.push_back(expect_b0);
        values.push_back(val);
        prev_pc = pc;
    };
    auto push_wait = [&]() {
        const uint32_t pc = static_cast<uint32_t>(nodes.size());
        mcu::McuPlanNode w{};
        w.completion_slot = 0u;
        w.flags = mcu::kMcuNodeWait;
        w.next = static_cast<uint16_t>(pc + 1u);
        nodes.push_back(w);
    };

    push_dispatch(0u, mcu::kMcuNodeChainCapable, 1u, false);
    push_dispatch(0u, mcu::kMcuNodeChainCapable, 2u, true);
    push_dispatch(0u, mcu::kMcuNodeChainCapable, 3u, true);
    push_dispatch(1u, 0u, 4u, false);
    push_dispatch(0u, mcu::kMcuNodeChainCapable, 5u, false);
    push_dispatch(0u, mcu::kMcuNodeChainCapable, 6u, true);
    push_dispatch(0u, mcu::kMcuNodeChainCapable | mcu::kMcuNodeForceBarrier, 7u, false);
    push_dispatch(0u, mcu::kMcuNodeChainCapable, 8u, false);
    push_wait();
    push_dispatch(0u, mcu::kMcuNodeChainCapable, 9u, false);
    push_dispatch(0u, mcu::kMcuNodeChainCapable, 10u, true);
    push_wait();
    mcu::McuPlanNode end{};
    end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(end);

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_probe_variant(0u, rig.chained_meta, 64u, kBlocks),
        mcu::make_probe_variant(1u, rig.fsm_meta, 64u, 1u),
    };
    if (!ctx.check(rig.upload_plan(nodes, vars), "transition plan uploaded")) return;

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.prepared_enabled = prepared_enabled;
    cfg.chain_enabled = 1u;
    cfg.chain_counter = rig.chain_counter;
    cfg.chain_max_rows = 32u;
    cfg.active_rows = 1u;
    cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
    cfg.doorbell_batch = 4u;
    cfg.queue_ahead_depth = 16u;
    if (!ctx.check(rig.start_fsm(cfg), "transition fsm started")) return;

    constexpr uint32_t kRuns = 4u;
    for (uint32_t r = 1u; r <= kRuns; ++r) {
        ctx.check(rig.fsm.request_run().ok(), "transition run requested");
        ctx.check(rig.fsm.wait_plans(r, 15000u).ok(), "transition run completed");
        ctx.check(rig.fsm.fault_code() == mcu::McuFaultCode::none, "transition no fault");
    }
    ctx.check(rig.drain_queue(10000u), "transition queue drained");

    const std::vector<uint32_t> got = rig.read_outputs(dispatch_pcs);
    uint32_t acc = 0u;
    bool values_ok = true;
    for (std::size_t i = 0; i < values.size(); ++i) {
        acc += values[i];
        if (got[i] != acc) values_ok = false;
    }
    ctx.check(values_ok, prepared_enabled ? "prepared transition outputs match"
                                          : "normal transition outputs match");

    constexpr uint64_t kChainedEligiblePerRun = 8ull;
    const uint64_t expected_ctr = kChainedEligiblePerRun * kBlocks * kRuns;
    ctx.check(rig.read_chain_counter() == expected_ctr,
              prepared_enabled ? "prepared monotonic chain counter matches"
                               : "normal monotonic chain counter matches");

    const uint32_t n = static_cast<uint32_t>(dispatch_pcs.size());
    const auto recs = rig.read_records(n * kRuns);
    bool flags_ok = true;
    for (uint32_t r = 0; r < kRuns; ++r) {
        for (uint32_t i = 0; i < n; ++i) {
            const bool is_chained =
                (recs[r * n + i].flags & mcu::kMcuRecordChained) != 0u;
            if (is_chained != expected_chained[i]) {
                std::printf("FAIL: prepared=%u run=%u idx=%u chained=%u expected=%u\n",
                            prepared_enabled, r, i, is_chained ? 1u : 0u,
                            expected_chained[i] ? 1u : 0u);
                flags_ok = false;
            }
        }
    }
    ctx.check(flags_ok, prepared_enabled ? "prepared kMcuRecordChained pattern exact"
                                         : "normal kMcuRecordChained pattern exact");
}

void test_active_rows_fallback_and_slot_magic_clear(shelf_test::TestContext& ctx) {
    ProbeRig rig;
    constexpr uint32_t kSteps = 6u;
    if (!ctx.check(rig.open(0, 16u, 2u, 8u, 0u, 32u), "fallback rig opened")) return;

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<uint32_t> pcs;
    for (uint32_t i = 0; i < kSteps; ++i) {
        mcu::McuPlanNode n{};
        n.variant_id = 0u;
        n.completion_slot = 0u;
        n.value = 3u;
        n.element_count = 1u;
        n.input_slot = i == 0u ? mcu::kMcuNoInput : static_cast<uint16_t>(i - 1u);
        n.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        n.next = static_cast<uint16_t>(i + 1u);
        nodes.push_back(n);
        pcs.push_back(i);
    }
    mcu::McuPlanNode wait{};
    wait.completion_slot = 0u;
    wait.flags = mcu::kMcuNodeWait;
    wait.next = static_cast<uint16_t>(kSteps + 1u);
    nodes.push_back(wait);
    mcu::McuPlanNode end{};
    end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(end);

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_probe_variant(0u, rig.chained_meta, 64u, 2u)};
    if (!ctx.check(rig.upload_plan(nodes, vars), "fallback plan uploaded")) return;

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.chain_enabled = 1u;
    cfg.chain_counter = rig.chain_counter;
    cfg.chain_max_rows = 32u;
    cfg.active_rows = 1u;
    if (!ctx.check(rig.start_fsm(cfg), "fallback fsm started")) return;

    ctx.check(rig.fsm.request_run().ok(), "fallback run 1 (chained) requested");
    ctx.check(rig.fsm.wait_plans(1u, 15000u).ok(), "fallback run 1 completed");
    const uint64_t ctr_after_run1 = rig.read_chain_counter();
    ctx.check(ctr_after_run1 == static_cast<uint64_t>(kSteps) * 2ull,
              "run 1 incremented chain counter");

    std::atomic_ref<uint32_t>(rig.fsm.host_state()->active_rows)
        .store(33u, std::memory_order_release);
    ctx.check(rig.fsm.request_run().ok(), "fallback run 2 (rows=33) requested");
    ctx.check(rig.fsm.wait_plans(2u, 15000u).ok(), "fallback run 2 completed");
    ctx.check(rig.fsm.fault_code() == mcu::McuFaultCode::none, "fallback run 2 no fault");
    ctx.check(rig.drain_queue(10000u), "fallback queue drained");

    const uint64_t ctr_after_run2 = rig.read_chain_counter();
    ctx.check(ctr_after_run2 == ctr_after_run1,
              "rows > chain_max_rows clears rec->magic and does not increment chain_counter");

    const auto recs = rig.read_records(kSteps * 2u);
    bool run2_all_barrier1 = true;
    for (uint32_t i = kSteps; i < kSteps * 2u; ++i) {
        if ((recs[i].flags & mcu::kMcuRecordChained) != 0u) run2_all_barrier1 = false;
    }
    ctx.check(run2_all_barrier1, "rows > chain_max_rows falls back to barrier=1");

    const auto got = rig.read_outputs(pcs);
    bool outputs_ok = true;
    for (uint32_t i = 0; i < kSteps; ++i) {
        if (got[i] != 3u * (i + 1u)) outputs_ok = false;
    }
    ctx.check(outputs_ok, "fallback outputs match");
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
    {
        auto local_bytes = mcu::GpuMcuFsm::kernel_local_bytes();
        ctx.check(local_bytes.ok(), "queried gpu_mcu_fsm_kernel attributes");
        if (local_bytes.ok()) {
            ctx.check(local_bytes.value() == 0u,
                      "gpu_mcu_fsm_kernel scratch/localSizeBytes == 0 (spill=0)");
        }
    }
    test_configure_validation(ctx);
    test_backward_compat_barrier1(ctx);
    test_chain_transitions(ctx, 0u);
    test_chain_transitions(ctx, 1u);
    test_active_rows_fallback_and_slot_magic_clear(ctx);
    return ctx.finish("test_gpu_mcu_chained_launch");
}
