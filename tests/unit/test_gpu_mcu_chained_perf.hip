#include "support/gpu_mcu_test_rig.h"
#include "support/test_harness.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;
using shelf_gpu_mcu_test::ProbeRig;

struct PerfResult {
    bool ok = false;
    double median_ms = 0.0;
    double mean_ms = 0.0;
    uint64_t mid_empty = 0;
    uint64_t doorbells = 0;
    uint32_t chained_records = 0;
    uint32_t final_output = 0;
};

PerfResult run_case(const char* label,
                    int clock_khz,
                    uint32_t dispatches,
                    uint32_t work,
                    uint32_t blocks,
                    bool use_chain,
                    uint32_t prepared_enabled,
                    mcu::McuDoorbellMode db_mode,
                    uint32_t db_batch,
                    uint32_t depth,
                    uint32_t warmup_runs,
                    uint32_t measure_runs) {
    PerfResult res{};
    ProbeRig rig;
    if (!rig.open(0, dispatches + 4u, 2u, 8u, 0u, dispatches + 16u, 1024u)) {
        return res;
    }

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<uint32_t> pcs;
    nodes.reserve(dispatches + 2u);
    pcs.reserve(dispatches);
    for (uint32_t i = 0; i < dispatches; ++i) {
        mcu::McuPlanNode n{};
        n.variant_id = 0u;
        n.completion_slot = 0u;
        n.value = 1u;
        n.element_count = 1u;
        n.input_slot = i == 0u ? mcu::kMcuNoInput : static_cast<uint16_t>(i - 1u);
        n.work = work;
        n.flags = mcu::kMcuNodeDispatch |
                  (use_chain ? mcu::kMcuNodeChainCapable : 0u);
        n.next = static_cast<uint16_t>(i + 1u);
        nodes.push_back(n);
        pcs.push_back(i);
    }
    mcu::McuPlanNode wait{};
    wait.completion_slot = 0u;
    wait.flags = mcu::kMcuNodeWait;
    wait.next = static_cast<uint16_t>(dispatches + 1u);
    nodes.push_back(wait);
    mcu::McuPlanNode end{};
    end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(end);

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_probe_variant(
            0u, use_chain ? rig.chained_meta : rig.fsm_meta, 64u, blocks)};
    if (!rig.upload_plan(nodes, vars)) return res;

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.prepared_enabled = prepared_enabled;
    cfg.chain_enabled = use_chain ? 1u : 0u;
    cfg.chain_counter = use_chain ? rig.chain_counter : nullptr;
    cfg.chain_max_rows = 32u;
    cfg.active_rows = 1u;
    cfg.doorbell_mode = static_cast<uint32_t>(db_mode);
    cfg.doorbell_batch = db_batch;
    cfg.queue_ahead_depth = depth;
    if (!rig.start_fsm(cfg)) return res;

    for (uint32_t r = 1u; r <= warmup_runs; ++r) {
        if (!rig.fsm.request_run().ok() || !rig.fsm.wait_plans(r, 30000u).ok()) {
            return res;
        }
    }
    const uint64_t empty_before = rig.fsm.mid_region_queue_empty_count();
    const uint64_t db_before = rig.fsm.doorbell_count();

    std::vector<double> samples_ms;
    samples_ms.reserve(measure_runs);
    double sum_ms = 0.0;
    for (uint32_t m = 1u; m <= measure_runs; ++m) {
        const uint32_t target = warmup_runs + m;
        if (!rig.fsm.request_run().ok() || !rig.fsm.wait_plans(target, 30000u).ok()) {
            return res;
        }
        const uint64_t ticks = rig.fsm.region_end_ts() - rig.fsm.region_start_ts();
        const double ms = mcu::gpu_wall_clock_ticks_to_ms(ticks, clock_khz);
        samples_ms.push_back(ms);
        sum_ms += ms;
    }
    if (!rig.drain_queue(10000u)) return res;
    if (rig.fsm.fault_code() != mcu::McuFaultCode::none) return res;

    std::sort(samples_ms.begin(), samples_ms.end());
    res.median_ms = samples_ms[samples_ms.size() / 2u];
    res.mean_ms = sum_ms / static_cast<double>(measure_runs);
    res.mid_empty = rig.fsm.mid_region_queue_empty_count() - empty_before;
    res.doorbells = (rig.fsm.doorbell_count() - db_before) / measure_runs;

    const auto recs = rig.read_records(dispatches);
    for (uint32_t i = 0; i < dispatches; ++i) {
        if ((recs[i].flags & mcu::kMcuRecordChained) != 0u) ++res.chained_records;
    }

    const auto out = rig.read_outputs({dispatches - 1u});
    res.final_output = out[0];
    res.ok = (res.final_output == dispatches);

    std::printf(
        "%-36s median=%.3f ms  mean=%.3f ms  mid_empty=%llu  doorbells/run=%llu  chained=%u/%u  out=%u\n",
        label, res.median_ms, res.mean_ms,
        static_cast<unsigned long long>(res.mid_empty),
        static_cast<unsigned long long>(res.doorbells),
        res.chained_records, dispatches, res.final_output);
    return res;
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
    auto rate = mcu::gpu_wall_clock_rate_khz(0);
    if (!ctx.check(rate.ok(), "wall clock rate queried")) {
        return ctx.finish("test_gpu_mcu_chained_perf");
    }
    const int clock_khz = rate.value();

    constexpr uint32_t kLayers = 32u;
    constexpr uint32_t kDispatchesPerLayer = 16u;
    constexpr uint32_t kTotalDispatches = kLayers * kDispatchesPerLayer;
    constexpr uint32_t kBlocks = 4u;
    constexpr uint32_t kWarmup = 3u;
    constexpr uint32_t kRuns = 15u;

    std::printf("--- workload: work=0 (dispatch+barrier overhead, %u dispatches, %u blocks) ---\n",
                kTotalDispatches, kBlocks);
    const PerfResult z_base = run_case(
        "A0: barrier=1 per_packet d=4",
        clock_khz, kTotalDispatches, 0u, kBlocks,
        false, 0u, mcu::McuDoorbellMode::per_packet, 1u, 4u, kWarmup, kRuns);
    const PerfResult z_b4 = run_case(
        "B01: chain=1 coalesce(4) d=16 p=0",
        clock_khz, kTotalDispatches, 0u, kBlocks,
        true, 0u, mcu::McuDoorbellMode::coalesce, 4u, 16u, kWarmup, kRuns);
    const PerfResult z_b8 = run_case(
        "B02: chain=1 coalesce(8) d=32 p=0",
        clock_khz, kTotalDispatches, 0u, kBlocks,
        true, 0u, mcu::McuDoorbellMode::coalesce, 8u, 32u, kWarmup, kRuns);
    const PerfResult z_b8p = run_case(
        "B03: chain=1 coalesce(8) d=32 p=1",
        clock_khz, kTotalDispatches, 0u, kBlocks,
        true, 1u, mcu::McuDoorbellMode::coalesce, 8u, 32u, kWarmup, kRuns);
    std::printf("work=0 delta(B02 vs A0): %.2f%% (%.3f ms -> %.3f ms, %.2f us/dispatch saved)\n",
                (z_base.median_ms - z_b8.median_ms) / z_base.median_ms * 100.0,
                z_base.median_ms, z_b8.median_ms,
                (z_base.median_ms - z_b8.median_ms) * 1000.0 / kTotalDispatches);

    std::printf("--- workload: work=128 (32-layer static region sim, %u dispatches, %u blocks) ---\n",
                kTotalDispatches, kBlocks);
    const PerfResult baseline = run_case(
        "A: barrier=1 per_packet d=4",
        clock_khz, kTotalDispatches, 128u, kBlocks,
        false, 0u, mcu::McuDoorbellMode::per_packet, 1u, 4u, kWarmup, kRuns);
    const PerfResult opt_b4 = run_case(
        "B1: chain=1 coalesce(4) d=16 prep=0",
        clock_khz, kTotalDispatches, 128u, kBlocks,
        true, 0u, mcu::McuDoorbellMode::coalesce, 4u, 16u, kWarmup, kRuns);
    const PerfResult opt_b8 = run_case(
        "B2: chain=1 coalesce(8) d=32 prep=0",
        clock_khz, kTotalDispatches, 128u, kBlocks,
        true, 0u, mcu::McuDoorbellMode::coalesce, 8u, 32u, kWarmup, kRuns);
    const PerfResult opt_b8_prep = run_case(
        "B3: chain=1 coalesce(8) d=32 prep=1",
        clock_khz, kTotalDispatches, 128u, kBlocks,
        true, 1u, mcu::McuDoorbellMode::coalesce, 8u, 32u, kWarmup, kRuns);

    ctx.check(z_base.ok && z_b4.ok && z_b8.ok && z_b8p.ok,
              "work=0 outputs match");
    ctx.check(baseline.ok && baseline.final_output == kTotalDispatches,
              "baseline outputs match");
    ctx.check(opt_b4.ok && opt_b4.final_output == kTotalDispatches,
              "chain coalesce(4) outputs match");
    ctx.check(opt_b8.ok && opt_b8.final_output == kTotalDispatches,
              "chain coalesce(8) outputs match");
    ctx.check(opt_b8_prep.ok && opt_b8_prep.final_output == kTotalDispatches,
              "chain coalesce(8) prepared outputs match");
    ctx.check(baseline.chained_records == 0u, "baseline has 0 chained records");
    ctx.check(opt_b4.chained_records == kTotalDispatches - 1u,
              "opt_b4 has N-1 chained records");
    ctx.check(opt_b8.chained_records == kTotalDispatches - 1u,
              "opt_b8 has N-1 chained records");
    ctx.check(opt_b8_prep.chained_records == kTotalDispatches - 1u,
              "opt_b8_prep has N-1 chained records");
    ctx.check(opt_b4.doorbells <= (kTotalDispatches / 4u) + 2u,
              "coalesce(4) maintains batched doorbell rate under backpressure");
    ctx.check(opt_b8.doorbells <= (kTotalDispatches / 8u) + 2u,
              "coalesce(8) maintains batched doorbell rate under backpressure");
    ctx.check(baseline.median_ms > 0.0 && opt_b8.median_ms > 0.0,
              "valid wall-clock timings recorded");

    const double speedup_b8 = (baseline.median_ms - opt_b8.median_ms) / baseline.median_ms * 100.0;
    const double speedup_b8p =
        (baseline.median_ms - opt_b8_prep.median_ms) / baseline.median_ms * 100.0;
    std::printf("work=128 delta(B2 vs A): %.2f%% (%.3f ms -> %.3f ms, %.2f us/dispatch saved)\n",
                speedup_b8, baseline.median_ms, opt_b8.median_ms,
                (baseline.median_ms - opt_b8.median_ms) * 1000.0 / kTotalDispatches);
    std::printf("work=128 delta(B3 vs A): %.2f%% (%.3f ms -> %.3f ms, %.2f us/dispatch saved)\n",
                speedup_b8p, baseline.median_ms, opt_b8_prep.median_ms,
                (baseline.median_ms - opt_b8_prep.median_ms) * 1000.0 / kTotalDispatches);

    return ctx.finish("test_gpu_mcu_chained_perf");
}
