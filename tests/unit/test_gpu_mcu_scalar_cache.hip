#include "support/gpu_mcu_test_rig.h"
#include "support/test_harness.h"

#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    namespace mcu = shelf::runtime::gpu_mcu;
    using shelf_gpu_mcu_test::ProbeRig;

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

    constexpr uint32_t kPairsPerPlan = 256u;
    constexpr uint32_t kPlans = 20u;
    constexpr uint32_t kTotalPairs = kPairsPerPlan * kPlans;
    constexpr uint32_t kWordCount = 32u;
    constexpr uint32_t kBlocks = 4u;
    constexpr uint32_t kDispatchesPerPlan = kPairsPerPlan * 2u;

    ProbeRig rig;
    if (!ctx.check(rig.open(0, kDispatchesPerPlan + 4u, 4u, 8u, 0u, 1024u, 1024u),
                   "scalar cache rig opened")) {
        return ctx.finish("test_gpu_mcu_scalar_cache");
    }

    uint32_t* table_dev = nullptr;
    uint32_t* result_dev = nullptr;
    mcu::GpuMcuScalarTestArgs* args_dev = nullptr;
    if (!ctx.check(hipMalloc(reinterpret_cast<void**>(&table_dev),
                             kWordCount * sizeof(uint32_t)) == hipSuccess,
                   "table allocated") ||
        !ctx.check(hipMalloc(reinterpret_cast<void**>(&result_dev),
                             2u * sizeof(uint32_t)) == hipSuccess,
                   "result allocated") ||
        !ctx.check(hipMalloc(reinterpret_cast<void**>(&args_dev),
                             kDispatchesPerPlan * sizeof(mcu::GpuMcuScalarTestArgs)) == hipSuccess,
                   "scalar args allocated")) {
        return ctx.finish("test_gpu_mcu_scalar_cache");
    }
    (void)hipMemset(table_dev, 0, kWordCount * sizeof(uint32_t));
    (void)hipMemset(result_dev, 0, 2u * sizeof(uint32_t));

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<mcu::McuKernargSourceDesc> sources;
    std::vector<mcu::GpuMcuScalarTestArgs> host_args(kDispatchesPerPlan);

    for (uint32_t p = 0; p < kPairsPerPlan; ++p) {
        const uint32_t w_idx = p * 2u;
        const uint32_t r_idx = p * 2u + 1u;

        mcu::McuPlanNode w_node{};
        w_node.variant_id = 0u;
        w_node.completion_slot = 0u;
        w_node.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        w_node.next = static_cast<uint16_t>(r_idx);
        nodes.push_back(w_node);

        mcu::McuKernargSourceDesc w_src{};
        w_src.source = reinterpret_cast<uint64_t>(args_dev + w_idx);
        w_src.explicit_args_bytes = static_cast<uint32_t>(sizeof(mcu::GpuMcuScalarTestArgs));
        w_src.flags = mcu::kMcuKernargSourcePrepared;
        sources.push_back(w_src);

        mcu::McuPlanNode r_node{};
        r_node.variant_id = 1u;
        r_node.completion_slot = 0u;
        r_node.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        r_node.next = static_cast<uint16_t>(r_idx + 1u);
        nodes.push_back(r_node);

        mcu::McuKernargSourceDesc r_src{};
        r_src.source = reinterpret_cast<uint64_t>(args_dev + r_idx);
        r_src.explicit_args_bytes = static_cast<uint32_t>(sizeof(mcu::GpuMcuScalarTestArgs));
        r_src.flags = mcu::kMcuKernargSourcePrepared;
        sources.push_back(r_src);
    }

    mcu::McuPlanNode wait{};
    wait.completion_slot = 0u;
    wait.flags = mcu::kMcuNodeWait;
    wait.next = static_cast<uint16_t>(kDispatchesPerPlan + 1u);
    nodes.push_back(wait);
    sources.push_back(mcu::McuKernargSourceDesc{});

    mcu::McuPlanNode end{};
    end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(end);
    sources.push_back(mcu::McuKernargSourceDesc{});

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_kernel_variant(0u, rig.scalar_writer_meta, 0u, 64u, kBlocks,
                                 mcu::kMcuAgentAqlPolicy),
        mcu::make_kernel_variant(1u, rig.scalar_reader_meta, 0u, 64u, kBlocks,
                                 mcu::kMcuAgentAqlPolicy),
    };
    if (!ctx.check(rig.upload_plan(nodes, vars, &sources), "scalar cache plan uploaded")) {
        (void)hipFree(args_dev);
        (void)hipFree(result_dev);
        (void)hipFree(table_dev);
        return ctx.finish("test_gpu_mcu_scalar_cache");
    }

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.prepared_enabled = 1u;
    cfg.chain_enabled = 1u;
    cfg.chain_counter = rig.chain_counter;
    cfg.chain_max_rows = 32u;
    cfg.active_rows = 1u;
    cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
    cfg.doorbell_batch = 8u;
    cfg.queue_ahead_depth = 32u;
    if (!ctx.check(rig.start_fsm(cfg), "scalar cache fsm started")) {
        (void)hipFree(args_dev);
        (void)hipFree(result_dev);
        (void)hipFree(table_dev);
        return ctx.finish("test_gpu_mcu_scalar_cache");
    }

    uint32_t last_expected_hash = 0u;
    for (uint32_t plan_idx = 0; plan_idx < kPlans; ++plan_idx) {
        const uint32_t gen_base = plan_idx * kDispatchesPerPlan;
        for (uint32_t p = 0; p < kPairsPerPlan; ++p) {
            const uint32_t seed = plan_idx * kPairsPerPlan + p + 1u;
            const uint32_t w_idx = p * 2u;
            const uint32_t r_idx = p * 2u + 1u;
            host_args[w_idx] = mcu::GpuMcuScalarTestArgs{
                .table_ptr = reinterpret_cast<uint64_t>(table_dev),
                .output_ptr = reinterpret_cast<uint64_t>(result_dev),
                .device_completion = 0ull,
                .iteration_seed = seed,
                .word_count = kWordCount,
                .generation = gen_base + w_idx + 1u,
                .flags = 0u,
            };
            host_args[r_idx] = mcu::GpuMcuScalarTestArgs{
                .table_ptr = reinterpret_cast<uint64_t>(table_dev),
                .output_ptr = reinterpret_cast<uint64_t>(result_dev),
                .device_completion = (p + 1u == kPairsPerPlan)
                                         ? reinterpret_cast<uint64_t>(rig.completions)
                                         : 0ull,
                .iteration_seed = seed,
                .word_count = kWordCount,
                .generation = gen_base + r_idx + 1u,
                .flags = 0u,
            };
            if (plan_idx + 1u == kPlans && p + 1u == kPairsPerPlan) {
                uint32_t h = 0u;
                for (uint32_t i = 0; i < kWordCount; ++i) {
                    h ^= (seed * 2654435761u) ^ (i * 0x9e3779b9u) ^ 0xa5a55a5au;
                }
                last_expected_hash = h;
            }
        }
        (void)rig.host_to_device(args_dev, host_args.data(),
                                 host_args.size() * sizeof(mcu::GpuMcuScalarTestArgs));
        if (!ctx.check(rig.fsm.request_run().ok(), "scalar cache plan requested") ||
            !ctx.check(rig.fsm.wait_plans(plan_idx + 1u, 30000u).ok(),
                       "scalar cache plan completed")) {
            break;
        }
    }

    ctx.check(rig.fsm.fault_code() == mcu::McuFaultCode::none, "scalar cache no fault");
    ctx.check(rig.drain_queue(10000u), "scalar cache queue drained");

    uint32_t host_result[2] = {0xffffffffu, 0u};
    (void)rig.device_to_host(host_result, result_dev, sizeof(host_result));
    ctx.check(host_result[0] == 0u, "zero K$ scalar read mismatches across 5120 chained pairs");
    ctx.check(host_result[1] == last_expected_hash,
              "final K$ scalar hash matches expected bit pattern");
    ctx.check(rig.read_chain_counter() ==
                  static_cast<uint64_t>(kTotalPairs) * 2ull * kBlocks,
              "chain counter equals total executed workgroups");

    const auto recs = rig.read_records(kDispatchesPerPlan);
    uint32_t chained_count = 0u;
    for (uint32_t i = 0; i < kDispatchesPerPlan; ++i) {
        if ((recs[i].flags & mcu::kMcuRecordChained) != 0u) ++chained_count;
    }
    ctx.check(chained_count == kDispatchesPerPlan - 1u,
              "all dispatches after first ran with barrier=0");

    std::printf("scalar_cache_test: pairs=%u blocks=%u mismatches=%u hash=0x%08x\n",
                kTotalPairs, kBlocks, host_result[0], host_result[1]);

    (void)rig.close();
    (void)hipFree(args_dev);
    (void)hipFree(result_dev);
    (void)hipFree(table_dev);
    return ctx.finish("test_gpu_mcu_scalar_cache");
}
