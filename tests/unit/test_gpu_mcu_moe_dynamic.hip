#include "support/gpu_mcu_test_rig.h"
#include "support/test_harness.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;
using shelf_gpu_mcu_test::ProbeRig;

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
    auto local_bytes = mcu::GpuMcuFsm::kernel_local_bytes();
    ctx.check(local_bytes.ok() && local_bytes.value() == 0u,
              "gpu_mcu_fsm_kernel scratch/localSizeBytes == 0 with MoE dynamic rule");

    auto rate = mcu::gpu_wall_clock_rate_khz(0);
    if (!ctx.check(rate.ok(), "wall clock rate queried")) {
        return ctx.finish("test_gpu_mcu_moe_dynamic");
    }

    constexpr uint32_t kGroupCap = 128u;
    constexpr uint32_t kRoundsPerPlan = 16u;
    constexpr uint32_t kPlans = 320u;
    constexpr uint32_t kTotalRounds = kRoundsPerPlan * kPlans;
    constexpr uint32_t kNodesPerRound = 3u;
    constexpr uint32_t kDispatchNodes = kRoundsPerPlan * kNodesPerRound;

    ProbeRig rig;
    if (!ctx.check(rig.open(0, kDispatchNodes + 4u, 6u, 8u, 0u, 256u, 1024u),
                   "moe dynamic rig opened")) {
        return ctx.finish("test_gpu_mcu_moe_dynamic");
    }

    const mcu::GpuMcuWorkerImage img = mcu::gpu_mcu_worker_image();
    auto r_code_res = mcu::GpuMcuAqlCodeObject::load_memory(
        rig.queue, img.data, img.bytes, mcu::kGpuMcuMoeSynthRouterSymbol);
    auto sp_code_res = mcu::GpuMcuAqlCodeObject::load_memory(
        rig.queue, img.data, img.bytes, mcu::kGpuMcuMoeSynthExpertSparseSymbol);
    auto dn_code_res = mcu::GpuMcuAqlCodeObject::load_memory(
        rig.queue, img.data, img.bytes, mcu::kGpuMcuMoeSynthExpertDenseSymbol);
    if (!ctx.check(r_code_res.ok() && sp_code_res.ok() && dn_code_res.ok(),
                   "moe synth worker kernels loaded")) {
        return ctx.finish("test_gpu_mcu_moe_dynamic");
    }
    auto r_code = r_code_res.release();
    auto sp_code = sp_code_res.release();
    auto dn_code = dn_code_res.release();

    uint32_t* hit_count_dev = nullptr;
    uint32_t* hit_rows_dev = nullptr;
    uint32_t* obs_dev = nullptr;
    mcu::GpuMcuMoeSynthRouterArgs* router_args_dev = nullptr;
    mcu::GpuMcuMoeSynthExpertArgs* expert_args_dev = nullptr;
    mcu::McuRuntimeNodeBinding* bindings_dev = nullptr;
    mcu::McuMoEDynamicRule* rules_dev = nullptr;

    const std::size_t obs_words = static_cast<std::size_t>(kRoundsPerPlan) * 4u;
    if (!ctx.check(hipMalloc(reinterpret_cast<void**>(&hit_count_dev), sizeof(uint32_t)) == hipSuccess &&
                   hipMalloc(reinterpret_cast<void**>(&hit_rows_dev), kGroupCap * sizeof(uint32_t)) == hipSuccess &&
                   hipMalloc(reinterpret_cast<void**>(&obs_dev), obs_words * sizeof(uint32_t)) == hipSuccess &&
                   hipMalloc(reinterpret_cast<void**>(&router_args_dev),
                             kRoundsPerPlan * sizeof(mcu::GpuMcuMoeSynthRouterArgs)) == hipSuccess &&
                   hipMalloc(reinterpret_cast<void**>(&expert_args_dev),
                             kRoundsPerPlan * sizeof(mcu::GpuMcuMoeSynthExpertArgs)) == hipSuccess &&
                   hipMalloc(reinterpret_cast<void**>(&bindings_dev),
                             (kDispatchNodes + 2u) * sizeof(mcu::McuRuntimeNodeBinding)) == hipSuccess &&
                   hipMalloc(reinterpret_cast<void**>(&rules_dev),
                             kRoundsPerPlan * sizeof(mcu::McuMoEDynamicRule)) == hipSuccess,
                   "moe dynamic device tables allocated")) {
        return ctx.finish("test_gpu_mcu_moe_dynamic");
    }

    (void)hipMemset(hit_count_dev, 0, sizeof(uint32_t));
    (void)hipMemset(hit_rows_dev, 0, kGroupCap * sizeof(uint32_t));
    (void)hipMemset(obs_dev, 0, obs_words * sizeof(uint32_t));

    std::vector<mcu::McuPlanNode> nodes;
    std::vector<mcu::McuKernargSourceDesc> sources;
    std::vector<mcu::McuRuntimeNodeBinding> host_bindings(kDispatchNodes + 2u);
    std::vector<mcu::McuMoEDynamicRule> host_rules(kRoundsPerPlan);
    std::vector<mcu::GpuMcuMoeSynthExpertArgs> host_expert_args(kRoundsPerPlan);

    for (uint32_t r = 0; r < kRoundsPerPlan; ++r) {
        const uint32_t pc_router = r * kNodesPerRound;
        const uint32_t pc_expert = pc_router + 1u;
        const uint32_t pc_tail = pc_router + 2u;

        mcu::McuPlanNode n_router{};
        n_router.variant_id = 0u;
        n_router.completion_slot = 0u;
        n_router.input_slot = static_cast<uint16_t>(r);
        n_router.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeSyncChain;
        n_router.next = static_cast<uint16_t>(pc_expert);
        nodes.push_back(n_router);

        mcu::McuKernargSourceDesc s_router{};
        s_router.source = reinterpret_cast<uint64_t>(router_args_dev + r);
        s_router.explicit_args_bytes = static_cast<uint32_t>(sizeof(mcu::GpuMcuMoeSynthRouterArgs));
        s_router.flags = mcu::kMcuKernargSourcePrepared;
        sources.push_back(s_router);

        host_bindings[pc_router].enabled = 1u;
        host_bindings[pc_router].variant_id = 0u;

        mcu::McuPlanNode n_expert{};
        n_expert.variant_id = 1u;
        n_expert.completion_slot = 0u;
        n_expert.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeDynamicMoE;
        n_expert.next = static_cast<uint16_t>(pc_tail);
        nodes.push_back(n_expert);

        mcu::McuKernargSourceDesc s_expert{};
        s_expert.source = reinterpret_cast<uint64_t>(expert_args_dev + r);
        s_expert.explicit_args_bytes = static_cast<uint32_t>(sizeof(mcu::GpuMcuMoeSynthExpertArgs));
        s_expert.flags = mcu::kMcuKernargSourcePrepared;
        sources.push_back(s_expert);

        host_bindings[pc_expert].enabled = 1u;
        host_bindings[pc_expert].variant_id = 1u;
        host_bindings[pc_expert].workgroup_count_x = 1u;
        host_bindings[pc_expert].workgroup_count_y = 1u;
        host_bindings[pc_expert].workgroup_count_z = 1u;

        host_expert_args[r].obs_ptr = reinterpret_cast<uint64_t>(obs_dev + r * 4u);
        host_expert_args[r].slot_index = r;

        mcu::McuPlanNode n_tail{};
        n_tail.variant_id = 3u;
        n_tail.completion_slot = 0u;
        n_tail.value = 1u;
        n_tail.element_count = 1u;
        n_tail.input_slot = mcu::kMcuNoInput;
        n_tail.flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        n_tail.next = static_cast<uint16_t>(pc_tail + 1u);
        nodes.push_back(n_tail);

        mcu::McuKernargSourceDesc s_tail{};
        s_tail.flags = mcu::kMcuKernargSourceSupervisorProbe;
        s_tail.explicit_args_bytes = static_cast<uint32_t>(sizeof(mcu::GpuMcuFsmWorkerArgs));
        sources.push_back(s_tail);

        host_bindings[pc_tail].enabled = 1u;
        host_bindings[pc_tail].variant_id = 3u;

        host_rules[r].hit_count_ptr = hit_count_dev;
        host_rules[r].hit_rows_ptr = hit_rows_dev;
        host_rules[r].group_capacity = kGroupCap;
        host_rules[r].dense_row_threshold = 4u;
        host_rules[r].target_count = 1u;
        host_rules[r].target_pc[0] = pc_expert;
        host_rules[r].sparse_variant[0] = 1u;
        host_rules[r].dense_variant[0] = 2u;
    }

    mcu::McuPlanNode wait{};
    wait.completion_slot = 0u;
    wait.flags = mcu::kMcuNodeWait;
    wait.next = static_cast<uint16_t>(kDispatchNodes + 1u);
    nodes.push_back(wait);
    sources.push_back(mcu::McuKernargSourceDesc{});
    host_bindings[kDispatchNodes].enabled = 1u;

    mcu::McuPlanNode end{};
    end.flags = mcu::kMcuNodeEnd;
    nodes.push_back(end);
    sources.push_back(mcu::McuKernargSourceDesc{});
    host_bindings[kDispatchNodes + 1u].enabled = 1u;

    std::vector<mcu::McuKernelVariantDesc> vars{
        mcu::make_kernel_variant(0u, r_code.metadata(), 0u, 64u, 1u, mcu::kMcuAgentAqlPolicy),
        mcu::make_kernel_variant(1u, sp_code.metadata(), 0u, 64u, 1u, mcu::kMcuAgentAqlPolicy,
                                 mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
        mcu::make_kernel_variant(2u, dn_code.metadata(), 0u, 64u, 1u, mcu::kMcuAgentAqlPolicy,
                                 mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
        mcu::make_probe_variant(3u, rig.chained_meta, 64u, 1u),
    };

    if (!ctx.check(rig.upload_plan(nodes, vars, &sources), "moe dynamic plan uploaded")) {
        return ctx.finish("test_gpu_mcu_moe_dynamic");
    }
    (void)rig.host_to_device(expert_args_dev, host_expert_args.data(),
                             host_expert_args.size() * sizeof(mcu::GpuMcuMoeSynthExpertArgs));
    (void)rig.host_to_device(bindings_dev, host_bindings.data(),
                             host_bindings.size() * sizeof(mcu::McuRuntimeNodeBinding));
    (void)rig.host_to_device(rules_dev, host_rules.data(),
                             host_rules.size() * sizeof(mcu::McuMoEDynamicRule));

    mcu::GpuMcuFsmConfig cfg{};
    cfg.barrier = 1u;
    cfg.prepared_enabled = 1u;
    cfg.chain_enabled = 1u;
    cfg.chain_counter = rig.chain_counter;
    cfg.chain_max_rows = 32u;
    cfg.active_rows = 4u;
    cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
    cfg.doorbell_batch = 8u;
    cfg.queue_ahead_depth = 32u;
    cfg.runtime_node_bindings = bindings_dev;
    cfg.runtime_node_binding_count = static_cast<uint32_t>(host_bindings.size());
    cfg.moe_rules = rules_dev;
    cfg.moe_rule_count = static_cast<uint32_t>(host_rules.size());
    if (!ctx.check(rig.start_fsm(cfg), "moe dynamic fsm started")) {
        return ctx.finish("test_gpu_mcu_moe_dynamic");
    }

    constexpr uint32_t kPatternHits[8] = {0u, 1u, 10u, 40u, 120u, 7u, 0u, 64u};
    constexpr uint32_t kPatternRows[8] = {0u, 1u, 3u, 4u, 8u, 2u, 0u, 5u};

    std::vector<mcu::GpuMcuMoeSynthRouterArgs> host_router_args(kRoundsPerPlan);
    std::vector<uint32_t> host_obs(obs_words, 0u);
    uint64_t expected_blocks = 0ull;
    uint32_t verified_rounds = 0u;
    bool all_rounds_ok = true;

    for (uint32_t p = 0; p < kPlans; ++p) {
        for (uint32_t r = 0; r < kRoundsPerPlan; ++r) {
            const uint32_t idx = (p * 3u + r) & 7u;
            host_router_args[r].hit_count_ptr = reinterpret_cast<uint64_t>(hit_count_dev);
            host_router_args[r].hit_rows_ptr = reinterpret_cast<uint64_t>(hit_rows_dev);
            host_router_args[r].obs_ptr = reinterpret_cast<uint64_t>(obs_dev + r * 4u);
            host_router_args[r].desired_hit_count = kPatternHits[idx];
            host_router_args[r].desired_max_rows = kPatternRows[idx];
            expected_blocks += 1ull + kPatternHits[idx] + 1ull;
        }
        (void)rig.host_to_device(router_args_dev, host_router_args.data(),
                                 host_router_args.size() * sizeof(mcu::GpuMcuMoeSynthRouterArgs));

        if (!rig.fsm.request_run().ok() || !rig.fsm.wait_plans(p + 1u, 30000u).ok()) {
            std::printf("FAIL: plan %u failed or timed out (fault=%u pc=%u)\n",
                        p, static_cast<unsigned>(rig.fsm.fault_code()), rig.fsm.fault_pc());
            all_rounds_ok = false;
            break;
        }
        (void)rig.device_to_host(host_obs.data(), obs_dev, obs_words * sizeof(uint32_t));
        for (uint32_t r = 0; r < kRoundsPerPlan; ++r) {
            const uint32_t hits = host_router_args[r].desired_hit_count;
            const uint32_t max_rows = host_router_args[r].desired_max_rows;
            const uint32_t got_blocks = host_obs[r * 4u + 0u];
            const uint32_t got_grid_z = host_obs[r * 4u + 1u];
            const uint32_t got_tag = host_obs[r * 4u + 2u];
            const uint32_t got_sum = host_obs[r * 4u + 3u];
            const uint32_t exp_sum = hits * (hits + 1u) / 2u;
            const uint32_t exp_tag = hits == 0u ? 0u : (max_rows >= 4u ? 2u : 1u);
            if (got_blocks != hits || got_grid_z != hits ||
                got_tag != exp_tag || got_sum != exp_sum) {
                std::printf(
                    "FAIL: plan=%u round=%u hits=%u max_rows=%u got=(blk=%u gz=%u tag=%u sum=%u) exp=(%u,%u,%u,%u)\n",
                    p, r, hits, max_rows, got_blocks, got_grid_z, got_tag, got_sum,
                    hits, hits, exp_tag, exp_sum);
                all_rounds_ok = false;
                break;
            }
            ++verified_rounds;
        }
        if (!all_rounds_ok) break;
    }

    ctx.check(all_rounds_ok, "all 5120 dynamic MoE rounds match hit_count/grid_z/variant/skip");
    ctx.check(verified_rounds == kTotalRounds, "verified 5120 rounds");
    ctx.check(rig.fsm.fault_code() == mcu::McuFaultCode::none, "no fsm fault");
    ctx.check(rig.drain_queue(10000u), "queue drained");
    ctx.check(rig.read_chain_counter() == expected_blocks,
              "monotonic chain_counter matches dynamic executed workgroups");

    const double avg_sync_us =
        mcu::gpu_wall_clock_ticks_to_us(rig.fsm.sync_wait_ticks(), rate.value()) /
        static_cast<double>(kTotalRounds);
    std::printf("moe_dynamic_test: rounds=%u avg_sync_wait=%.3f us total_blocks=%llu\n",
                verified_rounds, avg_sync_us, static_cast<unsigned long long>(expected_blocks));

    (void)rig.close();
    (void)r_code.shutdown();
    (void)sp_code.shutdown();
    (void)dn_code.shutdown();
    (void)hipFree(hit_count_dev);
    (void)hipFree(hit_rows_dev);
    (void)hipFree(obs_dev);
    (void)hipFree(router_args_dev);
    (void)hipFree(expert_args_dev);
    (void)hipFree(bindings_dev);
    (void)hipFree(rules_dev);
    return ctx.finish("test_gpu_mcu_moe_dynamic");
}
