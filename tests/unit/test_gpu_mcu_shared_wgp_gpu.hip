#include "support/test_harness.h"

#include <shelf/models/inkling2/mcu_decode_abi.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_symbols.h>
#include <shelf/models/qwen4/model/mcu_worker_images.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/fsm_worker.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>

#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;

void test_capacity_contract(shelf_test::TestContext& ctx) {
    mcu::GpuMcuSharedWgpKernelResource fsm{};
    fsm.threads_per_block = 256u;
    fsm.vgpr_count = 193u;
    fsm.lds_bytes = 18u * 1024u;
    fsm.max_blocks_per_wgp = 3u;

    mcu::GpuMcuSharedWgpKernelResource w120{};
    w120.threads_per_block = 256u;
    w120.vgpr_count = 120u;
    w120.lds_bytes = 12360u;
    w120.max_blocks_per_wgp = 5u;

    const auto c120 = mcu::gpu_mcu_compute_shared_wgp_capacity(32u, 1u, fsm, w120, 128u);
    ctx.check(c120.exclusive_worker_wgps == 31u, "v120 exclusive wgps == 31");
    ctx.check(c120.shared_wgp_worker_blocks == 3u, "v120 conservative shared limit");
    ctx.check(c120.total_coop_capacity == 158u, "v120 total coop cap == 158");
    ctx.check(c120.safe_for_shared_wgp, "v120 128 blocks safe for shared WGP");

    auto fits = [&](const auto& ctrl, const auto& worker, uint32_t grid) {
        return mcu::gpu_mcu_compute_shared_wgp_capacity(
            32u, 1u, ctrl, worker, grid).safe_for_shared_wgp;
    };
    ctx.check(fits(fsm, w120, 158u) && !fits(fsm, w120, 159u), "158/159 boundary");
    auto four = w120;
    four.max_blocks_per_wgp = 4u;
    ctx.check(!fits(fsm, four, 128u), "four blocks/WGP cannot authorize grid 128");
    auto invalid = fsm;
    invalid.vgpr_count = 0u;
    ctx.check(!fits(invalid, w120, 128u), "reject missing VGPR data");
    invalid = fsm;
    invalid.lds_bytes = 0xffffffffu;
    ctx.check(!fits(invalid, w120, 128u), "reject LDS rounding overflow");
    invalid = fsm;
    invalid.max_blocks_per_wgp = 0u;
    ctx.check(!fits(invalid, w120, 128u), "reject nonresident MCU");
    auto heavy = w120;
    heavy.vgpr_count = 193u;
    ctx.check(!fits(fsm, heavy, 128u), "exclusive VGPR bound overrides excess occupancy");
    heavy = w120;
    heavy.lds_bytes = 32769u;
    ctx.check(!fits(fsm, heavy, 128u), "exclusive LDS bound includes granularity");
    ctx.check(!fits(fsm, w120, 0u), "reject empty grid");

    mcu::GpuMcuSharedWgpKernelResource w141{};
    w141.threads_per_block = 256u;
    w141.vgpr_count = 142u;
    w141.lds_bytes = 12360u;
    w141.max_blocks_per_wgp = 4u;

    const auto c141_124 = mcu::gpu_mcu_compute_shared_wgp_capacity(32u, 1u, fsm, w141, 124u);
    const auto c141_127 = mcu::gpu_mcu_compute_shared_wgp_capacity(32u, 1u, fsm, w141, 127u);
    const auto c141_128 = mcu::gpu_mcu_compute_shared_wgp_capacity(32u, 1u, fsm, w141, 128u);
    ctx.check(c141_127.shared_wgp_worker_blocks == 3u, "v141 shared wgp blocks == 3");
    ctx.check(c141_127.total_coop_capacity == 127u, "v141 total coop cap == 127");
    ctx.check(c141_124.safe_for_shared_wgp, "v141 124 blocks safe");
    ctx.check(c141_127.safe_for_shared_wgp, "v141 127 blocks safe");
    ctx.check(!c141_128.safe_for_shared_wgp, "v141 128 blocks rejected (fail-safe to isolated)");

    mcu::GpuMcuSharedWgpKernelResource w_big_lds{};
    w_big_lds.threads_per_block = 256u;
    w_big_lds.vgpr_count = 64u;
    w_big_lds.lds_bytes = 120000u;
    w_big_lds.max_blocks_per_wgp = 1u;
    const auto c_lds = mcu::gpu_mcu_compute_shared_wgp_capacity(32u, 1u, fsm, w_big_lds, 32u);
    ctx.check(c_lds.shared_wgp_worker_blocks == 0u && !c_lds.safe_for_shared_wgp,
              "LDS overflow on shared WGP triggers rejection");

    setenv("SHELF_MCU", "0", 1);
    unsetenv("SHELF_MCU_SHARED_WGP");
    ctx.check(!mcu::gpu_mcu_shared_wgp_env_enabled(), "SHELF_MCU_SHARED_WGP OFF under SHELF_MCU=0");
    setenv("SHELF_MCU_SHARED_WGP", "1", 1);
    ctx.check(mcu::gpu_mcu_shared_wgp_env_enabled(), "SHELF_MCU_SHARED_WGP=1 enables opt-in");
    setenv("SHELF_MCU_SHARED_WGP", "0", 1);
    ctx.check(!mcu::gpu_mcu_shared_wgp_env_enabled(), "SHELF_MCU_SHARED_WGP=0 disables opt-in");
    setenv("SHELF_MCU", "1", 1);
    unsetenv("SHELF_MCU_SHARED_WGP");
    ctx.check(mcu::gpu_mcu_shared_wgp_env_enabled(), "SHELF_MCU=1 enables shared WGP by default");
    setenv("SHELF_MCU_SHARED_WGP", "0", 1);
    ctx.check(!mcu::gpu_mcu_shared_wgp_env_enabled(), "SHELF_MCU_SHARED_WGP=0 overrides SHELF_MCU=1");
    unsetenv("SHELF_MCU");
    unsetenv("SHELF_MCU_SHARED_WGP");
}

void test_partition_masks(shelf_test::TestContext& ctx) {
    auto iso_res = mcu::GpuMcuCuPartition::create(0, 1u, false);
    if (!ctx.check(iso_res.ok(), "create isolated CU partition")) return;
    auto iso = iso_res.release();
    ctx.check(!iso.shared_wgp(), "isolated partition shared_wgp==false");
    ctx.check(iso.control_wgp_count() == 1u && iso.worker_wgp_count() == 31u &&
                  iso.worker_cu_count() == 62u && iso.exclusive_worker_wgp_count() == 31u,
              "isolated partition 1 control / 31 worker WGP (62 CU)");
    ctx.check(iso.shutdown().ok(), "isolated partition shutdown");

    auto sh_res = mcu::GpuMcuCuPartition::create(0, 1u, true);
    if (!ctx.check(sh_res.ok(), "create shared WGP CU partition")) return;
    auto sh = sh_res.release();
    ctx.check(sh.shared_wgp(), "shared partition shared_wgp==true");
    ctx.check(sh.control_wgp_count() == 1u && sh.worker_wgp_count() == 32u &&
                  sh.worker_cu_count() == 64u && sh.exclusive_worker_wgp_count() == 31u,
              "shared partition 1 control / 32 worker WGP (64 CU)");

    auto q_res = mcu::GpuMcuAqlQueue::create_with_mask(
        0, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize, sh.hsa_worker_cu_mask_view());
    if (ctx.check(q_res.ok(), "shared WGP AQL queue create")) {
        auto q = q_res.release();
        auto rb = q.readback_mask();
        ctx.check(rb.ok() && rb.value() == sh.hsa_worker_cu_mask(),
                  "shared WGP AQL queue CU mask readback exact (all 64 CUs)");
        ctx.check(q.shutdown().ok(), "shared WGP AQL queue shutdown");
    }
    ctx.check(sh.shutdown().ok(), "shared partition shutdown");
}

void test_embedded_megakernels_audit(shelf_test::TestContext& ctx) {
    hipDeviceProp_t prop{};
    if (!ctx.check(hipGetDeviceProperties(&prop, 0) == hipSuccess, "hipGetDeviceProperties")) return;
    const uint32_t total_wgps = static_cast<uint32_t>(prop.multiProcessorCount);
    std::printf("[device] name=%s multiProcessorCount=%d sharedMemPerMP=%zu regsPerMP=%d\n",
                prop.name, prop.multiProcessorCount, prop.sharedMemPerMultiprocessor,
                prop.regsPerMultiprocessor);

    auto fsm_res = mcu::gpu_mcu_query_fsm_kernel_resource(mcu::kGpuMcuDefaultFsmDynamicLdsBytes);
    if (!ctx.check(fsm_res.ok(), "query micro_fsm resource")) return;
    const auto& fsm = fsm_res.value();
    std::printf("[audit] micro_fsm vgpr=%u lds=%u max_blocks=%u\n",
                fsm.vgpr_count, fsm.lds_bytes, fsm.max_blocks_per_wgp);

    const auto probe = mcu::gpu_mcu_worker_image();
    ctx.check(!mcu::gpu_mcu_coop_image_fits(
                  0, probe, {mcu::kGpuMcuSharedWgpCoopV141Symbol}, 128u, &fsm) &&
              !mcu::gpu_mcu_coop_image_fits(
                  0, probe, {mcu::kGpuMcuSharedWgpCoopV141Symbol}, 128u, nullptr) &&
              mcu::gpu_mcu_coop_image_fits(
                  0, probe, {mcu::kGpuMcuSharedWgpCoopV141Symbol}, 124u, nullptr),
              "real image rejects grid 128 and permits isolated grid 124");
    ctx.check(mcu::gpu_mcu_coop_image_fits(
                  0, shelf::qwen4::gpu_mcu_qwen4_batch_decode_image(),
                  {mcu::kGpuMcuQwen4BatchDecodeSingleRotG4Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeRotG4Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeBf16Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeFp8Symbol}, 128u, &fsm) &&
              mcu::gpu_mcu_coop_image_fits(
                  0, shelf::qwen4::gpu_mcu_qwen4_batch_decode_image(),
                  {mcu::kGpuMcuQwen4BatchDecodeSingleRotG4Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeRotG4Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeBf16Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeFp8Symbol}, 124u, nullptr),
              "production unified batch decode image passes both shared 128 and isolated 124 gates");
    ctx.check(mcu::gpu_mcu_coop_image_fits(
                  0, shelf::qwen4::gpu_mcu_qwen4_batch_decode_m16_image(),
                  {mcu::kGpuMcuQwen4BatchDecodeM16RotG4Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeM16Bf16Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeM16Fp8Symbol}, 128u, &fsm) &&
              mcu::gpu_mcu_coop_image_fits(
                  0, shelf::qwen4::gpu_mcu_qwen4_batch_decode_m16_image(),
                  {mcu::kGpuMcuQwen4BatchDecodeM16RotG4Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeM16Bf16Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeM16Fp8Symbol}, 124u, nullptr),
              "production unified batch decode m16 image passes both shared 128 and isolated 124 gates");
    ctx.check(mcu::gpu_mcu_coop_image_fits(
                  0, mcu::gpu_mcu_inkling2_exl3_decode_image(),
                  {shelf::inkling2::kGpuMcuInkling2Exl3BackboneSymbol}, 128u, &fsm) &&
              mcu::gpu_mcu_coop_image_fits(
                  0, mcu::gpu_mcu_inkling2_exl3_decode_image(),
                  {shelf::inkling2::kGpuMcuInkling2Exl3BackboneSymbol}, 124u, nullptr),
              "production inkling2 exl3 decode image passes both shared 128 and isolated 124 gates");
    auto inspect_image = [&](const char* tag, const mcu::GpuMcuWorkerImage& img,
                             std::initializer_list<const char*> syms, uint32_t req_grid,
                             bool expect_safe) {
        hipModule_t mod = nullptr;
        if (!ctx.check(hipModuleLoadData(&mod, img.data) == hipSuccess, tag)) return;
        for (const char* sym : syms) {
            auto kr = mcu::gpu_mcu_query_hsaco_kernel_resource(mod, sym, 256u, 0u);
            if (!ctx.check(kr.ok(), sym)) continue;
            const auto& r = kr.value();
            const auto cap = mcu::gpu_mcu_compute_shared_wgp_capacity(
                total_wgps, 1u, fsm, r, req_grid);
            std::printf(
                "[audit] %-48s vgpr=%3u lds=%5u blk/wgp=%u sh_blk=%u cap=%3u req=%3u safe=%d\n",
                sym, r.vgpr_count, r.lds_bytes, r.max_blocks_per_wgp,
                cap.shared_wgp_worker_blocks, cap.total_coop_capacity, req_grid,
                int(cap.safe_for_shared_wgp));
            if (expect_safe) {
                ctx.check(cap.safe_for_shared_wgp, sym);
            }
        }
        ctx.check(hipModuleUnload(mod) == hipSuccess, "unload audit module");
    };

    inspect_image("probe_worker", mcu::gpu_mcu_worker_image(),
                  {mcu::kGpuMcuSharedWgpCoopV120Symbol}, 128u, true);
    inspect_image("probe_worker_v141", mcu::gpu_mcu_worker_image(),
                  {mcu::kGpuMcuSharedWgpCoopV141Symbol}, 127u, true);
    inspect_image("qwen4_verify", shelf::qwen4::gpu_mcu_qwen4_verify_image(),
                  {mcu::kGpuMcuQwen4VerifyRotG4Symbol,
                   mcu::kGpuMcuQwen4VerifyBf16Symbol,
                   mcu::kGpuMcuQwen4VerifyFp8Symbol,
                   mcu::kGpuMcuQwen4VerifyRotG4M5Symbol,
                   mcu::kGpuMcuQwen4VerifyBf16M5Symbol,
                   mcu::kGpuMcuQwen4VerifyFp8M5Symbol},
                  128u, true);
    inspect_image("qwen4_mtp_draft", shelf::qwen4::gpu_mcu_qwen4_mtp_draft_image(),
                  {mcu::kGpuMcuQwen4MtpDraftFp8Symbol}, 128u, true);
    inspect_image("qwen4_batch_decode_single", shelf::qwen4::gpu_mcu_qwen4_batch_decode_image(),
                  {mcu::kGpuMcuQwen4BatchDecodeSingleRotG4Symbol}, 128u, true);
    inspect_image("qwen4_batch_decode", shelf::qwen4::gpu_mcu_qwen4_batch_decode_image(),
                  {mcu::kGpuMcuQwen4BatchDecodeRotG4Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeBf16Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeFp8Symbol},
                  128u, true);
    inspect_image("qwen4_batch_decode_m16", shelf::qwen4::gpu_mcu_qwen4_batch_decode_m16_image(),
                  {mcu::kGpuMcuQwen4BatchDecodeM16RotG4Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeM16Bf16Symbol,
                   mcu::kGpuMcuQwen4BatchDecodeM16Fp8Symbol},
                  128u, true);
    inspect_image("inkling2_exl3_decode", mcu::gpu_mcu_inkling2_exl3_decode_image(),
                  {shelf::inkling2::kGpuMcuInkling2Exl3BackboneSymbol},
                  128u, true);
}

struct ProbeOutcome {
    bool fsm_ok = false;
    uint32_t timed_out_iters = 0u;
    uint32_t completed_iters = 0u;
    uint32_t min_completed_blocks = 0xFFFFFFFFu;
    uint32_t max_arrived_observed = 0u;
    uint32_t active_wgps = 0u;
    uint32_t wgp0_hits = 0u;
    uint32_t min_wgp_hits = 0xFFFFFFFFu;
    uint32_t max_wgp_hits = 0u;
    uint32_t total_wgp_hits = 0u;
};

ProbeOutcome run_shared_wgp_probe(
    shelf_test::TestContext& ctx,
    bool shared_wgp,
    const char* symbol,
    uint32_t grid_blocks,
    uint32_t iterations,
    uint32_t barrier_rounds,
    uint32_t watchdog_ticks,
    uint32_t work_iters) {
    ProbeOutcome out{};

    auto part_res = mcu::GpuMcuCuPartition::create(0, 1u, shared_wgp);
    if (!ctx.check(part_res.ok(), "probe partition create")) return out;
    auto part = part_res.release();

    auto q_res = mcu::GpuMcuAqlQueue::create_with_mask(
        0, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize, part.hsa_worker_cu_mask_view());
    if (!ctx.check(q_res.ok(), "probe queue create")) {
        (void)part.shutdown();
        return out;
    }
    auto queue = q_res.release();

    const auto img = mcu::gpu_mcu_worker_image();
    auto co_res = mcu::GpuMcuAqlCodeObject::load_memory(queue, img.data, img.bytes, symbol);
    if (!ctx.check(co_res.ok(), "probe code object load")) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return out;
    }
    auto co = co_res.release();

    auto fsm_res = mcu::GpuMcuFsm::create_aql(0, part.hsa_control_cu_mask_view());
    if (!ctx.check(fsm_res.ok(), "probe fsm create")) {
        (void)co.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
        return out;
    }
    auto fsm = fsm_res.release();

    void* vram_kernarg = nullptr;
    uint32_t* out_dummy = nullptr;
    uint64_t* ts_dummy = nullptr;
    uint64_t* chain_ctr = nullptr;
    mcu::GpuMcuDeviceCompletion* comp = nullptr;
    mcu::McuPlanNode* d_plan = nullptr;
    mcu::McuKernelVariantDesc* d_var = nullptr;
    mcu::GpuMcuRetainedPacket* d_ret = nullptr;
    mcu::McuKernargSourceDesc* d_src = nullptr;
    mcu::McuRuntimeNodeBinding* d_bind = nullptr;
    mcu::GpuMcuFsmRunContext* d_ctx = nullptr;
    mcu::GpuMcuSharedWgpProbeArgs* d_args = nullptr;
    uint32_t* d_state = nullptr;
    uint32_t* d_wgp_hits = nullptr;
    uint32_t* sig_host = nullptr;
    uint32_t* sig_dev = nullptr;

    const bool alloc_ok =
        hipMalloc(&vram_kernarg, 4u * 512u) == hipSuccess &&
        hipMalloc(&out_dummy, 16u * sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(&ts_dummy, 16u * sizeof(uint64_t)) == hipSuccess &&
        hipMalloc(&chain_ctr, 2u * sizeof(uint64_t)) == hipSuccess &&
        hipMalloc(&comp, 2u * sizeof(mcu::GpuMcuDeviceCompletion)) == hipSuccess &&
        hipMalloc(&d_plan, 4u * sizeof(mcu::McuPlanNode)) == hipSuccess &&
        hipMalloc(&d_var, sizeof(mcu::McuKernelVariantDesc)) == hipSuccess &&
        hipMalloc(&d_ret, sizeof(mcu::GpuMcuRetainedPacket)) == hipSuccess &&
        hipMalloc(&d_src, 4u * sizeof(mcu::McuKernargSourceDesc)) == hipSuccess &&
        hipMalloc(&d_bind, 4u * sizeof(mcu::McuRuntimeNodeBinding)) == hipSuccess &&
        hipMalloc(&d_ctx, sizeof(mcu::GpuMcuFsmRunContext)) == hipSuccess &&
        hipMalloc(&d_args, sizeof(mcu::GpuMcuSharedWgpProbeArgs)) == hipSuccess &&
        hipMalloc(&d_state, 8u * sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(&d_wgp_hits, 64u * sizeof(uint32_t)) == hipSuccess &&
        hipHostMalloc(&sig_host, 8u * sizeof(uint32_t),
                      hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&sig_dev), sig_host, 0u) == hipSuccess;

    if (ctx.check(alloc_ok, "probe allocations")) {
        std::memset(sig_host, 0, 8u * sizeof(uint32_t));
        (void)hipMemset(vram_kernarg, 0, 4u * 512u);
        (void)hipMemset(chain_ctr, 0, 2u * sizeof(uint64_t));
        (void)hipMemset(comp, 0, 2u * sizeof(mcu::GpuMcuDeviceCompletion));
        (void)hipMemset(d_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext));
        (void)hipMemset(d_wgp_hits, 0, 64u * sizeof(uint32_t));

        mcu::GpuMcuSharedWgpProbeArgs ha{};
        ha.barrier_counter_ptr = reinterpret_cast<uint64_t>(d_state + 0);
        ha.barrier_sense_ptr = reinterpret_cast<uint64_t>(d_state + 1);
        ha.timed_out_ptr = reinterpret_cast<uint64_t>(d_state + 2);
        ha.max_arrived_ptr = reinterpret_cast<uint64_t>(d_state + 3);
        ha.wgp_hits_ptr = reinterpret_cast<uint64_t>(d_wgp_hits);
        ha.completed_ptr = reinterpret_cast<uint64_t>(d_state + 4);
        ha.expected_blocks = grid_blocks;
        ha.barrier_rounds = barrier_rounds;
        ha.watchdog_ticks = watchdog_ticks;
        ha.work_iters = work_iters;
        (void)hipMemcpy(d_args, &ha, sizeof(ha), hipMemcpyHostToDevice);

        std::array<mcu::McuPlanNode, 4u> h_plan{};
        std::array<mcu::McuKernargSourceDesc, 4u> h_src{};
        std::array<mcu::McuRuntimeNodeBinding, 4u> h_bind{};
        h_plan[0].variant_id = 0u;
        h_plan[0].next = 1u;
        h_plan[0].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
        h_src[0] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_args), sizeof(mcu::GpuMcuSharedWgpProbeArgs),
            mcu::kMcuKernargSourcePrepared};
        h_plan[1].flags = mcu::kMcuNodeWaitChain;
        h_plan[1].next = 2u;
        h_plan[2].flags = mcu::kMcuNodeEnd;
        h_plan[3].flags = mcu::kMcuNodeEnd;
        for (auto& b : h_bind) {
            b.enabled = 1u;
            b.variant_override = 0xFFFFFFFFu;
            b.workgroup_count_x = 1u;
            b.workgroup_count_y = 1u;
            b.workgroup_count_z = 1u;
        }
        h_bind[0].workgroup_count_x = grid_blocks;

        auto var = mcu::make_kernel_variant(0u, co.metadata(), 0u, 256u, grid_blocks,
                                            mcu::kMcuAgentAqlPolicy);
        auto ret = var.packet;
        (void)hipMemcpy(d_plan, h_plan.data(), sizeof(h_plan), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_var, &var, sizeof(var), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_ret, &ret, sizeof(ret), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_src, h_src.data(), sizeof(h_src), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice);

        mcu::GpuMcuFsmConfig cfg{};
        cfg.queue = queue.device_queue_view();
        cfg.plan = d_plan;
        cfg.node_count = 4u;
        cfg.plan_id = 0x53485747u;
        cfg.variants = d_var;
        cfg.variant_count = 1u;
        cfg.runtime_node_bindings = d_bind;
        cfg.runtime_node_binding_count = 4u;
        cfg.kernarg_sources = d_src;
        cfg.kernarg_source_count = 4u;
        cfg.retained = d_ret;
        cfg.retained_count = 1u;
        cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_kernarg);
        cfg.kernarg_slot_stride = 512u;
        cfg.kernarg_slot_count = 4u;
        cfg.completions = comp;
        cfg.completion_count = 2u;
        cfg.output_base = reinterpret_cast<uint64_t>(out_dummy);
        cfg.timestamps_base = reinterpret_cast<uint64_t>(ts_dummy);
        cfg.template_source = 1u;
        cfg.lds_budget_bytes = mcu::kGpuMcuDefaultFsmDynamicLdsBytes;
        cfg.barrier = 1u;
        cfg.prepared_enabled = 1u;
        cfg.idle_sleep = 1u;
        cfg.chain_enabled = 1u;
        cfg.chain_counter = chain_ctr;
        cfg.chain_max_rows = 32u;
        cfg.active_rows = 1u;
        cfg.queue_ahead_depth = 8u;
        cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
        cfg.doorbell_batch = 4u;
        cfg.start_signal = sig_dev + 0;
        cfg.done_signal = sig_dev + 1;
        cfg.result_code = sig_dev + 2;
        cfg.external_active_rows = sig_dev + 3;
        cfg.external_pc_range = sig_dev + 4;
        cfg.device_run_ctx = d_ctx;
        cfg.external_signal_agent_scope = 0u;

        if (ctx.check(fsm.configure(cfg).ok() && fsm.start().ok() && fsm.running(),
                      "MCU resident ready before worker launch")) {
            out.fsm_ok = true;
            for (uint32_t it = 1u; it <= iterations; ++it) {
                (void)hipMemset(d_state, 0, 8u * sizeof(uint32_t));
                (void)hipDeviceSynchronize();
                sig_host[3] = 1u;
                sig_host[4] = 0u;
                sig_host[5] = 4u;
                sig_host[6] = 0u;
                std::atomic_ref<uint32_t>(sig_host[0]).store(it, std::memory_order_release);

                const auto t0 = std::chrono::steady_clock::now();
                bool done = false;
                while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
                    if (std::atomic_ref<uint32_t>(sig_host[1]).load(std::memory_order_acquire) == it) {
                        done = true;
                        break;
                    }
                }
                if (!done || sig_host[2] != 0u) {
                    out.fsm_ok = false;
                    break;
                }

                std::array<uint32_t, 8u> h_state{};
                (void)hipMemcpy(h_state.data(), d_state, sizeof(h_state), hipMemcpyDeviceToHost);
                if (h_state[2] != 0u) {
                    ++out.timed_out_iters;
                } else {
                    ++out.completed_iters;
                }
                if (h_state[3] > out.max_arrived_observed) out.max_arrived_observed = h_state[3];
                if (h_state[4] < out.min_completed_blocks) out.min_completed_blocks = h_state[4];
            }

            std::array<uint32_t, 64u> h_wgp{};
            (void)hipMemcpy(h_wgp.data(), d_wgp_hits, sizeof(h_wgp), hipMemcpyDeviceToHost);
            out.wgp0_hits = h_wgp[0];
            for (uint32_t w = 0u; w < 32u; ++w) {
                if (h_wgp[w] > 0u) {
                    ++out.active_wgps;
                    if (h_wgp[w] < out.min_wgp_hits) out.min_wgp_hits = h_wgp[w];
                    if (h_wgp[w] > out.max_wgp_hits) out.max_wgp_hits = h_wgp[w];
                    out.total_wgp_hits += h_wgp[w];
                }
            }
        }
    }

    ctx.check(fsm.shutdown(&queue).ok(), "probe fsm clean shutdown");
    auto fd = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    fd(vram_kernarg); fd(out_dummy); fd(ts_dummy); fd(chain_ctr); fd(comp);
    fd(d_plan); fd(d_var); fd(d_ret); fd(d_src); fd(d_bind); fd(d_ctx);
    fd(d_args); fd(d_state); fd(d_wgp_hits);
    if (sig_host) (void)hipHostFree(sig_host);
    (void)co.shutdown();
    (void)queue.shutdown();
    (void)part.shutdown();
    return out;
}

void test_hardware_coresidency_and_stress(shelf_test::TestContext& ctx) {
    constexpr uint32_t kWatchdog200ms = 20000000u;
    constexpr uint32_t kWatchdog50ms = 5000000u;

    const auto r_v120_128 = run_shared_wgp_probe(
        ctx, true, mcu::kGpuMcuSharedWgpCoopV120Symbol, 128u, 100u, 2u, kWatchdog200ms, 8u);
    std::printf(
        "[probe] shared=1 v120 g128 x100: fsm_ok=%d ok_iters=%u to=%u min_blk=%u max_arr=%u "
        "active_wgps=%u wgp0_hits=%u min/max_wgp=%u/%u total=%u\n",
        int(r_v120_128.fsm_ok), r_v120_128.completed_iters, r_v120_128.timed_out_iters,
        r_v120_128.min_completed_blocks, r_v120_128.max_arrived_observed,
        r_v120_128.active_wgps, r_v120_128.wgp0_hits, r_v120_128.min_wgp_hits,
        r_v120_128.max_wgp_hits, r_v120_128.total_wgp_hits);
    ctx.check(r_v120_128.fsm_ok && r_v120_128.completed_iters == 100u &&
                  r_v120_128.timed_out_iters == 0u && r_v120_128.min_completed_blocks == 128u,
              "v120 g128 100 consecutive cooperative launches succeed without deadlock");
    ctx.check(r_v120_128.active_wgps == 32u && r_v120_128.wgp0_hits > 0u,
              "v120 g128 uses all 32 WGPs including MCU co-resident WGP 0");

    const auto r_v141_124 = run_shared_wgp_probe(
        ctx, true, mcu::kGpuMcuSharedWgpCoopV141Symbol, 124u, 10u, 2u, kWatchdog200ms, 8u);
    std::printf(
        "[probe] shared=1 v141 g124 x10:  fsm_ok=%d ok_iters=%u to=%u min_blk=%u active_wgps=%u wgp0_hits=%u\n",
        int(r_v141_124.fsm_ok), r_v141_124.completed_iters, r_v141_124.timed_out_iters,
        r_v141_124.min_completed_blocks, r_v141_124.active_wgps, r_v141_124.wgp0_hits);
    ctx.check(r_v141_124.fsm_ok && r_v141_124.completed_iters == 10u &&
                  r_v141_124.timed_out_iters == 0u && r_v141_124.min_completed_blocks == 124u &&
                  r_v141_124.wgp0_hits > 0u,
              "v141 g124 succeeds with WGP 0 co-residency");

    const auto r_v141_127 = run_shared_wgp_probe(
        ctx, true, mcu::kGpuMcuSharedWgpCoopV141Symbol, 127u, 10u, 2u, kWatchdog200ms, 8u);
    std::printf(
        "[probe] shared=1 v141 g127 x10:  fsm_ok=%d ok_iters=%u to=%u min_blk=%u active_wgps=%u wgp0_hits=%u\n",
        int(r_v141_127.fsm_ok), r_v141_127.completed_iters, r_v141_127.timed_out_iters,
        r_v141_127.min_completed_blocks, r_v141_127.active_wgps, r_v141_127.wgp0_hits);
    ctx.check(r_v141_127.fsm_ok && r_v141_127.completed_iters == 10u &&
                  r_v141_127.timed_out_iters == 0u && r_v141_127.min_completed_blocks == 127u &&
                  r_v141_127.wgp0_hits > 0u,
              "v141 g127 succeeds with WGP 0 co-residency");

    const auto r_v141_128 = run_shared_wgp_probe(
        ctx, true, mcu::kGpuMcuSharedWgpCoopV141Symbol, 128u, 1u, 2u, kWatchdog50ms, 4u);
    std::printf(
        "[probe] shared=1 v141 g128 x1 (telemetry): fsm_ok=%d ok_iters=%u to=%u max_arr=%u active_wgps=%u wgp0_hits=%u\n",
        int(r_v141_128.fsm_ok), r_v141_128.completed_iters, r_v141_128.timed_out_iters,
        r_v141_128.max_arrived_observed, r_v141_128.active_wgps, r_v141_128.wgp0_hits);
    ctx.check(r_v141_128.fsm_ok, "v141 g128 terminates cleanly without GPU hang");

    const auto r_overcap = run_shared_wgp_probe(
        ctx, true, mcu::kGpuMcuSharedWgpCoopV141Symbol, 192u, 1u, 2u, kWatchdog50ms, 1u);
    std::printf(
        "[probe] shared=1 v141 g192 overcap watchdog: fsm_ok=%d to=%u max_arr=%u wgp0_hits=%u\n",
        int(r_overcap.fsm_ok), r_overcap.timed_out_iters,
        r_overcap.max_arrived_observed, r_overcap.wgp0_hits);
    ctx.check(r_overcap.fsm_ok && r_overcap.timed_out_iters == 1u &&
                  r_overcap.max_arrived_observed < 192u && r_overcap.max_arrived_observed >= 127u,
              "over-capacity launch cleanly stops via watchdog and reports exact physical residency");

    auto fsm_res = mcu::gpu_mcu_query_fsm_kernel_resource(mcu::kGpuMcuDefaultFsmDynamicLdsBytes);
    if (ctx.check(fsm_res.ok(), "query fsm resource for fallback test")) {
        mcu::GpuMcuSharedWgpKernelResource over_worker{};
        over_worker.threads_per_block = 256u;
        over_worker.vgpr_count = 142u;
        over_worker.lds_bytes = 12360u;
        over_worker.max_blocks_per_wgp = 4u;
        const auto cap = mcu::gpu_mcu_compute_shared_wgp_capacity(
            32u, 1u, fsm_res.value(), over_worker, 128u);
        ctx.check(!cap.safe_for_shared_wgp, "capacity overflow rejects shared WGP mode");
        const auto r_fallback = run_shared_wgp_probe(
            ctx, cap.safe_for_shared_wgp, mcu::kGpuMcuSharedWgpCoopV141Symbol, 124u, 5u, 2u,
            kWatchdog200ms, 4u);
        std::printf(
            "[probe] fallback isolated=1 v141 g124 x5: fsm_ok=%d ok_iters=%u active_wgps=%u wgp0_hits=%u\n",
            int(r_fallback.fsm_ok), r_fallback.completed_iters,
            r_fallback.active_wgps, r_fallback.wgp0_hits);
        ctx.check(r_fallback.fsm_ok && r_fallback.completed_iters == 5u &&
                      r_fallback.active_wgps == 31u && r_fallback.wgp0_hits == 0u,
                  "fallback to isolated mode uses 31 WGPs with 0 hits on MCU WGP 0");
    }

    for (uint32_t cycle = 0u; cycle < 5u; ++cycle) {
        const auto r_sh = run_shared_wgp_probe(
            ctx, true, mcu::kGpuMcuSharedWgpCoopV120Symbol, 128u, 10u, 2u, kWatchdog200ms, 4u);
        const auto r_iso = run_shared_wgp_probe(
            ctx, false, mcu::kGpuMcuSharedWgpCoopV120Symbol, 124u, 5u, 2u, kWatchdog200ms, 4u);
        ctx.check(r_sh.fsm_ok && r_sh.completed_iters == 10u &&
                      r_sh.active_wgps == 32u && r_sh.wgp0_hits > 0u,
                  "alternating restart cycle shared WGP pass");
        ctx.check(r_iso.fsm_ok && r_iso.completed_iters == 5u &&
                      r_iso.active_wgps == 31u && r_iso.wgp0_hits == 0u,
                  "alternating restart cycle isolated WGP pass");
    }
}

}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    shelf_test::TestContext ctx;

    test_capacity_contract(ctx);

    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("SKIP: test_gpu_mcu_shared_wgp_gpu requires >= 1 GPU\n");
        return 77;
    }
    if (!ctx.check(hipSetDevice(0) == hipSuccess, "hipSetDevice(0)")) {
        return ctx.finish("test_gpu_mcu_shared_wgp_gpu");
    }

    test_partition_masks(ctx);
    test_embedded_megakernels_audit(ctx);
    test_hardware_coresidency_and_stress(ctx);
    return ctx.finish("test_gpu_mcu_shared_wgp_gpu");
}
