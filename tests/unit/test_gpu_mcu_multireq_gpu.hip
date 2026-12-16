#include "qwen4_megakernel/fixture.h"

#include <shelf/kernels/fused/ple_gather.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/runtime/continuous_batcher.h>
#include <shelf/runtime/gpu_mcu/execution/micro_fsm.h>
#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/runtime/gpu_mcu/infrastructure/aql.h>
#include <shelf/runtime/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;
namespace q4m = qwen4_megakernel_test;
namespace st = shelf::state;
namespace rt = shelf::runtime;

void test_hsaco_residency() {
    const auto img = mcu::gpu_mcu_qwen4_batch_decode_image();
    q4m::check(img.data != nullptr && img.bytes > 0u, "batch decode HSACO embedded");
    hipModule_t mod = nullptr;
    if (!q4m::context.check(hipModuleLoadData(&mod, img.data) == hipSuccess, "load batch decode HSACO")) {
        return;
    }
    const char* mega_syms[] = {
        mcu::kGpuMcuQwen4BatchDecodeSingleRotG4G124Symbol,
        mcu::kGpuMcuQwen4BatchDecodeRotG4G124Symbol,
        mcu::kGpuMcuQwen4BatchDecodeBf16G124Symbol,
        mcu::kGpuMcuQwen4BatchDecodeFp8G124Symbol,
    };
    for (const char* sym : mega_syms) {
        hipFunction_t fn = nullptr;
        if (!q4m::context.check(hipModuleGetFunction(&fn, mod, sym) == hipSuccess, "resolve megakernel symbol")) {
            continue;
        }
        int blocks = 0;
        const hipError_t rc = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 256, 0);
        std::printf("[residency] %s blocks_per_wgp=%d grid=%u\n", sym, blocks, mcu::kMultiReqR9700MaxCoopGrid);
        q4m::check(rc == hipSuccess && blocks > 0 &&
                       mcu::kMultiReqR9700WorkerWgps * static_cast<uint32_t>(blocks) >=
                           mcu::kMultiReqR9700MaxCoopGrid,
                   "batch decode megakernel fits 31-WGP cooperative grid (124)");
    }
    for (const char* aux_sym : {mcu::kGpuMcuQwen4BatchDecodeFinalizeSymbol,
                                mcu::kGpuMcuQwen4BatchLmHeadInt8W32Symbol,
                                mcu::kGpuMcuQwen4BatchLmHeadInt8W32WmmaSymbol,
                                mcu::kGpuMcuQwen4BatchPleGatherSymbol,
                                mcu::kGpuMcuQwen4BatchLoopStepSymbol}) {
        hipFunction_t fn_aux = nullptr;
        if (q4m::context.check(hipModuleGetFunction(&fn_aux, mod, aux_sym) == hipSuccess,
                               "resolve aux batch symbol")) {
            int blocks = 0;
            const hipError_t rc = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn_aux, 256, 0);
            std::printf("[residency] %s blocks_per_wgp=%d\n", aux_sym, blocks);
            q4m::check(rc == hipSuccess && blocks > 0, "aux batch kernel resident");
        }
    }
    q4m::check(hipModuleUnload(mod) == hipSuccess, "unload batch decode HSACO");

    const auto img_m16 = mcu::gpu_mcu_qwen4_batch_decode_m16_image();
    q4m::check(img_m16.data != nullptr && img_m16.bytes > 0u, "batch decode m16 HSACO embedded");
    hipModule_t mod_m16 = nullptr;
    if (q4m::context.check(hipModuleLoadData(&mod_m16, img_m16.data) == hipSuccess, "load batch decode m16 HSACO")) {
        for (const char* sym : {mcu::kGpuMcuQwen4BatchDecodeM16RotG4G124Symbol,
                                mcu::kGpuMcuQwen4BatchDecodeM16Bf16G124Symbol,
                                mcu::kGpuMcuQwen4BatchDecodeM16Fp8G124Symbol}) {
            hipFunction_t fn = nullptr;
            if (!q4m::context.check(hipModuleGetFunction(&fn, mod_m16, sym) == hipSuccess,
                                    "resolve m16 g124 megakernel symbol")) {
                continue;
            }
            int blocks = 0;
            const hipError_t rc = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 256, 0);
            std::printf("[residency] %s blocks_per_wgp=%d grid=%u\n", sym, blocks, mcu::kMultiReqR9700MaxCoopGrid);
            q4m::check(rc == hipSuccess && blocks > 0 &&
                           mcu::kMultiReqR9700WorkerWgps * static_cast<uint32_t>(blocks) >=
                               mcu::kMultiReqR9700MaxCoopGrid,
                       "batch decode m16 g124 megakernel fits 31-WGP cooperative grid (124)");
        }
        q4m::check(hipModuleUnload(mod_m16) == hipSuccess, "unload batch decode m16 HSACO");
    }

    const auto img_m16_g128 = mcu::gpu_mcu_qwen4_batch_decode_m16_g128_image();
    q4m::check(img_m16_g128.data != nullptr && img_m16_g128.bytes > 0u, "batch decode m16 g128 HSACO embedded");
    hipModule_t mod_m16_g128 = nullptr;
    if (q4m::context.check(hipModuleLoadData(&mod_m16_g128, img_m16_g128.data) == hipSuccess,
                           "load batch decode m16 g128 HSACO")) {
        for (const char* sym : {mcu::kGpuMcuQwen4BatchDecodeM16RotG4G128Symbol,
                                mcu::kGpuMcuQwen4BatchDecodeM16Bf16G128Symbol,
                                mcu::kGpuMcuQwen4BatchDecodeM16Fp8G128Symbol}) {
            hipFunction_t fn = nullptr;
            if (!q4m::context.check(hipModuleGetFunction(&fn, mod_m16_g128, sym) == hipSuccess,
                                    "resolve m16 g128 megakernel symbol")) {
                continue;
            }
            int blocks = 0;
            const hipError_t rc = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 256, 0);
            std::printf("[residency] %s blocks_per_wgp=%d grid=128\n", sym, blocks);
            q4m::check(rc == hipSuccess && blocks >= 5,
                       "batch decode m16 g128 megakernel achieves >=5 blocks/WGP for shared WGP");
        }
        q4m::check(hipModuleUnload(mod_m16_g128) == hipSuccess, "unload batch decode m16 g128 HSACO");
    }
}

void test_finalize_kernel_eos_and_ring_isolation() {
    auto part_res = mcu::GpuMcuCuPartition::create(0, mcu::kMultiReqR9700McuWgps);
    if (!q4m::context.check(part_res.ok(), "finalize test CU partition")) return;
    auto part = part_res.release();

    auto q_res = mcu::GpuMcuAqlQueue::create_with_mask(
        0, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize, part.hsa_worker_cu_mask_view());
    if (!q4m::context.check(q_res.ok(), "finalize test AQL queue")) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_res.release();

    const auto img = mcu::gpu_mcu_qwen4_batch_decode_image();
    auto co_res = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuQwen4BatchDecodeFinalizeSymbol);
    if (!q4m::context.check(co_res.ok(), "finalize test load code object")) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co = co_res.release();

    auto fsm_res = mcu::GpuMcuFsm::create_aql(0, part.hsa_control_cu_mask_view());
    if (!q4m::context.check(fsm_res.ok(), "finalize test FSM create")) {
        (void)co.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto fsm = fsm_res.release();

    constexpr uint32_t kMaxUnique = mcu::kMultiReqMaxUnique;
    constexpr uint32_t kRingCap = 32u;
    constexpr uint32_t kRingSlots = 16u;
    constexpr int32_t kGuard = -999999;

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
    mcu::McuPtrArg* d_ptr = nullptr;
    mcu::GpuMcuFsmRunContext* d_ctx = nullptr;
    uint32_t* sig_host = nullptr;
    uint32_t* sig_dev = nullptr;
    float* d_val = nullptr;
    int32_t* d_id = nullptr;
    uint32_t* d_uc = nullptr;
    int32_t* d_sampled = nullptr;
    int32_t* d_ring = nullptr;
    mcu::McuMultiReqFinalizeArgs* d_args = nullptr;
    mcu::McuMultiReqStepOutput* h_step_out = nullptr;
    mcu::McuMultiReqStepOutput* d_step_out = nullptr;

    bool ok =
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
        hipMalloc(&d_ptr, sizeof(mcu::McuPtrArg)) == hipSuccess &&
        hipMalloc(&d_ctx, sizeof(mcu::GpuMcuFsmRunContext)) == hipSuccess &&
        hipHostMalloc(&sig_host, 8u * sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&sig_dev), sig_host, 0u) == hipSuccess &&
        hipMalloc(&d_val, kRingSlots * kMaxUnique * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_id, kRingSlots * kMaxUnique * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_uc, sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(&d_sampled, kRingSlots * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_ring, kRingSlots * kRingCap * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_args, sizeof(mcu::McuMultiReqFinalizeArgs)) == hipSuccess &&
        hipHostMalloc(&h_step_out, sizeof(mcu::McuMultiReqStepOutput),
                      hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&d_step_out), h_step_out, 0u) == hipSuccess;
    q4m::check(ok, "finalize test allocations");

    if (ok) {
        std::memset(sig_host, 0, 8u * sizeof(uint32_t));
        *h_step_out = mcu::McuMultiReqStepOutput{};
        (void)hipMemset(vram_kernarg, 0, 4u * 512u);
        (void)hipMemset(chain_ctr, 0, 2u * sizeof(uint64_t));
        (void)hipMemset(comp, 0, 2u * sizeof(mcu::GpuMcuDeviceCompletion));
        (void)hipMemset(d_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext));

        std::vector<int32_t> ring_init(kRingSlots * kRingCap, kGuard);
        (void)hipMemcpy(d_ring, ring_init.data(), ring_init.size() * sizeof(int32_t), hipMemcpyHostToDevice);

        std::array<float, kRingSlots * kMaxUnique> h_val{};
        std::array<int32_t, kRingSlots * kMaxUnique> h_id{};
        h_val.fill(-100.0f);
        h_id.fill(99999);
        std::array<int32_t, kRingSlots> expected_toks{};
        for (uint32_t r = 0u; r < kRingSlots; ++r) {
            expected_toks[r] = (r == 1u || r == 11u) ? 151645 : static_cast<int32_t>(42u + r * 37u);
            const uint32_t c0 = kMaxUnique - 2u - (r % 8u);
            h_val[r * kMaxUnique + c0] = 9.5f;
            h_id[r * kMaxUnique + c0] = expected_toks[r];
            h_val[r * kMaxUnique + c0 + 1u] = 9.5f;
            h_id[r * kMaxUnique + c0 + 1u] = expected_toks[r] + 1;
        }
        const uint32_t uc = kMaxUnique;
        (void)hipMemcpy(d_val, h_val.data(), sizeof(h_val), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_id, h_id.data(), sizeof(h_id), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_uc, &uc, sizeof(uc), hipMemcpyHostToDevice);

        mcu::McuMultiReqFinalizeArgs fa{};
        fa.refine_max_val = d_val;
        fa.refine_max_id = d_id;
        fa.unique_count = d_uc;
        fa.sampled_tokens_out = d_sampled;
        fa.output_ring_base = d_ring;
        fa.step_out = d_step_out;
        fa.max_unique = kMaxUnique;
        fa.active_rows = kRingSlots;
        fa.active_mask = 0xFFFFu;
        fa.output_ring_cap = kRingCap;
        fa.output_ring_slots = kRingSlots;
        fa.stop_token_count = 1u;
        fa.stop_tokens[0] = 151645;
        for (uint32_t r = 0u; r < kRingSlots; ++r) {
            fa.row_slot_index[r] = r;
            fa.row_ring_slot[r] = r;
            fa.row_ring_pos[r] = (r * 2u + 1u) % kRingCap;
            fa.row_remaining_tokens[r] = (r == 3u || r == 15u) ? 1u : 10u;
            fa.row_ignore_eos[r] = 0u;
        }
        (void)hipMemcpy(d_args, &fa, sizeof(fa), hipMemcpyHostToDevice);

        mcu::McuPtrArg h_ptr{reinterpret_cast<uint64_t>(d_args)};
        std::array<mcu::McuPlanNode, 4u> h_plan{};
        std::array<mcu::McuKernargSourceDesc, 4u> h_src{};
        std::array<mcu::McuRuntimeNodeBinding, 4u> h_bind{};
        h_plan[0].variant_id = 0u;
        h_plan[0].next = 1u;
        h_plan[0].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
        h_src[0] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptr), sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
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
        auto var = mcu::make_kernel_variant(0u, co.metadata(), 0u, 256u, 1u, mcu::kMcuAgentAqlPolicy);
        auto ret = var.packet;
        (void)hipMemcpy(d_ptr, &h_ptr, sizeof(h_ptr), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_plan, h_plan.data(), sizeof(h_plan), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_var, &var, sizeof(var), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_ret, &ret, sizeof(ret), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_src, h_src.data(), sizeof(h_src), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice);

        mcu::GpuMcuFsmConfig cfg{};
        cfg.queue = queue.device_queue_view();
        cfg.plan = d_plan;
        cfg.node_count = 4u;
        cfg.plan_id = 0x46494e34u;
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
        cfg.lds_budget_bytes = 2048u;
        cfg.barrier = 1u;
        cfg.prepared_enabled = 1u;
        cfg.idle_sleep = 1u;
        cfg.chain_enabled = 1u;
        cfg.chain_counter = chain_ctr;
        cfg.chain_max_rows = 32u;
        cfg.active_rows = 4u;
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

        if (q4m::context.check(fsm.configure(cfg).ok() && fsm.start().ok(), "finalize test FSM start")) {
            sig_host[3] = kRingSlots;
            sig_host[4] = 0u;
            sig_host[5] = 4u;
            sig_host[6] = 0u;
            std::atomic_ref<uint32_t>(sig_host[0]).store(1u, std::memory_order_release);
            const auto t0 = std::chrono::steady_clock::now();
            bool done = false;
            while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
                if (std::atomic_ref<uint32_t>(sig_host[1]).load(std::memory_order_acquire) == 1u) {
                    done = true;
                    break;
                }
            }
            q4m::check(done && sig_host[2] == 0u, "finalize kernel FSM completed cleanly");
            if (done && sig_host[2] == 0u) {
                std::array<int32_t, kRingSlots> sampled_h{};
                std::vector<int32_t> ring_h(kRingSlots * kRingCap, 0);
                (void)hipMemcpy(sampled_h.data(), d_sampled, sizeof(sampled_h), hipMemcpyDeviceToHost);
                (void)hipMemcpy(ring_h.data(), d_ring, ring_h.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
                const uint32_t expect_eos = (1u << 1u) | (1u << 11u);
                const uint32_t expect_max = (1u << 3u) | (1u << 15u);
                const uint32_t expect_after = 0xFFFFu & ~(expect_eos | expect_max);
                q4m::check(h_step_out->completed_rows == kRingSlots && h_step_out->status_code == 0u,
                           "step_out status ok");
                q4m::check(h_step_out->eos_mask == expect_eos, "slots 1 and 11 EOS detected in eos_mask");
                q4m::check(h_step_out->max_tok_mask == expect_max, "slots 3 and 15 max_new_tokens detected");
                q4m::check(h_step_out->active_mask_after == expect_after, "c16 surviving slots preserved");
                for (uint32_t r = 0u; r < kRingSlots; ++r) {
                    q4m::check(sampled_h[r] == expected_toks[r] && h_step_out->sampled[r] == expected_toks[r],
                               "argmax tie-break matches expected token across all 16 rows");
                }
                uint32_t guard_corrupt = 0u;
                for (uint32_t s = 0u; s < kRingSlots; ++s) {
                    const uint32_t target_pos = (s * 2u + 1u) % kRingCap;
                    for (uint32_t p = 0u; p < kRingCap; ++p) {
                        const int32_t v = ring_h[s * kRingCap + p];
                        if (p == target_pos) {
                            if (v != expected_toks[s]) ++guard_corrupt;
                        } else if (v != kGuard) {
                            ++guard_corrupt;
                        }
                    }
                }
                q4m::check(guard_corrupt == 0u, "zero cross-slot output ring contamination across 16 slots");
            }
        }
    }

    (void)fsm.shutdown();
    auto fd = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    fd(vram_kernarg); fd(out_dummy); fd(ts_dummy); fd(chain_ctr); fd(comp);
    fd(d_plan); fd(d_var); fd(d_ret); fd(d_src); fd(d_bind); fd(d_ptr); fd(d_ctx);
    fd(d_val); fd(d_id); fd(d_uc); fd(d_sampled); fd(d_ring); fd(d_args);
    if (sig_host) (void)hipHostFree(sig_host);
    if (h_step_out) (void)hipHostFree(h_step_out);
    (void)co.shutdown();
    (void)queue.shutdown();
    (void)part.shutdown();
}

void run_multireq_parity_and_eos_lifecycle(
    shelf::gpu::GpuArena& arena,
    const char* tag,
    uint32_t exl3_ka,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream,
    bool half = false, bool mixed = false) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPagesPerSeq = kMaxSeq / kPageTokens;
    constexpr uint32_t kMaxSlots = 8u;
    constexpr uint32_t kTotalPages = kMaxSlots * kPagesPerSeq;
    const auto cfg = q4m::make_qwen4_35b_synthetic_config(kVocab);

    if (!q4m::context.check(arena.rewind(0u, stream).ok(), "multireq rewind")) return;

    shelf::qwen4::exp::Qwen4ExpRankWeights weights;
    std::mt19937 rng(20261214u + static_cast<uint32_t>(kv_dtype) + exl3_ka * 17u);
    q4m::build_synthetic_weights(arena, cfg, exl3_ka, half, weights, rng, mixed);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    if (!q4m::context.check(lowered.ok(), "multireq lower")) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    struct BatcherOutcome {
        std::vector<std::vector<int32_t>> generated;
        uint32_t leaked_kv_pages = 0u;
        uint32_t leaked_seq_slots = 0u;
        uint32_t leaked_gdn_slots = 0u;
        bool ok = false;
    };

    auto run_continuous_scenario = [&](bool enable_mcu_batch) -> BatcherOutcome {
        BatcherOutcome out;
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", "1", 1);
        setenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL", "1", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", "1", 1);
        setenv("SHELF_MCU_BATCH_DECODE", enable_mcu_batch ? "1" : "0", 1);

        const size_t mark = arena.used();
        auto slots_r = st::SequenceSlotPool::create(arena, kMaxSlots, kPagesPerSeq);
        auto gdn_r = st::GdnStatePool::create(arena, kMaxSlots, gdn_layout);
        auto kv_r = st::PagedKVPool::create(arena, kTotalPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        if (!q4m::context.check(slots_r.ok() && gdn_r.ok() && kv_r.ok(), "multireq pools")) {
            (void)arena.rewind(mark, stream);
            return out;
        }
        auto slots = slots_r.release();
        auto gdn = gdn_r.release();
        auto kv = kv_r.release();

        rt::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        rt::ExecutorConfig ec;
        q4m::apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 64u;
        ec.max_scheduled_requests = kMaxSlots;
        ec.max_scheduled_output_rows = kMaxSlots;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = rt::create_executor(std::move(input), slots, gdn, kv, arena, ec);
        if (!q4m::context.check(ex_res.ok(), "multireq create_executor")) {
            (void)arena.rewind(mark, stream);
            return out;
        }
        auto ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& ext) {
            ext.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.013f * float((tok * 17 + c) % 251));
                    ext[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        rt::ContinuousBatcherConfig bcfg{};
        bcfg.max_num_batched_tokens = 32u;
        bcfg.max_scheduled_requests = 4u;
        bcfg.max_seq_len = kMaxSeq;
        bcfg.page_tokens = kPageTokens;
        bcfg.sampled_ids_only = false;

        rt::ContinuousBatcher batcher(ex, slots, gdn, kv, bcfg, stream);

        const uint32_t prompt_lens[4] = {7u, 11u, 15u, 19u};
        const uint32_t max_new[4] = {10u, 4u, 10u, 7u};
        std::vector<uint64_t> ids;
        for (uint32_t r = 0u; r < 4u; ++r) {
            std::vector<int32_t> p(prompt_lens[r]);
            for (uint32_t i = 0u; i < prompt_lens[r]; ++i) {
                p[i] = static_cast<int32_t>(30u + r * 47u + i * 5u);
            }
            auto sub = batcher.submit(std::move(p), max_new[r]);
            if (!q4m::context.check(sub.ok(), "multireq submit initial c4")) {
                (void)rt::executor_shutdown(ex);
                (void)arena.rewind(mark, stream);
                return out;
            }
            ids.push_back(sub.value());
        }

        bool submitted_reuse = false;
        uint32_t step_count = 0u;
        while (batcher.has_pending() && step_count < 200u) {
            if (enable_mcu_batch && kv_dtype == shelf::kernel::KVCacheDType::ROTG4 &&
                exl3_ka == 4u && !half && !mixed) {
                setenv("SHELF_MCU_BATCH_DECODE", step_count == 2u || step_count == 4u ? "0" : "1", 1);
            }
            auto sr = batcher.step();
            if (!q4m::context.check(sr.ok() && sr.value().executed, "multireq step")) {
                (void)rt::executor_shutdown(ex);
                (void)arena.rewind(mark, stream);
                return out;
            }
            ++step_count;
            if (!submitted_reuse && batcher.finished_count() >= 1u) {
                std::vector<int32_t> p5(9u);
                for (uint32_t i = 0u; i < 9u; ++i) p5[i] = static_cast<int32_t>(500u + i * 13u);
                auto sub5 = batcher.submit(std::move(p5), 5u);
                if (q4m::context.check(sub5.ok(), "multireq submit slot-reuse req 5")) {
                    ids.push_back(sub5.value());
                    submitted_reuse = true;
                }
            }
        }
        q4m::check(submitted_reuse && !batcher.has_pending(), "multireq all requests completed with slot reuse");

        for (uint64_t id : ids) {
            const auto* req = batcher.request(id);
            if (req != nullptr) {
                out.generated.push_back(req->generated);
                q4m::check(batcher.retire(id).ok(), "multireq retire finished request");
            }
        }
        q4m::check(hipStreamSynchronize(stream) == hipSuccess, "multireq final sync");
        const auto* cache = static_cast<const shelf::qwen4::Qwen4_35bMegakernelCache*>(ex.custom_decode_cache);
        const auto steps = shelf::qwen4::qwen4_35b_mcu_batch_steps(cache);
        std::printf("[%s] opt_in=%d MCU steps=%llu\n", tag, int(enable_mcu_batch),
                    static_cast<unsigned long long>(steps));
        q4m::check((steps != 0u) == (enable_mcu_batch && exl3_ka >= 4u && exl3_ka <= 6u && !half && !mixed),
                   "actual MCU dispatch or fallback matches the weight contract");
        out.leaked_kv_pages = kv.num_used_pages();
        out.leaked_seq_slots = slots.num_used_slots();
        out.leaked_gdn_slots = gdn.num_used_slots();
        q4m::check(rt::executor_shutdown(ex).ok(), "multireq executor shutdown");
        (void)arena.rewind(mark, stream);
        out.ok = true;
        return out;
    };

    const auto ref = run_continuous_scenario(false);
    const auto mcu_out = run_continuous_scenario(true);
    setenv("SHELF_MCU_BATCH_DECODE", "0", 1);

    q4m::check(ref.ok && mcu_out.ok, tag);
    q4m::check(mcu_out.leaked_kv_pages == 0u, "kv_used_pages == 0 after all requests finish");
    q4m::check(mcu_out.leaked_seq_slots == 0u, "seq_used_slots == 0 after all requests finish");
    q4m::check(mcu_out.leaked_gdn_slots == 0u, "gdn_used_slots == 0 after all requests finish");
    q4m::check(ref.generated.size() == 5u && mcu_out.generated.size() == 5u, "5 total requests completed");

    uint32_t mismatches = 0u;
    for (size_t i = 0u; i < ref.generated.size() && i < mcu_out.generated.size(); ++i) {
        if (ref.generated[i] != mcu_out.generated[i]) {
            ++mismatches;
            std::fprintf(stderr, "[%s] req %zu mismatch: ref_len=%zu mcu_len=%zu\n",
                         tag, i, ref.generated[i].size(), mcu_out.generated[i].size());
        }
    }
    std::printf("[%s] reqs=%zu mismatches=%u leaks(kv=%u,seq=%u,gdn=%u)\n",
                tag, mcu_out.generated.size(), mismatches,
                mcu_out.leaked_kv_pages, mcu_out.leaked_seq_slots, mcu_out.leaked_gdn_slots);
    q4m::check(mismatches == 0u, "100% exact token parity across c=4 staggered EOS + slot reuse");
}

void test_c17_fallback_and_default_off(shelf::gpu::GpuArena& arena, hipStream_t stream) {
    setenv("SHELF_MCU_BATCH_DECODE", "1", 1);
    q4m::run_batch_decode_parity_suite(
        arena, "Fallback c=17 > 16 with SHELF_MCU_BATCH_DECODE=1", 17u,
        shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    setenv("SHELF_MCU_BATCH_DECODE", "0", 1);
    q4m::run_batch_decode_parity_suite(
        arena, "Default OFF SHELF_MCU_BATCH_DECODE=0 c=4 invariance", 4u,
        shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    q4m::run_batch_decode_parity_suite(
        arena, "Default OFF SHELF_MCU_BATCH_DECODE=0 c=16 invariance", 16u,
        shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
}

void test_batch_int8_w32_lm_head_and_autonomous_loop(hipStream_t stream) {
    auto part_res = mcu::GpuMcuCuPartition::create(0, mcu::kMultiReqR9700McuWgps);
    if (!q4m::context.check(part_res.ok(), "int8 lm_head test CU partition")) return;
    auto part = part_res.release();

    auto q_res = mcu::GpuMcuAqlQueue::create_with_mask(
        0, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize, part.hsa_worker_cu_mask_view());
    if (!q4m::context.check(q_res.ok(), "int8 lm_head test AQL queue")) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_res.release();

    const auto img = mcu::gpu_mcu_qwen4_batch_decode_image();
    auto co_lm_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuQwen4BatchLmHeadInt8W32Symbol);
    auto co_ls_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuQwen4BatchLoopStepSymbol);
    if (!q4m::context.check(co_lm_r.ok() && co_ls_r.ok(), "int8 lm_head test load code objects")) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_lm = co_lm_r.release();
    auto co_ls = co_ls_r.release();

    auto fsm_res = mcu::GpuMcuFsm::create_aql(0, part.hsa_control_cu_mask_view());
    if (!q4m::context.check(fsm_res.ok(), "int8 lm_head test FSM create")) {
        (void)co_ls.shutdown();
        (void)co_lm.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto fsm = fsm_res.release();

    constexpr uint32_t kVocab = 8195u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kBlocks = mcu::kMultiReqInt8LmHeadBlocks;
    constexpr uint32_t kRingCap = 32u;
    constexpr uint32_t kRingSlots = 4u;
    constexpr int32_t kGuard = -777777;

    struct Payload {
        mcu::McuMultiReqInt8LmHeadArgs lm{};
        mcu::McuMultiReqLoopStepArgs ls{};
        int32_t tokens[4]{};
        uint32_t positions[4]{};
        uint32_t rope_positions[4]{};
        uint32_t active_blocks = 0u;
        uint32_t cont_flag = 0u;
    };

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
    mcu::McuPtrArg* d_ptrs = nullptr;
    mcu::GpuMcuFsmRunContext* d_ctx = nullptr;
    uint32_t* sig_host = nullptr;
    uint32_t* sig_dev = nullptr;
    Payload* d_pay = nullptr;
    shelf::bf16_t* d_hidden = nullptr;
    uint8_t* d_codes = nullptr;
    shelf::fp16_t* d_scales = nullptr;
    float* d_logits = nullptr;
    float* d_bval = nullptr;
    int32_t* d_bid = nullptr;
    int32_t* d_sampled = nullptr;
    int32_t* d_ring = nullptr;
    mcu::McuMultiReqStepOutput* h_step_out = nullptr;
    mcu::McuMultiReqStepOutput* d_step_out = nullptr;
    mcu::McuMultiReqLoopState* h_loop = nullptr;
    mcu::McuMultiReqLoopState* d_loop = nullptr;

    bool ok =
        hipMalloc(&vram_kernarg, 8u * 512u) == hipSuccess &&
        hipMalloc(&out_dummy, 16u * sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(&ts_dummy, 16u * sizeof(uint64_t)) == hipSuccess &&
        hipMalloc(&chain_ctr, 2u * sizeof(uint64_t)) == hipSuccess &&
        hipMalloc(&comp, 2u * sizeof(mcu::GpuMcuDeviceCompletion)) == hipSuccess &&
        hipMalloc(&d_plan, 8u * sizeof(mcu::McuPlanNode)) == hipSuccess &&
        hipMalloc(&d_var, 2u * sizeof(mcu::McuKernelVariantDesc)) == hipSuccess &&
        hipMalloc(&d_ret, 2u * sizeof(mcu::GpuMcuRetainedPacket)) == hipSuccess &&
        hipMalloc(&d_src, 8u * sizeof(mcu::McuKernargSourceDesc)) == hipSuccess &&
        hipMalloc(&d_bind, 8u * sizeof(mcu::McuRuntimeNodeBinding)) == hipSuccess &&
        hipMalloc(&d_ptrs, 3u * sizeof(mcu::McuPtrArg)) == hipSuccess &&
        hipMalloc(&d_ctx, sizeof(mcu::GpuMcuFsmRunContext)) == hipSuccess &&
        hipHostMalloc(&sig_host, 8u * sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&sig_dev), sig_host, 0u) == hipSuccess &&
        hipMalloc(&d_pay, sizeof(Payload)) == hipSuccess &&
        hipMalloc(&d_hidden, 4u * kHidden * sizeof(shelf::bf16_t)) == hipSuccess &&
        hipMalloc(&d_codes, static_cast<size_t>(kVocab) * kHidden) == hipSuccess &&
        hipMalloc(&d_scales, static_cast<size_t>(kVocab) * (kHidden / 32u) * sizeof(shelf::fp16_t)) == hipSuccess &&
        hipMalloc(&d_logits, 4u * static_cast<size_t>(kVocab) * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_bval, 4u * kBlocks * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_bid, 4u * kBlocks * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_sampled, 4u * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_ring, kRingSlots * kRingCap * sizeof(int32_t)) == hipSuccess &&
        hipHostMalloc(&h_step_out, sizeof(mcu::McuMultiReqStepOutput),
                      hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&d_step_out), h_step_out, 0u) == hipSuccess &&
        hipHostMalloc(&h_loop, sizeof(mcu::McuMultiReqLoopState),
                      hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&d_loop), h_loop, 0u) == hipSuccess;
    q4m::check(ok, "int8 lm_head test allocations");

    if (ok) {
        std::memset(sig_host, 0, 8u * sizeof(uint32_t));
        (void)hipMemset(vram_kernarg, 0, 8u * 512u);
        (void)hipMemset(chain_ctr, 0, 2u * sizeof(uint64_t));
        (void)hipMemset(comp, 0, 2u * sizeof(mcu::GpuMcuDeviceCompletion));
        (void)hipMemset(d_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext));

        std::mt19937 rng(202612144u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<shelf::bf16_t> h_hidden(4u * kHidden);
        for (auto& x : h_hidden) x = shelf::bf16_t{shelf::f32_to_bf16_rne(dist(rng))};
        std::vector<uint8_t> h_codes(static_cast<size_t>(kVocab) * kHidden);
        std::uniform_int_distribution<int> idist(-127, 127);
        for (auto& c : h_codes) c = static_cast<uint8_t>(static_cast<int8_t>(idist(rng)));
        std::vector<shelf::fp16_t> h_scales(static_cast<size_t>(kVocab) * (kHidden / 32u));
        for (auto& sc : h_scales) {
            const float s = 0.005f + 0.01f * std::fabs(dist(rng));
            __half h = __float2half(s);
            std::memcpy(&sc, &h, sizeof(sc));
        }
        (void)hipMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice);

        std::array<mcu::McuPtrArg, 3u> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<uint64_t>(&d_pay->lm);
        h_ptrs[1].ptr = reinterpret_cast<uint64_t>(&d_pay->ls);
        h_ptrs[2].ptr = reinterpret_cast<uint64_t>(&d_pay->cont_flag);

        std::array<mcu::McuPlanNode, 8u> h_plan{};
        std::array<mcu::McuKernargSourceDesc, 8u> h_src{};
        std::array<mcu::McuRuntimeNodeBinding, 8u> h_bind{};
        h_plan[0].variant_id = 0u;
        h_plan[0].next = 1u;
        h_plan[0].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        h_src[0] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptrs + 0), sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        h_plan[1].variant_id = 1u;
        h_plan[1].next = 2u;
        h_plan[1].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeChainSignal;
        h_src[1] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptrs + 1), sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        h_plan[2].flags = mcu::kMcuNodeWaitChain;
        h_plan[2].next = 3u;
        h_plan[3].variant_id = 0u;
        h_plan[3].flags = mcu::kMcuNodeMtpLoopBranch;
        h_plan[3].next = 4u;
        h_src[3] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptrs + 2), sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        for (uint32_t i = 4u; i < 8u; ++i) h_plan[i].flags = mcu::kMcuNodeEnd;
        for (uint32_t i = 0u; i < 8u; ++i) {
            h_bind[i].enabled = 1u;
            h_bind[i].variant_override = 0xFFFFFFFFu;
            h_bind[i].workgroup_count_x = (i == 0u) ? kBlocks : 1u;
            h_bind[i].workgroup_count_y = 1u;
            h_bind[i].workgroup_count_z = 1u;
            h_bind[i].variant_id = (i == 1u) ? 1u : 0u;
        }
        std::array<mcu::McuKernelVariantDesc, 2u> h_vars{
            mcu::make_kernel_variant(0u, co_lm.metadata(), 0u, 256u, kBlocks, mcu::kMcuAgentAqlPolicy),
            mcu::make_kernel_variant(1u, co_ls.metadata(), 0u, 256u, 1u, mcu::kMcuAgentAqlPolicy),
        };
        std::array<mcu::GpuMcuRetainedPacket, 2u> h_ret{h_vars[0].packet, h_vars[1].packet};
        (void)hipMemcpy(d_ptrs, h_ptrs.data(), sizeof(h_ptrs), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_plan, h_plan.data(), sizeof(h_plan), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_var, h_vars.data(), sizeof(h_vars), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_ret, h_ret.data(), sizeof(h_ret), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_src, h_src.data(), sizeof(h_src), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice);

        mcu::GpuMcuFsmConfig cfg{};
        cfg.queue = queue.device_queue_view();
        cfg.plan = d_plan;
        cfg.node_count = 8u;
        cfg.plan_id = 0x4c4d3834u;
        cfg.variants = d_var;
        cfg.variant_count = 2u;
        cfg.runtime_node_bindings = d_bind;
        cfg.runtime_node_binding_count = 8u;
        cfg.kernarg_sources = d_src;
        cfg.kernarg_source_count = 8u;
        cfg.retained = d_ret;
        cfg.retained_count = 2u;
        cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_kernarg);
        cfg.kernarg_slot_stride = 512u;
        cfg.kernarg_slot_count = 8u;
        cfg.completions = comp;
        cfg.completion_count = 2u;
        cfg.output_base = reinterpret_cast<uint64_t>(out_dummy);
        cfg.timestamps_base = reinterpret_cast<uint64_t>(ts_dummy);
        cfg.template_source = 1u;
        cfg.lds_budget_bytes = 2048u;
        cfg.barrier = 1u;
        cfg.prepared_enabled = 1u;
        cfg.idle_sleep = 1u;
        cfg.chain_enabled = 1u;
        cfg.chain_counter = chain_ctr;
        cfg.chain_max_rows = 32u;
        cfg.active_rows = 4u;
        cfg.queue_ahead_depth = 16u;
        cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
        cfg.doorbell_batch = 4u;
        cfg.start_signal = sig_dev + 0;
        cfg.done_signal = sig_dev + 1;
        cfg.result_code = sig_dev + 2;
        cfg.external_active_rows = sig_dev + 3;
        cfg.external_pc_range = sig_dev + 4;
        cfg.device_run_ctx = d_ctx;
        cfg.external_signal_agent_scope = 0u;

        if (q4m::context.check(fsm.configure(cfg).ok() && fsm.start().ok(), "int8 lm_head FSM start")) {
            uint32_t epoch = 0u;
            auto run_fsm = [&](const Payload& pay, uint32_t rows) -> bool {
                *h_step_out = mcu::McuMultiReqStepOutput{};
                *h_loop = mcu::McuMultiReqLoopState{};
                h_loop->status_code = 0xFFFFFFFFu;
                (void)hipMemcpy(d_pay, &pay, sizeof(pay), hipMemcpyHostToDevice);
                ++epoch;
                sig_host[3] = rows;
                sig_host[4] = 0u;
                sig_host[5] = 8u;
                sig_host[6] = 0u;
                std::atomic_ref<uint32_t>(sig_host[0]).store(epoch, std::memory_order_release);
                const auto t0 = std::chrono::steady_clock::now();
                while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
                    if (std::atomic_ref<uint32_t>(sig_host[1]).load(std::memory_order_acquire) == epoch) {
                        return sig_host[2] == 0u;
                    }
                }
                return false;
            };

            std::array<int32_t, 4u> ref_argmax{};
            q4m::check(shelf::kernel::launch_lm_head_int8_w32(
                           d_hidden, kHidden, d_codes, d_scales, d_logits, kVocab,
                           4u, kVocab, kHidden, stream) == hipSuccess &&
                           hipStreamSynchronize(stream) == hipSuccess,
                       "reference launch_lm_head_int8_w32");
            std::vector<float> h_logits(4u * kVocab);
            (void)hipMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost);
            for (uint32_t r = 0u; r < 4u; ++r) {
                float bv = -INFINITY;
                int32_t bi = INT32_MAX;
                for (uint32_t v = 0u; v < kVocab; ++v) {
                    const float x = h_logits[static_cast<size_t>(r) * kVocab + v];
                    if (x > bv || (x == bv && static_cast<int32_t>(v) < bi)) {
                        bv = x;
                        bi = static_cast<int32_t>(v);
                    }
                }
                ref_argmax[r] = bi;
            }

            for (uint32_t rows = 1u; rows <= 4u; ++rows) {
                std::vector<int32_t> ring_init(kRingSlots * kRingCap, kGuard);
                (void)hipMemcpy(d_ring, ring_init.data(), ring_init.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                Payload pay{};
                pay.lm.hidden = reinterpret_cast<const uint16_t*>(d_hidden);
                pay.lm.codes = d_codes;
                pay.lm.scales = reinterpret_cast<const uint16_t*>(d_scales);
                pay.lm.block_max_val = d_bval;
                pay.lm.block_max_id = d_bid;
                pay.lm.active_blocks_out = &d_pay->active_blocks;
                pay.lm.rows = rows;
                pay.lm.vocab = kVocab;
                pay.lm.hidden_size = kHidden;
                pay.lm.hidden_row_stride = kHidden;
                pay.lm.num_blocks = kBlocks;

                pay.ls.refine_max_val = d_bval;
                pay.ls.refine_max_id = d_bid;
                pay.ls.unique_count = &d_pay->active_blocks;
                pay.ls.sampled_tokens_out = d_sampled;
                pay.ls.output_ring_base = d_ring;
                pay.ls.step_out = d_step_out;
                pay.ls.loop_state = d_loop;
                pay.ls.decode_tokens_dev = d_pay->tokens;
                pay.ls.decode_positions_dev = d_pay->positions;
                pay.ls.decode_rope_positions_dev = d_pay->rope_positions;
                pay.ls.loop_continue_flag = &d_pay->cont_flag;
                pay.ls.max_unique = kBlocks;
                pay.ls.active_rows = rows;
                pay.ls.active_mask = (1u << rows) - 1u;
                pay.ls.output_ring_cap = kRingCap;
                pay.ls.output_ring_slots = kRingSlots;
                pay.ls.max_steps = 1u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    pay.ls.row_slot_index[r] = r;
                    pay.ls.row_ring_slot[r] = r;
                    pay.ls.row_ring_pos[r] = 0u;
                    pay.ls.row_remaining_tokens[r] = 16u;
                    pay.ls.row_ignore_eos[r] = 1u;
                    pay.ls.row_kv_steps_left[r] = 16u;
                }
                q4m::check(run_fsm(pay, rows), "int8 lm_head 1-step FSM run");
                std::vector<float> partials(rows * kBlocks);
                std::vector<int32_t> partial_ids(rows * kBlocks);
                q4m::check(hipMemcpy(partials.data(), d_bval, partials.size() * sizeof(float),
                                     hipMemcpyDeviceToHost) == hipSuccess &&
                           hipMemcpy(partial_ids.data(), d_bid, partial_ids.size() * sizeof(int32_t),
                                     hipMemcpyDeviceToHost) == hipSuccess, "read INT8 partials");
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t block = 0; block < kBlocks; ++block) {
                        float best = -INFINITY;
                        int32_t id = -1;
                        for (uint32_t base = 8u * block; base < kVocab; base += 8u * kBlocks) {
                            for (uint32_t v = base; v < std::min(base + 8u, kVocab); ++v) {
                                const float value = h_logits[r * kVocab + v];
                                if (value > best) {
                                    best = value;
                                    id = static_cast<int32_t>(v);
                                }
                            }
                        }
                        const auto idx = r * kBlocks + block;
                        q4m::check(std::memcmp(&best, &partials[idx], sizeof(float)) == 0 &&
                                   id == partial_ids[idx], "INT8 block max and ID bit parity");
                    }
                }
                q4m::check(h_loop->steps_executed == 1u && h_loop->status_code == 0u,
                           "int8 lm_head 1-step status ok");
                for (uint32_t r = 0u; r < rows; ++r) {
                    q4m::check(h_loop->step_tokens[0][r] == ref_argmax[r],
                               "int8 lm_head GPU-MCU argmax bit-exact vs standard lm_head_int8_w32");
                }
            }

            {
                std::vector<int32_t> ring_init(kRingSlots * kRingCap, kGuard);
                (void)hipMemcpy(d_ring, ring_init.data(), ring_init.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                Payload pay{};
                pay.lm.hidden = reinterpret_cast<const uint16_t*>(d_hidden);
                pay.lm.codes = d_codes;
                pay.lm.scales = reinterpret_cast<const uint16_t*>(d_scales);
                pay.lm.block_max_val = d_bval;
                pay.lm.block_max_id = d_bid;
                pay.lm.active_blocks_out = &d_pay->active_blocks;
                pay.lm.rows = 4u;
                pay.lm.vocab = kVocab;
                pay.lm.hidden_size = kHidden;
                pay.lm.hidden_row_stride = kHidden;
                pay.lm.num_blocks = kBlocks;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    pay.tokens[r] = 10 + static_cast<int32_t>(r);
                    pay.positions[r] = 100u + r * 5u;
                    pay.rope_positions[r] = 100u + r * 5u;
                }
                pay.ls.refine_max_val = d_bval;
                pay.ls.refine_max_id = d_bid;
                pay.ls.unique_count = &d_pay->active_blocks;
                pay.ls.sampled_tokens_out = d_sampled;
                pay.ls.output_ring_base = d_ring;
                pay.ls.step_out = d_step_out;
                pay.ls.loop_state = d_loop;
                pay.ls.decode_tokens_dev = d_pay->tokens;
                pay.ls.decode_positions_dev = d_pay->positions;
                pay.ls.decode_rope_positions_dev = d_pay->rope_positions;
                pay.ls.loop_continue_flag = &d_pay->cont_flag;
                pay.ls.max_unique = kBlocks;
                pay.ls.active_rows = 4u;
                pay.ls.active_mask = 0xFu;
                pay.ls.output_ring_cap = kRingCap;
                pay.ls.output_ring_slots = kRingSlots;
                pay.ls.max_steps = 8u;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    pay.ls.row_slot_index[r] = r;
                    pay.ls.row_ring_slot[r] = r;
                    pay.ls.row_ring_pos[r] = 2u;
                    pay.ls.row_remaining_tokens[r] = 16u;
                    pay.ls.row_ignore_eos[r] = 1u;
                    pay.ls.row_kv_steps_left[r] = 16u;
                }
                q4m::check(run_fsm(pay, 4u), "8-step autonomous loop FSM run");
                q4m::check(h_loop->steps_executed == 8u &&
                               h_loop->stop_reason == static_cast<uint32_t>(mcu::McuMultiReqStopReason::MaxSteps) &&
                               h_loop->status_code == 0u,
                           "8-step autonomous loop completed full burst");
                Payload pay_after{};
                (void)hipMemcpy(&pay_after, d_pay, sizeof(pay_after), hipMemcpyDeviceToHost);
                std::vector<int32_t> ring_h(kRingSlots * kRingCap, 0);
                (void)hipMemcpy(ring_h.data(), d_ring, ring_h.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
                for (uint32_t r = 0u; r < 4u; ++r) {
                    q4m::check(pay_after.positions[r] == 100u + r * 5u + 7u, "autonomous loop advanced positions");
                    q4m::check(pay_after.tokens[r] == ref_argmax[r], "autonomous loop fed sampled token");
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        q4m::check(h_loop->step_tokens[s][r] == ref_argmax[r], "autonomous loop step token matches");
                        q4m::check(ring_h[r * kRingCap + 2u + s] == ref_argmax[r], "autonomous loop ring token matches");
                    }
                    q4m::check(ring_h[r * kRingCap + 1u] == kGuard && ring_h[r * kRingCap + 10u] == kGuard,
                               "autonomous loop ring guards untouched");
                }

                pay.ls.stop_token_count = 1u;
                pay.ls.stop_tokens[0] = ref_argmax[1];
                pay.ls.row_ignore_eos[1] = 0u;
                pay.ls.max_steps = 8u;
                q4m::check(run_fsm(pay, 4u), "mid-loop EOS exit FSM run");
                q4m::check(h_loop->steps_executed == 1u &&
                               h_loop->stop_reason == static_cast<uint32_t>(mcu::McuMultiReqStopReason::Eos) &&
                               h_loop->eos_mask == 0x2u &&
                               h_loop->active_mask_after == 0xDu,
                           "mid-loop EOS immediately exits loop and preserves survivors");

                pay.ls.stop_token_count = 0u;
                pay.ls.row_ignore_eos[1] = 1u;
                pay.ls.row_kv_steps_left[2] = 4u;
                pay.ls.max_steps = 8u;
                q4m::check(run_fsm(pay, 4u), "KV limit exit FSM run");
                q4m::check(h_loop->steps_executed == 4u &&
                               h_loop->stop_reason == static_cast<uint32_t>(mcu::McuMultiReqStopReason::KvLimit) &&
                               h_loop->status_code == 0u,
                           "KV limit immediately exits autonomous loop at exact step");
                {
                    mcu::McuMultiReqKvFreeList* h_fl = nullptr;
                    mcu::McuMultiReqKvFreeList* d_fl = nullptr;
                    uint32_t* d_bt = nullptr;
                    constexpr uint32_t kBtStride = 8u;
                    const bool fl_alloc_ok =
                        hipHostMalloc(reinterpret_cast<void**>(&h_fl), sizeof(mcu::McuMultiReqKvFreeList),
                                      hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
                        hipHostGetDevicePointer(reinterpret_cast<void**>(&d_fl), h_fl, 0u) == hipSuccess &&
                        hipMalloc(&d_bt, 4u * kBtStride * sizeof(uint32_t)) == hipSuccess &&
                        hipMemset(d_bt, 0xFF, 4u * kBtStride * sizeof(uint32_t)) == hipSuccess;
                    q4m::check(fl_alloc_ok, "KV freelist test allocations");
                    if (fl_alloc_ok) {
                        *h_fl = mcu::McuMultiReqKvFreeList{};
                        h_fl->pages[0] = 101u;
                        h_fl->pages[1] = 102u;
                        h_fl->pages[2] = 103u;
                        h_fl->pages[3] = 104u;
                        h_fl->pages[4] = 105u;
                        h_fl->top = 5u;
                        h_fl->low_watermark = 2u;
                        h_fl->page_tokens = 4u;
                        h_fl->page_count = 256u;
                        h_fl->block_table_stride = kBtStride;
                        h_fl->dev_block_tables = d_bt;
                        h_fl->enabled = 1u;
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            h_fl->row_block_count[r] = 1u;
                            pay.ls.row_kv_steps_left[r] = 2u;
                            pay.ls.row_remaining_tokens[r] = 16u;
                        }
                        pay.ls.kv_freelist = d_fl;
                        pay.ls.max_steps = 8u;
                        q4m::check(run_fsm(pay, 4u), "KV freelist on-demand alloc FSM run");
                        std::array<uint32_t, 4u * kBtStride> h_bt{};
                        (void)hipMemcpy(h_bt.data(), d_bt, sizeof(h_bt), hipMemcpyDeviceToHost);
                        q4m::check(h_loop->status_code == 0u &&
                                       h_loop->steps_executed == 6u &&
                                       h_loop->stop_reason == static_cast<uint32_t>(mcu::McuMultiReqStopReason::KvLimit) &&
                                       h_fl->alloc_count == 4u &&
                                       h_fl->top == 1u &&
                                       h_fl->low_watermark_hit == 1u,
                                   "KV freelist allocates across page boundary, signals low watermark, stops cleanly on exhaustion");
                        bool bt_ok = true;
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const auto& e = h_fl->alloc_log[i];
                            if (e.row != i || e.slot != i || e.block_idx != 1u ||
                                e.phys_page != (105u - i) ||
                                h_bt[static_cast<size_t>(e.slot) * kBtStride + e.block_idx] != e.phys_page) {
                                bt_ok = false;
                            }
                        }
                        q4m::check(bt_ok, "KV freelist updated device block_tables and alloc_log atomically");
                        pay.ls.kv_freelist = nullptr;
                    }
                    if (d_bt) (void)hipFree(d_bt);
                    if (h_fl) (void)hipHostFree(h_fl);
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    pay.ls.row_kv_steps_left[r] = 33u;
                    pay.ls.row_remaining_tokens[r] = 33u;
                }
                for (uint32_t steps = 1; steps <= mcu::kMultiReqMaxBurstSteps; ++steps) {
                    pay.ls.max_steps = steps;
                    q4m::check(run_fsm(pay, 4u) && h_loop->status_code == 0u &&
                               h_loop->steps_executed == steps &&
                               h_loop->step_tokens[steps - 1u][3] == ref_argmax[3] &&
                               h_step_out->ring_write_pos[3] == 3u * kRingCap + (steps + 1u) % kRingCap,
                               "burst length and ring wrap");
                }
                pay.ls.row_remaining_tokens[0] = 3u;
                q4m::check(run_fsm(pay, 4u) && h_loop->steps_executed == 3u &&
                           h_loop->max_tok_mask == 1u && h_loop->active_mask_after == 14u,
                           "stop on first max_tokens");
                pay.ls.row_kv_steps_left[2] = 0u;
                q4m::check(run_fsm(pay, 4u) && h_loop->status_code != 0u &&
                           h_loop->steps_executed == 0u, "zero KV rejected");
                pay.ls.row_kv_steps_left[2] = 1u;
                q4m::check(hipMemset(d_hidden, 0, h_hidden.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
                           run_fsm(pay, 4u) && h_loop->status_code == 0u &&
                           h_loop->step_tokens[0][0] == 0, "tie resolves to minimum ID");
                q4m::check(hipMemset(d_hidden, 0xff, h_hidden.size() * sizeof(shelf::bf16_t)) == hipSuccess &&
                           run_fsm(pay, 4u) && h_loop->status_code != 0u &&
                           h_loop->stop_reason == static_cast<uint32_t>(mcu::McuMultiReqStopReason::DeviceError),
                           "non-finite logits stop the loop");
            }
        }
    }

    (void)fsm.shutdown();
    auto fd = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    fd(vram_kernarg); fd(out_dummy); fd(ts_dummy); fd(chain_ctr); fd(comp);
    fd(d_plan); fd(d_var); fd(d_ret); fd(d_src); fd(d_bind); fd(d_ptrs); fd(d_ctx);
    fd(d_pay); fd(d_hidden); fd(d_codes); fd(d_scales); fd(d_logits);
    fd(d_bval); fd(d_bid); fd(d_sampled); fd(d_ring);
    if (sig_host) (void)hipHostFree(sig_host);
    if (h_step_out) (void)hipHostFree(h_step_out);
    if (h_loop) (void)hipHostFree(h_loop);
    (void)co_ls.shutdown();
    (void)co_lm.shutdown();
    (void)queue.shutdown();
    (void)part.shutdown();
}

void test_batch_int8_w32_wmma_lm_head_c16(hipStream_t stream) {
    auto part_res = mcu::GpuMcuCuPartition::create(0, mcu::kMultiReqR9700McuWgps, true);
    if (!q4m::context.check(part_res.ok(), "wmma int8 lm_head test CU partition")) return;
    auto part = part_res.release();

    auto q_res = mcu::GpuMcuAqlQueue::create_with_mask(
        0, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize, part.hsa_worker_cu_mask_view());
    if (!q4m::context.check(q_res.ok(), "wmma int8 lm_head test AQL queue")) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_res.release();

    const auto img = mcu::gpu_mcu_qwen4_batch_decode_image();
    auto co_lm_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuQwen4BatchLmHeadInt8W32WmmaSymbol);
    auto co_ls_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuQwen4BatchLoopStepSymbol);
    if (!q4m::context.check(co_lm_r.ok() && co_ls_r.ok(), "wmma int8 lm_head load code objects")) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_lm = co_lm_r.release();
    auto co_ls = co_ls_r.release();

    auto fsm_res = mcu::GpuMcuFsm::create_aql(0, part.hsa_control_cu_mask_view());
    if (!q4m::context.check(fsm_res.ok(), "wmma int8 lm_head FSM create")) {
        (void)co_ls.shutdown();
        (void)co_lm.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto fsm = fsm_res.release();

    constexpr uint32_t kVocab = 8195u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kMaxRows = 16u;
    constexpr uint32_t kBlocks = (kVocab + 127u) / 128u;
    constexpr uint32_t kRingCap = 32u;
    constexpr uint32_t kRingSlots = 16u;
    constexpr int32_t kGuard = -666666;

    struct Payload {
        mcu::McuMultiReqInt8LmHeadArgs lm{};
        mcu::McuMultiReqLoopStepArgs ls{};
        int32_t tokens[kMaxRows]{};
        uint32_t positions[kMaxRows]{};
        uint32_t rope_positions[kMaxRows]{};
        uint32_t active_blocks = 0u;
        uint32_t cont_flag = 0u;
    };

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
    mcu::McuPtrArg* d_ptrs = nullptr;
    mcu::GpuMcuFsmRunContext* d_ctx = nullptr;
    uint32_t* sig_host = nullptr;
    uint32_t* sig_dev = nullptr;
    Payload* d_pay = nullptr;
    shelf::bf16_t* d_hidden = nullptr;
    uint8_t* d_codes = nullptr;
    shelf::fp16_t* d_scales = nullptr;
    float* d_logits = nullptr;
    float* d_bval = nullptr;
    int32_t* d_bid = nullptr;
    int32_t* d_sampled = nullptr;
    int32_t* d_ring = nullptr;
    mcu::McuMultiReqStepOutput* h_step_out = nullptr;
    mcu::McuMultiReqStepOutput* d_step_out = nullptr;
    mcu::McuMultiReqLoopState* h_loop = nullptr;
    mcu::McuMultiReqLoopState* d_loop = nullptr;

    bool ok =
        hipMalloc(&vram_kernarg, 8u * 512u) == hipSuccess &&
        hipMalloc(&out_dummy, 16u * sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(&ts_dummy, 16u * sizeof(uint64_t)) == hipSuccess &&
        hipMalloc(&chain_ctr, 2u * sizeof(uint64_t)) == hipSuccess &&
        hipMalloc(&comp, 2u * sizeof(mcu::GpuMcuDeviceCompletion)) == hipSuccess &&
        hipMalloc(&d_plan, 8u * sizeof(mcu::McuPlanNode)) == hipSuccess &&
        hipMalloc(&d_var, 2u * sizeof(mcu::McuKernelVariantDesc)) == hipSuccess &&
        hipMalloc(&d_ret, 2u * sizeof(mcu::GpuMcuRetainedPacket)) == hipSuccess &&
        hipMalloc(&d_src, 8u * sizeof(mcu::McuKernargSourceDesc)) == hipSuccess &&
        hipMalloc(&d_bind, 8u * sizeof(mcu::McuRuntimeNodeBinding)) == hipSuccess &&
        hipMalloc(&d_ptrs, 3u * sizeof(mcu::McuPtrArg)) == hipSuccess &&
        hipMalloc(&d_ctx, sizeof(mcu::GpuMcuFsmRunContext)) == hipSuccess &&
        hipHostMalloc(&sig_host, 8u * sizeof(uint32_t), hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&sig_dev), sig_host, 0u) == hipSuccess &&
        hipMalloc(&d_pay, sizeof(Payload)) == hipSuccess &&
        hipMalloc(&d_hidden, kMaxRows * kHidden * sizeof(shelf::bf16_t)) == hipSuccess &&
        hipMalloc(&d_codes, static_cast<size_t>(kVocab) * kHidden) == hipSuccess &&
        hipMalloc(&d_scales, static_cast<size_t>(kVocab) * (kHidden / 32u) * sizeof(shelf::fp16_t)) == hipSuccess &&
        hipMalloc(&d_logits, kMaxRows * static_cast<size_t>(kVocab) * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_bval, kMaxRows * kBlocks * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_bid, kMaxRows * kBlocks * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_sampled, kMaxRows * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_ring, kRingSlots * kRingCap * sizeof(int32_t)) == hipSuccess &&
        hipHostMalloc(&h_step_out, sizeof(mcu::McuMultiReqStepOutput),
                      hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&d_step_out), h_step_out, 0u) == hipSuccess &&
        hipHostMalloc(&h_loop, sizeof(mcu::McuMultiReqLoopState),
                      hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer(reinterpret_cast<void**>(&d_loop), h_loop, 0u) == hipSuccess;
    q4m::check(ok, "wmma int8 lm_head test allocations");

    if (ok) {
        std::memset(sig_host, 0, 8u * sizeof(uint32_t));
        (void)hipMemset(vram_kernarg, 0, 8u * 512u);
        (void)hipMemset(chain_ctr, 0, 2u * sizeof(uint64_t));
        (void)hipMemset(comp, 0, 2u * sizeof(mcu::GpuMcuDeviceCompletion));
        (void)hipMemset(d_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext));

        std::mt19937 rng(202612151u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<shelf::bf16_t> h_hidden(kMaxRows * kHidden);
        for (auto& x : h_hidden) x = shelf::bf16_t{shelf::f32_to_bf16_rne(dist(rng))};
        std::vector<uint8_t> h_codes(static_cast<size_t>(kVocab) * kHidden);
        std::uniform_int_distribution<int> idist(-127, 127);
        for (auto& c : h_codes) c = static_cast<uint8_t>(static_cast<int8_t>(idist(rng)));
        std::vector<shelf::fp16_t> h_scales(static_cast<size_t>(kVocab) * (kHidden / 32u));
        for (auto& sc : h_scales) {
            const float s = 0.005f + 0.01f * std::fabs(dist(rng));
            __half h = __float2half(s);
            std::memcpy(&sc, &h, sizeof(sc));
        }
        (void)hipMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(shelf::bf16_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_codes, h_codes.data(), h_codes.size(), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(shelf::fp16_t), hipMemcpyHostToDevice);

        std::array<mcu::McuPtrArg, 3u> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<uint64_t>(&d_pay->lm);
        h_ptrs[1].ptr = reinterpret_cast<uint64_t>(&d_pay->ls);
        h_ptrs[2].ptr = reinterpret_cast<uint64_t>(&d_pay->cont_flag);

        std::array<mcu::McuPlanNode, 8u> h_plan{};
        std::array<mcu::McuKernargSourceDesc, 8u> h_src{};
        std::array<mcu::McuRuntimeNodeBinding, 8u> h_bind{};
        h_plan[0].variant_id = 0u;
        h_plan[0].next = 1u;
        h_plan[0].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        h_src[0] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptrs + 0), sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        h_plan[1].variant_id = 1u;
        h_plan[1].next = 2u;
        h_plan[1].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeChainSignal;
        h_src[1] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptrs + 1), sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        h_plan[2].flags = mcu::kMcuNodeWaitChain;
        h_plan[2].next = 3u;
        h_plan[3].variant_id = 0u;
        h_plan[3].flags = mcu::kMcuNodeMtpLoopBranch;
        h_plan[3].next = 4u;
        h_src[3] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(d_ptrs + 2), sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        for (uint32_t i = 4u; i < 8u; ++i) h_plan[i].flags = mcu::kMcuNodeEnd;
        for (uint32_t i = 0u; i < 8u; ++i) {
            h_bind[i].enabled = 1u;
            h_bind[i].variant_override = 0xFFFFFFFFu;
            h_bind[i].workgroup_count_x = (i == 0u) ? kBlocks : 1u;
            h_bind[i].workgroup_count_y = 1u;
            h_bind[i].workgroup_count_z = 1u;
            h_bind[i].variant_id = (i == 1u) ? 1u : 0u;
        }
        std::array<mcu::McuKernelVariantDesc, 2u> h_vars{
            mcu::make_kernel_variant(0u, co_lm.metadata(), 0u, 256u, kBlocks, mcu::kMcuAgentAqlPolicy),
            mcu::make_kernel_variant(1u, co_ls.metadata(), 0u, 256u, 1u, mcu::kMcuAgentAqlPolicy),
        };
        std::array<mcu::GpuMcuRetainedPacket, 2u> h_ret{h_vars[0].packet, h_vars[1].packet};
        (void)hipMemcpy(d_ptrs, h_ptrs.data(), sizeof(h_ptrs), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_plan, h_plan.data(), sizeof(h_plan), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_var, h_vars.data(), sizeof(h_vars), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_ret, h_ret.data(), sizeof(h_ret), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_src, h_src.data(), sizeof(h_src), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice);

        mcu::GpuMcuFsmConfig cfg{};
        cfg.queue = queue.device_queue_view();
        cfg.plan = d_plan;
        cfg.node_count = 8u;
        cfg.plan_id = 0x574d3136u;
        cfg.variants = d_var;
        cfg.variant_count = 2u;
        cfg.runtime_node_bindings = d_bind;
        cfg.runtime_node_binding_count = 8u;
        cfg.kernarg_sources = d_src;
        cfg.kernarg_source_count = 8u;
        cfg.retained = d_ret;
        cfg.retained_count = 2u;
        cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_kernarg);
        cfg.kernarg_slot_stride = 512u;
        cfg.kernarg_slot_count = 8u;
        cfg.completions = comp;
        cfg.completion_count = 2u;
        cfg.output_base = reinterpret_cast<uint64_t>(out_dummy);
        cfg.timestamps_base = reinterpret_cast<uint64_t>(ts_dummy);
        cfg.template_source = 1u;
        cfg.lds_budget_bytes = mcu::kGpuMcuQwen4FsmDynamicLdsBytes;
        cfg.barrier = 1u;
        cfg.prepared_enabled = 1u;
        cfg.idle_sleep = 1u;
        cfg.chain_enabled = 1u;
        cfg.chain_counter = chain_ctr;
        cfg.chain_max_rows = 32u;
        cfg.active_rows = kMaxRows;
        cfg.queue_ahead_depth = 16u;
        cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
        cfg.doorbell_batch = 4u;
        cfg.start_signal = sig_dev + 0;
        cfg.done_signal = sig_dev + 1;
        cfg.result_code = sig_dev + 2;
        cfg.external_active_rows = sig_dev + 3;
        cfg.external_pc_range = sig_dev + 4;
        cfg.device_run_ctx = d_ctx;
        cfg.external_signal_agent_scope = 0u;

        if (q4m::context.check(fsm.configure(cfg).ok() && fsm.start().ok(), "wmma int8 lm_head FSM start")) {
            uint32_t epoch = 0u;
            auto run_fsm = [&](const Payload& pay, uint32_t rows) -> bool {
                *h_step_out = mcu::McuMultiReqStepOutput{};
                *h_loop = mcu::McuMultiReqLoopState{};
                h_loop->status_code = 0xFFFFFFFFu;
                (void)hipMemcpy(d_pay, &pay, sizeof(pay), hipMemcpyHostToDevice);
                ++epoch;
                sig_host[3] = rows;
                sig_host[4] = 0u;
                sig_host[5] = 8u;
                sig_host[6] = 0u;
                std::atomic_ref<uint32_t>(sig_host[0]).store(epoch, std::memory_order_release);
                const auto t0 = std::chrono::steady_clock::now();
                while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
                    if (std::atomic_ref<uint32_t>(sig_host[1]).load(std::memory_order_acquire) == epoch) {
                        return sig_host[2] == 0u;
                    }
                }
                return false;
            };

            std::array<int32_t, kMaxRows> ref_argmax{};
            q4m::check(shelf::kernel::launch_lm_head_int8_w32(
                           d_hidden, kHidden, d_codes, d_scales, d_logits, kVocab,
                           kMaxRows, kVocab, kHidden, stream) == hipSuccess &&
                           hipStreamSynchronize(stream) == hipSuccess,
                       "reference launch_lm_head_int8_w32 m=16");
            std::vector<float> h_logits(kMaxRows * static_cast<size_t>(kVocab));
            (void)hipMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost);
            for (uint32_t r = 0u; r < kMaxRows; ++r) {
                float bv = -INFINITY;
                int32_t bi = INT32_MAX;
                for (uint32_t v = 0u; v < kVocab; ++v) {
                    const float x = h_logits[static_cast<size_t>(r) * kVocab + v];
                    if (x > bv || (x == bv && static_cast<int32_t>(v) < bi)) {
                        bv = x;
                        bi = static_cast<int32_t>(v);
                    }
                }
                ref_argmax[r] = bi;
            }

            for (uint32_t rows = 5u; rows <= kMaxRows; ++rows) {
                std::vector<int32_t> ring_init(kRingSlots * kRingCap, kGuard);
                (void)hipMemcpy(d_ring, ring_init.data(), ring_init.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                Payload pay{};
                pay.lm.hidden = reinterpret_cast<const uint16_t*>(d_hidden);
                pay.lm.codes = d_codes;
                pay.lm.scales = reinterpret_cast<const uint16_t*>(d_scales);
                pay.lm.block_max_val = d_bval;
                pay.lm.block_max_id = d_bid;
                pay.lm.active_blocks_out = &d_pay->active_blocks;
                pay.lm.rows = rows;
                pay.lm.vocab = kVocab;
                pay.lm.hidden_size = kHidden;
                pay.lm.hidden_row_stride = kHidden;
                pay.lm.num_blocks = kBlocks;

                pay.ls.refine_max_val = d_bval;
                pay.ls.refine_max_id = d_bid;
                pay.ls.unique_count = &d_pay->active_blocks;
                pay.ls.sampled_tokens_out = d_sampled;
                pay.ls.output_ring_base = d_ring;
                pay.ls.step_out = d_step_out;
                pay.ls.loop_state = d_loop;
                pay.ls.decode_tokens_dev = d_pay->tokens;
                pay.ls.decode_positions_dev = d_pay->positions;
                pay.ls.decode_rope_positions_dev = d_pay->rope_positions;
                pay.ls.loop_continue_flag = &d_pay->cont_flag;
                pay.ls.max_unique = kBlocks;
                pay.ls.active_rows = rows;
                pay.ls.active_mask = (rows == 16u) ? 0xFFFFu : ((1u << rows) - 1u);
                pay.ls.output_ring_cap = kRingCap;
                pay.ls.output_ring_slots = kRingSlots;
                pay.ls.max_steps = 8u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    pay.tokens[r] = 10 + static_cast<int32_t>(r);
                    pay.positions[r] = 100u + r * 3u;
                    pay.rope_positions[r] = 100u + r * 3u;
                    pay.ls.row_slot_index[r] = r;
                    pay.ls.row_ring_slot[r] = r;
                    pay.ls.row_ring_pos[r] = 2u;
                    pay.ls.row_remaining_tokens[r] = 16u;
                    pay.ls.row_ignore_eos[r] = 1u;
                    pay.ls.row_kv_steps_left[r] = 16u;
                }
                q4m::check(run_fsm(pay, rows), "wmma int8 lm_head 8-step burst FSM run");
                q4m::check(h_loop->steps_executed == 8u && h_loop->status_code == 0u,
                           "wmma int8 lm_head 8-step burst status ok");
                for (uint32_t r = 0u; r < rows; ++r) {
                    q4m::check(h_loop->step_tokens[0][r] == ref_argmax[r] &&
                                   h_loop->step_tokens[7][r] == ref_argmax[r],
                               "wmma int8 lm_head argmax bit-exact vs standard lm_head_int8_w32");
                }
                if (rows == 15u) {
                    pay.ls.row_slot_index[3] = 15u;
                    pay.ls.row_ring_slot[3] = 15u;
                    pay.ls.active_mask = 0xFFFFu ^ (1u << 3u);
                    pay.ls.stop_token_count = 1u;
                    pay.ls.stop_tokens[0] = ref_argmax[3];
                    pay.ls.row_ignore_eos[3] = 0u;
                    q4m::check(run_fsm(pay, rows) && h_loop->steps_executed == 1u &&
                                   h_loop->eos_mask == (1u << 15u) &&
                                   h_loop->active_mask_after == (pay.ls.active_mask ^ (1u << 15u)),
                               "sparse slot mask maps row 3 EOS to slot 15");
                    pay.ls.max_unique = mcu::kMultiReqMaxUnique + 1u;
                    q4m::check(run_fsm(pay, rows) && h_loop->steps_executed == 0u &&
                                   h_loop->status_code == 1u &&
                                   h_loop->stop_reason == static_cast<uint32_t>(mcu::McuMultiReqStopReason::InvalidArgs),
                               "oversized refine stride rejected before reading candidates");
                }
                if (rows == 16u) {
                    pay.ls.stop_token_count = 1u;
                    pay.ls.stop_tokens[0] = ref_argmax[13];
                    pay.ls.row_ignore_eos[13] = 0u;
                    q4m::check(run_fsm(pay, 16u) && h_loop->steps_executed == 1u &&
                                   h_loop->stop_reason == static_cast<uint32_t>(mcu::McuMultiReqStopReason::Eos) &&
                                   h_loop->eos_mask == (1u << 13u) &&
                                   h_loop->active_mask_after == (0xFFFFu ^ (1u << 13u)),
                               "c16 mid-loop EOS on row 13 exits immediately and preserves 15 survivors");

                    pay.ls.stop_token_count = 0u;
                    pay.ls.row_ignore_eos[13] = 1u;
                    pay.ls.row_kv_steps_left[10] = 3u;
                    q4m::check(run_fsm(pay, 16u) && h_loop->steps_executed == 3u &&
                                   h_loop->stop_reason == static_cast<uint32_t>(mcu::McuMultiReqStopReason::KvLimit) &&
                                   h_loop->status_code == 0u,
                               "c16 KV limit on row 10 exits at exact step");
                }
            }
        }
    }

    (void)fsm.shutdown();
    auto fd = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    fd(vram_kernarg); fd(out_dummy); fd(ts_dummy); fd(chain_ctr); fd(comp);
    fd(d_plan); fd(d_var); fd(d_ret); fd(d_src); fd(d_bind); fd(d_ptrs); fd(d_ctx);
    fd(d_pay); fd(d_hidden); fd(d_codes); fd(d_scales); fd(d_logits);
    fd(d_bval); fd(d_bid); fd(d_sampled); fd(d_ring);
    if (sig_host) (void)hipHostFree(sig_host);
    if (h_step_out) (void)hipHostFree(h_step_out);
    if (h_loop) (void)hipHostFree(h_loop);
    (void)co_ls.shutdown();
    (void)co_lm.shutdown();
    (void)queue.shutdown();
    (void)part.shutdown();
}

void run_multireq_autonomous_int8_burst_lifecycle(
    shelf::gpu::GpuArena& arena,
    hipStream_t stream,
    uint32_t concurrency = 4u,
    bool shared_wgp = false) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPagesPerSeq = kMaxSeq / kPageTokens;
    constexpr uint32_t kMaxSlots = 16u;
    constexpr uint32_t kTotalPages = kMaxSlots * kPagesPerSeq;
    const auto cfg = q4m::make_qwen4_35b_synthetic_config(kVocab);

    if (!q4m::context.check(arena.rewind(0u, stream).ok(), "burst rewind")) return;

    shelf::qwen4::exp::Qwen4ExpRankWeights weights;
    std::mt19937 rng(202612149u);
    q4m::build_synthetic_weights(arena, cfg, 4u, false, weights, rng, false);

    std::vector<uint8_t> lm_codes_h(static_cast<size_t>(kVocab) * cfg.hidden_size);
    std::uniform_int_distribution<int> idist(-127, 127);
    for (auto& c : lm_codes_h) c = static_cast<uint8_t>(static_cast<int8_t>(idist(rng)));
    std::vector<shelf::fp16_t> lm_scales_h(static_cast<size_t>(kVocab) * (cfg.hidden_size / 32u));
    std::uniform_real_distribution<float> sdist(0.002f, 0.015f);
    for (auto& sc : lm_scales_h) {
        __half hv = __float2half(sdist(rng));
        std::memcpy(&sc, &hv, sizeof(sc));
    }
    auto q_codes_r = q4m::upload_tensor<uint8_t>(arena, {kVocab, cfg.hidden_size}, lm_codes_h);
    auto q_scales_r = q4m::upload_tensor<shelf::fp16_t>(
        arena, {kVocab, cfg.hidden_size / 32u}, lm_scales_h);
    if (!q4m::context.check(q_codes_r.ok() && q_scales_r.ok(), "burst int8 lm_head upload")) return;
    weights.lm_head = shelf::weights::MatrixWeight{};
    weights.lm_head.encoding = shelf::weights::MatrixEncoding::Int8W32;
    weights.lm_head.rows = kVocab;
    weights.lm_head.cols = cfg.hidden_size;
    weights.lm_head.k_padded = cfg.hidden_size;
    weights.lm_head.codes = q_codes_r.release();
    weights.lm_head.scales = q_scales_r.release();

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    if (!q4m::context.check(lowered.ok(), "burst lower")) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    constexpr uint32_t kPleHeads = 8u;
    constexpr uint32_t kPleRowWidth = 256u;
    constexpr uint32_t kPleRows = 64u;
    constexpr uint32_t kPleNgramSize = 5u;
    constexpr uint32_t kPleHeadsPerNgram = 2u;
    constexpr uint32_t kPleRowBytes = kPleRowWidth / 2u;
    constexpr int32_t kPleEos = 248044;
    static_assert(kPleHeads == (kPleNgramSize - 1u) * kPleHeadsPerNgram);
    const std::array<int64_t, kPleNgramSize> kPleMults = {1, 31, 997, 32749, 1048573};
    std::array<int64_t, kPleHeads> kPleVocab{};
    for (uint32_t h = 0u; h < kPleHeads; ++h) {
        kPleVocab[h] = static_cast<int64_t>(kPleRows - (h % 5u));
    }
    std::array<float, shelf::kernel::kPleGatherMaxCodebook> ple_cb{};
    for (uint32_t i = 0u; i < 16u; ++i) {
        ple_cb[i] = (static_cast<float>(static_cast<int>(i) - 8) * 0.0625f);
    }
    std::vector<uint8_t> ple_codes_h(static_cast<size_t>(kPleHeads) * kPleRows * kPleRowBytes);
    std::vector<uint16_t> ple_scales_h(static_cast<size_t>(kPleHeads) * kPleRows, 0x3c00u);
    std::uniform_int_distribution<int> u8dist(0, 255);
    for (auto& b : ple_codes_h) b = static_cast<uint8_t>(u8dist(rng));

    auto ple_codes_t = q4m::upload_tensor<uint8_t>(arena, {ple_codes_h.size()}, ple_codes_h);
    auto ple_scales_t = q4m::upload_tensor<uint16_t>(arena, {ple_scales_h.size()}, ple_scales_h);
    if (!q4m::context.check(ple_codes_t.ok() && ple_scales_t.ok(), "burst ple upload")) {
        return;
    }
    const auto ple_codes_dev = ple_codes_t.release();
    const auto ple_scales_dev = ple_scales_t.release();
    const uint8_t* ple_codes_d = ple_codes_dev.data<uint8_t>();
    const uint8_t* ple_scales_d = reinterpret_cast<const uint8_t*>(ple_scales_dev.data<uint16_t>());
    std::vector<shelf::kernel::PleGatherNgramHead> ple_heads_h(kPleHeads);
    for (uint32_t h = 0u; h < kPleHeads; ++h) {
        auto& hd = ple_heads_h[h];
        hd.codes = ple_codes_d + static_cast<size_t>(h) * kPleRows * kPleRowBytes;
        hd.scales = ple_scales_d + static_cast<size_t>(h) * kPleRows * 2u;
        hd.rows = kPleRows;
        hd.row_bytes = kPleRowBytes;
        hd.interleaved_stride = 0u;
        hd.bits = 4u;
        hd.scale_bytes = 2u;
        for (uint32_t i = 0u; i < shelf::kernel::kPleGatherMaxCodebook; ++i) hd.codebook[i] = ple_cb[i];
    }
    std::vector<uint8_t> ple_heads_bytes(ple_heads_h.size() * sizeof(shelf::kernel::PleGatherNgramHead));
    std::memcpy(ple_heads_bytes.data(), ple_heads_h.data(), ple_heads_bytes.size());
    auto ple_heads_t = q4m::upload_tensor<uint8_t>(arena, {ple_heads_bytes.size()}, ple_heads_bytes);
    if (!q4m::context.check(ple_heads_t.ok(), "burst ple heads upload")) return;
    const auto ple_heads_dev = ple_heads_t.release();
    const auto* ple_heads_d =
        reinterpret_cast<const shelf::kernel::PleGatherNgramHead*>(ple_heads_dev.data<uint8_t>());

    auto host_ple_gather_token = [&](const std::vector<int32_t>& hist, uint32_t pos, int32_t cur_tok,
                                     shelf::bf16_t* dst) {
        const uint32_t max_tail = kPleNgramSize - 1u;
        const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(pos, hist.size()));
        const uint32_t tail = avail < max_tail ? avail : max_tail;
        const uint32_t tail_base = avail - tail;
        auto hist_at = [&](uint32_t idx) -> int32_t {
            return idx < tail ? hist[tail_base + idx] : cur_tok;
        };
        for (uint32_t h = 0u; h < kPleHeads; ++h) {
            const uint32_t ngram = 2u + h / kPleHeadsPerNgram;
            uint64_t mixed = 0u;
            for (uint32_t shift = 0u; shift < ngram; ++shift) {
                int32_t tval = kPleEos;
                if (tail >= shift) {
                    bool in_seg = true;
                    for (uint32_t i = tail - shift; i < tail; ++i) {
                        if (hist_at(i) == kPleEos) {
                            in_seg = false;
                            break;
                        }
                    }
                    if (in_seg) tval = hist_at(tail - shift);
                }
                const uint64_t weighted =
                    static_cast<uint64_t>(static_cast<int64_t>(tval)) *
                    static_cast<uint64_t>(kPleMults[shift]);
                if (shift == 0u) mixed = weighted;
                else mixed ^= weighted;
            }
            const int64_t sz = kPleVocab[h];
            int64_t rem = static_cast<int64_t>(mixed) % sz;
            if (rem < 0) rem += sz;
            const uint64_t row_id = static_cast<uint64_t>(rem);
            const uint8_t* rc =
                ple_codes_h.data() + (static_cast<size_t>(h) * kPleRows + row_id) * kPleRowBytes;
            shelf::bf16_t* out_h = dst + static_cast<size_t>(h) * kPleRowWidth;
            for (uint32_t j = 0u; j < kPleRowBytes; ++j) {
                const uint8_t byte = rc[j];
                out_h[2u * j + 0u] = shelf::bf16_t{shelf::f32_to_bf16_rne(ple_cb[byte & 0xFu])};
                out_h[2u * j + 1u] = shelf::bf16_t{shelf::f32_to_bf16_rne(ple_cb[(byte >> 4u) & 0xFu])};
            }
        }
    };

    struct BurstOutcome {
        std::vector<std::vector<int32_t>> generated;
        uint32_t step_calls = 0u;
        uint64_t mcu_steps = 0u;
        uint32_t leaked_kv_pages = 0u;
        uint32_t leaked_seq_slots = 0u;
        uint32_t leaked_gdn_slots = 0u;
        bool ok = false;
    };

    enum class Route { Default, Off, HipMega, McuSingle, McuBurst };
    auto run_burst_scenario = [&](Route route, int32_t forced_eos_tok, bool cancel = false) -> BurstOutcome {
        BurstOutcome out;
        const bool enable_mcu = route == Route::McuSingle || route == Route::McuBurst;
        const bool register_mega = enable_mcu || route == Route::HipMega;
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", "1", 1);
        setenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL", "1", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", "1", 1);
        if (route == Route::Default) {
            setenv("SHELF_MCU", "0", 1);
            unsetenv("SHELF_MCU_BATCH_DECODE");
        } else {
            unsetenv("SHELF_MCU");
            setenv("SHELF_MCU_BATCH_DECODE", register_mega ? "1" : "0", 1);
        }
        setenv("SHELF_MCU_BATCH_BURST", route == Route::McuSingle ? "1" : "8", 1);
        setenv("SHELF_MCU_SHARED_WGP", shared_wgp ? "1" : "0", 1);

        const size_t mark = arena.used();
        auto slots_r = st::SequenceSlotPool::create(arena, kMaxSlots, kPagesPerSeq);
        auto gdn_r = st::GdnStatePool::create(arena, kMaxSlots, gdn_layout);
        auto kv_r = st::PagedKVPool::create(
            arena, kTotalPages, kPageTokens, 10u, 2u, 256u,
            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u});
        if (!q4m::context.check(slots_r.ok() && gdn_r.ok() && kv_r.ok(), "burst pools")) {
            (void)arena.rewind(mark, stream);
            return out;
        }
        auto slots = slots_r.release();
        auto gdn = gdn_r.release();
        auto kv = kv_r.release();

        rt::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        rt::ExecutorConfig ec;
        q4m::apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 64u;
        ec.max_scheduled_requests = kMaxSlots;
        ec.max_scheduled_output_rows = kMaxSlots;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = rt::create_executor(std::move(input), slots, gdn, kv, arena, ec);
        if (!q4m::context.check(ex_res.ok(), "burst create_executor")) {
            (void)arena.rewind(mark, stream);
            return out;
        }
        auto ex = ex_res.release();
        // 同じ本体で HIP と MCU を比較する。既定経路は本体の登録自体がない。
        q4m::check((ex.config.custom_decode.resident_eligible != nullptr) == register_mega,
                   "INT8-W32 decode hook registration");
        if (route == Route::HipMega) setenv("SHELF_MCU_BATCH_DECODE", "0", 1);
        auto ple_hist = std::make_shared<std::array<std::vector<int32_t>, kMaxSlots>>();
        ex.external_input_preparer = [&, ple_hist](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& ext) {
            ext.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (const auto& sr : b.requests) {
                const uint32_t s = sr.sequence->slot;
                const uint32_t base_pos = sr.prefix_tokens;
                auto& hist = (*ple_hist)[s];
                if (hist.size() > base_pos) hist.resize(base_pos);
                for (uint32_t t = 0u; t < sr.num_tokens; ++t) {
                    const uint32_t r = sr.token_begin + t;
                    const uint32_t pos = base_pos + t;
                    const int32_t tok = b.token_ids[r];
                    host_ple_gather_token(hist, pos, tok, ext.data() + static_cast<size_t>(r) * 2048u);
                    if (hist.size() == pos) hist.push_back(tok);
                }
            }
            return shelf::Status::make_ok();
        };
        ex.external_input_mcu_ple_provider = [&, ple_hist](
            uint32_t slot, uint32_t position, shelf::execution::McuPleGatherDesc& desc) -> bool {
            if (slot >= kMaxSlots) return false;
            desc.ngram_heads = ple_heads_d;
            desc.head_count = kPleHeads;
            desc.row_width = kPleRowWidth;
            desc.ngram_size = kPleNgramSize;
            desc.heads_per_ngram = kPleHeadsPerNgram;
            desc.eos_token_id = kPleEos;
            for (uint32_t i = 0u; i < kPleNgramSize; ++i) desc.layer_multipliers[i] = kPleMults[i];
            for (uint32_t h = 0u; h < kPleHeads; ++h) desc.head_vocab_sizes[h] = kPleVocab[h];
            const auto& hist = (*ple_hist)[slot];
            const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(position, hist.size()));
            const uint32_t max_tail = kPleNgramSize - 1u;
            const uint32_t tail = avail < max_tail ? avail : max_tail;
            desc.prefix_tail_len = tail;
            for (uint32_t i = 0u; i < tail; ++i) {
                desc.prefix_tail[i] = hist[avail - tail + i];
            }
            return true;
        };
        ex.external_input_mcu_ple_advance = [ple_hist](
            uint32_t slot, uint32_t base_position, std::span<const int32_t> tokens) {
            if (slot >= kMaxSlots) return;
            auto& hist = (*ple_hist)[slot];
            if (hist.size() > base_position) hist.resize(base_position);
            for (int32_t t : tokens) hist.push_back(t);
        };

        rt::ContinuousBatcherConfig bcfg{};
        bcfg.max_num_batched_tokens = 64u;
        bcfg.max_scheduled_requests = concurrency;
        bcfg.max_seq_len = kMaxSeq;
        bcfg.page_tokens = kPageTokens;
        bcfg.sampled_ids_only = true;
        if (forced_eos_tok >= 0) {
            bcfg.eos_token_ids = {forced_eos_tok};
        }

        rt::ContinuousBatcher batcher(ex, slots, gdn, kv, bcfg, stream);

        std::vector<uint64_t> ids;
        for (uint32_t r = 0u; r < concurrency; ++r) {
            const uint32_t prompt_len = cancel ? 4u : (10u + (r % 7u));
            const uint32_t req_max_new = (r + 1u == concurrency) ? 14u : 20u;
            std::vector<int32_t> p(prompt_len);
            for (uint32_t i = 0u; i < prompt_len; ++i) {
                p[i] = static_cast<int32_t>(40u + r * 53u + i * 7u);
            }
            auto sub = batcher.submit(std::move(p), req_max_new);
            if (!q4m::context.check(sub.ok(), "burst submit")) {
                (void)rt::executor_shutdown(ex);
                (void)arena.rewind(mark, stream);
                return out;
            }
            ids.push_back(sub.value());
        }

        bool submitted_reuse = false;
        while (batcher.has_pending() && out.step_calls < 200u) {
            auto sr = batcher.step();
            if (!q4m::context.check(sr.ok() && sr.value().executed, "burst step")) {
                (void)rt::executor_shutdown(ex);
                (void)arena.rewind(mark, stream);
                return out;
            }
            ++out.step_calls;
            q4m::check(batcher.kv_capacity_snapshot().banker_safe, "Banker safety after burst");
            if (cancel && !submitted_reuse && batcher.request(ids[0])->generated.size() >= 9u) {
                q4m::check(batcher.cancel(ids[0]).ok(), "cancel after burst");
            }
            if (!submitted_reuse && batcher.finished_count() >= 1u) {
                std::vector<int32_t> p5(13u);
                for (uint32_t i = 0u; i < 13u; ++i) p5[i] = static_cast<int32_t>(600u + i * 11u);
                auto sub5 = batcher.submit(std::move(p5), 10u);
                if (q4m::context.check(sub5.ok(), "burst submit slot-reuse req 5")) {
                    ids.push_back(sub5.value());
                    submitted_reuse = true;
                }
            }
        }
        q4m::check(submitted_reuse && !batcher.has_pending(), "burst all requests completed with slot reuse");
        for (uint64_t id : ids) {
            const auto* req = batcher.request(id);
            if (req != nullptr) {
                out.generated.push_back(req->generated);
                q4m::check(batcher.retire(id).ok(), "burst retire");
            }
        }
        q4m::check(hipStreamSynchronize(stream) == hipSuccess, "burst final sync");
        const auto* cache = static_cast<const shelf::qwen4::Qwen4_35bMegakernelCache*>(ex.custom_decode_cache);
        out.mcu_steps = shelf::qwen4::qwen4_35b_mcu_batch_steps(cache);
        q4m::check((out.mcu_steps != 0u) == enable_mcu, "INT8-W32 selected execution route");
        out.leaked_kv_pages = kv.num_used_pages();
        out.leaked_seq_slots = slots.num_used_slots();
        out.leaked_gdn_slots = gdn.num_used_slots();
        q4m::check(rt::executor_shutdown(ex).ok(), "burst executor shutdown");
        (void)arena.rewind(mark, stream);
        out.ok = true;
        return out;
    };

    const auto ref0 = run_burst_scenario(Route::HipMega, -1);
    const int32_t mid_eos_tok =
        (ref0.ok && ref0.generated.size() >= 2u && ref0.generated[1].size() >= 5u)
            ? ref0.generated[1][4]
            : -1;
    q4m::check(mid_eos_tok >= 0, "mid-EOS fixture token");
    const auto legacy = run_burst_scenario(Route::Default, mid_eos_tok);
    const auto off = run_burst_scenario(Route::Off, mid_eos_tok);
    const auto ref = run_burst_scenario(Route::HipMega, mid_eos_tok);
    const auto single = run_burst_scenario(Route::McuSingle, mid_eos_tok);
    const auto mcu_out = run_burst_scenario(Route::McuBurst, mid_eos_tok);
    const size_t expected_reqs = static_cast<size_t>(concurrency) + 1u;
    q4m::check(legacy.ok && off.ok && legacy.generated.size() == expected_reqs && legacy.generated == off.generated,
               "INT8-W32 default and explicit off parity");
    q4m::check(single.ok && single.generated.size() == expected_reqs && single.generated == ref.generated &&
               single.generated == mcu_out.generated, "HIP megakernel, single-step MCU and burst parity");
    for (size_t i = 0; i < legacy.generated.size() && i < ref.generated.size(); ++i) {
        if (legacy.generated[i] == ref.generated[i]) continue;
        const auto& a = legacy.generated[i];
        const auto& b = ref.generated[i];
        const auto diff = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
        std::printf("[INT8-W32 primitive vs HIP megakernel] c=%u shared=%d request=%zu first_diff=%zu\n",
                    concurrency, int(shared_wgp), i, static_cast<size_t>(diff.first - a.begin()));
    }
    const auto cancel_ref = run_burst_scenario(Route::HipMega, -1, true);
    const auto cancel_mcu = run_burst_scenario(Route::McuBurst, -1, true);
    q4m::check(cancel_mcu.ok && cancel_ref.ok && cancel_mcu.generated.size() == expected_reqs &&
               cancel_mcu.generated[0].size() == 9u && cancel_mcu.generated == cancel_ref.generated &&
               !cancel_mcu.leaked_kv_pages && !cancel_mcu.leaked_seq_slots && !cancel_mcu.leaked_gdn_slots,
               "cancel and reuse retain survivor tokens and release resources");
    unsetenv("SHELF_MCU");
    setenv("SHELF_MCU_BATCH_DECODE", "0", 1);
    setenv("SHELF_MCU_SHARED_WGP", "0", 1);
    unsetenv("SHELF_MCU_BATCH_BURST");

    q4m::check(ref.ok && mcu_out.ok, "autonomous INT8-W32 burst scenario ok");
    q4m::check(mcu_out.mcu_steps > 0u, "autonomous INT8-W32 burst executed on GPU-MCU");
    q4m::check(mcu_out.step_calls < ref.step_calls,
               "autonomous burst reduced host ContinuousBatcher::step() roundtrips");
    q4m::check(mcu_out.leaked_kv_pages == 0u && mcu_out.leaked_seq_slots == 0u &&
                   mcu_out.leaked_gdn_slots == 0u,
               "autonomous burst zero kv/seq/gdn leaks");
    uint32_t mismatches = 0u;
    for (size_t i = 0u; i < ref.generated.size() && i < mcu_out.generated.size(); ++i) {
        if (ref.generated[i] != mcu_out.generated[i]) ++mismatches;
    }
    std::printf("[Autonomous INT8-W32 Burst c=%u shared=%d + mid-EOS + KV boundary] host_steps ref=%u mcu=%u mcu_decode_steps=%llu mismatches=%u leaks=(%u,%u,%u)\n",
                concurrency, int(shared_wgp), ref.step_calls, mcu_out.step_calls,
                static_cast<unsigned long long>(mcu_out.mcu_steps),
                mismatches, mcu_out.leaked_kv_pages, mcu_out.leaked_seq_slots, mcu_out.leaked_gdn_slots);
    q4m::check(mismatches == 0u, "100% exact token parity across autonomous burst + mid-loop EOS + KV boundary + slot reuse");
}

}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    if (!q4m::context.check(hipSetDevice(0) == hipSuccess, "hipSetDevice(0)")) return 1;

    test_hsaco_residency();
    test_finalize_kernel_eos_and_ring_isolation();

    hipStream_t stream = nullptr;
    if (!q4m::context.check(hipStreamCreate(&stream) == hipSuccess, "hipStreamCreate")) return 1;

    test_batch_int8_w32_lm_head_and_autonomous_loop(stream);
    test_batch_int8_w32_wmma_lm_head_c16(stream);

    auto arena_res = q4m::create_test_arena(0, 11ull << 30);
    if (q4m::context.check(arena_res.ok(), "multireq arena create")) {
        auto arena = arena_res.release();
        setenv("SHELF_MCU_BATCH_DECODE_MIN_ROWS", "1", 1);
        run_multireq_autonomous_int8_burst_lifecycle(arena, stream, 1u, false);
        run_multireq_autonomous_int8_burst_lifecycle(arena, stream, 1u, true);
        unsetenv("SHELF_MCU_BATCH_DECODE_MIN_ROWS");
        run_multireq_autonomous_int8_burst_lifecycle(arena, stream, 4u, false);
        run_multireq_autonomous_int8_burst_lifecycle(arena, stream, 8u, true);
        run_multireq_autonomous_int8_burst_lifecycle(arena, stream, 16u, false);
        run_multireq_autonomous_int8_burst_lifecycle(arena, stream, 16u, true);
        run_multireq_parity_and_eos_lifecycle(
            arena, "GPU-MCU MultiReq c=4+reuse ROTG4-k4v4 (4bpw)", 4u,
            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
        run_multireq_parity_and_eos_lifecycle(
            arena, "GPU-MCU MultiReq c=4+reuse ROTG4-k4v4 (5bpw)", 5u,
            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
        run_multireq_parity_and_eos_lifecycle(
            arena, "GPU-MCU MultiReq c=4+reuse ROTG4-k4v4 (6bpw)", 6u,
            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
        run_multireq_parity_and_eos_lifecycle(
            arena, "GPU-MCU MultiReq c=4+reuse ROTG4-k4v4 (3bpw fallback)", 3u,
            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
        run_multireq_parity_and_eos_lifecycle(
            arena, "GPU-MCU MultiReq c=4+reuse BF16-KV (4bpw)", 4u,
            shelf::kernel::KVCacheDType::BF16, {}, stream);
        run_multireq_parity_and_eos_lifecycle(
            arena, "GPU-MCU MultiReq c=4+reuse FP8-KV (4bpw)", 4u,
            shelf::kernel::KVCacheDType::FP8_E4M3, {}, stream);
        run_multireq_parity_and_eos_lifecycle(
            arena, "ROTG4 half-bit fallback", 4u,
            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, true);
        run_multireq_parity_and_eos_lifecycle(
            arena, "ROTG4 mixed-rate fallback", 4u,
            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, false, true);
        test_c17_fallback_and_default_off(arena, stream);
        q4m::check(arena.shutdown().ok(), "multireq arena shutdown");
    }

    q4m::check(hipStreamDestroy(stream) == hipSuccess, "hipStreamDestroy");
    return q4m::context.finish("test_gpu_mcu_multireq_gpu");
}
