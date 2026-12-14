#include "qwen4_megakernel/fixture.h"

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
#include <random>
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
    const char* mega_syms[3] = {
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
    hipFunction_t fn_fin = nullptr;
    if (q4m::context.check(hipModuleGetFunction(&fn_fin, mod, mcu::kGpuMcuQwen4BatchDecodeFinalizeSymbol) == hipSuccess,
                           "resolve finalize symbol")) {
        int blocks = 0;
        const hipError_t rc = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn_fin, 256, 0);
        q4m::check(rc == hipSuccess && blocks > 0, "finalize kernel resident");
    }
    q4m::check(hipModuleUnload(mod) == hipSuccess, "unload batch decode HSACO");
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

    constexpr uint32_t kMaxUnique = 16u;
    constexpr uint32_t kRingCap = 32u;
    constexpr uint32_t kRingSlots = 4u;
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
        hipMalloc(&d_val, 4u * kMaxUnique * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_id, 4u * kMaxUnique * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_uc, sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(&d_sampled, 4u * sizeof(int32_t)) == hipSuccess &&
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

        std::array<float, 4u * kMaxUnique> h_val{};
        std::array<int32_t, 4u * kMaxUnique> h_id{};
        h_val.fill(-100.0f);
        h_id.fill(99999);
        const int32_t expected_toks[4] = {42, 151645, 777, 888};
        for (uint32_t r = 0u; r < 4u; ++r) {
            h_val[r * kMaxUnique + (r + 3u)] = 9.5f;
            h_id[r * kMaxUnique + (r + 3u)] = expected_toks[r];
            h_val[r * kMaxUnique + (r + 4u)] = 9.5f;
            h_id[r * kMaxUnique + (r + 4u)] = expected_toks[r] + 1;
        }
        const uint32_t uc = 12u;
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
        fa.active_rows = 4u;
        fa.active_mask = 0xFu;
        fa.output_ring_cap = kRingCap;
        fa.output_ring_slots = kRingSlots;
        fa.stop_token_count = 1u;
        fa.stop_tokens[0] = 151645;
        for (uint32_t r = 0u; r < 4u; ++r) {
            fa.row_slot_index[r] = r;
            fa.row_ring_slot[r] = r;
            fa.row_ring_pos[r] = r * 2u + 1u;
            fa.row_remaining_tokens[r] = (r == 3u) ? 1u : 10u;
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
            sig_host[3] = 4u;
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
                std::array<int32_t, 4u> sampled_h{};
                std::vector<int32_t> ring_h(kRingSlots * kRingCap, 0);
                (void)hipMemcpy(sampled_h.data(), d_sampled, sizeof(sampled_h), hipMemcpyDeviceToHost);
                (void)hipMemcpy(ring_h.data(), d_ring, ring_h.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
                q4m::check(h_step_out->completed_rows == 4u && h_step_out->status_code == 0u, "step_out status ok");
                q4m::check(h_step_out->eos_mask == 0x2u, "slot 1 EOS detected in eos_mask");
                q4m::check(h_step_out->max_tok_mask == 0x8u, "slot 3 max_new_tokens detected in max_tok_mask");
                q4m::check(h_step_out->active_mask_after == 0x5u, "surviving slots 0 and 2 remain active (0b0101)");
                for (uint32_t r = 0u; r < 4u; ++r) {
                    q4m::check(sampled_h[r] == expected_toks[r] && h_step_out->sampled[r] == expected_toks[r],
                               "argmax tie-break matches expected token");
                }
                uint32_t guard_corrupt = 0u;
                for (uint32_t s = 0u; s < kRingSlots; ++s) {
                    for (uint32_t p = 0u; p < kRingCap; ++p) {
                        const int32_t v = ring_h[s * kRingCap + p];
                        const bool is_target = (p == s * 2u + 1u);
                        if (is_target) {
                            if (v != expected_toks[s]) ++guard_corrupt;
                        } else if (v != kGuard) {
                            ++guard_corrupt;
                        }
                    }
                }
                q4m::check(guard_corrupt == 0u, "zero cross-slot output ring contamination");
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
        ec.max_batch_rows = 32u;
        ec.max_scheduled_requests = 8u;
        ec.max_scheduled_output_rows = 8u;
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
        q4m::check((steps != 0u) == (enable_mcu_batch && exl3_ka == 4u && !half && !mixed),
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

void test_c5_fallback_and_default_off(shelf::gpu::GpuArena& arena, hipStream_t stream) {
    setenv("SHELF_MCU_BATCH_DECODE", "1", 1);
    q4m::run_batch_decode_parity_suite(
        arena, "Fallback c=5 > 4 with SHELF_MCU_BATCH_DECODE=1", 5u,
        shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    setenv("SHELF_MCU_BATCH_DECODE", "0", 1);
    q4m::run_batch_decode_parity_suite(
        arena, "Default OFF SHELF_MCU_BATCH_DECODE=0 c=4 invariance", 4u,
        shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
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

    auto arena_res = q4m::create_test_arena(0, 11ull << 30);
    if (q4m::context.check(arena_res.ok(), "multireq arena create")) {
        auto arena = arena_res.release();
        run_multireq_parity_and_eos_lifecycle(
            arena, "GPU-MCU MultiReq c=4+reuse ROTG4-k4v4 (4bpw)", 4u,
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
        test_c5_fallback_and_default_off(arena, stream);
        q4m::check(arena.shutdown().ok(), "multireq arena shutdown");
    }

    q4m::check(hipStreamDestroy(stream) == hipSuccess, "hipStreamDestroy");
    return q4m::context.finish("test_gpu_mcu_multireq_gpu");
}
