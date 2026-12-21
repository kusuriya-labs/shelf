#include "support/test_harness.h"

#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_symbols.h>
#include <shelf/models/qwen4/model/mcu_worker_images.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;
namespace smp = shelf::runtime::gpu_mcu::sampling;

__global__ __launch_bounds__(256) void test_screened_topk_gumbel_m16_kernel(
    const float* row_logits,
    uint32_t vocab_size,
    const int32_t* block_ids,
    uint32_t num_blocks,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t sample_index,
    float presence_penalty,
    const uint32_t* presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    int32_t* out_tok) {
    const int32_t tok = smp::in_wgp_sample_screened_topk_gumbel_wgp(
        row_logits, vocab_size, block_ids, num_blocks,
        temperature, top_p, min_p, top_k, seed, sample_index,
        presence_penalty, presence_bitset, presence_bitset_words,
        spec_tokens, spec_count);
    if (threadIdx.x == 0u) *out_tok = tok;
}

__global__ __launch_bounds__(256) void test_partition_topk_m16_kernel(
    const float* row_logits,
    uint32_t beg,
    uint32_t end,
    uint32_t top_k,
    float presence_penalty,
    const uint32_t* presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    float* out_vals,
    int32_t* out_ids,
    uint32_t* out_invalid) {
    if (top_k <= 32u) {
        smp::in_wgp_partition_topk_impl<false>(
            row_logits, beg, end, top_k, presence_penalty,
            presence_bitset, presence_bitset_words,
            spec_tokens, spec_count, out_vals, out_ids, out_invalid);
    } else {
        smp::in_wgp_partition_topk_impl<true>(
            row_logits, beg, end, top_k, presence_penalty,
            presence_bitset, presence_bitset_words,
            spec_tokens, spec_count, out_vals, out_ids, out_invalid);
    }
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_bits_to_f32_host(uint16_t bits) {
    __half h{};
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

bool wait_fsm_done(volatile uint32_t* done_sig, uint32_t expect, uint32_t timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    while (true) {
        const uint32_t cur = __atomic_load_n(done_sig, __ATOMIC_ACQUIRE);
        if (cur >= expect) return true;
        const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        if (dt > static_cast<int64_t>(timeout_ms)) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

void run_screened_and_partition_spec_gt4_tests(shelf_test::TestContext& ctx) {
    constexpr uint32_t kV = 2048u;
    constexpr uint32_t kBlks = 16u;
    constexpr uint32_t kWords = (kV + 31u) >> 5u;
    constexpr uint32_t kSpecCount = 10u;

    std::vector<float> h_logits(kV, -4.0f);
    for (uint32_t i = 0u; i < kV; ++i) {
        h_logits[i] = -2.0f + 0.0005f * static_cast<float>(i % 257u);
    }
    const std::array<int32_t, kSpecCount> h_spec{
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109};
    h_logits[109] = 10.0f;
    h_logits[104] = 9.5f;
    h_logits[512] = 7.0f;
    h_logits[513] = 6.9f;
    std::array<int32_t, kBlks> h_blks{};
    for (uint32_t b = 0u; b < kBlks; ++b) h_blks[b] = static_cast<int32_t>(b);
    std::vector<uint32_t> h_bits(kWords, 0u);

    float* d_logits = nullptr;
    int32_t* d_blks = nullptr;
    uint32_t* d_bits = nullptr;
    int32_t* d_spec = nullptr;
    int32_t* d_out_tok = nullptr;
    float* d_part_vals = nullptr;
    int32_t* d_part_ids = nullptr;
    uint32_t* d_part_inv = nullptr;

    const bool alloc_ok =
        hipMalloc(&d_logits, kV * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_blks, kBlks * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_bits, kWords * sizeof(uint32_t)) == hipSuccess &&
        hipMalloc(&d_spec, kSpecCount * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_out_tok, sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_part_vals, 64u * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_part_ids, 64u * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&d_part_inv, sizeof(uint32_t)) == hipSuccess;
    ctx.check(alloc_ok, "spec_gt4: gpu allocations");
    if (alloc_ok) {
        const bool copy_ok =
            hipMemcpy(d_logits, h_logits.data(), kV * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(d_blks, h_blks.data(), kBlks * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(d_bits, h_bits.data(), kWords * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(d_spec, h_spec.data(), kSpecCount * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess;
        ctx.check(copy_ok, "spec_gt4: gpu uploads");

        bool screened_ok = true;
        for (uint32_t top_k : {1u, 16u, 48u}) {
            hipLaunchKernelGGL(
                test_screened_topk_gumbel_m16_kernel, dim3(1), dim3(256), 0, nullptr,
                d_logits, kV, d_blks, kBlks, 0.5f, 0.95f, 0.02f, top_k,
                2026ull, 13ull, 6.0f, d_bits, kWords, d_spec, kSpecCount, d_out_tok);
            int32_t gpu_tok = -1;
            const bool launch_ok =
                hipGetLastError() == hipSuccess &&
                hipDeviceSynchronize() == hipSuccess &&
                hipMemcpy(&gpu_tok, d_out_tok, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess;
            const int32_t cpu_tok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                h_logits.data(), kV, h_blks.data(), kBlks,
                0.5f, 0.95f, 0.02f, top_k, 2026ull, 13ull,
                6.0f, h_bits.data(), kWords, h_spec.data(), kSpecCount);
            if (!launch_ok || gpu_tok != cpu_tok || gpu_tok == 109 || gpu_tok == 104) {
                std::fprintf(stderr, "spec_gt4 screened mismatch: k=%u gpu=%d cpu=%d\n",
                             top_k, gpu_tok, cpu_tok);
                screened_ok = false;
            }
        }
        ctx.check(screened_ok,
                  "in_wgp_sample_screened_topk_gumbel_wgp applies presence penalty to spec_tokens[4..9]");

        bool part_ok = true;
        for (uint32_t top_k : {4u, 40u}) {
            hipLaunchKernelGGL(
                test_partition_topk_m16_kernel, dim3(1), dim3(256), 0, nullptr,
                d_logits, 0u, kV, top_k, 6.0f, d_bits, kWords, d_spec, kSpecCount,
                d_part_vals, d_part_ids, d_part_inv);
            std::vector<float> vals(top_k, 0.0f);
            std::vector<int32_t> ids(top_k, -1);
            uint32_t inv = 1u;
            const bool launch_ok =
                hipGetLastError() == hipSuccess &&
                hipDeviceSynchronize() == hipSuccess &&
                hipMemcpy(vals.data(), d_part_vals, top_k * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
                hipMemcpy(ids.data(), d_part_ids, top_k * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess &&
                hipMemcpy(&inv, d_part_inv, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess;
            if (!launch_ok || inv != 0u || ids[0] != 512 || std::fabs(vals[0] - 7.0f) > 1e-5f ||
                ids[1] != 513 || std::fabs(vals[1] - 6.9f) > 1e-5f) {
                std::fprintf(stderr, "spec_gt4 partition mismatch: k=%u inv=%u top0=(%d,%.3f) top1=(%d,%.3f)\n",
                             top_k, inv, ids[0], vals[0], ids[1], vals[1]);
                part_ok = false;
            }
        }
        ctx.check(part_ok,
                  "in_wgp_partition_topk_impl applies presence penalty to spec_tokens[4..9]");
    }
    if (d_logits) (void)hipFree(d_logits);
    if (d_blks) (void)hipFree(d_blks);
    if (d_bits) (void)hipFree(d_bits);
    if (d_spec) (void)hipFree(d_spec);
    if (d_out_tok) (void)hipFree(d_out_tok);
    if (d_part_vals) (void)hipFree(d_part_vals);
    if (d_part_ids) (void)hipFree(d_part_ids);
    if (d_part_inv) (void)hipFree(d_part_inv);
}

void run_fsm_m16_sampling_tests(shelf_test::TestContext& ctx) {
    const int dev = 0;
    auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, false);
    ctx.check(part_r.ok(), "fsm m16: create cu partition");
    if (!part_r.ok()) return;
    auto part = part_r.release();

    auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
        dev, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize, part.hsa_worker_cu_mask_view());
    ctx.check(q_r.ok(), "fsm m16: create aql queue");
    if (!q_r.ok()) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_r.release();

    const mcu::GpuMcuWorkerImage ops_img = mcu::gpu_mcu_mtp_batch_ops_image();
    const mcu::GpuMcuWorkerImage bd_img = shelf::qwen4::gpu_mcu_qwen4_batch_decode_image();
    ctx.check(ops_img.data != nullptr && ops_img.bytes > 0u &&
              bd_img.data != nullptr && bd_img.bytes > 0u,
              "fsm m16: worker images non-empty");
    if (ops_img.data == nullptr || ops_img.bytes == 0u ||
        bd_img.data == nullptr || bd_img.bytes == 0u) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }

    auto co_s1_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, ops_img.data, ops_img.bytes, mcu::kGpuMcuMtpSampleStage1Symbol);
    auto co_s2_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, ops_img.data, ops_img.bytes, mcu::kGpuMcuMtpSampleStage2Symbol);
    auto co_s3_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, ops_img.data, ops_img.bytes, mcu::kGpuMcuMtpSampleStage3Symbol);
    auto co_hs_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, bd_img.data, bd_img.bytes, mcu::kGpuMcuQwen4BatchHeadScreenFwdWmmaSymbol);
    ctx.check(co_s1_r.ok() && co_s2_r.ok() && co_s3_r.ok() && co_hs_r.ok(),
              "fsm m16: load kernel code objects");
    if (!co_s1_r.ok() || !co_s2_r.ok() || !co_s3_r.ok() || !co_hs_r.ok()) {
        if (co_s1_r.ok()) (void)co_s1_r.value().shutdown();
        if (co_s2_r.ok()) (void)co_s2_r.value().shutdown();
        if (co_s3_r.ok()) (void)co_s3_r.value().shutdown();
        if (co_hs_r.ok()) (void)co_hs_r.value().shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_s1 = co_s1_r.release();
    auto co_s2 = co_s2_r.release();
    auto co_s3 = co_s3_r.release();
    auto co_hs = co_hs_r.release();

    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;
    auto dalloc = [&](std::size_t bytes) -> void* {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        dev_allocs.push_back(p);
        return p;
    };
    auto halloc = [&](std::size_t bytes, void** dev_out) -> void* {
        void* h = nullptr;
        if (hipHostMalloc(&h, bytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
            return nullptr;
        }
        host_allocs.push_back(h);
        if (hipHostGetDevicePointer(dev_out, h, 0u) != hipSuccess) return nullptr;
        return h;
    };

    auto cleanup_all = [&](mcu::GpuMcuFsm* fsm_ptr) {
        if (fsm_ptr != nullptr && fsm_ptr->valid()) {
            (void)fsm_ptr->shutdown();
            (void)queue.drain_after_producer_stop(5000u);
        }
        for (void* h : host_allocs) (void)hipHostFree(h);
        for (void* d : dev_allocs) (void)hipFree(d);
        (void)co_hs.shutdown();
        (void)co_s3.shutdown();
        (void)co_s2.shutdown();
        (void)co_s1.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
    };

    constexpr uint32_t kRows = 16u;
    constexpr uint32_t kDrafts = 15u;
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kBitsetWords = (kVocab + 31u) >> 5u;
    constexpr uint32_t kRingLen = 64u;
    constexpr uint32_t kNodes = 12u;
    constexpr uint32_t kVars = 4u;
    constexpr uint32_t kPtrs = 4u;

    auto* d_mw_args = static_cast<mcu::McuMultiWgpSamplingArgs*>(dalloc(sizeof(mcu::McuMultiWgpSamplingArgs)));
    auto* d_mw_scratch = static_cast<mcu::McuMultiWgpSamplingScratch*>(dalloc(sizeof(mcu::McuMultiWgpSamplingScratch)));
    auto* d_acc_args = static_cast<mcu::McuMtpAcceptArgs*>(dalloc(sizeof(mcu::McuMtpAcceptArgs)));
    auto* d_step_args = static_cast<mcu::McuMtpDraftStepArgs*>(dalloc(sizeof(mcu::McuMtpDraftStepArgs)));
    auto* d_hs_args = static_cast<mcu::McuHeadScreenVerifyArgs*>(dalloc(sizeof(mcu::McuHeadScreenVerifyArgs)));
    auto* d_samp = static_cast<smp::InWgpSamplingState*>(dalloc(sizeof(smp::InWgpSamplingState)));
    auto* d_rows_val = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_vtok = static_cast<int32_t*>(dalloc(32u * sizeof(int32_t)));
    auto* d_rmv = static_cast<float*>(dalloc(64u * sizeof(float)));
    auto* d_rmi = static_cast<int32_t*>(dalloc(64u * sizeof(int32_t)));
    auto* d_uc = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_ring = static_cast<int32_t*>(dalloc(kRingLen * sizeof(int32_t)));
    auto* d_bitset = static_cast<uint32_t*>(dalloc(kBitsetWords * sizeof(uint32_t)));
    auto* d_cand = static_cast<float*>(dalloc(static_cast<std::size_t>(kRows) * kVocab * sizeof(float)));
    auto* d_dfa_tr = static_cast<uint32_t*>(dalloc(12u * 12u * sizeof(uint32_t)));
    auto* d_dfa_t2c = static_cast<uint16_t*>(dalloc(kVocab * sizeof(uint16_t)));
    auto* d_loop_step = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_branch_flag = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));

    constexpr uint32_t kHsVocab = 512u;
    constexpr uint32_t kHsHidden = 256u;
    constexpr uint32_t kHsGroups = kHsHidden >> 7u;
    constexpr uint32_t kHsNb = kHsVocab >> 7u;
    constexpr uint32_t kHsTraceOff = 7u;
    constexpr uint32_t kHsTotalLogitRows = 32u;
    const std::size_t kHsBmaxOff =
        (static_cast<std::size_t>(kRows) * kHsGroups * sizeof(float) + 255u) & ~std::size_t{255u};
    const std::size_t kHsScratchBytes =
        kHsBmaxOff + static_cast<std::size_t>(kRows) * kHsNb * sizeof(float) + 256u;
    auto* d_hs_codes = static_cast<uint4*>(dalloc(static_cast<std::size_t>(3u * kHsGroups) * kHsVocab * sizeof(uint4)));
    auto* d_hs_scales = static_cast<uint16_t*>(dalloc(static_cast<std::size_t>(kHsGroups) * kHsVocab * sizeof(uint16_t)));
    auto* d_hs_xcodes = static_cast<int8_t*>(dalloc(static_cast<std::size_t>(kRows) * kHsHidden * sizeof(int8_t)));
    auto* d_hs_xscales = static_cast<float*>(dalloc(static_cast<std::size_t>(kRows) * kHsGroups * sizeof(float)));
    auto* d_hs_scratch = static_cast<uint8_t*>(dalloc(kHsScratchBytes));
    auto* d_hs_full_logits = static_cast<float*>(dalloc(static_cast<std::size_t>(kHsTotalLogitRows) * kHsVocab * sizeof(float)));
    auto* d_hs_trace_off = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));

    void* vram_ka = dalloc(16u * 512u);
    auto* out_dummy = static_cast<uint32_t*>(dalloc(64u));
    auto* ts_dummy = static_cast<uint64_t*>(dalloc(64u));
    auto* cc = static_cast<uint64_t*>(dalloc(4u * sizeof(uint64_t)));
    auto* comps = static_cast<mcu::GpuMcuDeviceCompletion*>(dalloc(8u * sizeof(mcu::GpuMcuDeviceCompletion)));
    auto* d_plan = static_cast<mcu::McuPlanNode*>(dalloc(kNodes * sizeof(mcu::McuPlanNode)));
    auto* d_vars = static_cast<mcu::McuKernelVariantDesc*>(dalloc(kVars * sizeof(mcu::McuKernelVariantDesc)));
    auto* d_ret = static_cast<mcu::GpuMcuRetainedPacket*>(dalloc(kVars * sizeof(mcu::GpuMcuRetainedPacket)));
    auto* d_srcs = static_cast<mcu::McuKernargSourceDesc*>(dalloc(kNodes * sizeof(mcu::McuKernargSourceDesc)));
    auto* d_bind = static_cast<mcu::McuRuntimeNodeBinding*>(dalloc(kNodes * sizeof(mcu::McuRuntimeNodeBinding)));
    auto* d_ptrs = static_cast<mcu::McuPtrArg*>(dalloc(kPtrs * sizeof(mcu::McuPtrArg)));
    auto* d_ctx = static_cast<mcu::GpuMcuFsmRunContext*>(dalloc(sizeof(mcu::GpuMcuFsmRunContext)));

    void* d_aout_v = nullptr;
    auto* h_aout = static_cast<mcu::McuMtpAcceptOutput*>(halloc(sizeof(mcu::McuMtpAcceptOutput), &d_aout_v));
    auto* d_aout = static_cast<mcu::McuMtpAcceptOutput*>(d_aout_v);
    void* sig_d_v = nullptr;
    auto* sig_h = static_cast<uint32_t*>(halloc(8u * sizeof(uint32_t), &sig_d_v));
    auto* sig_d = static_cast<uint32_t*>(sig_d_v);

    if (!d_mw_args || !d_mw_scratch || !d_acc_args || !d_step_args || !d_hs_args || !d_samp ||
        !d_rows_val || !d_vtok || !d_rmv || !d_rmi || !d_uc || !d_ring || !d_bitset || !d_cand ||
        !d_dfa_tr || !d_dfa_t2c || !d_loop_step || !d_branch_flag || !d_hs_codes || !d_hs_scales ||
        !d_hs_xcodes || !d_hs_xscales || !d_hs_scratch || !d_hs_full_logits || !d_hs_trace_off ||
        !vram_ka || !out_dummy || !ts_dummy || !cc || !comps || !d_plan || !d_vars || !d_ret ||
        !d_srcs || !d_bind || !d_ptrs || !d_ctx || !h_aout || !sig_h) {
        ctx.check(false, "fsm m16: allocations");
        cleanup_all(nullptr);
        return;
    }

    (void)hipMemset(vram_ka, 0, 16u * 512u);
    (void)hipMemset(cc, 0, 4u * sizeof(uint64_t));
    (void)hipMemset(comps, 0, 8u * sizeof(mcu::GpuMcuDeviceCompletion));
    (void)hipMemset(d_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext));
    std::memset(sig_h, 0, 8u * sizeof(uint32_t));

    std::array<mcu::McuPtrArg, kPtrs> h_ptrs{};
    h_ptrs[0].ptr = reinterpret_cast<uint64_t>(d_mw_args);
    h_ptrs[1].ptr = reinterpret_cast<uint64_t>(d_acc_args);
    h_ptrs[2].ptr = reinterpret_cast<uint64_t>(d_step_args);
    h_ptrs[3].ptr = reinterpret_cast<uint64_t>(d_hs_args);

    std::array<mcu::McuPlanNode, kNodes> h_plan{};
    std::array<mcu::McuKernargSourceDesc, kNodes> h_srcs{};

    h_plan[0].variant_id = 0u;
    h_plan[0].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                      mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
    h_plan[0].next = 1u;
    h_srcs[0] = {reinterpret_cast<uint64_t>(d_ptrs + 0), sizeof(mcu::McuPtrArg),
                 mcu::kMcuKernargSourcePrepared};

    h_plan[1].flags = mcu::kMcuNodeWaitChain;
    h_plan[1].next = 2u;

    h_plan[2].variant_id = 1u;
    h_plan[2].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                      mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
    h_plan[2].next = 3u;
    h_srcs[2] = {reinterpret_cast<uint64_t>(d_ptrs + 0), sizeof(mcu::McuPtrArg),
                 mcu::kMcuKernargSourcePrepared};

    h_plan[3].flags = mcu::kMcuNodeWaitChain;
    h_plan[3].next = 4u;

    h_plan[4].variant_id = 2u;
    h_plan[4].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                      mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
    h_plan[4].next = 5u;
    h_srcs[4] = {reinterpret_cast<uint64_t>(d_ptrs + 0), sizeof(mcu::McuPtrArg),
                 mcu::kMcuKernargSourcePrepared};

    h_plan[5].flags = mcu::kMcuNodeWaitChain;
    h_plan[5].next = 6u;

    h_plan[6].flags = mcu::kMcuNodeInWgpMtpAccept;
    h_plan[6].next = 7u;
    h_srcs[6] = {reinterpret_cast<uint64_t>(d_ptrs + 1), sizeof(mcu::McuPtrArg),
                 mcu::kMcuKernargSourcePrepared};

    h_plan[7].flags = mcu::kMcuNodeInWgpMtpDraftStep;
    h_plan[7].next = 8u;
    h_srcs[7] = {reinterpret_cast<uint64_t>(d_ptrs + 2), sizeof(mcu::McuPtrArg),
                 mcu::kMcuKernargSourcePrepared};

    h_plan[8].variant_id = 3u;
    h_plan[8].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                      mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
    h_plan[8].next = 9u;
    h_srcs[8] = {reinterpret_cast<uint64_t>(d_ptrs + 3), sizeof(mcu::McuPtrArg),
                 mcu::kMcuKernargSourcePrepared};

    h_plan[9].flags = mcu::kMcuNodeWaitChain;
    h_plan[9].next = 10u;

    h_plan[10].flags = mcu::kMcuNodeEnd;

    const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
    std::array<mcu::McuKernelVariantDesc, kVars> h_vars{
        mcu::make_kernel_variant(0u, co_s1.metadata(), 0u, 256u, kRows * mcu::kMcuMultiWgpParts, wp),
        mcu::make_kernel_variant(1u, co_s2.metadata(), 0u, 256u, kRows * mcu::kMcuMultiWgpParts, wp),
        mcu::make_kernel_variant(2u, co_s3.metadata(), 0u, 256u, kRows * mcu::kMcuMultiWgpParts, wp),
        mcu::make_kernel_variant(3u, co_hs.metadata(), 0u, 256u, kHsNb, wp),
    };
    std::array<mcu::GpuMcuRetainedPacket, kVars> h_ret{
        h_vars[0].packet, h_vars[1].packet, h_vars[2].packet, h_vars[3].packet};

    ctx.check(hipMemcpy(d_ptrs, h_ptrs.data(), sizeof(h_ptrs), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_plan, h_plan.data(), sizeof(h_plan), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_vars, h_vars.data(), sizeof(h_vars), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_ret, h_ret.data(), sizeof(h_ret), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_srcs, h_srcs.data(), sizeof(h_srcs), hipMemcpyHostToDevice) == hipSuccess,
              "fsm m16: upload plan");

    auto fsm_r = mcu::GpuMcuFsm::create_aql(dev, part.hsa_control_cu_mask_view());
    ctx.check(fsm_r.ok(), "fsm m16: create fsm");
    if (!fsm_r.ok()) {
        cleanup_all(nullptr);
        return;
    }
    auto fsm = fsm_r.release();
    mcu::GpuMcuFsmConfig cfg{};
    cfg.queue = queue.device_queue_view();
    cfg.plan = d_plan;
    cfg.node_count = kNodes;
    cfg.plan_id = 0x534D3136u;
    cfg.variants = d_vars;
    cfg.variant_count = kVars;
    cfg.retained = d_ret;
    cfg.retained_count = kVars;
    cfg.runtime_node_bindings = d_bind;
    cfg.runtime_node_binding_count = kNodes;
    cfg.kernarg_sources = d_srcs;
    cfg.kernarg_source_count = kNodes;
    cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_ka);
    cfg.kernarg_slot_stride = 512u;
    cfg.kernarg_slot_count = 16u;
    cfg.completions = comps;
    cfg.completion_count = 8u;
    cfg.output_base = reinterpret_cast<uint64_t>(out_dummy);
    cfg.timestamps_base = reinterpret_cast<uint64_t>(ts_dummy);
    cfg.template_source = 1u;
    cfg.lds_budget_bytes = mcu::kGpuMcuDefaultFsmDynamicLdsBytes;
    cfg.barrier = 1u;
    cfg.prepared_enabled = 1u;
    cfg.idle_sleep = 1u;
    cfg.chain_enabled = 1u;
    cfg.chain_counter = cc;
    cfg.chain_max_rows = 16u;
    cfg.active_rows = 1u;
    cfg.queue_ahead_depth = 16u;
    cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
    cfg.doorbell_batch = 4u;
    cfg.start_signal = sig_d + 0;
    cfg.done_signal = sig_d + 1;
    cfg.result_code = sig_d + 2;
    cfg.external_active_rows = sig_d + 3;
    cfg.external_pc_range = sig_d + 4;
    cfg.device_run_ctx = d_ctx;
    cfg.external_signal_agent_scope = 0u;

    const bool launched = fsm.configure(cfg).ok() && fsm.start().ok();
    ctx.check(launched, "fsm m16: configure and start fsm");
    if (!launched) {
        cleanup_all(&fsm);
        return;
    }

    uint32_t seq = 0u;
    auto run_bindings = [&](const std::array<mcu::McuRuntimeNodeBinding, kNodes>& h_bind) -> bool {
        if (hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
        ++seq;
        __atomic_store_n(sig_h + 0, seq, __ATOMIC_RELEASE);
        return wait_fsm_done(sig_h + 1, seq, 5000u) && sig_h[2] == 0u;
    };

    auto make_base_bindings = [&]() {
        std::array<mcu::McuRuntimeNodeBinding, kNodes> b{};
        for (uint32_t i = 0u; i < kNodes; ++i) {
            b[i].enabled = 0u;
            b[i].variant_override = 0xFFFFFFFFu;
            b[i].workgroup_count_x = 1u;
            b[i].workgroup_count_y = 1u;
            b[i].workgroup_count_z = 1u;
        }
        b[10].enabled = 1u;
        return b;
    };

    auto run_multi_wgp_mode_case = [&](uint32_t mode, const char* label) {
        const uint32_t parts = (mode == 1u) ? mcu::kMcuMultiWgpTopKParts : mcu::kMcuMultiWgpParts;
        std::vector<int32_t> h_ring(kRingLen, -1);
        std::vector<uint32_t> h_bits(kBitsetWords, 0u);
        std::vector<float> h_logits(static_cast<std::size_t>(kRows) * kVocab, -6.0f);

        smp::InWgpSamplingState h_samp{};
        h_samp.layout.lds_budget_bytes = smp::kInWgpSamplingLdsBudgetBytes;
        h_samp.layout.history_ring_len = kRingLen;
        h_samp.layout.penalty_table_entries = smp::kInWgpDefaultPenaltyTableEntries;
        h_samp.layout.scratch_bytes = smp::kInWgpDefaultScratchBytes;
        h_samp.presence.presence_penalty = 2.0f;
        h_samp.presence.frequency_penalty = 0.0f;
        h_samp.presence.repetition_penalty = 1.0f;
        h_samp.presence.penalty_last_n = 0u;
        h_samp.host_fallback_enabled = 1u;
        h_samp.in_wgp_execution_allowed = 1u;
        h_samp.vocab_size = kVocab;
        h_samp.history_ring_len = kRingLen;
        h_samp.presence_bitset_words = kBitsetWords;
        h_samp.max_rows = kRows;
        h_samp.max_unique = kVocab / 128u;
        h_samp.generation_limit = 1000ull;
        if (mode == 0u) {
            h_samp.stochastic.temperature = 0.0f;
        } else if (mode == 1u) {
            h_samp.stochastic.temperature = 0.7f;
            h_samp.stochastic.top_p = 0.95f;
            h_samp.stochastic.top_k = 16u;
            h_samp.stochastic.min_p = 0.02f;
            h_samp.stochastic.seed = 9001ull;
            h_samp.stochastic.sample_index = 100ull;
        } else {
            h_samp.stochastic.temperature = 0.8f;
            h_samp.stochastic.top_p = 0.95f;
            h_samp.stochastic.top_k = 0u;
            h_samp.stochastic.min_p = 0.01f;
            h_samp.stochastic.seed = 4242ull;
            h_samp.stochastic.sample_index = 200ull;
        }

        std::array<int32_t, kRows> ref_toks{};
        std::array<int32_t, kRows + 1u> h_vtok{};
        h_vtok[0] = 42;
        for (uint32_t r = 0u; r < kRows; ++r) {
            float* row_ptr = h_logits.data() + static_cast<std::size_t>(r) * kVocab;
            for (uint32_t t = 0u; t < kVocab; ++t) {
                row_ptr[t] = -5.0f + 0.0002f * static_cast<float>((t + r * 37u) % 251u);
            }
            if (r > 0u) {
                row_ptr[static_cast<uint32_t>(ref_toks[r - 1u])] = 10.0f;
                if (r >= 2u) {
                    row_ptr[static_cast<uint32_t>(ref_toks[r - 2u])] = 9.8f;
                }
            }
            const uint32_t base_c = 200u + r * 64u;
            for (uint32_t c = 0u; c < 12u; ++c) {
                row_ptr[base_c + c] = 9.0f - 0.15f * static_cast<float>(c);
            }

            smp::InWgpSamplingState cpu_st = h_samp;
            cpu_st.history_ring = h_ring.data();
            cpu_st.presence_bitset = h_bits.data();
            if (mode != 0u) {
                cpu_st.stochastic.sample_index = h_samp.stochastic.sample_index + r;
            }
            const auto ref = smp::in_wgp_sample_candidates_cpu(
                cpu_st, 0u, (r > 0u) ? (h_vtok.data() + 1u) : nullptr, r, row_ptr, nullptr, kVocab);
            if (ref.fallback_to_host != 0u || ref.token_id < 0 ||
                static_cast<uint32_t>(ref.token_id) >= kVocab) {
                std::fprintf(stderr, "%s cpu ref failed at row=%u fb=%u reason=%u tok=%d\n",
                             label, r, ref.fallback_to_host, ref.fallback_reason, ref.token_id);
                ctx.check(false, label);
                return;
            }
            ref_toks[r] = ref.token_id;
            if (r < kDrafts) {
                h_vtok[r + 1u] = ref.token_id;
            }
        }

        smp::InWgpSamplingState dev_samp = h_samp;
        dev_samp.history_ring = d_ring;
        dev_samp.presence_bitset = d_bitset;
        dev_samp.cand_logits = d_cand;

        mcu::McuMultiWgpSamplingArgs mw{};
        mw.sampling_state = d_samp;
        mw.verify_tokens = d_vtok;
        mw.rows_ptr = d_rows_val;
        mw.scratch = d_mw_scratch;
        mw.enabled = 1u;
        mw.mode = mode;
        mw.parts = parts;
        mw.max_rows = kRows;

        mcu::McuMtpAcceptArgs acc{};
        acc.refine_max_val = d_rmv;
        acc.refine_max_id = d_rmi;
        acc.unique_count = d_uc;
        acc.verify_tokens = d_vtok;
        acc.output = d_aout;
        acc.drafts = kDrafts;
        acc.max_unique = kVocab / 128u;
        acc.remaining_tokens = 32u;
        acc.stop_after_token = -1;
        acc.sampling_state = d_samp;
        acc.multi_wgp_sampling = d_mw_args;

        const uint32_t uc_val = kVocab / 128u;
        const uint32_t rows_val = kRows;
        *h_aout = mcu::McuMtpAcceptOutput{};
        (void)hipMemset(d_mw_scratch, 0, sizeof(mcu::McuMultiWgpSamplingScratch));
        (void)hipMemcpy(d_ring, h_ring.data(), kRingLen * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_bitset, h_bits.data(), kBitsetWords * sizeof(uint32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_cand, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_vtok, h_vtok.data(), h_vtok.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_uc, &uc_val, sizeof(uc_val), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_rows_val, &rows_val, sizeof(rows_val), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_samp, &dev_samp, sizeof(dev_samp), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_mw_args, &mw, sizeof(mw), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_acc_args, &acc, sizeof(acc), hipMemcpyHostToDevice);

        auto h_bind = make_base_bindings();
        h_bind[0].enabled = 1u;
        h_bind[0].variant_id = 0u;
        h_bind[0].workgroup_count_x = kRows * parts;
        h_bind[1].enabled = 1u;
        if (mode == 2u) {
            h_bind[2].enabled = 1u;
            h_bind[2].variant_id = 1u;
            h_bind[2].workgroup_count_x = kRows * parts;
            h_bind[3].enabled = 1u;
            h_bind[4].enabled = 1u;
            h_bind[4].variant_id = 2u;
            h_bind[4].workgroup_count_x = kRows * parts;
            h_bind[5].enabled = 1u;
        }
        h_bind[6].enabled = 1u;

        const bool done = run_bindings(h_bind);
        bool mw_all_rows_active = false;
        if constexpr (mcu::kMcuMultiWgpMaxRows >= kRows) {
            mcu::McuMultiWgpSamplingScratch h_sc{};
            if (done && hipMemcpy(&h_sc, d_mw_scratch, sizeof(h_sc), hipMemcpyDeviceToHost) == hipSuccess) {
                mw_all_rows_active = true;
                for (uint32_t r = 0u; r < kRows; ++r) {
                    uint32_t fin_sum = 0u;
                    for (uint32_t p = 0u; p < parts; ++p) {
                        fin_sum += h_sc.part_finite[r][p];
                    }
                    if (fin_sum != kVocab) {
                        mw_all_rows_active = false;
                        break;
                    }
                    if (mode == 2u && h_sc.row_cand_id[r][0] < 0) {
                        mw_all_rows_active = false;
                        break;
                    }
                }
            }
        }
        bool all_match = done && mw_all_rows_active &&
                         h_aout->fallback_to_host == 0u &&
                         h_aout->accepted_drafts == kDrafts &&
                         h_aout->emitted_count == kRows;
        for (uint32_t r = 0u; r < kRows && all_match; ++r) {
            if (h_aout->sampled[r] != ref_toks[r] || h_aout->emitted[r] != ref_toks[r]) {
                std::fprintf(stderr, "%s mismatch at row=%u gpu=%d cpu=%d\n",
                             label, r, h_aout->sampled[r], ref_toks[r]);
                all_match = false;
            }
        }
        if (!all_match) {
            std::fprintf(stderr, "%s summary: done=%d mw16=%d fb=%u acc=%u emit=%u\n",
                         label, done ? 1 : 0, mw_all_rows_active ? 1 : 0,
                         h_aout->fallback_to_host, h_aout->accepted_drafts, h_aout->emitted_count);
        }
        ctx.check(all_match, label);
    };

    run_multi_wgp_mode_case(0u, "multi_wgp mode=0 M=16 greedy + spec presence[0..14] matches CPU");
    run_multi_wgp_mode_case(1u, "multi_wgp mode=1 M=16 top_k + spec presence[0..14] matches CPU");
    run_multi_wgp_mode_case(2u, "multi_wgp mode=2 M=16 full_vocab + spec presence[0..14] matches CPU");

    {
        constexpr uint32_t kStates = 12u;
        constexpr uint32_t kClasses = 12u;
        std::vector<uint32_t> h_tr(kStates * kClasses, smp::kInWgpDfaInvalidState);
        for (uint32_t st = 0u; st < 10u; ++st) {
            h_tr[st * kClasses + (st + 1u)] = st + 1u;
        }
        std::vector<uint16_t> h_t2c(kVocab, 0u);
        for (uint32_t st = 0u; st < 10u; ++st) {
            h_t2c[10u + st] = static_cast<uint16_t>(st + 1u);
        }

        smp::InWgpSamplingState h_samp{};
        h_samp.layout.lds_budget_bytes = smp::kInWgpSamplingLdsBudgetBytes;
        h_samp.layout.history_ring_len = kRingLen;
        h_samp.layout.penalty_table_entries = smp::kInWgpDefaultPenaltyTableEntries;
        h_samp.layout.scratch_bytes = smp::kInWgpDefaultScratchBytes;
        h_samp.dfa.enabled = 1u;
        h_samp.dfa.num_states = kStates;
        h_samp.dfa.num_token_classes = kClasses;
        h_samp.dfa.vocab_size = kVocab;
        h_samp.dfa.start_state = 0u;
        h_samp.dfa.transitions = d_dfa_tr;
        h_samp.dfa.token_to_class = d_dfa_t2c;
        h_samp.dfa_current_state = 0u;
        h_samp.vocab_size = kVocab;
        h_samp.max_rows = kRows;
        h_samp.max_unique = 16u;

        std::array<int32_t, 16u> h_vtok{};
        h_vtok[0] = 0;
        for (uint32_t s = 0u; s < 8u; ++s) {
            h_vtok[1u + s] = static_cast<int32_t>(10u + s);
        }
        h_vtok[9] = -1;

        std::array<float, 32u> h_rmv{};
        std::array<int32_t, 32u> h_rmi{};
        for (uint32_t i = 0u; i < 16u; ++i) {
            h_rmv[i] = -10.0f;
            h_rmi[i] = static_cast<int32_t>(100u + i);
            h_rmv[16u + i] = -11.0f;
            h_rmi[16u + i] = static_cast<int32_t>(200u + i);
        }
        h_rmv[0] = 20.0f;
        h_rmi[0] = 16;
        h_rmv[1] = 15.0f;
        h_rmi[1] = 18;
        h_rmv[2] = 12.0f;
        h_rmi[2] = 17;

        const uint32_t uc_val = 16u;
        const uint32_t eff_step_val = 8u;
        const uint32_t zero_u32 = 0u;

        mcu::McuMtpDraftStepArgs step{};
        step.refine_max_val = d_rmv;
        step.refine_max_id = d_rmi;
        step.unique_count = d_uc;
        step.verify_tokens_dev = d_vtok;
        step.loop_step_ptr = d_loop_step;
        step.branch_flag_ptr = d_branch_flag;
        step.step_idx = 1u;
        step.max_drafts = 12u;
        step.max_unique = 16u;
        step.sampling_state = d_samp;

        (void)hipMemcpy(d_dfa_tr, h_tr.data(), h_tr.size() * sizeof(uint32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_dfa_t2c, h_t2c.data(), h_t2c.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_samp, &h_samp, sizeof(h_samp), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_vtok, h_vtok.data(), h_vtok.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_rmv, h_rmv.data(), h_rmv.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_rmi, h_rmi.data(), h_rmi.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_uc, &uc_val, sizeof(uc_val), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_loop_step, &eff_step_val, sizeof(eff_step_val), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_branch_flag, &zero_u32, sizeof(zero_u32), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_step_args, &step, sizeof(step), hipMemcpyHostToDevice);

        auto h_bind = make_base_bindings();
        h_bind[7].enabled = 1u;
        const bool done = run_bindings(h_bind);
        int32_t chosen_tok = -1;
        (void)hipMemcpy(&chosen_tok, d_vtok + 9, sizeof(int32_t), hipMemcpyDeviceToHost);
        if (!done || chosen_tok != 18) {
            std::fprintf(stderr, "dfa eff_step=8 mismatch: done=%d chosen=%d expected=18\n",
                         done ? 1 : 0, chosen_tok);
        }
        ctx.check(done && chosen_tok == 18,
                  "mcu_in_wgp_mtp_draft_step advances DFA beyond 6 steps (eff_step=8 -> token 18)");
    }

    {
        std::vector<uint4> h_codes(static_cast<std::size_t>(3u * kHsGroups) * kHsVocab, make_uint4(0u, 0u, 0u, 0u));
        std::vector<uint16_t> h_scales(static_cast<std::size_t>(kHsGroups) * kHsVocab, 0u);
        std::vector<int8_t> h_xcodes(static_cast<std::size_t>(kRows) * kHsHidden, 0);
        std::vector<float> h_xscales(static_cast<std::size_t>(kRows) * kHsGroups, 0.0f);
        std::vector<float> h_gbias(static_cast<std::size_t>(kRows) * kHsGroups, 0.0f);
        std::vector<uint8_t> h_w3(static_cast<std::size_t>(kHsGroups) * kHsVocab * 128u, 0u);

        auto set_lane = [](uint4& v, uint32_t q, uint32_t val) {
            if (q == 0u) v.x |= val;
            else if (q == 1u) v.y |= val;
            else if (q == 2u) v.z |= val;
            else v.w |= val;
        };

        for (uint32_t g = 0u; g < kHsGroups; ++g) {
            for (uint32_t j = 0u; j < kHsVocab; ++j) {
                const float sw = 0.05f + 0.01f * static_cast<float>((j + g * 7u) % 13u);
                h_scales[static_cast<std::size_t>(g) * kHsVocab + j] = f32_to_f16_bits(sw);
                uint4 cw0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 cw1 = make_uint4(0u, 0u, 0u, 0u);
                uint4 hi4 = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t k = 0u; k < 128u; ++k) {
                    const uint32_t w = (g * 3u + j * 5u + k * 7u) & 7u;
                    h_w3[(static_cast<std::size_t>(g) * kHsVocab + j) * 128u + k] = static_cast<uint8_t>(w);
                    const uint32_t half = k >> 6u;
                    const uint32_t q = (k & 63u) >> 4u;
                    const uint32_t t = k & 15u;
                    const uint32_t p = t >> 1u;
                    const uint32_t shift16 = (t & 1u) ? 16u : 0u;
                    const uint32_t lo_bits = (w & 3u) << (shift16 + 2u * p);
                    if (half == 0u) set_lane(cw0, q, lo_bits);
                    else set_lane(cw1, q, lo_bits);
                    if ((w & 4u) != 0u) {
                        const uint32_t hi_bit = 1u << (shift16 + ((q & 1u) ? 8u : 0u) + p);
                        set_lane(hi4, half * 2u + (q >> 1u), hi_bit);
                    }
                }
                h_codes[static_cast<std::size_t>(3u * g + 0u) * kHsVocab + j] = cw0;
                h_codes[static_cast<std::size_t>(3u * g + 1u) * kHsVocab + j] = cw1;
                h_codes[static_cast<std::size_t>(3u * g + 2u) * kHsVocab + j] = hi4;
            }
        }
        for (uint32_t r = 0u; r < kRows; ++r) {
            for (uint32_t g = 0u; g < kHsGroups; ++g) {
                h_xscales[static_cast<std::size_t>(r) * kHsGroups + g] =
                    0.02f + 0.005f * static_cast<float>(r + g);
                int32_t xsum = 0;
                for (uint32_t k = 0u; k < 128u; ++k) {
                    const int8_t xv = static_cast<int8_t>(
                        static_cast<int32_t>((r * 13u + g * 17u + k * 3u) % 21u) - 10);
                    h_xcodes[static_cast<std::size_t>(r) * kHsHidden + g * 128u + k] = xv;
                    xsum += static_cast<int32_t>(xv);
                }
                h_gbias[static_cast<std::size_t>(r) * kHsGroups + g] = 3.5f * static_cast<float>(xsum);
            }
        }

        std::vector<float> h_init_logits(static_cast<std::size_t>(kHsTotalLogitRows) * kHsVocab, -999.0f);
        const uint32_t trace_off_val = kHsTraceOff;
        (void)hipMemset(d_hs_scratch, 0, kHsScratchBytes);
        (void)hipMemcpy(d_hs_codes, h_codes.data(), h_codes.size() * sizeof(uint4), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_hs_scales, h_scales.data(), h_scales.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_hs_xcodes, h_xcodes.data(), h_xcodes.size() * sizeof(int8_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_hs_xscales, h_xscales.data(), h_xscales.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_hs_scratch, h_gbias.data(), h_gbias.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_hs_full_logits, h_init_logits.data(),
                        h_init_logits.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_hs_trace_off, &trace_off_val, sizeof(trace_off_val), hipMemcpyHostToDevice);

        mcu::McuHeadScreenVerifyArgs hs{};
        hs.x_codes = d_hs_xcodes;
        hs.x_scales = d_hs_xscales;
        hs.screen_codes = d_hs_codes;
        hs.screen_scales = d_hs_scales;
        hs.scratch = d_hs_scratch;
        hs.full_logits = d_hs_full_logits;
        hs.trace_offset = d_hs_trace_off;
        hs.rows = kRows;
        hs.hidden_size = kHsHidden;
        hs.code_stride = kHsHidden;
        hs.scale_stride = kHsGroups;
        hs.vocab = kHsVocab;
        hs.hot = 1u;
        hs.full_logits_use_screen = 1u;
        (void)hipMemcpy(d_hs_args, &hs, sizeof(hs), hipMemcpyHostToDevice);

        auto h_bind = make_base_bindings();
        h_bind[8].enabled = 1u;
        h_bind[8].variant_id = 3u;
        h_bind[8].workgroup_count_x = kHsNb;
        h_bind[9].enabled = 1u;
        const bool done = run_bindings(h_bind);

        std::vector<float> h_out_logits(static_cast<std::size_t>(kHsTotalLogitRows) * kHsVocab, 0.0f);
        std::vector<float> h_bmax(static_cast<std::size_t>(kRows) * kHsNb, 0.0f);
        (void)hipMemcpy(h_out_logits.data(), d_hs_full_logits,
                        h_out_logits.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(h_bmax.data(), d_hs_scratch + kHsBmaxOff,
                        h_bmax.size() * sizeof(float), hipMemcpyDeviceToHost);

        bool logits_ok = done;
        bool canary_ok = done;
        float max_err = 0.0f;
        for (uint32_t r = 0u; r < kHsTotalLogitRows; ++r) {
            if (r < kHsTraceOff || r >= kHsTraceOff + kRows) {
                for (uint32_t j = 0u; j < kHsVocab; ++j) {
                    if (h_out_logits[static_cast<std::size_t>(r) * kHsVocab + j] != -999.0f) {
                        canary_ok = false;
                    }
                }
            }
        }
        for (uint32_t r = 0u; r < kRows; ++r) {
            for (uint32_t b = 0u; b < kHsNb; ++b) {
                float ref_bmax = -INFINITY;
                for (uint32_t jj = 0u; jj < 128u; ++jj) {
                    const uint32_t j = b * 128u + jj;
                    float ref = 0.0f;
                    for (uint32_t g = 0u; g < kHsGroups; ++g) {
                        int32_t acc = 0;
                        for (uint32_t k = 0u; k < 128u; ++k) {
                            const int32_t xv = static_cast<int32_t>(
                                h_xcodes[static_cast<std::size_t>(r) * kHsHidden + g * 128u + k]);
                            const int32_t wv = static_cast<int32_t>(
                                h_w3[(static_cast<std::size_t>(g) * kHsVocab + j) * 128u + k]);
                            acc += xv * wv;
                        }
                        const float sw = f16_bits_to_f32_host(
                            h_scales[static_cast<std::size_t>(g) * kHsVocab + j]);
                        const float gs = h_xscales[static_cast<std::size_t>(r) * kHsGroups + g];
                        const float gb = h_gbias[static_cast<std::size_t>(r) * kHsGroups + g];
                        ref += (sw * gs) * (static_cast<float>(acc) - gb);
                    }
                    ref_bmax = std::max(ref_bmax, ref);
                    const float got =
                        h_out_logits[static_cast<std::size_t>(kHsTraceOff + r) * kHsVocab + j];
                    const float err = std::fabs(got - ref);
                    if (err > max_err) max_err = err;
                    if (!std::isfinite(got) || err > 1e-4f) {
                        logits_ok = false;
                    }
                }
                const float got_bmax = h_bmax[static_cast<std::size_t>(r) * kHsNb + b];
                if (std::fabs(got_bmax - ref_bmax) > 1e-4f) {
                    logits_ok = false;
                }
            }
        }
        if (!logits_ok || !canary_ok) {
            std::fprintf(stderr, "batch_head_screen_fwd_wmma full_logits: done=%d logits_ok=%d canary_ok=%d max_err=%.6g\n",
                         done ? 1 : 0, logits_ok ? 1 : 0, canary_ok ? 1 : 0, max_err);
        }
        ctx.check(logits_ok && canary_ok,
                  "shelf_gpu_mcu_qwen4_35b_batch_head_screen_fwd_wmma writes 16 rows full_logits at trace_offset");
    }

    cleanup_all(&fsm);
}

}

int main() {
    shelf_test::TestContext ctx;
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("FAIL: hipSetDevice\n");
        return 1;
    }

    ctx.check(mcu::kMcuMultiWgpMaxRows == 16u, "ABI: kMcuMultiWgpMaxRows == 16");
    run_screened_and_partition_spec_gt4_tests(ctx);
    run_fsm_m16_sampling_tests(ctx);

    return ctx.finish("test_qwen4_35b_mcu_mtp_sampling_m16_gpu");
}
