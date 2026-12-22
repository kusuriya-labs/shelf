#include <shelf/models/qwen4/model/mcu_batch_mtp.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_mtp_abi.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/shadow_ngram.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>
#include <shelf/kernels/optimized/linear/head_screen.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;
namespace q4 = ::shelf::qwen4;

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

void test_shared_wgp_occupancy(int dev) {
    const mcu::GpuMcuWorkerImage img = q4::gpu_mcu_qwen4_batch_mtp_image();
    check(img.data != nullptr && img.bytes > 0u, "batch_mtp image non-empty");

    auto fsm_res = mcu::gpu_mcu_query_fsm_kernel_resource(mcu::kGpuMcuDefaultFsmDynamicLdsBytes);
    check(fsm_res.ok(), "query fsm kernel resource ok");
    if (!fsm_res.ok()) return;

    const std::initializer_list<const char*> coop_syms{
        mcu::kGpuMcuBatchMtpDraftFp8Symbol,
        mcu::kGpuMcuBatchMtpVerifyRotG4Symbol,
        mcu::kGpuMcuBatchMtpVerifyBf16Symbol,
        mcu::kGpuMcuBatchMtpVerifyFp8Symbol,
    };
    const bool fits128 = mcu::gpu_mcu_coop_image_fits(
        dev, img, coop_syms, mcu::kBatchMtpGridSharedWgp, &fsm_res.value());
    const bool fits124 = mcu::gpu_mcu_coop_image_fits(
        dev, img, coop_syms, mcu::kBatchMtpGridExclusive, nullptr);
    check(fits128, "unified batch_mtp coop image fits 128-CTA shared-WGP with FSM resident");
    check(fits124, "unified batch_mtp coop image fits 124-CTA isolated-WGP");
    std::printf("occupancy: shared_wgp_128=%d exclusive_124=%d\n",
                fits128 ? 1 : 0, fits124 ? 1 : 0);
}

void test_gdn_flush_and_accept_via_fsm(int dev) {
    const mcu::GpuMcuWorkerImage img = q4::gpu_mcu_qwen4_batch_mtp_image();
    auto fsm_res = mcu::gpu_mcu_query_fsm_kernel_resource(mcu::kGpuMcuDefaultFsmDynamicLdsBytes);
    const bool shared_wgp = fsm_res.ok() && mcu::gpu_mcu_coop_image_fits(
        dev, img,
        {mcu::kGpuMcuBatchMtpDraftFp8Symbol,
         mcu::kGpuMcuBatchMtpVerifyRotG4Symbol,
         mcu::kGpuMcuBatchMtpVerifyBf16Symbol,
         mcu::kGpuMcuBatchMtpVerifyFp8Symbol},
        mcu::kBatchMtpGridSharedWgp, &fsm_res.value());

    auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, shared_wgp);
    check(part_r.ok(), "cu partition create");
    if (!part_r.ok()) return;
    auto part = part_r.release();

    auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
        dev, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize,
        part.hsa_worker_cu_mask_view());
    check(q_r.ok(), "aql queue create");
    if (!q_r.ok()) return;
    auto queue = q_r.release();

    auto co_flush_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuBatchMtpGdnFlushSymbol);
    check(co_flush_r.ok(), "load batch MTP image");
    if (!co_flush_r.ok()) return;
    auto co_flush = co_flush_r.release();
    check(!co_flush.resolve_symbol(queue, nullptr).ok(), "reject null kernel name");
    check(!co_flush.resolve_symbol(queue, "").ok(), "reject empty kernel name");
    auto missing = co_flush.resolve_symbol(queue, "missing_batch_mtp_kernel");
    check(!missing.ok() && missing.status().message().find("missing_batch_mtp_kernel") !=
          std::string::npos, "report missing kernel name");
    auto accept = co_flush.resolve_symbol(queue, mcu::kGpuMcuBatchMtpAcceptStepSymbol);
    check(accept.ok(), "resolve accept from flush executable");
    if (!accept.ok()) return;
    check(accept.value().kernel_object != co_flush.metadata().kernel_object,
          "independent kernel metadata");

    constexpr uint32_t kSlots = 4u;
    constexpr uint32_t kLayers = 2u;
    constexpr uint32_t kVHeads = 32u;
    constexpr uint32_t kKDim = 128u;
    constexpr uint32_t kVDim = 128u;
    constexpr uint32_t kBankRows = 3u * kSlots;
    constexpr uint64_t kLayerStateStride = static_cast<uint64_t>(kVHeads) * kKDim * kVDim;
    constexpr uint64_t kSlotStateStride = static_cast<uint64_t>(kLayers) * kLayerStateStride;
    constexpr uint64_t kStateTotal = static_cast<uint64_t>(kSlots) * kSlotStateStride;
    constexpr uint64_t kDeltaLayerStride = 2ull * kBankRows * kVHeads * kVDim;
    constexpr uint64_t kALayerStride = 2ull * kBankRows * kVHeads;

    std::vector<float> h_state(kStateTotal);
    std::vector<float> h_ref(kStateTotal);
    std::vector<float> h_delta(kLayers * kDeltaLayerStride, 0.0f);
    std::vector<float> h_k(kLayers * kDeltaLayerStride, 0.0f);
    std::vector<float> h_a(kLayers * kALayerStride, 0.0f);

    uint32_t rng = 0x12345678u;
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(static_cast<int32_t>(rng >> 8u) - 8388608) / 8388608.0f) * 0.5f;
    };
    for (size_t i = 0u; i < kStateTotal; ++i) {
        h_state[i] = next_f();
        h_ref[i] = h_state[i];
    }

    const uint32_t bank = 1u;
    const uint32_t committed[kSlots] = {3u, 1u, 2u, 3u};
    const uint32_t row_begin[kSlots] = {0u, 3u, 6u, 9u};
    const uint32_t slot_ids[kSlots] = {0u, 1u, 2u, 3u};

    for (uint32_t l = 0u; l < kLayers; ++l) {
        for (uint32_t s = 0u; s < kSlots; ++s) {
            for (uint32_t pm = 0u; pm < committed[s]; ++pm) {
                const uint64_t r = static_cast<uint64_t>(bank * kBankRows + row_begin[s] + pm);
                for (uint32_t vh = 0u; vh < kVHeads; ++vh) {
                    const float a_val = 0.85f + 0.1f * next_f();
                    h_a[l * kALayerStride + r * kVHeads + vh] = a_val;
                    for (uint32_t d = 0u; d < kVDim; ++d) {
                        h_delta[l * kDeltaLayerStride + r * (kVHeads * kVDim) + vh * kVDim + d] = next_f();
                        h_k[l * kDeltaLayerStride + r * (kVHeads * kVDim) + vh * kVDim + d] = next_f();
                    }
                    for (uint32_t kk = 0u; kk < kKDim; ++kk) {
                        const float kv = h_k[l * kDeltaLayerStride + r * (kVHeads * kVDim) + vh * kVDim + kk];
                        float* sp = &h_ref[slot_ids[s] * kSlotStateStride + l * kLayerStateStride +
                                           vh * kKDim * kVDim + kk * kVDim];
                        const float* dp = &h_delta[l * kDeltaLayerStride + r * (kVHeads * kVDim) + vh * kVDim];
                        for (uint32_t vv = 0u; vv < kVDim; ++vv) {
                            sp[vv] = std::fma(sp[vv], a_val, kv * dp[vv]);
                        }
                    }
                }
            }
        }
    }

    float* d_state = nullptr;
    float* d_delta = nullptr;
    float* d_k = nullptr;
    float* d_a = nullptr;
    mcu::McuBatchMtpGdnAnchorState* d_anchor = nullptr;
    mcu::McuBatchMtpGdnFlushArgs* d_flush = nullptr;
    mcu::McuBatchMtpAcceptArgs* d_accept = nullptr;
    mcu::McuBatchMtpAcceptOutput* h_aout = nullptr;
    mcu::McuBatchMtpAcceptOutput* d_aout = nullptr;
    mcu::McuBatchMtpRollbackArgs* d_rb = nullptr;
    mcu::McuBatchMtpDraftArgs* d_d0 = nullptr;
    mcu::McuBatchMtpCopyHiddenArgs* d_ch = nullptr;
    float* d_rmv = nullptr;
    int32_t* d_rmi = nullptr;
    uint32_t* d_uc = nullptr;
    uint32_t* d_err = nullptr;
    int32_t* d_vtok = nullptr;
    uint32_t* d_vpos = nullptr;
    int32_t* d_d0tok = nullptr;
    uint32_t* d_d0pos = nullptr;
    uint8_t* d_d0sl = nullptr;
    uint8_t* d_d0ho = nullptr;
    uint32_t* d_curpos = nullptr;
    uint32_t* d_cont = nullptr;

    check(hipMalloc(&d_state, kStateTotal * sizeof(float)) == hipSuccess, "malloc state");
    check(hipMalloc(&d_delta, h_delta.size() * sizeof(float)) == hipSuccess, "malloc delta");
    check(hipMalloc(&d_k, h_k.size() * sizeof(float)) == hipSuccess, "malloc k");
    check(hipMalloc(&d_a, h_a.size() * sizeof(float)) == hipSuccess, "malloc a");
    check(hipMalloc(&d_anchor, sizeof(mcu::McuBatchMtpGdnAnchorState)) == hipSuccess, "malloc anchor");
    check(hipMalloc(&d_flush, sizeof(mcu::McuBatchMtpGdnFlushArgs)) == hipSuccess, "malloc flush");
    check(hipMalloc(&d_accept, sizeof(mcu::McuBatchMtpAcceptArgs)) == hipSuccess, "malloc accept");
    check(hipHostMalloc(&h_aout, sizeof(mcu::McuBatchMtpAcceptOutput),
                        hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess, "hostmalloc aout");
    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_aout), h_aout, 0u) == hipSuccess, "devptr aout");
    check(hipMalloc(&d_rb, sizeof(mcu::McuBatchMtpRollbackArgs)) == hipSuccess, "malloc rb");
    check(hipMalloc(&d_d0, sizeof(mcu::McuBatchMtpDraftArgs)) == hipSuccess, "malloc d0");
    check(hipMalloc(&d_ch, sizeof(mcu::McuBatchMtpCopyHiddenArgs)) == hipSuccess, "malloc ch");
    check(hipMalloc(&d_rmv, 16u * 4u * sizeof(float)) == hipSuccess, "malloc rmv");
    check(hipMalloc(&d_rmi, 16u * 4u * sizeof(int32_t)) == hipSuccess, "malloc rmi");
    check(hipMalloc(&d_uc, sizeof(uint32_t)) == hipSuccess, "malloc uc");
    check(hipMalloc(&d_err, sizeof(uint32_t)) == hipSuccess, "malloc err");
    check(hipMalloc(&d_vtok, 16u * sizeof(int32_t)) == hipSuccess, "malloc vtok");
    check(hipMalloc(&d_vpos, 16u * sizeof(uint32_t)) == hipSuccess, "malloc vpos");
    check(hipMalloc(&d_d0tok, 16u * sizeof(int32_t)) == hipSuccess, "malloc d0tok");
    check(hipMalloc(&d_d0pos, 16u * sizeof(uint32_t)) == hipSuccess, "malloc d0pos");
    check(hipMalloc(&d_d0sl, 16u) == hipSuccess, "malloc d0sl");
    check(hipMalloc(&d_d0ho, 16u) == hipSuccess, "malloc d0ho");
    check(hipMalloc(&d_curpos, 4u * sizeof(uint32_t)) == hipSuccess, "malloc curpos");
    check(hipMalloc(&d_cont, sizeof(uint32_t)) == hipSuccess, "malloc cont");

    check(hipMemcpy(d_state, h_state.data(), kStateTotal * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy state");
    check(hipMemcpy(d_delta, h_delta.data(), h_delta.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy delta");
    check(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy k");
    check(hipMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy a");

    mcu::McuBatchMtpGdnAnchorState h_anchor{};
    h_anchor.cur_bank = bank;
    h_anchor.prev_slot_count = kSlots;
    check(hipMemcpy(d_anchor, &h_anchor, sizeof(h_anchor), hipMemcpyHostToDevice) == hipSuccess, "copy anchor");

    mcu::McuBatchMtpGdnFlushArgs h_flush{};
    h_flush.recurrent_base = d_state;
    h_flush.compact_delta = d_delta;
    h_flush.compact_k = d_k;
    h_flush.compact_a = d_a;
    h_flush.anchor = d_anchor;
    h_flush.recurrent_slot_stride = kSlotStateStride;
    h_flush.recurrent_layer_stride = kLayerStateStride;
    h_flush.compact_delta_layer_stride = kDeltaLayerStride;
    h_flush.compact_k_layer_stride = kDeltaLayerStride;
    h_flush.compact_a_layer_stride = kALayerStride;
    h_flush.max_sequences = kSlots;
    h_flush.num_gdn_states = kLayers;
    h_flush.num_v_heads = kVHeads;
    h_flush.bank = bank;
    h_flush.bank_row_stride = kBankRows;
    h_flush.count = kSlots;
    for (uint32_t s = 0u; s < kSlots; ++s) {
        h_flush.slots[s] = slot_ids[s];
        h_flush.row_begin[s] = row_begin[s];
        h_flush.committed[s] = committed[s];
    }
    check(hipMemcpy(d_flush, &h_flush, sizeof(h_flush), hipMemcpyHostToDevice) == hipSuccess, "copy flush");

    std::array<int32_t, 12> h_vtok{
        10, 20, 30,
        40, 50, 60,
        70, 80, 90,
        100, 110, 120
    };
    std::array<float, 12 * 4> h_rmv{};
    std::array<int32_t, 12 * 4> h_rmi{};
    const int32_t sampled_toks[12] = {
        20, 30, 31,
        999, 51, 61,
        80, 2, 91,
        110, 120, 121
    };
    for (uint32_t r = 0u; r < 12u; ++r) {
        for (uint32_t b = 0u; b < 4u; ++b) {
            h_rmv[r * 4u + b] = (b == 2u) ? 5.0f : 1.0f;
            h_rmi[r * 4u + b] = (b == 2u) ? sampled_toks[r] : static_cast<int32_t>(b);
        }
    }
    const uint32_t h_uc = 4u;
    const uint32_t h_err = 0u;
    const uint32_t h_curpos[4] = {10u, 20u, 30u, 40u};
    check(hipMemcpy(d_vtok, h_vtok.data(), sizeof(h_vtok), hipMemcpyHostToDevice) == hipSuccess, "copy vtok");
    check(hipMemcpy(d_rmv, h_rmv.data(), sizeof(h_rmv), hipMemcpyHostToDevice) == hipSuccess, "copy rmv");
    check(hipMemcpy(d_rmi, h_rmi.data(), sizeof(h_rmi), hipMemcpyHostToDevice) == hipSuccess, "copy rmi");
    check(hipMemcpy(d_uc, &h_uc, sizeof(h_uc), hipMemcpyHostToDevice) == hipSuccess, "copy uc");
    check(hipMemcpy(d_err, &h_err, sizeof(h_err), hipMemcpyHostToDevice) == hipSuccess, "copy err");
    check(hipMemcpy(d_curpos, h_curpos, sizeof(h_curpos), hipMemcpyHostToDevice) == hipSuccess, "copy curpos");
    check(hipMemset(d_rb, 0, sizeof(mcu::McuBatchMtpRollbackArgs)) == hipSuccess, "zero rb");
    check(hipMemset(d_d0, 0, sizeof(mcu::McuBatchMtpDraftArgs)) == hipSuccess, "zero d0");
    check(hipMemset(d_ch, 0, sizeof(mcu::McuBatchMtpCopyHiddenArgs)) == hipSuccess, "zero ch");

    *h_aout = mcu::McuBatchMtpAcceptOutput{};
    mcu::McuBatchMtpAcceptArgs h_acc{};
    h_acc.refine_max_val = d_rmv;
    h_acc.refine_max_id = d_rmi;
    h_acc.unique_count = d_uc;
    h_acc.error_word = d_err;
    h_acc.verify_tokens = d_vtok;
    h_acc.verify_positions = d_vpos;
    h_acc.draft0_tokens = d_d0tok;
    h_acc.draft0_positions = d_d0pos;
    h_acc.draft0_row_slot = d_d0sl;
    h_acc.draft0_row_hidden_off = d_d0ho;
    h_acc.draft0_args = d_d0;
    h_acc.anchor = d_anchor;
    h_acc.rollback_args = d_rb;
    h_acc.copy_hidden_args = d_ch;
    h_acc.output = d_aout;
    h_acc.loop_continue_flag = d_cont;
    h_acc.cur_target_pos = d_curpos;
    h_acc.active_slots = kSlots;
    h_acc.drafts = 2u;
    h_acc.verify_stride = 3u;
    h_acc.max_unique = 4u;
    h_acc.max_rounds = 4u;
    h_acc.stop_token_count = 1u;
    h_acc.stop_tokens[0] = 2;
    for (uint32_t s = 0u; s < kSlots; ++s) {
        h_acc.slot_seq_id[s] = slot_ids[s];
        h_acc.slot_max_target_pos[s] = 1000u;
        h_acc.slot_max_draft_pos[s] = 1000u;
        h_acc.slot_remaining_tokens[s] = 32u;
        h_acc.slot_ignore_eos[s] = 0u;
    }
    check(hipMemcpy(d_accept, &h_acc, sizeof(h_acc), hipMemcpyHostToDevice) == hipSuccess, "copy accept");

    constexpr uint32_t kNodes = 4u;
    constexpr uint32_t kVars = 2u;
    void* vram_ka = nullptr;
    uint32_t* out_dummy = nullptr;
    uint64_t* ts_dummy = nullptr;
    uint64_t* cc = nullptr;
    mcu::GpuMcuDeviceCompletion* comps = nullptr;
    mcu::McuPlanNode* d_plan = nullptr;
    mcu::McuKernelVariantDesc* d_vars = nullptr;
    mcu::GpuMcuRetainedPacket* d_ret = nullptr;
    mcu::McuKernargSourceDesc* d_srcs = nullptr;
    mcu::McuRuntimeNodeBinding* d_bind = nullptr;
    mcu::McuPtrArg* d_ptrs = nullptr;
    mcu::GpuMcuFsmRunContext* d_ctx = nullptr;
    uint32_t* sig_h = nullptr;
    uint32_t* sig_d = nullptr;

    check(hipMalloc(&vram_ka, 16u * 512u) == hipSuccess, "malloc ka");
    check(hipMalloc(&out_dummy, 16u * sizeof(uint32_t)) == hipSuccess, "malloc out");
    check(hipMalloc(&ts_dummy, 64u * sizeof(uint64_t)) == hipSuccess, "malloc ts");
    check(hipMalloc(&cc, 2u * sizeof(uint64_t)) == hipSuccess, "malloc cc");
    check(hipMalloc(&comps, 4u * sizeof(mcu::GpuMcuDeviceCompletion)) == hipSuccess, "malloc comps");
    check(hipMalloc(&d_plan, kNodes * sizeof(mcu::McuPlanNode)) == hipSuccess, "malloc plan");
    check(hipMalloc(&d_vars, kVars * sizeof(mcu::McuKernelVariantDesc)) == hipSuccess, "malloc vars");
    check(hipMalloc(&d_ret, kVars * sizeof(mcu::GpuMcuRetainedPacket)) == hipSuccess, "malloc ret");
    check(hipMalloc(&d_srcs, kNodes * sizeof(mcu::McuKernargSourceDesc)) == hipSuccess, "malloc srcs");
    check(hipMalloc(&d_bind, kNodes * sizeof(mcu::McuRuntimeNodeBinding)) == hipSuccess, "malloc bind");
    check(hipMalloc(&d_ptrs, 2u * sizeof(mcu::McuPtrArg)) == hipSuccess, "malloc ptrs");
    check(hipMalloc(&d_ctx, sizeof(mcu::GpuMcuFsmRunContext)) == hipSuccess, "malloc ctx");
    check(hipHostMalloc(&sig_h, 8u * sizeof(uint32_t),
                        hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess, "hostmalloc sig");
    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&sig_d), sig_h, 0u) == hipSuccess, "devptr sig");

    check(hipMemset(vram_ka, 0, 16u * 512u) == hipSuccess, "zero ka");
    check(hipMemset(cc, 0, 2u * sizeof(uint64_t)) == hipSuccess, "zero cc");
    check(hipMemset(comps, 0, 4u * sizeof(mcu::GpuMcuDeviceCompletion)) == hipSuccess, "zero comps");
    check(hipMemset(d_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext)) == hipSuccess, "zero ctx");
    std::memset(sig_h, 0, 8u * sizeof(uint32_t));

    std::array<mcu::McuPtrArg, 2> h_ptrs{};
    h_ptrs[0].ptr = reinterpret_cast<uint64_t>(d_flush);
    h_ptrs[1].ptr = reinterpret_cast<uint64_t>(d_accept);

    std::array<mcu::McuPlanNode, kNodes> h_plan{};
    std::array<mcu::McuKernargSourceDesc, kNodes> h_srcs{};
    std::array<mcu::McuRuntimeNodeBinding, kNodes> h_bind{};
    const uint32_t kHwBar = mcu::kMcuNodeDispatch;
    const uint32_t kHwBarSig =
        mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
        mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;

    h_plan[0].variant_id = 0u;
    h_plan[0].flags = kHwBar;
    h_plan[0].next = 1u;
    h_srcs[0] = {reinterpret_cast<uint64_t>(d_ptrs + 0), sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
    h_bind[0] = {1u, 0u, 0u, 128u, kSlots, kLayers, 0xFFFFFFFFu};

    h_plan[1].variant_id = 1u;
    h_plan[1].flags = kHwBarSig;
    h_plan[1].next = 2u;
    h_srcs[1] = {reinterpret_cast<uint64_t>(d_ptrs + 1), sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
    h_bind[1] = {1u, 1u, 0u, 1u, 1u, 1u, 0xFFFFFFFFu};

    h_plan[2].flags = mcu::kMcuNodeWaitChain;
    h_plan[2].next = 3u;
    h_bind[2].enabled = 1u;

    h_plan[3].flags = mcu::kMcuNodeEnd;
    h_bind[3].enabled = 1u;

    const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
    std::array<mcu::McuKernelVariantDesc, kVars> h_vars{
        mcu::make_kernel_variant(0u, co_flush.metadata(), 0u, 256u, 128u, wp,
                                 mcu::AqlHiddenArgsPolicy::IfFits, kSlots, kLayers),
        mcu::make_kernel_variant(1u, accept.value(), 0u, 256u, 1u, wp),
    };
    std::array<mcu::GpuMcuRetainedPacket, kVars> h_ret{h_vars[0].packet, h_vars[1].packet};

    check(hipMemcpy(d_ptrs, h_ptrs.data(), sizeof(h_ptrs), hipMemcpyHostToDevice) == hipSuccess, "cp ptrs");
    check(hipMemcpy(d_plan, h_plan.data(), sizeof(h_plan), hipMemcpyHostToDevice) == hipSuccess, "cp plan");
    check(hipMemcpy(d_vars, h_vars.data(), sizeof(h_vars), hipMemcpyHostToDevice) == hipSuccess, "cp vars");
    check(hipMemcpy(d_ret, h_ret.data(), sizeof(h_ret), hipMemcpyHostToDevice) == hipSuccess, "cp ret");
    check(hipMemcpy(d_srcs, h_srcs.data(), sizeof(h_srcs), hipMemcpyHostToDevice) == hipSuccess, "cp srcs");
    check(hipMemcpy(d_bind, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice) == hipSuccess, "cp bind");

    auto fsm_r = mcu::GpuMcuFsm::create_aql(dev, part.hsa_control_cu_mask_view());
    check(fsm_r.ok(), "fsm create");
    if (fsm_r.ok()) {
        auto fsm = fsm_r.release();
        mcu::GpuMcuFsmConfig cfg{};
        cfg.queue = queue.device_queue_view();
        cfg.plan = d_plan;
        cfg.node_count = kNodes;
        cfg.plan_id = 0x54455354u;
        cfg.variants = d_vars;
        cfg.variant_count = kVars;
        cfg.runtime_node_bindings = d_bind;
        cfg.runtime_node_binding_count = kNodes;
        cfg.kernarg_sources = d_srcs;
        cfg.kernarg_source_count = kNodes;
        cfg.retained = d_ret;
        cfg.retained_count = kVars;
        cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_ka);
        cfg.kernarg_slot_stride = 512u;
        cfg.kernarg_slot_count = 16u;
        cfg.completions = comps;
        cfg.completion_count = 4u;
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

        const auto configured = fsm.configure(cfg);
        check(configured.ok(), "fsm configure");
        if (!configured.ok()) return;
        const auto started = fsm.start();
        check(started.ok(), "fsm start");
        if (!started.ok()) return;

        sig_h[3] = 12u;
        sig_h[4] = 0u;
        sig_h[5] = kNodes;
        std::atomic_ref<uint32_t>(sig_h[0]).store(1u, std::memory_order_release);
        const auto t0 = std::chrono::steady_clock::now();
        bool done = false;
        while (!done) {
            if (std::atomic_ref<uint32_t>(sig_h[1]).load(std::memory_order_acquire) == 1u) {
                done = true;
                break;
            }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) break;
        }
        check(done, "fsm completed");
        check(sig_h[2] == 0u, "fsm rc == 0");
        if (!done || sig_h[2] != 0u) {
            if (fsm.shutdown(&queue).ok()) check(queue.drain_after_producer_stop(5000u).ok(), "drain after error");
            return;
        }

        std::vector<float> h_out(kStateTotal);
        check(hipMemcpy(h_out.data(), d_state, kStateTotal * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h state");
        check(std::memcmp(h_out.data(), h_ref.data(), kStateTotal * sizeof(float)) == 0,
              "gdn flush fp32 bit-exact match");

        uint32_t h_cont = 1u;
        mcu::McuBatchMtpRollbackArgs h_rb_out{};
        check(hipMemcpy(&h_cont, d_cont, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h cont");
        check(hipMemcpy(&h_rb_out, d_rb, sizeof(h_rb_out), hipMemcpyDeviceToHost) == hipSuccess, "d2h rb");

        check(h_aout->rounds_executed == 1u, "accept rounds_executed == 1");
        check(h_aout->error_code == 0u, "accept error_code == 0");
        check(h_cont == 0u, "burst stopped immediately on slot 2 EOS");
        check(h_aout->slot_emitted_count[0] == 3u, "slot 0 emitted 3 (full accept)");
        check(h_aout->slot_emitted_count[1] == 1u, "slot 1 emitted 1 (mismatch)");
        check(h_aout->slot_emitted_count[2] == 2u && h_aout->slot_finished[2] == 1u, "slot 2 emitted 2 and hit EOS");
        check(h_aout->slot_emitted_count[3] == 3u, "slot 3 emitted 3 (full accept)");
        check(h_rb_out.count == 2u, "rollback count == 2 (slots 1 and 2)");
        check(h_rb_out.slots[0] == 1u && h_rb_out.gdn_conv_rows[0] == 3u && h_rb_out.qsa_rows[0] == 4u,
              "slot 1 rollback row exact");
        check(h_rb_out.slots[1] == 2u && h_rb_out.gdn_conv_rows[1] == 7u && h_rb_out.qsa_rows[1] == 8u,
              "slot 2 rollback row exact");

        auto rerun = [&](uint32_t error, uint32_t epoch) {
            *h_aout = mcu::McuBatchMtpAcceptOutput{};
            h_acc.stop_token_count = 0u;
            h_acc.slot_remaining_tokens[0] = 5u;
            h_acc.gdn_flush_args = d_flush;
            if (hipMemcpy(d_err, &error, sizeof(error), hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(d_curpos, h_curpos, sizeof(h_curpos), hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(d_accept, &h_acc, sizeof(h_acc), hipMemcpyHostToDevice) != hipSuccess) return false;
            sig_h[3] = 12u;
            sig_h[5] = kNodes;
            std::atomic_ref<uint32_t>(sig_h[0]).store(epoch, std::memory_order_release);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (std::atomic_ref<uint32_t>(sig_h[1]).load(std::memory_order_acquire) != epoch) {
                if (std::chrono::steady_clock::now() > deadline) return false;
            }
            return sig_h[2] == 0u &&
                   hipMemcpy(&h_cont, d_cont, sizeof(h_cont), hipMemcpyDeviceToHost) == hipSuccess &&
                   hipMemcpy(&h_flush, d_flush, sizeof(h_flush), hipMemcpyDeviceToHost) == hipSuccess;
        };
        if (!rerun(0u, 2u)) {
            check(false, "next epoch with two tokens remaining");
            if (fsm.shutdown(&queue).ok()) check(queue.drain_after_producer_stop(5000u).ok(), "drain after rerun failure");
            return;
        }
        check(h_cont == 0u && h_aout->slot_emitted_count[0] == 3u &&
              h_aout->slot_finished[0] == 0u, "stop at emitted + drafts == remaining");
        check(h_flush.count == kSlots && h_flush.bank == bank &&
              h_flush.committed[0] == 3u && h_flush.committed[1] == 1u &&
              h_flush.committed[2] == 2u, "flush committed rows only");
        check(rerun(7u, 3u), "next epoch with injected verifier error");
        check(h_cont == 0u && h_aout->error_code == 7u && h_flush.count == 0u &&
              h_aout->slot_emitted_count[0] == 0u, "invalid rows never committed");
        check(fsm.shutdown(&queue).ok(), "fsm shutdown");
        if (fsm.valid()) return;
    }

    const auto drained = queue.drain_after_producer_stop(5000u);
    check(drained.ok(), "worker barrier completion");
    if (!drained.ok()) return;
    const auto stopped = queue.shutdown();
    check(stopped.ok(), "worker shutdown");
    if (!stopped.ok()) return;
    (void)hipFree(vram_ka);
    (void)hipFree(out_dummy);
    (void)hipFree(ts_dummy);
    (void)hipFree(cc);
    (void)hipFree(comps);
    (void)hipFree(d_plan);
    (void)hipFree(d_vars);
    (void)hipFree(d_ret);
    (void)hipFree(d_srcs);
    (void)hipFree(d_bind);
    (void)hipFree(d_ptrs);
    (void)hipFree(d_ctx);
    (void)hipHostFree(sig_h);
    (void)hipFree(d_state);
    (void)hipFree(d_delta);
    (void)hipFree(d_k);
    (void)hipFree(d_a);
    (void)hipFree(d_anchor);
    (void)hipFree(d_flush);
    (void)hipFree(d_accept);
    (void)hipHostFree(h_aout);
    (void)hipFree(d_rb);
    (void)hipFree(d_d0);
    (void)hipFree(d_ch);
    (void)hipFree(d_rmv);
    (void)hipFree(d_rmi);
    (void)hipFree(d_uc);
    (void)hipFree(d_err);
    (void)hipFree(d_vtok);
    (void)hipFree(d_vpos);
    (void)hipFree(d_d0tok);
    (void)hipFree(d_d0pos);
    (void)hipFree(d_d0sl);
    (void)hipFree(d_d0ho);
    (void)hipFree(d_curpos);
    (void)hipFree(d_cont);
    check(co_flush.shutdown().ok() && co_flush.shutdown().ok(), "shared executable shutdown");
    (void)part.shutdown();
}

void test_batch_mtp_draft_fp8_exl3_multilane_parity(int dev) {
    namespace krn = ::shelf::kernel;
    namespace rt_ns = ::shelf::runtime;
    namespace qnt = ::shelf::quantization;

    const mcu::GpuMcuWorkerImage img = q4::gpu_mcu_qwen4_batch_mtp_image();
    auto fsm_res = mcu::gpu_mcu_query_fsm_kernel_resource(mcu::kGpuMcuDefaultFsmDynamicLdsBytes);
    const bool shared_wgp = fsm_res.ok() && mcu::gpu_mcu_coop_image_fits(
        dev, img, {mcu::kGpuMcuBatchMtpDraftFp8Symbol},
        mcu::kBatchMtpGridSharedWgp, &fsm_res.value());
    const uint32_t grid = shared_wgp ? mcu::kBatchMtpGridSharedWgp : mcu::kBatchMtpGridExclusive;

    auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, shared_wgp);
    check(part_r.ok(), "draft parity: cu partition create");
    if (!part_r.ok()) return;
    auto part = part_r.release();

    auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
        dev, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize,
        part.hsa_worker_cu_mask_view());
    check(q_r.ok(), "draft parity: aql queue create");
    if (!q_r.ok()) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_r.release();

    auto co_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuBatchMtpDraftFp8Symbol);
    check(co_r.ok(), "draft parity: load draft_fp8 code object");
    if (!co_r.ok()) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_draft = co_r.release();
    const auto& meta = co_draft.metadata();
    const std::size_t ka_bytes = std::max<std::size_t>(
        meta.kernarg_segment_size,
        static_cast<std::size_t>(mcu::kMcuChainRecOffset) + sizeof(mcu::McuChainRec));
    auto ka_r = queue.allocate_kernarg(ka_bytes, 1u);
    check(ka_r.ok(), "draft parity: allocate kernarg");
    if (!ka_r.ok()) {
        (void)co_draft.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto ka = ka_r.value();

    std::vector<void*> hip_allocs;
    auto dev_alloc = [&](std::size_t bytes) -> void* {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        hip_allocs.push_back(p);
        return p;
    };
    auto cleanup = [&]() {
        for (void* p : hip_allocs) (void)hipFree(p);
        (void)co_draft.shutdown();
        (void)queue.shutdown();
        (void)part.shutdown();
    };

    auto f2bf = [](float f) -> ::shelf::bf16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &f, 4u);
        uint32_t lsb = (u >> 16u) & 1u;
        u += 0x7FFFu + lsb;
        return ::shelf::bf16_t{static_cast<uint16_t>(u >> 16u)};
    };
    auto bf2f = [](::shelf::bf16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b.data) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &u, 4u);
        return f;
    };

    uint32_t rng = 0x5EED447Au;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    auto next_f = [&](float scale) -> float {
        const float u = static_cast<float>(static_cast<int32_t>(next_u32() >> 8u) - 8388608) / 8388608.0f;
        return u * scale;
    };

    constexpr uint32_t kH = krn::kQwen4_35bHidden;
    constexpr uint32_t kW = krn::kQwen4_35bWidth;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kI = krn::kQwen4_35bMoeInter;
    constexpr uint32_t kE = krn::kQwen4_35bExperts;
    constexpr uint32_t kVocab = 64u;
    constexpr uint32_t kSlots = 8u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPagesPerSlot = 2u;
    constexpr uint32_t kNumPages = kSlots * kPagesPerSlot;
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kHeadDim = 256u;

    auto make_bf16_weight = [&](uint32_t rows, uint32_t cols, float scale) -> rt_ns::WeightSlot {
        const std::size_t n = static_cast<std::size_t>(rows) * cols;
        std::vector<::shelf::bf16_t> h(n);
        for (std::size_t i = 0u; i < n; ++i) h[i] = f2bf(next_f(scale));
        void* d = dev_alloc(n * sizeof(::shelf::bf16_t));
        check(d != nullptr && hipMemcpy(d, h.data(), n * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "draft parity: upload bf16 weight");
        rt_ns::WeightSlot ws{};
        ws.format = qnt::WeightFormat::Bf16;
        ws.rows = rows;
        ws.cols = cols;
        ws.k_padded = cols;
        ws.experts = 1u;
        ws.payload.bf16.data = d;
        return ws;
    };

    auto make_exl3_weight = [&](uint32_t rows, uint32_t cols, uint32_t experts) -> rt_ns::WeightSlot {
        const std::size_t code_words = (static_cast<std::size_t>(rows) * cols) / 8u;
        std::vector<uint32_t> hc(code_words);
        for (std::size_t i = 0u; i < code_words; ++i) hc[i] = next_u32();
        std::vector<uint16_t> h_suh(cols), h_svh(rows);
        for (uint32_t i = 0u; i < cols; ++i) h_suh[i] = (next_u32() & 1u) ? 0x3C00u : 0xBC00u;
        for (uint32_t i = 0u; i < rows; ++i) h_svh[i] = (next_u32() & 1u) ? 0x3C00u : 0xBC00u;
        void* dc = dev_alloc(code_words * sizeof(uint32_t));
        void* dsu = dev_alloc(cols * sizeof(uint16_t));
        void* dsv = dev_alloc(rows * sizeof(uint16_t));
        check(dc != nullptr && dsu != nullptr && dsv != nullptr &&
              hipMemcpy(dc, hc.data(), code_words * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dsu, h_suh.data(), cols * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dsv, h_svh.data(), rows * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
              "draft parity: upload exl3 weight");
        rt_ns::WeightSlot ws{};
        ws.format = qnt::WeightFormat::Exl3Mul24;
        ws.rows = rows;
        ws.cols = cols;
        ws.k_padded = cols;
        ws.experts = experts;
        ws.payload.exl3.codes = dc;
        ws.payload.exl3.suh = dsu;
        ws.payload.exl3.svh = dsv;
        ws.payload.exl3.ka = 4u;
        ws.payload.exl3.half_rate = false;
        ws.payload.exl3.cpu_nmajor = true;
        ws.payload.exl3.codes_batch_stride_bytes = 0u;
        ws.payload.exl3.suh_batch_stride_bytes = 0u;
        ws.payload.exl3.svh_batch_stride_bytes = 0u;
        return ws;
    };

    auto make_param = [&](uint32_t elems, float scale) -> rt_ns::StaticParameterSlot {
        std::vector<::shelf::bf16_t> h(elems);
        for (uint32_t i = 0u; i < elems; ++i) h[i] = f2bf(next_f(scale));
        void* d = dev_alloc(elems * sizeof(::shelf::bf16_t));
        check(d != nullptr && hipMemcpy(d, h.data(), elems * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "draft parity: upload param");
        rt_ns::StaticParameterSlot ps{};
        ps.device_ptr = d;
        return ps;
    };

    std::array<rt_ns::WeightSlot, 23> h_weights{};
    h_weights[0] = make_bf16_weight(kVocab, kH, 0.5f);
    h_weights[1] = make_exl3_weight(kH, kH, 1u);        // fc_embed (splits=2)
    h_weights[2] = make_exl3_weight(kH, kH, 1u);        // fc_hidden (splits=2 for m<=16, splits=1 for m>16)
    h_weights[3] = make_exl3_weight(8192u, kH, 1u);     // q_proj (splits=1)
    h_weights[4] = make_exl3_weight(512u, kH, 1u);      // k_proj (splits=2)
    h_weights[5] = make_exl3_weight(512u, kH, 1u);      // v_proj (splits=2)
    h_weights[6] = make_exl3_weight(kH, 4096u, 1u);     // o_proj (splits=4)
    h_weights[7] = make_bf16_weight(kE, kH, 0.25f);     // router
    h_weights[8] = make_bf16_weight(1u, kH, 0.25f);     // shared_gate
    h_weights[9] = make_exl3_weight(kI, kH, 1u);        // shared_gate_proj (splits=2)
    h_weights[10] = make_exl3_weight(kI, kH, 1u);       // shared_up_proj (splits=2)
    h_weights[11] = make_exl3_weight(kH, kI, 1u);       // shared_down_proj (splits=1, SwiGLU expf)
    h_weights[12] = make_exl3_weight(kI, kH, kE);       // gate_experts (exact_div=false)
    h_weights[13] = make_exl3_weight(kI, kH, kE);       // up_experts (exact_div=false)
    h_weights[14] = make_exl3_weight(kH, kI, kE);       // down_experts (exact_div=false, SwiGLU expf)
    h_weights[15] = make_bf16_weight(256u, kW, 0.08f);  // attn_hc_down
    h_weights[16] = make_bf16_weight(kW, 256u, 0.08f);  // attn_hc_up
    h_weights[17] = make_bf16_weight(kHc, kW, 0.08f);   // attn_hc_inject
    h_weights[18] = make_bf16_weight(256u, kW, 0.08f);  // mlp_hc_down
    h_weights[19] = make_bf16_weight(kW, 256u, 0.08f);  // mlp_hc_up
    h_weights[20] = make_bf16_weight(kHc, kW, 0.08f);   // mlp_hc_inject
    h_weights[21] = make_bf16_weight(256u, kW, 0.08f);  // mixer_down
    h_weights[22] = make_bf16_weight(kW, 256u, 0.08f);  // mixer_up

    std::array<rt_ns::StaticParameterSlot, 7> h_params{
        make_param(kH, 0.1f),
        make_param(kW, 0.1f),
        make_param(kW, 0.1f),
        make_param(kHeadDim, 0.1f),
        make_param(kHeadDim, 0.1f),
        make_param(kW, 0.1f),
        make_param(kW, 0.1f),
    };

    auto* d_weights = static_cast<rt_ns::WeightSlot*>(dev_alloc(sizeof(h_weights)));
    auto* d_params = static_cast<rt_ns::StaticParameterSlot*>(dev_alloc(sizeof(h_params)));
    auto* d_scratch = static_cast<uint8_t*>(dev_alloc(mcu::kBatchMtpDraftScratchBytes));
    auto* d_ctrl = static_cast<krn::Qwen4_35bCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bCtrl)));
    auto* d_vctrl = static_cast<krn::Qwen4_35bVerifyCtrl*>(dev_alloc(sizeof(krn::Qwen4_35bVerifyCtrl)));
    auto* d_err = static_cast<uint32_t*>(dev_alloc(sizeof(uint32_t)));
    auto* d_args = static_cast<mcu::McuBatchMtpDraftArgs*>(dev_alloc(sizeof(mcu::McuBatchMtpDraftArgs)));
    auto* d_toks = static_cast<int32_t*>(dev_alloc(mcu::kBatchMtpMaxVerifyRows * sizeof(int32_t)));
    auto* d_pos = static_cast<uint32_t*>(dev_alloc(mcu::kBatchMtpMaxVerifyRows * sizeof(uint32_t)));
    auto* d_rsl = static_cast<uint8_t*>(dev_alloc(mcu::kBatchMtpMaxVerifyRows));
    auto* d_rho = static_cast<uint8_t*>(dev_alloc(mcu::kBatchMtpMaxVerifyRows));
    auto* d_wide_out0 = static_cast<::shelf::bf16_t*>(dev_alloc(kSlots * kW * sizeof(::shelf::bf16_t)));
    auto* d_fin_out0 = static_cast<::shelf::bf16_t*>(dev_alloc(kSlots * kH * sizeof(::shelf::bf16_t)));
    auto* d_wide_out1 = static_cast<::shelf::bf16_t*>(dev_alloc(kSlots * kW * sizeof(::shelf::bf16_t)));
    auto* d_fin_out1 = static_cast<::shelf::bf16_t*>(dev_alloc(kSlots * kH * sizeof(::shelf::bf16_t)));

    const std::size_t kv_elems = static_cast<std::size_t>(kNumPages) * kPageTokens * kKvHeads * kHeadDim;
    const std::size_t kv_scales = static_cast<std::size_t>(kNumPages) * kPageTokens * kKvHeads;
    auto* d_k_pool = static_cast<uint8_t*>(dev_alloc(kv_elems));
    auto* d_v_pool = static_cast<uint8_t*>(dev_alloc(kv_elems));
    auto* d_ks_pool = static_cast<float*>(dev_alloc(kv_scales * sizeof(float)));
    auto* d_vs_pool = static_cast<float*>(dev_alloc(kv_scales * sizeof(float)));
    auto* d_bt = static_cast<uint32_t*>(dev_alloc(kSlots * kPagesPerSlot * sizeof(uint32_t)));

    std::array<::shelf::bf16_t*, kSlots> d_slot_in{};
    for (uint32_t sl = 0u; sl < kSlots; ++sl) {
        std::vector<::shelf::bf16_t> h_in(3u * kW);
        for (std::size_t i = 0u; i < h_in.size(); ++i) h_in[i] = f2bf(next_f(0.4f));
        d_slot_in[sl] = static_cast<::shelf::bf16_t*>(dev_alloc(h_in.size() * sizeof(::shelf::bf16_t)));
        check(d_slot_in[sl] != nullptr &&
              hipMemcpy(d_slot_in[sl], h_in.data(), h_in.size() * sizeof(::shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
              "draft parity: upload slot input hidden");
    }

    std::array<uint32_t, kSlots * kPagesPerSlot> h_bt{};
    for (uint32_t sl = 0u; sl < kSlots; ++sl) {
        for (uint32_t p = 0u; p < kPagesPerSlot; ++p) h_bt[sl * kPagesPerSlot + p] = sl * kPagesPerSlot + p;
    }

    if (!d_weights || !d_params || !d_scratch || !d_ctrl || !d_vctrl || !d_err || !d_args ||
        !d_toks || !d_pos || !d_rsl || !d_rho || !d_wide_out0 || !d_fin_out0 ||
        !d_wide_out1 || !d_fin_out1 || !d_k_pool || !d_v_pool || !d_ks_pool || !d_vs_pool || !d_bt) {
        check(false, "draft parity: device allocation");
        cleanup();
        return;
    }
    check(hipMemcpy(d_weights, h_weights.data(), sizeof(h_weights), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_params, h_params.data(), sizeof(h_params), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_bt, h_bt.data(), sizeof(h_bt), hipMemcpyHostToDevice) == hipSuccess,
          "draft parity: upload tables");

    struct RunResult {
        std::vector<::shelf::bf16_t> d0_wide;
        std::vector<::shelf::bf16_t> d0_fin;
        std::vector<::shelf::bf16_t> d1_wide;
        std::vector<::shelf::bf16_t> d1_fin;
        uint32_t err0 = 1u;
        uint32_t err1 = 1u;
    };

    auto launch_one = [&](const mcu::McuBatchMtpDraftArgs& h_a) -> uint32_t {
        uint32_t zero = 0u;
        check(hipMemset(d_ctrl, 0, sizeof(krn::Qwen4_35bCtrl)) == hipSuccess &&
              hipMemset(d_vctrl, 0, sizeof(krn::Qwen4_35bVerifyCtrl)) == hipSuccess &&
              hipMemcpy(d_err, &zero, sizeof(zero), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_args, &h_a, sizeof(h_a), hipMemcpyHostToDevice) == hipSuccess &&
              hipDeviceSynchronize() == hipSuccess,
              "draft parity: prepare launch");
        std::memset(ka.base, 0, ka.actual_size);
        std::memcpy(ka.base, &d_args, sizeof(d_args));
        mcu::GpuAqlDispatchDesc desc{};
        desc.kernel_object = meta.kernel_object;
        desc.global_work_items_x = grid * 256u;
        desc.workgroup_size_x = 256u;
        desc.private_segment_size = meta.private_segment_size;
        desc.group_segment_size = meta.static_group_segment_size;
        desc.kernarg_address = ka.base;
        check(!mcu::prepare_and_build_aql_packet(
                  meta, desc, mcu::kDefaultAqlPolicy, 264u, sizeof(d_args),
                  mcu::AqlHiddenArgsPolicy::Required, true).ok(),
              "draft parity: CPU guard rejects 264B < 416B chained kernarg");
        check(queue.submit_host_checked(
                  meta, desc, mcu::kDefaultAqlPolicy, ka.slot_stride, sizeof(d_args),
                  mcu::AqlHiddenArgsPolicy::Required, true).ok(),
              "draft parity: submit_host_checked");
        check(queue.drain_after_producer_stop(10000u).ok(), "draft parity: drain");
        uint32_t err = 99u;
        check(hipMemcpy(&err, d_err, sizeof(err), hipMemcpyDeviceToHost) == hipSuccess, "draft parity: read err");
        return err;
    };

    auto run_depth0_and_depth1 = [&](uint32_t active_slots, const uint32_t* prefs) -> RunResult {
        RunResult out{};
        check(hipMemset(d_k_pool, 0, kv_elems) == hipSuccess &&
              hipMemset(d_v_pool, 0, kv_elems) == hipSuccess &&
              hipMemset(d_ks_pool, 0, kv_scales * sizeof(float)) == hipSuccess &&
              hipMemset(d_vs_pool, 0, kv_scales * sizeof(float)) == hipSuccess,
              "draft parity: zero kv pool");

        std::vector<int32_t> h_toks;
        std::vector<uint32_t> h_pos;
        std::vector<uint8_t> h_rsl;
        std::vector<uint8_t> h_rho;
        mcu::McuBatchMtpDraftArgs a0{};
        a0.weights = d_weights;
        a0.params = d_params;
        a0.error_word = d_err;
        a0.token_ids = d_toks;
        a0.positions = d_pos;
        a0.row_slot = d_rsl;
        a0.row_hidden_off = d_rho;
        a0.wide_hidden_out = d_wide_out0;
        a0.final_hidden_out = d_fin_out0;
        a0.scratch = d_scratch;
        a0.ctrl = d_ctrl;
        a0.verify_ctrl = d_vctrl;
        a0.fp8_k_pool = d_k_pool;
        a0.fp8_v_pool = d_v_pool;
        a0.fp8_k_scale_pool = d_ks_pool;
        a0.fp8_v_scale_pool = d_vs_pool;
        a0.block_table_stride = kPagesPerSlot;
        a0.num_pages = kNumPages;
        a0.page_tokens = kPageTokens;
        a0.active_slots = active_slots;
        a0.w_embed = 0u;
        a0.w_fc_embed = 1u;
        a0.w_fc_hidden = 2u;
        a0.w_q = 3u;
        a0.w_k = 4u;
        a0.w_v = 5u;
        a0.w_o = 6u;
        a0.w_router = 7u;
        a0.w_shared_gate = 8u;
        a0.w_shared_gate_proj = 9u;
        a0.w_shared_up_proj = 10u;
        a0.w_shared_down_proj = 11u;
        a0.w_gate_experts = 12u;
        a0.w_up_experts = 13u;
        a0.w_down_experts = 14u;
        a0.w_attn_hc_down = 15u;
        a0.w_attn_hc_up = 16u;
        a0.w_attn_hc_inject = 17u;
        a0.w_mlp_hc_down = 18u;
        a0.w_mlp_hc_up = 19u;
        a0.w_mlp_hc_inject = 20u;
        a0.w_mixer_down = 21u;
        a0.w_mixer_up = 22u;
        a0.p_enorm = 0u;
        a0.p_hnorm = 1u;
        a0.p_attn_hc_norm = 2u;
        a0.p_q_norm = 3u;
        a0.p_k_norm = 4u;
        a0.p_mlp_hc_norm = 5u;
        a0.p_mixer_norm = 6u;

        for (uint32_t sl = 0u; sl < active_slots; ++sl) {
            a0.slot_hidden_in_ptrs[sl] = d_slot_in[sl];
            a0.slot_block_tables[sl] = d_bt + sl * kPagesPerSlot;
            for (uint32_t k = 0u; k < prefs[sl]; ++k) {
                h_toks.push_back(static_cast<int32_t>((sl * 7u + k * 3u + 1u) % kVocab));
                h_pos.push_back(k);
                h_rsl.push_back(static_cast<uint8_t>(sl));
                h_rho.push_back(static_cast<uint8_t>(k));
            }
            a0.slot_last_row[sl] = static_cast<uint32_t>(h_toks.size()) - 1u;
        }
        a0.total_rows = static_cast<uint32_t>(h_toks.size());
        check(hipMemcpy(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rsl, h_rsl.data(), h_rsl.size(), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rho, h_rho.data(), h_rho.size(), hipMemcpyHostToDevice) == hipSuccess,
              "draft parity: upload d0 metadata");
        out.err0 = launch_one(a0);
        out.d0_wide.resize(active_slots * kW);
        out.d0_fin.resize(active_slots * kH);
        check(hipMemcpy(out.d0_wide.data(), d_wide_out0, out.d0_wide.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(out.d0_fin.data(), d_fin_out0, out.d0_fin.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "draft parity: download d0 outputs");

        // Depth-1: 1 row per slot consuming Depth-0 wide_hidden_out and multi-row FP8 KV cache
        mcu::McuBatchMtpDraftArgs a1 = a0;
        std::vector<int32_t> h1_toks(active_slots);
        std::vector<uint32_t> h1_pos(active_slots);
        std::vector<uint8_t> h1_rsl(active_slots);
        std::vector<uint8_t> h1_rho(active_slots, 0u);
        for (uint32_t sl = 0u; sl < active_slots; ++sl) {
            h1_toks[sl] = static_cast<int32_t>((sl * 11u + 5u) % kVocab);
            h1_pos[sl] = prefs[sl];
            h1_rsl[sl] = static_cast<uint8_t>(sl);
            a1.slot_hidden_in_ptrs[sl] = d_wide_out0 + sl * kW;
            a1.slot_last_row[sl] = sl;
        }
        a1.total_rows = active_slots;
        a1.wide_hidden_out = d_wide_out1;
        a1.final_hidden_out = d_fin_out1;
        check(hipMemcpy(d_toks, h1_toks.data(), h1_toks.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_pos, h1_pos.data(), h1_pos.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rsl, h1_rsl.data(), h1_rsl.size(), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_rho, h1_rho.data(), h1_rho.size(), hipMemcpyHostToDevice) == hipSuccess,
              "draft parity: upload d1 metadata");
        out.err1 = launch_one(a1);
        out.d1_wide.resize(active_slots * kW);
        out.d1_fin.resize(active_slots * kH);
        check(hipMemcpy(out.d1_wide.data(), d_wide_out1, out.d1_wide.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(out.d1_fin.data(), d_fin_out1, out.d1_fin.size() * sizeof(::shelf::bf16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "draft parity: download d1 outputs");
        return out;
    };

    // Case A (m_count = 12 <= 16 -> fh_ksplits = 2) vs Case B (first 5 slots, m_count = 9 <= 16 -> fh_ksplits = 2)
    const uint32_t prefs_a[8] = {1u, 2u, 3u, 1u, 2u, 1u, 1u, 1u};
    const uint32_t prefs_b[5] = {1u, 2u, 3u, 1u, 2u};
    // Case C (m_count = 18 > 16 -> fh_ksplits = 1 on Depth-0, fh_ksplits = 2 on Depth-1)
    const uint32_t prefs_c[8] = {1u, 2u, 3u, 1u, 2u, 3u, 3u, 3u};

    const RunResult res_a = run_depth0_and_depth1(8u, prefs_a);
    const RunResult res_b = run_depth0_and_depth1(5u, prefs_b);
    const RunResult res_c = run_depth0_and_depth1(8u, prefs_c);

    check(res_a.err0 == 0u && res_a.err1 == 0u, "draft parity: case A no error");
    check(res_b.err0 == 0u && res_b.err1 == 0u, "draft parity: case B no error");
    check(res_c.err0 == 0u && res_c.err1 == 0u, "draft parity: case C no error");

    auto check_finite_nonzero = [&](const std::vector<::shelf::bf16_t>& v, const char* label) {
        float max_abs = 0.0f;
        bool all_fin = true;
        for (const auto& b : v) {
            const float f = bf2f(b);
            if (!std::isfinite(f)) all_fin = false;
            max_abs = std::max(max_abs, std::fabs(f));
        }
        check(all_fin && max_abs > 1e-2f, label);
    };
    check_finite_nonzero(res_a.d0_fin, "draft parity: case A d0 finite/nonzero");
    check_finite_nonzero(res_a.d1_fin, "draft parity: case A d1 finite/nonzero");
    check_finite_nonzero(res_c.d0_fin, "draft parity: case C d0 finite/nonzero");
    check_finite_nonzero(res_c.d1_fin, "draft parity: case C d1 finite/nonzero");

    // Bit-exact match for slots 0..4 between Case A (8 slots, m=12) and Case B (5 slots, m=9)
    // in both variable-length Depth-0 and multi-row-KV Depth-1.
    auto bit_diffs = [&](const std::vector<::shelf::bf16_t>& a,
                         const std::vector<::shelf::bf16_t>& b,
                         std::size_t elems) -> std::size_t {
        std::size_t d = 0u;
        for (std::size_t i = 0u; i < elems; ++i) {
            if (a[i].data != b[i].data) ++d;
        }
        return d;
    };
    const std::size_t ab_d0_w = bit_diffs(res_a.d0_wide, res_b.d0_wide, 5u * kW);
    const std::size_t ab_d0_f = bit_diffs(res_a.d0_fin, res_b.d0_fin, 5u * kH);
    const std::size_t ab_d1_w = bit_diffs(res_a.d1_wide, res_b.d1_wide, 5u * kW);
    const std::size_t ab_d1_f = bit_diffs(res_a.d1_fin, res_b.d1_fin, 5u * kH);
    check(ab_d0_w == 0u && ab_d0_f == 0u, "draft parity: 8-slot vs 5-slot Depth-0 bit-exact");
    check(ab_d1_w == 0u && ab_d1_f == 0u, "draft parity: 8-slot vs 5-slot Depth-1 bit-exact");

    // Split-K boundary check: Case C (m=18 > 16, fh_ksplits=1) vs Case B (m=9 <= 16, fh_ksplits=2)
    auto max_diff_f = [&](const std::vector<::shelf::bf16_t>& a,
                          const std::vector<::shelf::bf16_t>& b,
                          std::size_t elems) -> float {
        float md = 0.0f;
        for (std::size_t i = 0u; i < elems; ++i) {
            md = std::max(md, std::fabs(bf2f(a[i]) - bf2f(b[i])));
        }
        return md;
    };
    const float cb_d0_f = max_diff_f(res_c.d0_fin, res_b.d0_fin, 5u * kH);
    const float cb_d1_f = max_diff_f(res_c.d1_fin, res_b.d1_fin, 5u * kH);
    std::printf("draft_fp8_exl3_multilane: ab_bit_diffs=(%zu,%zu,%zu,%zu) cb_max_diff=(%.6f,%.6f)\n",
                ab_d0_w, ab_d0_f, ab_d1_w, ab_d1_f, cb_d0_f, cb_d1_f);
    check(cb_d0_f <= 0.125f, "draft parity: m>16 vs m<=16 Depth-0 tight parity");
    check(cb_d1_f <= 0.125f, "draft parity: m>16 vs m<=16 Depth-1 tight parity");

    cleanup();
}

void test_batch_mtp_shadow_ngram_and_burst8_via_fsm(int dev) {
    const mcu::GpuMcuWorkerImage img = q4::gpu_mcu_qwen4_batch_mtp_image();
    auto fsm_res = mcu::gpu_mcu_query_fsm_kernel_resource(mcu::kGpuMcuDefaultFsmDynamicLdsBytes);
    const bool shared_wgp = fsm_res.ok() && mcu::gpu_mcu_coop_image_fits(
        dev, img,
        {mcu::kGpuMcuBatchMtpDraftFp8Symbol,
         mcu::kGpuMcuBatchMtpVerifyRotG4Symbol,
         mcu::kGpuMcuBatchMtpVerifyBf16Symbol,
         mcu::kGpuMcuBatchMtpVerifyFp8Symbol},
        mcu::kBatchMtpGridSharedWgp, &fsm_res.value());

    auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, shared_wgp);
    check(part_r.ok(), "shadow ngram gpu: cu partition create");
    if (!part_r.ok()) return;
    auto part = part_r.release();

    auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
        dev, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize,
        part.hsa_worker_cu_mask_view());
    check(q_r.ok(), "shadow ngram gpu: aql queue create");
    if (!q_r.ok()) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_r.release();

    auto co_step_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuBatchMtpDraftStepSymbol);
    auto co_accept_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuBatchMtpAcceptStepSymbol);
    check(co_step_r.ok() && co_accept_r.ok(), "shadow ngram gpu: load step & accept");
    if (!co_step_r.ok() || !co_accept_r.ok()) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_step = co_step_r.release();
    auto co_accept = co_accept_r.release();

    constexpr uint32_t kSlots = 2u;
    constexpr uint32_t kDrafts = 2u;
    constexpr uint32_t kStride = 3u;
    constexpr std::size_t kRingElems = mcu::kMcuShadowNgramRingCap;
    constexpr std::size_t kBktElems = mcu::kMcuShadowNgramBuckets * mcu::kMcuShadowNgramWays;

    std::vector<void*> allocs;
    auto dalloc = [&](std::size_t bytes) -> void* {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        allocs.push_back(p);
        return p;
    };

    std::array<int32_t*, kSlots> d_ring{};
    std::array<uint32_t*, kSlots> d_b3{};
    std::array<uint32_t*, kSlots> d_b4{};
    std::array<mcu::McuShadowNgramState, mcu::kBatchMtpMaxSlots> h_ng{};
    for (uint32_t s = 0u; s < kSlots; ++s) {
        d_ring[s] = static_cast<int32_t*>(dalloc(kRingElems * sizeof(int32_t)));
        d_b3[s] = static_cast<uint32_t*>(dalloc(kBktElems * sizeof(uint32_t)));
        d_b4[s] = static_cast<uint32_t*>(dalloc(kBktElems * sizeof(uint32_t)));
        std::vector<int32_t> hr(kRingElems, 0);
        std::vector<uint32_t> hb3(kBktElems, 0u);
        std::vector<uint32_t> hb4(kBktElems, 0u);
        uint32_t total = 0u;
        const int32_t base = static_cast<int32_t>(100 + s * 100);
        for (int rep = 0; rep < 2; ++rep) {
            for (int k = 0; k < 12; ++k) {
                mcu::shadow_ngram_ingest_token(hr.data(), hb3.data(), hb4.data(), total, base + k);
            }
        }
        for (int k = 0; k < 8; ++k) {
            mcu::shadow_ngram_ingest_token(hr.data(), hb3.data(), hb4.data(), total, base + k);
        }
        check(hipMemcpy(d_ring[s], hr.data(), kRingElems * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_b3[s], hb3.data(), kBktElems * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_b4[s], hb4.data(), kBktElems * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
              "shadow ngram gpu: upload slot tables");
        h_ng[s].ring = d_ring[s];
        h_ng[s].buckets3 = d_b3[s];
        h_ng[s].buckets4 = d_b4[s];
        h_ng[s].total_tokens = total;
        h_ng[s].enabled = 1u;
        h_ng[s].min_match_replace = 6u;
        h_ng[s].min_match_extend = 5u;
        h_ng[s].min_match_full_skip = 8u;
        h_ng[s].copy_mode = 0u;
    }

    auto* d_ng = static_cast<mcu::McuShadowNgramState*>(dalloc(sizeof(h_ng)));
    auto* d_prep = static_cast<mcu::McuBatchMtpDraftStepArgs*>(dalloc(sizeof(mcu::McuBatchMtpDraftStepArgs)));
    auto* d_step0 = static_cast<mcu::McuBatchMtpDraftStepArgs*>(dalloc(sizeof(mcu::McuBatchMtpDraftStepArgs)));
    auto* d_accept = static_cast<mcu::McuBatchMtpAcceptArgs*>(dalloc(sizeof(mcu::McuBatchMtpAcceptArgs)));
    auto* d_vtok = static_cast<int32_t*>(dalloc(kSlots * kStride * sizeof(int32_t)));
    auto* d_vpos = static_cast<uint32_t*>(dalloc(kSlots * kStride * sizeof(uint32_t)));
    auto* d_d0tok = static_cast<int32_t*>(dalloc(16u * sizeof(int32_t)));
    auto* d_d0pos = static_cast<uint32_t*>(dalloc(16u * sizeof(uint32_t)));
    auto* d_d0sl = static_cast<uint8_t*>(dalloc(16u));
    auto* d_d0ho = static_cast<uint8_t*>(dalloc(16u));
    auto* d_d0 = static_cast<mcu::McuBatchMtpDraftArgs*>(dalloc(sizeof(mcu::McuBatchMtpDraftArgs)));
    auto* d_curpos = static_cast<uint32_t*>(dalloc(kSlots * sizeof(uint32_t)));
    auto* d_rmv = static_cast<float*>(dalloc(kSlots * kStride * 2u * sizeof(float)));
    auto* d_rmi = static_cast<int32_t*>(dalloc(kSlots * kStride * 2u * sizeof(int32_t)));
    auto* d_uc = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_err = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_skip_prep = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_skip_d0 = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));
    auto* d_cont = static_cast<uint32_t*>(dalloc(sizeof(uint32_t)));

    mcu::McuBatchMtpAcceptOutput* h_aout = nullptr;
    mcu::McuBatchMtpAcceptOutput* d_aout = nullptr;
    check(hipHostMalloc(&h_aout, sizeof(mcu::McuBatchMtpAcceptOutput),
                        hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
          hipHostGetDevicePointer(reinterpret_cast<void**>(&d_aout), h_aout, 0u) == hipSuccess,
          "shadow ngram gpu: alloc accept_out");

    std::array<int32_t, kSlots * kStride> h_vtok{108, 0, 0, 208, 0, 0};
    std::array<uint32_t, kSlots> h_curpos{32u, 32u};
    std::array<float, kSlots * kStride * 2u> h_rmv{};
    std::array<int32_t, kSlots * kStride * 2u> h_rmi{};
    const int32_t verify_sampled[kSlots * kStride] = {109, 110, 111, 209, 210, 211};
    for (uint32_t r = 0u; r < kSlots * kStride; ++r) {
        h_rmv[r * 2u + 0u] = 1.0f;
        h_rmi[r * 2u + 0u] = 1;
        h_rmv[r * 2u + 1u] = 5.0f;
        h_rmi[r * 2u + 1u] = verify_sampled[r];
    }
    std::array<float, kSlots * 2u> h_d0_rmv{1.0f, 5.0f, 1.0f, 5.0f};
    std::array<int32_t, kSlots * 2u> h_d0_rmi{1, 109, 1, 999};
    auto* d_d0_rmv = static_cast<float*>(dalloc(sizeof(h_d0_rmv)));
    auto* d_d0_rmi = static_cast<int32_t*>(dalloc(sizeof(h_d0_rmi)));

    const uint32_t h_uc = 2u;
    const uint32_t h_zero = 0u;
    check(hipMemcpy(d_ng, h_ng.data(), sizeof(h_ng), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_vtok, h_vtok.data(), sizeof(h_vtok), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_curpos, h_curpos.data(), sizeof(h_curpos), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_rmv, h_rmv.data(), sizeof(h_rmv), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_rmi, h_rmi.data(), sizeof(h_rmi), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_d0_rmv, h_d0_rmv.data(), sizeof(h_d0_rmv), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_d0_rmi, h_d0_rmi.data(), sizeof(h_d0_rmi), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_uc, &h_uc, sizeof(h_uc), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_err, &h_zero, sizeof(h_zero), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemset(d_d0, 0, sizeof(mcu::McuBatchMtpDraftArgs)) == hipSuccess,
          "shadow ngram gpu: upload buffers");

    mcu::McuBatchMtpDraftStepArgs h_prep{};
    h_prep.verify_tokens = d_vtok;
    h_prep.shadow_ngram = d_ng;
    h_prep.branch_skip_flag = d_skip_prep;
    h_prep.active_slots = kSlots;
    h_prep.drafts = kDrafts;
    h_prep.step_idx = mcu::kBatchMtpDraftStepPrepIdx;
    h_prep.verify_stride = kStride;

    mcu::McuBatchMtpDraftStepArgs h_step0{};
    h_step0.refine_max_val = d_d0_rmv;
    h_step0.refine_max_id = d_d0_rmi;
    h_step0.unique_count = d_uc;
    h_step0.verify_tokens = d_vtok;
    h_step0.error_word = d_err;
    h_step0.cur_target_pos = d_curpos;
    h_step0.shadow_ngram = d_ng;
    h_step0.branch_skip_flag = d_skip_d0;
    h_step0.active_slots = kSlots;
    h_step0.drafts = kDrafts;
    h_step0.step_idx = 0u;
    h_step0.max_unique = 2u;
    h_step0.verify_stride = kStride;

    *h_aout = mcu::McuBatchMtpAcceptOutput{};
    mcu::McuBatchMtpAcceptArgs h_acc{};
    h_acc.refine_max_val = d_rmv;
    h_acc.refine_max_id = d_rmi;
    h_acc.unique_count = d_uc;
    h_acc.error_word = d_err;
    h_acc.verify_tokens = d_vtok;
    h_acc.verify_positions = d_vpos;
    h_acc.draft0_tokens = d_d0tok;
    h_acc.draft0_positions = d_d0pos;
    h_acc.draft0_row_slot = d_d0sl;
    h_acc.draft0_row_hidden_off = d_d0ho;
    h_acc.draft0_args = d_d0;
    h_acc.shadow_ngram = d_ng;
    h_acc.output = d_aout;
    h_acc.loop_continue_flag = d_cont;
    h_acc.cur_target_pos = d_curpos;
    h_acc.active_slots = kSlots;
    h_acc.drafts = kDrafts;
    h_acc.verify_stride = kStride;
    h_acc.max_unique = 2u;
    h_acc.max_rounds = 1u;
    for (uint32_t s = 0u; s < kSlots; ++s) {
        h_acc.slot_seq_id[s] = s;
        h_acc.slot_max_target_pos[s] = 1000u;
        h_acc.slot_max_draft_pos[s] = 1000u;
        h_acc.slot_remaining_tokens[s] = 32u;
        h_acc.slot_ignore_eos[s] = 1u;
    }

    check(hipMemcpy(d_prep, &h_prep, sizeof(h_prep), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_step0, &h_step0, sizeof(h_step0), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_accept, &h_acc, sizeof(h_acc), hipMemcpyHostToDevice) == hipSuccess,
          "shadow ngram gpu: upload args");

    auto ka_r = queue.allocate_kernarg(512u, 3u);
    check(ka_r.ok(), "shadow ngram gpu: allocate kernarg");
    if (ka_r.ok()) {
        auto ka = ka_r.value();
        auto run_k = [&](const mcu::GpuMcuAqlCodeObject& co, void* arg_dev_ptr, uint32_t slot_idx) {
            unsigned char* slot = ka.slot(slot_idx);
            std::memset(slot, 0, ka.slot_stride);
            std::memcpy(slot, &arg_dev_ptr, sizeof(arg_dev_ptr));
            mcu::GpuAqlDispatchDesc desc{};
            desc.kernel_object = co.metadata().kernel_object;
            desc.global_work_items_x = 256u;
            desc.workgroup_size_x = 256u;
            desc.private_segment_size = co.metadata().private_segment_size;
            desc.group_segment_size = co.metadata().static_group_segment_size;
            desc.kernarg_address = slot;
            check(queue.submit_host_checked(
                      co.metadata(), desc, mcu::kDefaultAqlPolicy, ka.slot_stride,
                      sizeof(arg_dev_ptr), mcu::AqlHiddenArgsPolicy::Required, true).ok(),
                  "shadow ngram gpu: submit_host_checked");
            check(queue.drain_after_producer_stop(5000u).ok(), "shadow ngram gpu: drain");
        };
        run_k(co_step, d_prep, 0u);
        run_k(co_step, d_step0, 1u);
        uint32_t skip_prep = 99u, skip_d0 = 99u;
        std::array<int32_t, kSlots * kStride> vtok_after{};
        check(hipMemcpy(&skip_prep, d_skip_prep, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&skip_d0, d_skip_d0, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(vtok_after.data(), d_vtok, sizeof(vtok_after), hipMemcpyDeviceToHost) == hipSuccess,
              "shadow ngram gpu: read draft_step outputs");
        check(skip_prep == 0u, "shadow ngram gpu: copy_mode=0 does not full-skip on round 0");
        check(skip_d0 == 1u, "shadow ngram gpu: both slots satisfied by shadow ngram -> skips draft1");
        check(vtok_after[1] == 109 && vtok_after[2] == 110,
              "shadow ngram gpu: slot 0 neural-confirmed replace exact");
        check(vtok_after[4] == 209 && vtok_after[5] == 210,
              "shadow ngram gpu: slot 1 strong copy override exact");

        run_k(co_accept, d_accept, 2u);
        check(h_aout->error_code == 0u && h_aout->rounds_executed == 1u,
              "shadow ngram gpu: accept completed cleanly");
        check(h_aout->slot_accepted_drafts[0] == 2u && h_aout->slot_accepted_drafts[1] == 2u,
              "shadow ngram gpu: both slots accepted 2 shadow-ngram drafts");
        check(h_aout->slot_ngram_replace_hits[0] == 1u && h_aout->slot_ngram_replace_hits[1] == 1u,
              "shadow ngram gpu: replace hits recorded for both slots");
        check(h_aout->slot_ngram_copy_streak[0] == 1u && h_aout->slot_ngram_copy_streak[1] == 1u,
              "shadow ngram gpu: copy streak incremented for both slots");
        check(h_aout->slot_ngram_total_tokens[0] == 35u && h_aout->slot_ngram_total_tokens[1] == 35u,
              "shadow ngram gpu: committed tokens ingested into per-slot GPU ring (32 + 3 = 35)");
    }

    (void)queue.shutdown();
    (void)co_accept.shutdown();
    (void)co_step.shutdown();
    (void)part.shutdown();
    if (h_aout != nullptr) (void)hipHostFree(h_aout);
    for (void* p : allocs) (void)hipFree(p);
}

void test_batch_mtp_gumbel_coupling_kernels_gpu(int dev) {
    namespace smp = ::shelf::runtime::gpu_mcu::sampling;
    const mcu::GpuMcuWorkerImage img = q4::gpu_mcu_qwen4_batch_mtp_image();
    auto part_r = mcu::GpuMcuCuPartition::create(dev, 1u, false);
    check(part_r.ok(), "gumbel gpu: partition create");
    if (!part_r.ok()) return;
    auto part = part_r.release();

    auto q_r = mcu::GpuMcuAqlQueue::create_with_mask(
        dev, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize,
        part.hsa_worker_cu_mask_view());
    check(q_r.ok(), "gumbel gpu: queue create");
    if (!q_r.ok()) {
        (void)part.shutdown();
        return;
    }
    auto queue = q_r.release();

    auto co_scr_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuBatchMtpSampleScreenedSymbol);
    auto co_s1_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuBatchMtpSampleFullS1Symbol);
    auto co_s2_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuBatchMtpSampleFullS2Symbol);
    auto co_step_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuBatchMtpDraftStepSymbol);
    auto co_acc_r = mcu::GpuMcuAqlCodeObject::load_memory(
        queue, img.data, img.bytes, mcu::kGpuMcuBatchMtpAcceptStepSymbol);
    check(co_scr_r.ok() && co_s1_r.ok() && co_s2_r.ok() && co_step_r.ok() && co_acc_r.ok(),
          "gumbel gpu: load batch mtp sampling & step code objects");
    if (!co_scr_r.ok() || !co_s1_r.ok() || !co_s2_r.ok() || !co_step_r.ok() || !co_acc_r.ok()) {
        (void)queue.shutdown();
        (void)part.shutdown();
        return;
    }
    auto co_scr = co_scr_r.release();
    auto co_s1 = co_s1_r.release();
    auto co_s2 = co_s2_r.release();
    auto co_step = co_step_r.release();
    auto co_acc = co_acc_r.release();

    constexpr uint32_t kSlots = 2u;
    constexpr uint32_t kDrafts = 2u;
    constexpr uint32_t kStride = kDrafts + 1u;
    constexpr uint32_t kRows = kSlots * kStride;
    constexpr uint32_t kVocab = 2048u;
    constexpr uint32_t kHidden = 256u;
    constexpr uint32_t kHot = 8u;
    constexpr uint32_t kParts = mcu::kBatchMtpSampleParts;
    constexpr uint32_t kBitWords = (kVocab + 31u) >> 5u;

    auto align256 = [](std::size_t v) -> std::size_t { return (v + 255u) & ~std::size_t{255u}; };
    const uint32_t nb = kVocab >> 7u;
    const uint32_t groups = kHidden >> 7u;
    auto list_offset = [&](uint32_t rows) {
        std::size_t off = 0u;
        if (rows <= 4u) {
            off = align256(off + static_cast<std::size_t>(rows) * kHidden * sizeof(uint16_t));
            off = align256(off + static_cast<std::size_t>(rows) * groups * sizeof(float));
        }
        off = align256(off + static_cast<std::size_t>(rows) * groups * sizeof(float));
        return align256(off + static_cast<std::size_t>(rows) * nb * sizeof(float));
    };
    const std::size_t off_list = list_offset(kRows);
    const std::size_t draft_list = list_offset(kSlots);
    std::size_t off = off_list;
    off = align256(off + static_cast<std::size_t>(kRows) * kHot * sizeof(int32_t));
    const std::size_t off_ub = off;
    off = align256(off + static_cast<std::size_t>(nb) * sizeof(int32_t));
    off = align256(off + static_cast<std::size_t>(nb) * sizeof(uint64_t));
    const std::size_t off_uc = off;
    const std::size_t hs_bytes = std::max(align256(off + sizeof(uint32_t)),
        align256(draft_list + kSlots * kHot * sizeof(int32_t)));

    std::vector<void*> allocs;
    auto dev_alloc = [&](auto*& ptr, std::size_t bytes) -> bool {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return false;
        allocs.push_back(p);
        ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(p);
        return true;
    };

    float* d_logits = nullptr;
    uint8_t* d_hs = nullptr;
    int32_t* d_vtok = nullptr;
    uint32_t* d_vpos = nullptr;
    int32_t* d_d0tok = nullptr;
    uint32_t* d_d0pos = nullptr;
    uint8_t* d_d0sl = nullptr;
    uint8_t* d_d0ho = nullptr;
    int32_t* d_d1tok = nullptr;
    uint32_t* d_d1pos = nullptr;
    uint32_t* d_curpos = nullptr;
    uint32_t* d_cont = nullptr;
    uint32_t* d_err = nullptr;
    uint32_t* d_bits = nullptr;
    float* d_pval = nullptr;
    int32_t* d_pid = nullptr;
    uint32_t* d_pinv = nullptr;
    int32_t* d_out_tok = nullptr;
    mcu::McuBatchMtpSlotSamplingState* d_sstate = nullptr;
    mcu::McuBatchMtpSampleArgs* d_sargs = nullptr;
    mcu::McuBatchMtpDraftStepArgs* d_dstep = nullptr;
    mcu::McuBatchMtpAcceptArgs* d_aargs = nullptr;
    mcu::McuBatchMtpDraftArgs* d_d0args = nullptr;
    mcu::McuBatchMtpGdnAnchorState* d_anchor = nullptr;
    mcu::McuBatchMtpRollbackArgs* d_rb = nullptr;
    mcu::McuBatchMtpCopyHiddenArgs* d_ch = nullptr;
    mcu::McuBatchMtpAcceptOutput* h_aout = nullptr;
    mcu::McuBatchMtpAcceptOutput* d_aout = nullptr;

    const bool allocated = dev_alloc(d_logits, static_cast<std::size_t>(kRows) * kVocab * sizeof(float)) &&
          dev_alloc(d_hs, hs_bytes) &&
          dev_alloc(d_vtok, kRows * sizeof(int32_t)) &&
          dev_alloc(d_vpos, kRows * sizeof(uint32_t)) &&
          dev_alloc(d_d0tok, kRows * sizeof(int32_t)) &&
          dev_alloc(d_d0pos, kRows * sizeof(uint32_t)) &&
          dev_alloc(d_d0sl, kRows) &&
          dev_alloc(d_d0ho, kRows) &&
          dev_alloc(d_d1tok, kSlots * sizeof(int32_t)) &&
          dev_alloc(d_d1pos, kSlots * sizeof(uint32_t)) &&
          dev_alloc(d_curpos, kSlots * sizeof(uint32_t)) &&
          dev_alloc(d_cont, sizeof(uint32_t)) &&
          dev_alloc(d_err, sizeof(uint32_t)) &&
          dev_alloc(d_bits, kSlots * kBitWords * sizeof(uint32_t)) &&
          dev_alloc(d_pval, static_cast<std::size_t>(kRows) * kParts * mcu::kBatchMtpSampleMaxTopK * sizeof(float)) &&
          dev_alloc(d_pid, static_cast<std::size_t>(kRows) * kParts * mcu::kBatchMtpSampleMaxTopK * sizeof(int32_t)) &&
          dev_alloc(d_pinv, static_cast<std::size_t>(kRows) * kParts * sizeof(uint32_t)) &&
          dev_alloc(d_out_tok, kRows * sizeof(int32_t)) &&
          dev_alloc(d_sstate, sizeof(mcu::McuBatchMtpSlotSamplingState)) &&
          dev_alloc(d_sargs, sizeof(mcu::McuBatchMtpSampleArgs)) &&
          dev_alloc(d_dstep, sizeof(mcu::McuBatchMtpDraftStepArgs)) &&
          dev_alloc(d_aargs, sizeof(mcu::McuBatchMtpAcceptArgs)) &&
          dev_alloc(d_d0args, sizeof(mcu::McuBatchMtpDraftArgs)) &&
          dev_alloc(d_anchor, sizeof(mcu::McuBatchMtpGdnAnchorState)) &&
          dev_alloc(d_rb, sizeof(mcu::McuBatchMtpRollbackArgs)) &&
          dev_alloc(d_ch, sizeof(mcu::McuBatchMtpCopyHiddenArgs)) &&
          hipHostMalloc(&h_aout, sizeof(mcu::McuBatchMtpAcceptOutput),
                        hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
          hipHostGetDevicePointer(reinterpret_cast<void**>(&d_aout), h_aout, 0u) == hipSuccess;
    check(allocated, "gumbel gpu: device allocations");

    std::vector<float> h_logits(static_cast<std::size_t>(kRows) * kVocab, -4.0f);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t v = 0u; v < kVocab; ++v) {
            h_logits[static_cast<std::size_t>(r) * kVocab + v] =
                std::sin(static_cast<float>(v * 13u + r * 37u) * 0.031f) * 3.5f -
                static_cast<float>((v + r) % 23u) * 0.06f;
        }
        h_logits[static_cast<std::size_t>(r) * kVocab + 130u] = 4.5f;
        h_logits[static_cast<std::size_t>(r) * kVocab + 131u] = 4.5f;
    }

    std::vector<uint8_t> h_hs(hs_bytes, 0u);
    auto* h_list = reinterpret_cast<int32_t*>(h_hs.data() + off_list);
    auto* h_ub = reinterpret_cast<int32_t*>(h_hs.data() + off_ub);
    auto* h_uc = reinterpret_cast<uint32_t*>(h_hs.data() + off_uc);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t b = 0u; b < kHot; ++b) {
            h_list[r * kHot + b] = static_cast<int32_t>((b + r) % nb);
        }
    }
    for (uint32_t b = 0u; b < kHot; ++b) h_ub[b] = static_cast<int32_t>(b);
    *h_uc = kHot;

    std::array<int32_t, kRows> h_vtok{10, 130, 260, 20, 131, 390};
    std::vector<uint32_t> h_bits(kSlots * kBitWords, 0u);
    smp::presence_bitset_set(h_bits.data(), kBitWords, kVocab, 10);
    smp::presence_bitset_set(h_bits.data(), kBitWords, kVocab, 130);
    smp::presence_bitset_set(h_bits.data() + kBitWords, kBitWords, kVocab, 20);

    auto ka_r = queue.allocate_kernarg(512u, 8u);
    check(ka_r.ok(), "gumbel gpu: allocate kernarg");
    if (allocated && ka_r.ok()) {
        auto ka = ka_r.value();
        auto dispatch = [&](const mcu::GpuMcuAqlCodeObject& co, void* arg_ptr,
                            uint32_t grid_x, uint32_t slot_idx) {
            if (hipStreamSynchronize(nullptr) != hipSuccess) {
                check(false, "gumbel gpu: complete HIP writes before AQL dispatch");
                return;
            }
            unsigned char* slot = ka.slot(slot_idx);
            std::memset(slot, 0, ka.slot_stride);
            std::memcpy(slot, &arg_ptr, sizeof(arg_ptr));
            mcu::GpuAqlDispatchDesc desc{};
            desc.kernel_object = co.metadata().kernel_object;
            desc.global_work_items_x = grid_x * 256u;
            desc.workgroup_size_x = 256u;
            desc.private_segment_size = co.metadata().private_segment_size;
            desc.group_segment_size = co.metadata().static_group_segment_size;
            desc.kernarg_address = slot;
            check(queue.submit_host_checked(
                      co.metadata(), desc, mcu::kDefaultAqlPolicy, ka.slot_stride,
                      sizeof(arg_ptr), mcu::AqlHiddenArgsPolicy::Required, true).ok(),
                  "gumbel gpu: submit_host_checked");
            check(queue.drain_after_producer_stop(5000u).ok(), "gumbel gpu: drain");
        };

        check(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_hs, h_hs.data(), hs_bytes, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_vtok, h_vtok.data(), sizeof(h_vtok), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_bits, h_bits.data(), h_bits.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
              "gumbel gpu: initial uploads");

        bool screened_parity_ok = true;
        bool full_parity_ok = true;
        for (uint32_t top_k : {1u, 20u, 32u, 33u, 64u}) {
            mcu::McuBatchMtpSlotSamplingState h_ss{};
            h_ss.presence_bitsets = d_bits;
            h_ss.presence_bitset_words = kBitWords;
            h_ss.top_k = top_k;
            h_ss.vocab_size = kVocab;
            h_ss.any_presence_penalty = 1u;
            h_ss.temperature[0] = 1.0f;
            h_ss.temperature[1] = 0.7f;
            h_ss.top_p[0] = 0.95f;
            h_ss.top_p[1] = 0.80f;
            h_ss.min_p[0] = 0.0f;
            h_ss.min_p[1] = 0.05f;
            h_ss.presence_penalty[0] = 0.0f;
            h_ss.presence_penalty[1] = 1.5f;
            h_ss.seed[0] = 42ull;
            h_ss.seed[1] = 1337ull;
            h_ss.sample_index[0] = 10ull;
            h_ss.sample_index[1] = 25ull;

            const uint32_t zero_u = 0u;
            mcu::McuBatchMtpSampleArgs h_sa{};
            h_sa.logits = d_logits;
            h_sa.hs_scratch = d_hs;
            h_sa.verify_tokens = d_vtok;
            h_sa.sampling = d_sstate;
            h_sa.part_topk_val = d_pval;
            h_sa.part_topk_id = d_pid;
            h_sa.part_invalid = d_pinv;
            h_sa.out_tokens = d_out_tok;
            h_sa.error_word = d_err;
            h_sa.rows = kRows;
            h_sa.vocab = kVocab;
            h_sa.hidden_size = kHidden;
            h_sa.hot = kHot;
            h_sa.active_slots = kSlots;
            h_sa.verify_stride = kStride;
            h_sa.is_draft = 0u;
            h_sa.draft_step_idx = 0u;
            h_sa.parts = kParts;

            check(hipMemcpy(d_sstate, &h_ss, sizeof(h_ss), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_sargs, &h_sa, sizeof(h_sa), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_err, &zero_u, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
                  "gumbel gpu: upload sample args");

            dispatch(co_scr, d_sargs, kRows, 0u);
            std::array<int32_t, kRows> gpu_scr{};
            uint32_t gpu_err = 99u;
            check(hipMemcpy(gpu_scr.data(), d_out_tok, sizeof(gpu_scr), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(&gpu_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
                  "gumbel gpu: read screened tokens");
            if (gpu_err != 0u) screened_parity_ok = false;
            for (uint32_t r = 0u; r < kRows; ++r) {
                const uint32_t s = r / kStride;
                const uint32_t st = r - s * kStride;
                const int32_t cpu_tok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                    h_logits.data() + static_cast<std::size_t>(r) * kVocab,
                    kVocab, h_list + r * kHot, kHot,
                    h_ss.temperature[s], h_ss.top_p[s], h_ss.min_p[s], top_k,
                    h_ss.seed[s], h_ss.sample_index[s] + st,
                    h_ss.presence_penalty[s], h_bits.data() + s * kBitWords, kBitWords,
                    h_vtok.data() + s * kStride + 1u, st);
                if (gpu_scr[r] != cpu_tok || cpu_tok < 0) {
                    std::fprintf(stderr, "batch screened mismatch: k=%u r=%u gpu=%d cpu=%d err=%u\n",
                                 top_k, r, gpu_scr[r], cpu_tok, gpu_err);
                    screened_parity_ok = false;
                }
            }

            for (uint32_t step = 0u; step < kDrafts; ++step) {
                auto draft = h_sa;
                draft.rows = kSlots;
                draft.is_draft = 1u;
                draft.draft_step_idx = step;
                for (uint32_t slot = 0u; slot < kSlots; ++slot) {
                    const uint32_t row = slot * kStride + step;
                    check(hipMemcpy(d_logits + slot * kVocab, h_logits.data() + row * kVocab,
                                    kVocab * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                          hipMemcpy(d_hs + draft_list + slot * kHot * sizeof(int32_t),
                                    h_list + row * kHot, kHot * sizeof(int32_t),
                                    hipMemcpyHostToDevice) == hipSuccess,
                          "gumbel gpu: copy matching draft logits and blocks");
                }
                check(hipMemcpy(d_sargs, &draft, sizeof(draft), hipMemcpyHostToDevice) == hipSuccess,
                      "gumbel gpu: prepare draft step");
                for (uint32_t repeat = 0u; repeat < 8u; ++repeat) {
                    check(hipMemsetAsync(d_out_tok, 0xff, kSlots * sizeof(int32_t), nullptr) == hipSuccess,
                          "gumbel gpu: reset draft output");
                    dispatch(co_scr, d_sargs, kSlots, 7u);
                    std::array<int32_t, kSlots> sampled{};
                    check(hipMemcpy(sampled.data(), d_out_tok, sizeof(sampled), hipMemcpyDeviceToHost) == hipSuccess &&
                          hipMemcpy(&gpu_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
                          "gumbel gpu: read draft tokens");
                    for (uint32_t slot = 0u; slot < kSlots; ++slot) {
                        const int32_t expected = gpu_scr[slot * kStride + step];
                        const bool match = gpu_err == 0u && sampled[slot] >= 0 && sampled[slot] == expected;
                        if (!match) {
                            std::fprintf(stderr, "draft/verify mismatch: k=%u step=%u slot=%u repeat=%u "
                                         "draft=%d verify=%d err=%u\n",
                                         top_k, step, slot, repeat, sampled[slot], expected, gpu_err);
                        }
                        check(match, "gumbel gpu: identical draft and verify rows share per-slot noise");
                    }
                }
            }
            check(hipMemcpy(d_sargs, &h_sa, sizeof(h_sa), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_hs, h_hs.data(), hs_bytes, hipMemcpyHostToDevice) == hipSuccess,
                  "gumbel gpu: restore verify inputs");
            dispatch(co_s1, d_sargs, kRows * kParts, 1u);
            dispatch(co_s2, d_sargs, kRows, 2u);
            std::array<int32_t, kRows> gpu_full{};
            check(hipMemcpy(gpu_full.data(), d_out_tok, sizeof(gpu_full), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(&gpu_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
                  "gumbel gpu: read full-vocab tokens");
            if (gpu_err != 0u) full_parity_ok = false;
            for (uint32_t r = 0u; r < kRows; ++r) {
                const uint32_t s = r / kStride;
                const uint32_t st = r - s * kStride;
                const int32_t cpu_tok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                    h_logits.data() + static_cast<std::size_t>(r) * kVocab,
                    kVocab, nullptr, 0u,
                    h_ss.temperature[s], h_ss.top_p[s], h_ss.min_p[s], top_k,
                    h_ss.seed[s], h_ss.sample_index[s] + st,
                    h_ss.presence_penalty[s], h_bits.data() + s * kBitWords, kBitWords,
                    h_vtok.data() + s * kStride + 1u, st);
                if (gpu_full[r] != cpu_tok || cpu_tok < 0) {
                    std::fprintf(stderr, "batch full mismatch: k=%u r=%u gpu=%d cpu=%d err=%u\n",
                                 top_k, r, gpu_full[r], cpu_tok, gpu_err);
                    full_parity_ok = false;
                }
            }
        }
        check(screened_parity_ok, "gumbel gpu: sample_screened matches CPU bit-exact for K=1,20,32,33,64");
        check(full_parity_ok, "gumbel gpu: sample_full_s1+s2 matches CPU bit-exact for K=1,20,32,33,64");

        std::array<int32_t, kSlots> draft_sampled{130, 500};
        const uint32_t h_curpos[kSlots] = {32u, 48u};
        check(hipMemcpy(d_out_tok, draft_sampled.data(), sizeof(draft_sampled), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_curpos, h_curpos, sizeof(h_curpos), hipMemcpyHostToDevice) == hipSuccess,
              "gumbel gpu: upload draft_step inputs");
        mcu::McuBatchMtpDraftStepArgs h_ds{};
        h_ds.verify_tokens = d_vtok;
        h_ds.error_word = d_err;
        h_ds.next_draft_tokens = d_d1tok;
        h_ds.next_draft_positions = d_d1pos;
        h_ds.cur_target_pos = d_curpos;
        h_ds.sampled_tokens = d_out_tok;
        h_ds.active_slots = kSlots;
        h_ds.drafts = kDrafts;
        h_ds.step_idx = 0u;
        h_ds.max_unique = kHot;
        h_ds.verify_stride = kStride;
        check(hipMemcpy(d_dstep, &h_ds, sizeof(h_ds), hipMemcpyHostToDevice) == hipSuccess,
              "gumbel gpu: upload draft_step args");
        dispatch(co_step, d_dstep, 1u, 3u);
        std::array<int32_t, kRows> vtok_after_draft{};
        check(hipMemcpy(vtok_after_draft.data(), d_vtok, sizeof(vtok_after_draft), hipMemcpyDeviceToHost) == hipSuccess,
              "gumbel gpu: read vtok after draft_step");
        check(vtok_after_draft[1] == 130 && vtok_after_draft[4] == 500,
              "gumbel gpu: draft_step consumes sampled_tokens");

        std::array<int32_t, kRows> verify_sampled{130, 260, 777, 888, 390, 999};
        check(hipMemcpy(d_out_tok, verify_sampled.data(), sizeof(verify_sampled), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemset(d_d0args, 0, sizeof(mcu::McuBatchMtpDraftArgs)) == hipSuccess &&
              hipMemset(d_anchor, 0, sizeof(mcu::McuBatchMtpGdnAnchorState)) == hipSuccess &&
              hipMemset(d_rb, 0, sizeof(mcu::McuBatchMtpRollbackArgs)) == hipSuccess &&
              hipMemset(d_ch, 0, sizeof(mcu::McuBatchMtpCopyHiddenArgs)) == hipSuccess,
              "gumbel gpu: upload accept_step inputs");
        *h_aout = mcu::McuBatchMtpAcceptOutput{};
        mcu::McuBatchMtpAcceptArgs h_aa{};
        h_aa.error_word = d_err;
        h_aa.verify_tokens = d_vtok;
        h_aa.verify_positions = d_vpos;
        h_aa.draft0_tokens = d_d0tok;
        h_aa.draft0_positions = d_d0pos;
        h_aa.draft0_row_slot = d_d0sl;
        h_aa.draft0_row_hidden_off = d_d0ho;
        h_aa.draft0_args = d_d0args;
        h_aa.anchor = d_anchor;
        h_aa.rollback_args = d_rb;
        h_aa.copy_hidden_args = d_ch;
        h_aa.output = d_aout;
        h_aa.loop_continue_flag = d_cont;
        h_aa.cur_target_pos = d_curpos;
        h_aa.sampled_tokens = d_out_tok;
        h_aa.sampling = d_sstate;
        h_aa.active_slots = kSlots;
        h_aa.drafts = kDrafts;
        h_aa.verify_stride = kStride;
        h_aa.max_unique = kHot;
        h_aa.max_rounds = 1u;
        for (uint32_t s = 0u; s < kSlots; ++s) {
            h_aa.slot_seq_id[s] = s;
            h_aa.slot_max_target_pos[s] = 1000u;
            h_aa.slot_max_draft_pos[s] = 1000u;
            h_aa.slot_remaining_tokens[s] = 16u;
            h_aa.slot_ignore_eos[s] = 1u;
        }
        check(hipMemcpy(d_aargs, &h_aa, sizeof(h_aa), hipMemcpyHostToDevice) == hipSuccess,
              "gumbel gpu: upload accept_step args");
        dispatch(co_acc, d_aargs, 1u, 4u);

        mcu::McuBatchMtpSlotSamplingState ss_after{};
        std::vector<uint32_t> bits_after(kSlots * kBitWords, 0u);
        check(hipMemcpy(&ss_after, d_sstate, sizeof(ss_after), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(bits_after.data(), d_bits, bits_after.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
              "gumbel gpu: read post-accept sampling state and bitsets");
        check(h_aout->error_code == 0u &&
              h_aout->slot_emitted_count[0] == 3u && h_aout->slot_accepted_drafts[0] == 2u &&
              h_aout->slot_emitted_count[1] == 1u && h_aout->slot_accepted_drafts[1] == 0u,
              "gumbel gpu: accept_step handles full-accept and partial-accept from sampled_tokens");
        check(ss_after.sample_index[0] == 10ull + kStride &&
              ss_after.sample_index[1] == 25ull + kStride,
              "gumbel gpu: sample_index advances by verify_stride on both full and partial accept");
        check(((bits_after[777u >> 5u] >> (777u & 31u)) & 1u) == 1u &&
              ((bits_after[kBitWords + (888u >> 5u)] >> (888u & 31u)) & 1u) == 1u &&
              ((bits_after[kBitWords + (999u >> 5u)] >> (999u & 31u)) & 1u) == 0u,
              "gumbel gpu: presence bitset marks only committed tokens");

        std::vector<float> nan_logits = h_logits;
        nan_logits[12] = std::numeric_limits<float>::quiet_NaN();
        const uint32_t zero_u = 0u;
        check(hipMemcpy(d_logits, nan_logits.data(), nan_logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_err, &zero_u, sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess,
              "gumbel gpu: upload NaN logits");
        dispatch(co_s1, d_sargs, kRows * kParts, 5u);
        dispatch(co_s2, d_sargs, kRows, 6u);
        int32_t nan_tok = 0;
        uint32_t nan_err = 0u;
        check(hipMemcpy(&nan_tok, d_out_tok, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(&nan_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
              "gumbel gpu: read NaN result");
        check(nan_tok == -1 && nan_err == static_cast<uint32_t>(shelf::runtime::ProgramStatus::NUMERIC_ERROR),
              "gumbel gpu: NaN logit fails closed with NUMERIC_ERROR");
    }

    (void)queue.shutdown();
    (void)co_acc.shutdown();
    (void)co_step.shutdown();
    (void)co_s2.shutdown();
    (void)co_s1.shutdown();
    (void)co_scr.shutdown();
    (void)part.shutdown();
    if (h_aout != nullptr) (void)hipHostFree(h_aout);
    for (void* p : allocs) (void)hipFree(p);
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::fprintf(stderr, "No HIP device available\n");
        return 1;
    }
    int dev = 0;
    (void)hipGetDevice(&dev);
    test_shared_wgp_occupancy(dev);
    test_gdn_flush_and_accept_via_fsm(dev);
    test_batch_mtp_draft_fp8_exl3_multilane_parity(dev);
    test_batch_mtp_shadow_ngram_and_burst8_via_fsm(dev);
    test_batch_mtp_gumbel_coupling_kernels_gpu(dev);
    if (g_failed != 0) {
        std::fprintf(stderr, "test_gpu_mcu_batch_mtp_gpu FAILED (%d)\n", g_failed);
        return 1;
    }
    std::printf("test_gpu_mcu_batch_mtp_gpu PASSED\n");
    return 0;
}
