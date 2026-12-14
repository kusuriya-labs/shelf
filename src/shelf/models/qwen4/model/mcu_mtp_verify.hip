#include "mcu_mtp_verify.h"

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/runtime/gpu_mcu/execution/micro_fsm.h>
#include <shelf/runtime/gpu_mcu/infrastructure/aql.h>
#include <shelf/runtime/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

namespace shelf::qwen4 {
namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;
namespace krn = ::shelf::kernel;
using ::shelf::execution::HostExecutionContext;
using ::shelf::execution::McuMtpVerifyTail;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::Program;
using ::shelf::runtime::WeightSlot;

constexpr uint32_t kMtpPlanNodes = 64u;
constexpr uint32_t kMtpSingleStartPc = 46u;
constexpr uint32_t kMtpEndPc = 59u;
constexpr uint32_t kMtpVariants = 14u;
constexpr uint32_t kMtpPtrSlots = 22u;
constexpr uint32_t kMtpVerifyGrid = 128u;
constexpr uint32_t kMtpEmittedRingCap = 512u;

inline std::size_t align_up_256(std::size_t v) noexcept {
    return (v + 255u) & ~std::size_t{255u};
}

inline std::size_t head_screen_unique_count_offset(
    uint32_t rows, uint32_t vocab, uint32_t hidden, uint32_t hot) noexcept {
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t eff_hot = hot > nb ? nb : hot;
    const std::size_t max_picks = static_cast<std::size_t>(rows) * eff_hot;
    const std::size_t max_unique = std::min<std::size_t>(max_picks, nb);
    const bool use_wmma = rows > 4u;
    std::size_t cur = 0u;
    if (!use_wmma) {
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * hidden * sizeof(uint16_t));
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    }
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * nb * sizeof(float));
    cur = align_up_256(cur + max_picks * sizeof(int32_t));
    cur = align_up_256(cur + max_unique * sizeof(int32_t));
    cur = align_up_256(cur + max_unique * sizeof(uint64_t));
    return cur;
}

struct alignas(64) McuMtpVerifyPayload {
    krn::Qwen4_35bMegakernelArgs verify_args{};
    mcu::McuHeadScreenVerifyArgs head_args{};
    mcu::McuMtpAcceptArgs accept_args{};
    mcu::McuMtpRollbackArgs rollback_args{};
    krn::GdnRecurrenceArgs commit_args{};
    mcu::McuMtpCopyHiddenArgs copy_hidden_args{};
    ::shelf::runtime::DeviceRequestDescriptor commit_req{};

    krn::Qwen4_35bMtpDraftArgs draft0_args{};
    mcu::McuHeadScreenVerifyArgs draft0_head_args{};
    mcu::McuMtpDraftStepArgs draft0_step_args{};
    krn::Qwen4_35bMtpDraftArgs draft1_args{};
    mcu::McuHeadScreenVerifyArgs draft1_head_args{};
    mcu::McuMtpDraftStepArgs draft1_step_args{};
    krn::Qwen4_35bMtpDraftArgs draft2_args{};
    mcu::McuHeadScreenVerifyArgs draft2_head_args{};
    mcu::McuMtpDraftStepArgs draft2_step_args{};
    mcu::McuMtpDraftStepArgs bg0_step_args{};
    mcu::McuMtpDraftStepArgs bg1_step_args{};
    mcu::McuMtpDraftStepArgs bg2_step_args{};
    mcu::McuPleGatherArgs ple_gather_args{};

    int32_t verify_tokens_dev[8]{};
    uint32_t verify_positions_dev[8]{};
    int32_t draft0_tokens_dev[8]{};
    uint32_t draft0_positions_dev[8]{};
    int32_t draft1_tokens_dev[8]{};
    uint32_t draft1_positions_dev[8]{};
    int32_t draft2_tokens_dev[8]{};
    uint32_t draft2_positions_dev[8]{};
    uint32_t loop_continue_flag = 0u;
    uint32_t rollback_pending_flag = 0u;
    uint32_t branch_d0_flag = 0u;
    uint32_t branch_d1_flag = 0u;
    ::shelf::runtime::WeightSlot draft_weights_dev[32]{};
    ::shelf::runtime::StaticParameterSlot draft_params_dev[16]{};
};

struct McuMtpVerifyRuntime {
    int device = -1;
    bool initialized = false;
    uint32_t host_epoch = 0u;
    hipStream_t copy_stream = nullptr;
    mcu::GpuMcuCuPartition partition;
    mcu::GpuMcuAqlQueue queue;
    mcu::GpuMcuAqlCodeObject co_verify_rotg4;
    mcu::GpuMcuAqlCodeObject co_verify_bf16;
    mcu::GpuMcuAqlCodeObject co_verify_fp8;
    mcu::GpuMcuAqlCodeObject co_hs_rot_prep;
    mcu::GpuMcuAqlCodeObject co_hs_fwd_r4;
    mcu::GpuMcuAqlCodeObject co_hs_pick;
    mcu::GpuMcuAqlCodeObject co_hs_dedup;
    mcu::GpuMcuAqlCodeObject co_hs_refine_argmax;
    mcu::GpuMcuAqlCodeObject co_rollback;
    mcu::GpuMcuAqlCodeObject co_gdn_commit;
    mcu::GpuMcuAqlCodeObject co_copy_hidden;
    mcu::GpuMcuAqlCodeObject co_mtp_draft;
    mcu::GpuMcuAqlCodeObject co_hs_fwd_r1;
    mcu::GpuMcuAqlCodeObject co_ple_gather;
    mcu::GpuMcuFsm fsm;

    void* vram_kernarg = nullptr;
    uint32_t* output_dummy = nullptr;
    uint64_t* timestamps_dummy = nullptr;
    uint64_t* chain_counter = nullptr;
    mcu::GpuMcuDeviceCompletion* completions = nullptr;
    mcu::McuPlanNode* plan = nullptr;
    mcu::McuKernelVariantDesc* variants = nullptr;
    mcu::GpuMcuRetainedPacket* retained = nullptr;
    mcu::McuKernargSourceDesc* sources = nullptr;
    mcu::McuRuntimeNodeBinding* bindings = nullptr;
    mcu::McuPtrArg* ptr_args = nullptr;
    mcu::GpuMcuFsmRunContext* device_run_ctx = nullptr;
    uint32_t* signals_host = nullptr;
    uint32_t* signals_dev = nullptr;

    McuMtpVerifyPayload* dev_payload = nullptr;
    krn::Qwen4_35bCtrl* dev_ctrl_g124 = nullptr;
    krn::Qwen4_35bCtrl* dev_draft_ctrl = nullptr;
    krn::Qwen4_35bVerifyCtrl* dev_draft_verify_ctrl = nullptr;
    uint8_t* dev_draft_scratch = nullptr;
    ::shelf::bf16_t* dev_draft0_wide_out = nullptr;
    ::shelf::bf16_t* dev_draft1_wide_out = nullptr;
    ::shelf::bf16_t* dev_draft0_final_out = nullptr;
    ::shelf::bf16_t* dev_draft1_final_out = nullptr;
    int8_t* hs_x_codes = nullptr;
    float* hs_x_scales = nullptr;
    void* hs_scratch = nullptr;
    std::size_t hs_scratch_bytes = 0u;
    float* refine_max_val = nullptr;
    int32_t* refine_max_id = nullptr;
    mcu::McuMtpAcceptOutput* host_accept_out = nullptr;
    mcu::McuMtpAcceptOutput* dev_accept_out = nullptr;
    int32_t* host_emitted_ring = nullptr;
    int32_t* dev_emitted_ring = nullptr;
    float* gdn_pp_delta = nullptr;
    float* gdn_pp_k = nullptr;
    float* gdn_pp_a = nullptr;

    Status init(int dev) {
        if (initialized) return Status::make_ok();
        device = dev;
        host_epoch = 0u;
        if (hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) != hipSuccess) {
            return Status::hip_error("hipStreamCreateWithFlags(mcu mtp copy)",
                                     "create failed", __FILE__, __LINE__);
        }
        auto part = mcu::GpuMcuCuPartition::create(dev, 1u);
        if (!part.ok()) { (void)shutdown(); return part.status(); }
        partition = part.release();

        auto q = mcu::GpuMcuAqlQueue::create_with_mask(
            dev, mcu::AqlQueueOwner::GpuMcu, mcu::kAqlDefaultQueueSize,
            partition.hsa_worker_cu_mask_view());
        if (!q.ok()) { (void)shutdown(); return q.status(); }
        queue = q.release();

        const mcu::GpuMcuWorkerImage img_v = mcu::gpu_mcu_qwen4_verify_image();
        const mcu::GpuMcuWorkerImage img_d = mcu::gpu_mcu_qwen4_mtp_draft_image();
        const mcu::GpuMcuWorkerImage img_hs = mcu::gpu_mcu_head_screen_image();
        const mcu::GpuMcuWorkerImage img_mtp = mcu::gpu_mcu_mtp_batch_ops_image();
        const mcu::GpuMcuWorkerImage img_rec = mcu::gpu_mcu_gdn_recurrence_image();
        const mcu::GpuMcuWorkerImage img_ple = mcu::gpu_mcu_ple_gather_image();

        auto r0 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_v.data, img_v.bytes, mcu::kGpuMcuQwen4VerifyRotG4G124Symbol);
        auto r1 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_v.data, img_v.bytes, mcu::kGpuMcuQwen4VerifyBf16G124Symbol);
        auto r2 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenRotatePrepSymbol);
        auto r3 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenFwdR4Symbol);
        auto r4 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenPickSymbol);
        auto r5 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenDedupSymbol);
        auto r6 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenRefineArgmaxSymbol);
        auto r7 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_mtp.data, img_mtp.bytes, mcu::kGpuMcuMtpRollbackFusedSymbol);
        auto r8 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_rec.data, img_rec.bytes, mcu::kGpuMcuGdnCommitCompactLogSymbol);
        auto r9 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_mtp.data, img_mtp.bytes, mcu::kGpuMcuMtpCopyHiddenSymbol);
        auto r10 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_d.data, img_d.bytes, mcu::kGpuMcuQwen4MtpDraftFp8Symbol);
        auto r11 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hs.data, img_hs.bytes, mcu::kGpuMcuHeadScreenFwdR1Symbol);
        auto r12 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_ple.data, img_ple.bytes, mcu::kGpuMcuPleGatherNgram4Symbol);
        auto r13 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_v.data, img_v.bytes, mcu::kGpuMcuQwen4VerifyFp8G124Symbol);
        if (!r0.ok() || !r1.ok() || !r2.ok() || !r3.ok() || !r4.ok() ||
            !r5.ok() || !r6.ok() || !r7.ok() || !r8.ok() || !r9.ok() ||
            !r10.ok() || !r11.ok() || !r12.ok() || !r13.ok()) {
            (void)shutdown();
            return Status::invalid_state("failed to load MTP GPU-MCU HSACO kernels",
                                         __FILE__, __LINE__);
        }
        co_verify_rotg4 = r0.release();
        co_verify_bf16 = r1.release();
        co_hs_rot_prep = r2.release();
        co_hs_fwd_r4 = r3.release();
        co_hs_pick = r4.release();
        co_hs_dedup = r5.release();
        co_hs_refine_argmax = r6.release();
        co_rollback = r7.release();
        co_gdn_commit = r8.release();
        co_copy_hidden = r9.release();
        co_mtp_draft = r10.release();
        co_hs_fwd_r1 = r11.release();
        co_ple_gather = r12.release();
        co_verify_fp8 = r13.release();

        constexpr uint32_t kKernargSlots = 64u;
        constexpr std::size_t kSlotStride = 512u;
        hs_scratch_bytes = krn::head_screen_scratch_bytes(8u, 262144u, 4096u, 64u);
        if (hs_scratch_bytes < 512u * 1024u) hs_scratch_bytes = 512u * 1024u;

        if (hipMalloc(&vram_kernarg, kSlotStride * kKernargSlots) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&output_dummy), 16u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&timestamps_dummy), 64u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&chain_counter), 2u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&completions), 4u * sizeof(mcu::GpuMcuDeviceCompletion)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&plan), kMtpPlanNodes * sizeof(mcu::McuPlanNode)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&variants), kMtpVariants * sizeof(mcu::McuKernelVariantDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&retained), kMtpVariants * sizeof(mcu::GpuMcuRetainedPacket)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&sources), kMtpPlanNodes * sizeof(mcu::McuKernargSourceDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&bindings), kMtpPlanNodes * sizeof(mcu::McuRuntimeNodeBinding)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&ptr_args), kMtpPtrSlots * sizeof(mcu::McuPtrArg)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&device_run_ctx), sizeof(mcu::GpuMcuFsmRunContext)) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&signals_host), 8u * sizeof(uint32_t),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&signals_dev),
                                    signals_host, 0u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_payload), sizeof(McuMtpVerifyPayload)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_ctrl_g124), sizeof(krn::Qwen4_35bCtrl)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_draft_ctrl), sizeof(krn::Qwen4_35bCtrl)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_draft_verify_ctrl), sizeof(krn::Qwen4_35bVerifyCtrl)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_draft_scratch), krn::kQwen4_35bMtpScratchBytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_draft0_wide_out), 4u * krn::kQwen4_35bWidth * sizeof(::shelf::bf16_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_draft1_wide_out), 4u * krn::kQwen4_35bWidth * sizeof(::shelf::bf16_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_draft0_final_out), krn::kQwen4_35bHidden * sizeof(::shelf::bf16_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_draft1_final_out), krn::kQwen4_35bHidden * sizeof(::shelf::bf16_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&hs_x_codes), 8u * 4096u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&hs_x_scales), 8u * 32u * sizeof(float)) != hipSuccess ||
            hipMalloc(&hs_scratch, hs_scratch_bytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&refine_max_val), 8u * 256u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&refine_max_id), 8u * 256u * sizeof(int32_t)) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&host_accept_out), sizeof(mcu::McuMtpAcceptOutput),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_accept_out),
                                    host_accept_out, 0u) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&host_emitted_ring), kMtpEmittedRingCap * sizeof(int32_t),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_emitted_ring),
                                    host_emitted_ring, 0u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&gdn_pp_delta), 32u * 8u * 4096u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&gdn_pp_k), 32u * 8u * 4096u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&gdn_pp_a), 32u * 8u * 32u * sizeof(float)) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(mcu mtp verify runtime)", "allocation failed",
                                     __FILE__, __LINE__);
        }

        (void)hipMemsetAsync(vram_kernarg, 0, kSlotStride * kKernargSlots, copy_stream);
        (void)hipMemsetAsync(output_dummy, 0, 16u * sizeof(uint32_t), copy_stream);
        (void)hipMemsetAsync(timestamps_dummy, 0, 64u * sizeof(uint64_t), copy_stream);
        (void)hipMemsetAsync(chain_counter, 0, 2u * sizeof(uint64_t), copy_stream);
        (void)hipMemsetAsync(completions, 0, 4u * sizeof(mcu::GpuMcuDeviceCompletion), copy_stream);
        (void)hipMemsetAsync(device_run_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext), copy_stream);
        (void)hipMemsetAsync(dev_ctrl_g124, 0, sizeof(krn::Qwen4_35bCtrl), copy_stream);
        (void)hipMemsetAsync(dev_draft_ctrl, 0, sizeof(krn::Qwen4_35bCtrl), copy_stream);
        (void)hipMemsetAsync(dev_draft_verify_ctrl, 0, sizeof(krn::Qwen4_35bVerifyCtrl), copy_stream);
        std::memset(signals_host, 0, 8u * sizeof(uint32_t));
        *host_accept_out = mcu::McuMtpAcceptOutput{};

        std::array<mcu::McuPtrArg, kMtpPtrSlots> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<uint64_t>(&dev_payload->verify_args);
        h_ptrs[1].ptr = reinterpret_cast<uint64_t>(&dev_payload->head_args);
        h_ptrs[2].ptr = reinterpret_cast<uint64_t>(&dev_payload->accept_args);
        h_ptrs[3].ptr = reinterpret_cast<uint64_t>(&dev_payload->rollback_args);
        h_ptrs[4].ptr = reinterpret_cast<uint64_t>(&dev_payload->commit_args);
        h_ptrs[5].ptr = reinterpret_cast<uint64_t>(&dev_payload->copy_hidden_args);
        h_ptrs[6].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_args);
        h_ptrs[7].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_head_args);
        h_ptrs[8].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_step_args);
        h_ptrs[9].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_args);
        h_ptrs[10].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_head_args);
        h_ptrs[11].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_step_args);
        h_ptrs[12].ptr = reinterpret_cast<uint64_t>(&dev_payload->ple_gather_args);
        h_ptrs[13].ptr = reinterpret_cast<uint64_t>(&dev_payload->loop_continue_flag);
        h_ptrs[14].ptr = reinterpret_cast<uint64_t>(&dev_payload->bg0_step_args);
        h_ptrs[15].ptr = reinterpret_cast<uint64_t>(&dev_payload->bg1_step_args);
        h_ptrs[16].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft2_args);
        h_ptrs[17].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft2_head_args);
        h_ptrs[18].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft2_step_args);
        h_ptrs[19].ptr = reinterpret_cast<uint64_t>(&dev_payload->bg2_step_args);
        h_ptrs[20].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_d0_flag);
        h_ptrs[21].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_d1_flag);

        std::array<mcu::McuPlanNode, kMtpPlanNodes> h_plan{};
        std::array<mcu::McuKernargSourceDesc, kMtpPlanNodes> h_srcs{};
        std::array<mcu::McuRuntimeNodeBinding, kMtpPlanNodes> h_bind{};

        auto set_src = [&](uint32_t pc, uint32_t ptr_idx) {
            h_srcs[pc] = mcu::McuKernargSourceDesc{
                reinterpret_cast<uint64_t>(ptr_args + ptr_idx),
                sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        };
        const uint32_t kHwBar = mcu::kMcuNodeDispatch;
        const uint32_t kHwBarSig =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
        auto def = [&](uint32_t pc, uint16_t var_id, uint32_t flags, int32_t ptr_idx,
                       uint16_t next_pc = 0xFFFFu) {
            h_plan[pc].variant_id = var_id;
            h_plan[pc].completion_slot = 0u;
            h_plan[pc].flags = flags;
            h_plan[pc].next = (next_pc == 0xFFFFu) ? static_cast<uint16_t>(pc + 1u) : next_pc;
            if (ptr_idx >= 0) set_src(pc, static_cast<uint32_t>(ptr_idx));
            h_bind[pc].enabled = 1u;
            h_bind[pc].variant_id = var_id;
            h_bind[pc].variant_override = 0xFFFFFFFFu;
            h_bind[pc].workgroup_count_x = 1u;
            h_bind[pc].workgroup_count_y = 1u;
            h_bind[pc].workgroup_count_z = 1u;
        };

        def(0u, 10u, kHwBar, 6);
        def(1u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 14, 3u);
        def(2u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(3u, 2u, kHwBar, 7);
        def(4u, 11u, kHwBar, 7);
        def(5u, 4u, kHwBar, 7);
        def(6u, 6u, kHwBarSig, 7);
        def(7u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(8u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 8);
        def(9u, 29u, mcu::kMcuNodeMtpLoopBranch, 20, 10u);

        def(10u, 10u, kHwBar, 9);
        def(11u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 15, 13u);
        def(12u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(13u, 2u, kHwBar, 10);
        def(14u, 11u, kHwBar, 10);
        def(15u, 4u, kHwBar, 10);
        def(16u, 6u, kHwBarSig, 10);
        def(17u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(18u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 11);
        def(19u, 29u, mcu::kMcuNodeMtpLoopBranch, 21, 20u);

        def(20u, 10u, kHwBar, 16);
        def(21u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 19, 23u);
        def(22u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(23u, 2u, kHwBar, 17);
        def(24u, 11u, kHwBar, 17);
        def(25u, 4u, kHwBar, 17);
        def(26u, 6u, kHwBarSig, 17);
        def(27u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(28u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 18);

        def(29u, 0u, kHwBar, 0, 31u);
        def(30u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(31u, 2u, kHwBar, 1);
        def(32u, 3u, kHwBar, 1);
        def(33u, 4u, kHwBar, 1);
        def(34u, 5u, kHwBar, 1);
        def(35u, 6u, kHwBarSig, 1);
        def(36u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(37u, 0u, mcu::kMcuNodeInWgpMtpAccept, 2);
        def(38u, 0u, mcu::kMcuNodeMtpLoopBranch, 13, 39u);
        def(39u, 7u, kHwBar, 3);
        def(40u, 8u, kHwBar, 4);
        def(41u, 9u, kHwBarSig, 5);
        def(42u, 0u, mcu::kMcuNodeWaitChain, -1, kMtpEndPc);
        def(43u, 0u, mcu::kMcuNodeEnd, -1);
        def(44u, 0u, mcu::kMcuNodeEnd, -1);
        def(45u, 0u, mcu::kMcuNodeEnd, -1);

        def(46u, 0u, kHwBar, 0, 48u);
        def(47u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(48u, 2u, kHwBar, 1);
        def(49u, 3u, kHwBar, 1);
        def(50u, 4u, kHwBar, 1);
        def(51u, 5u, kHwBar, 1);
        def(52u, 6u, kHwBarSig, 1);
        def(53u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(54u, 0u, mcu::kMcuNodeInWgpMtpAccept, 2);
        def(55u, 7u, kHwBar, 3);
        def(56u, 8u, kHwBar, 4);
        def(57u, 9u, kHwBarSig, 5);
        def(58u, 0u, mcu::kMcuNodeWaitChain, -1, kMtpEndPc);
        h_plan[kMtpEndPc].flags = mcu::kMcuNodeEnd;
        h_bind[kMtpEndPc].enabled = 1u;

        const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kMtpVariants> h_vars{
            mcu::make_kernel_variant(0u, co_verify_rotg4.metadata(), 0u, 256u, kMtpVerifyGrid, wp),
            mcu::make_kernel_variant(1u, co_verify_bf16.metadata(), 0u, 256u, kMtpVerifyGrid, wp),
            mcu::make_kernel_variant(2u, co_hs_rot_prep.metadata(), 0u, 128u, 3u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 16u, 1u),
            mcu::make_kernel_variant(3u, co_hs_fwd_r4.metadata(), 0u, 128u, 1940u, wp),
            mcu::make_kernel_variant(4u, co_hs_pick.metadata(), 0u, 512u, 3u, wp),
            mcu::make_kernel_variant(5u, co_hs_dedup.metadata(), 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(6u, co_hs_refine_argmax.metadata(), 0u, 256u, 96u, wp),
            mcu::make_kernel_variant(7u, co_rollback.metadata(), 0u, 256u, 80u, wp),
            mcu::make_kernel_variant(8u, co_gdn_commit.metadata(), 0u, 128u, 128u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 30u),
            mcu::make_kernel_variant(9u, co_copy_hidden.metadata(), 0u, 256u, 16u, wp),
            mcu::make_kernel_variant(10u, co_mtp_draft.metadata(), 0u, 256u, kMtpVerifyGrid, wp),
            mcu::make_kernel_variant(11u, co_hs_fwd_r1.metadata(), 0u, 128u, 1940u, wp),
            mcu::make_kernel_variant(12u, co_ple_gather.metadata(), 0u, 256u, 2u, wp),
            mcu::make_kernel_variant(13u, co_verify_fp8.metadata(), 0u, 256u, kMtpVerifyGrid, wp),
        };
        std::array<mcu::GpuMcuRetainedPacket, kMtpVariants> h_ret{};
        for (uint32_t i = 0u; i < kMtpVariants; ++i) h_ret[i] = h_vars[i].packet;

        if (hipMemcpyAsync(ptr_args, h_ptrs.data(), sizeof(h_ptrs),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(plan, h_plan.data(), sizeof(h_plan),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(variants, h_vars.data(), sizeof(h_vars),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(retained, h_ret.data(), sizeof(h_ret),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(sources, h_srcs.data(), sizeof(h_srcs),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(bindings, h_bind.data(), sizeof(h_bind),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipStreamSynchronize(copy_stream) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMemcpyAsync(mcu mtp tables)", "upload failed",
                                     __FILE__, __LINE__);
        }

        auto f = mcu::GpuMcuFsm::create_aql(dev, partition.hsa_control_cu_mask_view());
        if (!f.ok()) { (void)shutdown(); return f.status(); }
        fsm = f.release();

        mcu::GpuMcuFsmConfig cfg{};
        cfg.queue = queue.device_queue_view();
        cfg.plan = plan;
        cfg.node_count = kMtpPlanNodes;
        cfg.plan_id = 0x4d545034u;
        cfg.variants = variants;
        cfg.variant_count = kMtpVariants;
        cfg.runtime_node_bindings = bindings;
        cfg.runtime_node_binding_count = kMtpPlanNodes;
        cfg.kernarg_sources = sources;
        cfg.kernarg_source_count = kMtpPlanNodes;
        cfg.retained = retained;
        cfg.retained_count = kMtpVariants;
        cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_kernarg);
        cfg.kernarg_slot_stride = kSlotStride;
        cfg.kernarg_slot_count = kKernargSlots;
        cfg.completions = completions;
        cfg.completion_count = 4u;
        cfg.output_base = reinterpret_cast<uint64_t>(output_dummy);
        cfg.timestamps_base = reinterpret_cast<uint64_t>(timestamps_dummy);
        cfg.template_source = 1u;
        cfg.lds_budget_bytes = 2048u;
        cfg.barrier = 1u;
        cfg.prepared_enabled = 1u;
        cfg.idle_sleep = 1u;
        cfg.chain_enabled = 1u;
        cfg.chain_counter = chain_counter;
        cfg.chain_max_rows = 32u;
        cfg.active_rows = 1u;
        cfg.queue_ahead_depth = 32u;
        cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::coalesce);
        cfg.doorbell_batch = 8u;
        cfg.start_signal = signals_dev + 0;
        cfg.done_signal = signals_dev + 1;
        cfg.result_code = signals_dev + 2;
        cfg.external_active_rows = signals_dev + 3;
        cfg.external_pc_range = signals_dev + 4;
        cfg.device_run_ctx = device_run_ctx;
        cfg.external_signal_agent_scope = 0u;

        if (const Status st = fsm.configure(cfg); !st.ok()) {
            (void)shutdown();
            return st;
        }
        if (const Status st = fsm.start(); !st.ok()) {
            (void)shutdown();
            return st;
        }
        initialized = true;
        return Status::make_ok();
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        auto note = [&](Status s) { if (!s.ok() && first.ok()) first = s; };
        if (fsm.valid()) note(fsm.shutdown());
        if (copy_stream != nullptr) {
            if (hipStreamDestroy(copy_stream) != hipSuccess) {
                note(Status::hip_error("hipStreamDestroy(mcu mtp copy)", "destroy failed",
                                       __FILE__, __LINE__));
            }
            copy_stream = nullptr;
        }
        auto free_dev = [](auto*& p) {
            if (p != nullptr) {
                (void)hipFree(p);
                p = nullptr;
            }
        };
        free_dev(vram_kernarg);
        free_dev(output_dummy);
        free_dev(timestamps_dummy);
        free_dev(chain_counter);
        free_dev(completions);
        free_dev(plan);
        free_dev(variants);
        free_dev(retained);
        free_dev(sources);
        free_dev(bindings);
        free_dev(ptr_args);
        free_dev(device_run_ctx);
        free_dev(dev_payload);
        free_dev(dev_ctrl_g124);
        free_dev(dev_draft_ctrl);
        free_dev(dev_draft_verify_ctrl);
        free_dev(dev_draft_scratch);
        free_dev(dev_draft0_wide_out);
        free_dev(dev_draft1_wide_out);
        free_dev(dev_draft0_final_out);
        free_dev(dev_draft1_final_out);
        free_dev(hs_x_codes);
        free_dev(hs_x_scales);
        free_dev(hs_scratch);
        free_dev(refine_max_val);
        free_dev(refine_max_id);
        free_dev(gdn_pp_delta);
        free_dev(gdn_pp_k);
        free_dev(gdn_pp_a);
        if (signals_host != nullptr) {
            (void)hipHostFree(signals_host);
            signals_host = nullptr;
            signals_dev = nullptr;
        }
        if (host_accept_out != nullptr) {
            (void)hipHostFree(host_accept_out);
            host_accept_out = nullptr;
            dev_accept_out = nullptr;
        }
        if (host_emitted_ring != nullptr) {
            (void)hipHostFree(host_emitted_ring);
            host_emitted_ring = nullptr;
            dev_emitted_ring = nullptr;
        }
        note(co_verify_fp8.shutdown());
        note(co_ple_gather.shutdown());
        note(co_hs_fwd_r1.shutdown());
        note(co_mtp_draft.shutdown());
        note(co_copy_hidden.shutdown());
        note(co_gdn_commit.shutdown());
        note(co_rollback.shutdown());
        note(co_hs_refine_argmax.shutdown());
        note(co_hs_dedup.shutdown());
        note(co_hs_pick.shutdown());
        note(co_hs_fwd_r4.shutdown());
        note(co_hs_rot_prep.shutdown());
        note(co_verify_bf16.shutdown());
        note(co_verify_rotg4.shutdown());
        note(queue.shutdown());
        note(partition.shutdown());
        initialized = false;
        device = -1;
        host_epoch = 0u;
        return first;
    }

    ~McuMtpVerifyRuntime() { (void)shutdown(); }
};

std::mutex g_mcu_mtp_mutex;
std::array<std::unique_ptr<McuMtpVerifyRuntime>, 8> g_mcu_mtp_runtimes;

Result<McuMtpVerifyRuntime*> acquire_mtp_runtime(int device) {
    std::lock_guard<std::mutex> lock(g_mcu_mtp_mutex);
    if (device < 0 || static_cast<size_t>(device) >= g_mcu_mtp_runtimes.size()) {
        return Status::invalid_argument("invalid device for mcu mtp verify", __FILE__, __LINE__);
    }
    auto& slot = g_mcu_mtp_runtimes[static_cast<size_t>(device)];
    if (!slot) slot = std::make_unique<McuMtpVerifyRuntime>();
    if (!slot->initialized) {
        const Status st = slot->init(device);
        if (!st.ok()) return st;
    }
    return slot.get();
}

bool populate_draft_weight_indices(const McuMtpVerifyTail& tail,
                                   const ::shelf::runtime::WeightSlot* dev_w,
                                   const ::shelf::runtime::StaticParameterSlot* dev_p,
                                   krn::Qwen4_35bMtpDraftArgs& d) noexcept {
    if (tail.draft_weights_host == nullptr || tail.draft_params_host == nullptr ||
        tail.draft_param_count < 7u || tail.draft_param_count > 16u ||
        tail.draft_weight_count < 20u || tail.draft_weight_count > 32u) {
        return false;
    }
    const WeightSlot* hw = tail.draft_weights_host;
    const uint32_t nw = tail.draft_weight_count;
    const bool has_shared = (nw == 24u);
    if (!has_shared && nw != 20u) return false;
    d.weights = dev_w;
    d.params = dev_p;
    d.w_embed = 0u;
    d.w_fc_hidden = 2u;
    d.w_fc_embed = 3u;
    d.w_q = 4u;
    d.w_k = 5u;
    d.w_v = 6u;
    d.w_o = 7u;
    d.w_router = 8u;
    uint32_t cur = 9u;
    if (has_shared) {
        d.w_shared_gate = cur++;
        d.w_shared_gate_proj = cur++;
        d.w_shared_up_proj = cur++;
        d.w_shared_down_proj = cur++;
    } else {
        d.w_shared_gate = ::shelf::runtime::kNoWeight;
        d.w_shared_gate_proj = ::shelf::runtime::kNoWeight;
        d.w_shared_up_proj = ::shelf::runtime::kNoWeight;
        d.w_shared_down_proj = ::shelf::runtime::kNoWeight;
    }
    d.w_gate_experts = cur++;
    d.w_up_experts = cur++;
    d.w_down_experts = cur++;
    d.w_attn_hc_down = cur++;
    d.w_attn_hc_up = cur++;
    d.w_attn_hc_inject = cur++;
    d.w_mlp_hc_down = cur++;
    d.w_mlp_hc_up = cur++;
    d.w_mlp_hc_inject = cur++;
    d.w_mixer_down = cur++;
    d.w_mixer_up = cur++;
    if (cur != nw) return false;
    if (hw[d.w_fc_hidden].rows != krn::kQwen4_35bHidden ||
        hw[d.w_fc_embed].rows != krn::kQwen4_35bHidden ||
        hw[d.w_q].rows != 8192u || hw[d.w_k].rows != 512u ||
        hw[d.w_v].rows != 512u || hw[d.w_o].rows != krn::kQwen4_35bHidden ||
        hw[d.w_router].rows != krn::kQwen4_35bExperts ||
        hw[d.w_attn_hc_down].rows != 256u || hw[d.w_mixer_down].rows != 256u) {
        return false;
    }
    d.p_enorm = 0u;
    d.p_hnorm = 1u;
    d.p_attn_hc_norm = 2u;
    d.p_mlp_hc_norm = 3u;
    d.p_q_norm = 4u;
    d.p_k_norm = 5u;
    d.p_mixer_norm = 6u;
    return true;
}

}

bool mcu_mtp_verify_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_MCU_MTP");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

Status warmup_qwen4_35b_mcu_mtp_verify(int device) {
    if (!mcu_mtp_verify_enabled()) return Status::make_ok();
    auto rt_res = acquire_mtp_runtime(device);
    return rt_res.ok() ? Status::make_ok() : rt_res.status();
}

Status shutdown_qwen4_35b_mcu_mtp_verify() noexcept {
    std::lock_guard<std::mutex> lock(g_mcu_mtp_mutex);
    Status first = Status::make_ok();
    for (auto& rt : g_mcu_mtp_runtimes) {
        if (rt) {
            Status s = rt->shutdown();
            if (!s.ok() && first.ok()) first = s;
            rt.reset();
        }
    }
    return first;
}

Result<bool> try_launch_qwen4_35b_mcu_mtp_verify(
    const Program& program,
    size_t tail_begin,
    const krn::Qwen4_35bMegakernelArgs& base_verify_args,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    McuMtpVerifyTail* tail = ctx.mcu_mtp_tail;
    if (!mcu_mtp_verify_enabled() || tail == nullptr || ctx.capturing_graph ||
        ctx.tp_active || ctx.tp_size > 1u ||
        ctx.actual_rows < 2u || ctx.actual_rows > 4u ||
        ctx.actual_rows != tail->drafts + 1u ||
        ctx.actual_outputs != ctx.actual_rows ||
        ctx.head_screen_codes == nullptr || ctx.head_screen_scales == nullptr ||
        ctx.head_screen_source == nullptr ||
        ctx.head_screen_mode != krn::HeadScreenMode::Bit3 ||
        (base_verify_args.kv_dtype != krn::KVCacheDType::ROTG4 &&
         base_verify_args.kv_dtype != krn::KVCacheDType::BF16 &&
         base_verify_args.kv_dtype != krn::KVCacheDType::FP8_E4M3)) {
        return false;
    }

    const WeightSlot* lm_w = nullptr;
    for (size_t i = tail_begin; i < program.dispatches.size(); ++i) {
        const auto& d = program.dispatches[i];
        if (d.kernel_id == KernelId::LINEAR_EXL3_INT8 &&
            d.weight_index < ctx.weight_count &&
            ctx.weights[d.weight_index].payload.exl3.codes == ctx.head_screen_source) {
            lm_w = &ctx.weights[d.weight_index];
            break;
        }
    }
    if (lm_w == nullptr || lm_w->payload.exl3.ka != 6u || lm_w->payload.exl3.half_rate != 0u ||
        lm_w->rows == 0u || (lm_w->rows % 128u) != 0u ||
        lm_w->cols != krn::kQwen4_35bHidden ||
        lm_w->payload.exl3.suh == nullptr || lm_w->payload.exl3.svh == nullptr) {
        return false;
    }

    const bool auto_loop = tail->autonomous_loop && (tail->drafts == 2u || tail->drafts == 3u);
    if (auto_loop) {
        if (tail->draft0_rows == 0u || tail->draft0_rows > 4u ||
            tail->draft_fp8_k_pool == nullptr || tail->draft_fp8_v_pool == nullptr ||
            tail->draft_fp8_k_scale_pool == nullptr || tail->draft_fp8_v_scale_pool == nullptr ||
            tail->draft_block_table_dev == nullptr || tail->draft_page_tokens == 0u ||
            tail->hidden_cache_dst == nullptr) {
            return false;
        }
        if (base_verify_args.ple_external != nullptr && !tail->has_ple_gather) {
            return false;
        }
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    auto rt_res = acquire_mtp_runtime(device);
    if (!rt_res.ok()) return rt_res.status();
    McuMtpVerifyRuntime* rt = rt_res.value();

    const uint32_t rows = ctx.actual_rows;
    const uint32_t vocab = lm_w->rows;
    const uint32_t hidden = lm_w->cols;
    const uint32_t hot = std::min(ctx.head_screen_hot, vocab / 128u);
    if (hot == 0u) return false;
    static const uint32_t draft_hot_cap = [] {
        const char* env = std::getenv("SHELF_MCU_DRAFT_HOT");
        if (env != nullptr && env[0] != '\0') {
            const unsigned long v = std::strtoul(env, nullptr, 10);
            if (v >= 4u && v <= 64u) return static_cast<uint32_t>(v);
        }
        return 16u;
    }();
    const uint32_t draft_hot = std::min(hot, draft_hot_cap);
    const uint32_t max_unique = std::min(rows * hot, vocab / 128u);
    if (max_unique > 256u) return false;
    const std::size_t need_scratch = krn::head_screen_scratch_bytes(rows, vocab, hidden, hot);
    if (need_scratch == 0u || need_scratch > rt->hs_scratch_bytes) return false;

    McuMtpVerifyPayload p{};
    p.verify_args = base_verify_args;
    p.verify_args.ctrl = rt->dev_ctrl_g124;

    if (auto_loop) {
        p.verify_tokens_dev[0] = tail->initial_pending_token;
        for (uint32_t i = 0u; i <= tail->drafts; ++i) {
            p.verify_positions_dev[i] = tail->cur_target_pos + i;
        }
        for (uint32_t i = 0u; i < tail->draft0_rows && i < 4u; ++i) {
            p.draft0_tokens_dev[i] = tail->draft0_tokens[i];
            p.draft0_positions_dev[i] = tail->draft0_positions[i];
        }
        p.verify_args.token_ids = rt->dev_payload->verify_tokens_dev;
        p.verify_args.positions = rt->dev_payload->verify_positions_dev;
        p.verify_args.rope_positions = rt->dev_payload->verify_positions_dev;

        for (uint32_t i = 0u; i < tail->draft_weight_count && i < 32u; ++i) {
            p.draft_weights_dev[i] = tail->draft_weights_host[i];
        }
        for (uint32_t i = 0u; i < tail->draft_param_count && i < 16u; ++i) {
            p.draft_params_dev[i] = tail->draft_params_host[i];
        }
        auto fill_draft_base = [&](krn::Qwen4_35bMtpDraftArgs& da) -> bool {
            if (!populate_draft_weight_indices(
                    *tail, rt->dev_payload->draft_weights_dev,
                    rt->dev_payload->draft_params_dev, da)) {
                return false;
            }
            da.scratch = rt->dev_draft_scratch;
            da.ctrl = rt->dev_draft_ctrl;
            da.verify_ctrl = rt->dev_draft_verify_ctrl;
            da.fp8_k_pool = tail->draft_fp8_k_pool;
            da.fp8_v_pool = tail->draft_fp8_v_pool;
            da.fp8_k_scale_pool = tail->draft_fp8_k_scale_pool;
            da.fp8_v_scale_pool = tail->draft_fp8_v_scale_pool;
            da.block_table = tail->draft_block_table_dev;
            da.block_table_stride = tail->draft_block_table_stride;
            da.num_pages = tail->draft_num_pages;
            da.page_tokens = tail->draft_page_tokens;
            da.sink_tokens = tail->draft_sink_tokens;
            da.window_tokens = tail->draft_window_tokens;
            da.kv_valid_from = tail->draft_kv_valid_from;
            da.sink_valid = tail->draft_sink_valid;
            da.rope_inv_freq = base_verify_args.rope_inv_freq;
            da.rope_has_inv_freq = base_verify_args.rope_has_inv_freq;
            da.rope_theta = base_verify_args.rope_theta;
            da.rope_attention_factor = base_verify_args.rope_attention_factor;
            da.eps = base_verify_args.eps;
            return true;
        };
        if (!fill_draft_base(p.draft0_args) || !fill_draft_base(p.draft1_args) ||
            !fill_draft_base(p.draft2_args)) {
            return false;
        }
        p.draft0_args.token_ids = rt->dev_payload->draft0_tokens_dev;
        p.draft0_args.positions = rt->dev_payload->draft0_positions_dev;
        p.draft0_args.hidden_in = static_cast<const ::shelf::bf16_t*>(tail->hidden_cache_dst);
        p.draft0_args.wide_hidden_out = rt->dev_draft0_wide_out;
        p.draft0_args.final_hidden_out = rt->dev_draft0_final_out;
        p.draft0_args.rows = tail->draft0_rows;

        p.draft1_args.token_ids = rt->dev_payload->draft1_tokens_dev;
        p.draft1_args.positions = rt->dev_payload->draft1_positions_dev;
        p.draft1_args.hidden_in = rt->dev_draft0_wide_out;
        p.draft1_args.wide_hidden_out = rt->dev_draft1_wide_out;
        p.draft1_args.final_hidden_out = rt->dev_draft1_final_out;
        p.draft1_args.rows = 1u;

        p.draft2_args.token_ids = rt->dev_payload->draft2_tokens_dev;
        p.draft2_args.positions = rt->dev_payload->draft2_positions_dev;
        p.draft2_args.hidden_in = rt->dev_draft1_wide_out;
        p.draft2_args.wide_hidden_out = rt->dev_draft0_wide_out;
        p.draft2_args.final_hidden_out = rt->dev_draft0_final_out;
        p.draft2_args.rows = 1u;

        auto fill_draft_head = [&](mcu::McuHeadScreenVerifyArgs& ha, const ::shelf::bf16_t* hptr) {
            ha.hidden = hptr;
            ha.suh = static_cast<const uint16_t*>(lm_w->payload.exl3.suh);
            ha.screen_codes = ctx.head_screen_codes;
            ha.screen_scales = ctx.head_screen_scales;
            ha.trellis = static_cast<const uint16_t*>(lm_w->payload.exl3.codes);
            ha.svh = static_cast<const uint16_t*>(lm_w->payload.exl3.svh);
            ha.x_codes = rt->hs_x_codes;
            ha.x_scales = rt->hs_x_scales;
            ha.scratch = rt->hs_scratch;
            ha.refine_max_val = rt->refine_max_val;
            ha.refine_max_id = rt->refine_max_id;
            ha.rows = 1u;
            ha.vocab = vocab;
            ha.hidden_size = hidden;
            ha.input_stride = hidden;
            ha.code_stride = hidden;
            ha.scale_stride = hidden >> 7u;
            ha.hot = draft_hot;
            ha.max_unique = draft_hot;
        };
        fill_draft_head(p.draft0_head_args, rt->dev_draft0_final_out);
        fill_draft_head(p.draft1_head_args, rt->dev_draft1_final_out);
        fill_draft_head(p.draft2_head_args, rt->dev_draft0_final_out);

        static const bool dyn_k_enabled = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_DYN_K");
            return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
        }();
        static const float dyn_k_th1 = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_TH1");
            return (env != nullptr && env[0] != '\0') ? std::strtof(env, nullptr) : 1.0f;
        }();
        static const float dyn_k_th3 = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_TH3");
            return (env != nullptr && env[0] != '\0') ? std::strtof(env, nullptr) : 3.0f;
        }();

        const std::size_t uc_off1 = head_screen_unique_count_offset(1u, vocab, hidden, draft_hot);
        const auto* uc1_ptr =
            reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rt->hs_scratch) + uc_off1);
        const uint32_t* verify_uc_ptrs[4]{};
        for (uint32_t r = 1u; r <= 4u; ++r) {
            const std::size_t uo = head_screen_unique_count_offset(r, vocab, hidden, hot);
            verify_uc_ptrs[r - 1u] =
                reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rt->hs_scratch) + uo);
        }
        const bool run_ple_auto = tail->has_ple_gather && base_verify_args.ple_external != nullptr;

        auto fill_step_common = [&](mcu::McuMtpDraftStepArgs& sa) {
            sa.refine_max_val = rt->refine_max_val;
            sa.refine_max_id = rt->refine_max_id;
            sa.unique_count = uc1_ptr;
            sa.verify_tokens_dev = rt->dev_payload->verify_tokens_dev;
            sa.verify_positions_dev = rt->dev_payload->verify_positions_dev;
            sa.ple_gather_args = run_ple_auto ? &rt->dev_payload->ple_gather_args : nullptr;
            sa.verify_rows_ptr = &rt->dev_payload->verify_args.rows;
            sa.head_rows_ptr = &rt->dev_payload->head_args.rows;
            sa.accept_args = &rt->dev_payload->accept_args;
            for (uint32_t r = 0u; r < 4u; ++r) sa.verify_uc_ptrs[r] = verify_uc_ptrs[r];
            sa.max_unique = draft_hot;
            sa.verify_rot_pc = 31u;
            sa.verify_pick_pc = 33u;
            sa.verify_refine_pc = 35u;
            sa.verify_hot = hot;
            sa.verify_max_unique = max_unique;
            sa.max_drafts = tail->drafts;
            sa.dyn_k_enabled = dyn_k_enabled ? 1u : 0u;
        };

        fill_step_common(p.draft0_step_args);
        p.draft0_step_args.cur_draft_args = &rt->dev_payload->draft0_args;
        p.draft0_step_args.next_draft_args = &rt->dev_payload->draft1_args;
        p.draft0_step_args.next_draft_tokens_dev = rt->dev_payload->draft1_tokens_dev;
        p.draft0_step_args.next_draft_positions_dev = rt->dev_payload->draft1_positions_dev;
        p.draft0_step_args.branch_flag_ptr = &rt->dev_payload->branch_d0_flag;
        p.draft0_step_args.step_idx = 0u;
        p.draft0_step_args.margin_thresh = dyn_k_th1;

        fill_step_common(p.draft1_step_args);
        p.draft1_step_args.cur_draft_args = &rt->dev_payload->draft1_args;
        p.draft1_step_args.next_draft_args = &rt->dev_payload->draft2_args;
        p.draft1_step_args.next_draft_tokens_dev = rt->dev_payload->draft2_tokens_dev;
        p.draft1_step_args.next_draft_positions_dev = rt->dev_payload->draft2_positions_dev;
        p.draft1_step_args.branch_flag_ptr = &rt->dev_payload->branch_d1_flag;
        p.draft1_step_args.step_idx = 1u;
        p.draft1_step_args.margin_thresh = dyn_k_th3;

        fill_step_common(p.draft2_step_args);
        p.draft2_step_args.cur_draft_args = &rt->dev_payload->draft2_args;
        p.draft2_step_args.next_draft_args = nullptr;
        p.draft2_step_args.step_idx = 5u;

        p.bg0_step_args.ple_gather_args = run_ple_auto ? &rt->dev_payload->ple_gather_args : nullptr;
        p.bg0_step_args.rollback_args = &rt->dev_payload->rollback_args;
        p.bg0_step_args.rollback_pending_ptr = &rt->dev_payload->rollback_pending_flag;
        p.bg0_step_args.step_idx = 2u;

        p.bg1_step_args.ple_gather_args = run_ple_auto ? &rt->dev_payload->ple_gather_args : nullptr;
        p.bg1_step_args.step_idx = 3u;

        p.bg2_step_args.ple_gather_args = run_ple_auto ? &rt->dev_payload->ple_gather_args : nullptr;
        p.bg2_step_args.step_idx = 4u;

        if (tail->has_ple_gather && base_verify_args.ple_external != nullptr) {
            const auto& pd = tail->ple_gather;
            p.ple_gather_args.ngram_heads =
                static_cast<const krn::PleGatherNgramHead*>(pd.ngram_heads);
            p.ple_gather_args.verify_tokens = rt->dev_payload->verify_tokens_dev;
            p.ple_gather_args.output = const_cast<::shelf::bf16_t*>(base_verify_args.ple_external);
            p.ple_gather_args.num_tokens = rows;
            p.ple_gather_args.head_count = pd.head_count;
            p.ple_gather_args.row_width = pd.row_width;
            p.ple_gather_args.output_row_stride = pd.head_count * pd.row_width;
            p.ple_gather_args.ngram_size = pd.ngram_size;
            p.ple_gather_args.heads_per_ngram = pd.heads_per_ngram;
            p.ple_gather_args.eos_token_id = pd.eos_token_id;
            p.ple_gather_args.prefix_tail_len = pd.prefix_tail_len;
            for (uint32_t i = 0u; i < 8u; ++i) {
                p.ple_gather_args.prefix_tail[i] = pd.prefix_tail[i];
                p.ple_gather_args.layer_multipliers[i] = pd.layer_multipliers[i];
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                p.ple_gather_args.head_vocab_sizes[i] = pd.head_vocab_sizes[i];
            }
        }
    }

    p.head_args.hidden = base_verify_args.final_hidden_out;
    p.head_args.suh = static_cast<const uint16_t*>(lm_w->payload.exl3.suh);
    p.head_args.screen_codes = ctx.head_screen_codes;
    p.head_args.screen_scales = ctx.head_screen_scales;
    p.head_args.trellis = static_cast<const uint16_t*>(lm_w->payload.exl3.codes);
    p.head_args.svh = static_cast<const uint16_t*>(lm_w->payload.exl3.svh);
    p.head_args.x_codes = rt->hs_x_codes;
    p.head_args.x_scales = rt->hs_x_scales;
    p.head_args.scratch = rt->hs_scratch;
    p.head_args.refine_max_val = rt->refine_max_val;
    p.head_args.refine_max_id = rt->refine_max_id;
    p.head_args.rows = rows;
    p.head_args.vocab = vocab;
    p.head_args.hidden_size = hidden;
    p.head_args.input_stride = hidden;
    p.head_args.code_stride = hidden;
    p.head_args.scale_stride = hidden >> 7u;
    p.head_args.hot = hot;
    p.head_args.max_unique = max_unique;

    const auto& gdn = base_verify_args.gdn_state;
    const auto& qsa = base_verify_args.qsa_state;
    p.rollback_args.gdn_conv_base = gdn.conv_base;
    p.rollback_args.gdn_hist_conv_base = base_verify_args.gdn_conv_history_store;
    p.rollback_args.gdn_conv_slot_stride = gdn.conv_slot_stride;
    p.rollback_args.gdn_hist_row_stride = base_verify_args.gdn_conv_history_row_stride;
    p.rollback_args.qsa_partial_base = reinterpret_cast<uint16_t*>(qsa.partial_base);
    p.rollback_args.qsa_hist_partial = reinterpret_cast<const uint16_t*>(base_verify_args.qsa_partial_history);
    p.rollback_args.qsa_pool_count_base = qsa.pool_count_base;
    p.rollback_args.qsa_partial_count_base = qsa.partial_count_base;
    p.rollback_args.qsa_hist_counts = base_verify_args.qsa_count_history;
    p.rollback_args.qsa_partial_slot_stride = qsa.partial_slot_stride;
    p.rollback_args.qsa_partial_layer_stride = qsa.partial_layer_stride;
    p.rollback_args.qsa_hist_partial_state_stride = base_verify_args.qsa_history_partial_state_stride;
    p.rollback_args.qsa_count_slot_stride = qsa.count_slot_stride;
    p.rollback_args.qsa_count_layer_stride = qsa.count_layer_stride;
    p.rollback_args.qsa_hist_count_state_stride = base_verify_args.qsa_history_count_state_stride;
    p.rollback_args.qsa_num_states = qsa.num_qsa_states;
    p.rollback_args.qsa_partial_elems = qsa.compress_ratio * qsa.head_dim;
    p.rollback_args.ple_base = reinterpret_cast<uint16_t*>(base_verify_args.ple_conv_state_base);
    p.rollback_args.ple_hist_store = reinterpret_cast<const uint16_t*>(base_verify_args.ple_conv_history_store);
    p.rollback_args.ple_slot_stride = base_verify_args.ple_conv_slot_stride;
    p.rollback_args.ple_layer_stride = base_verify_args.ple_conv_layer_stride;
    p.rollback_args.ple_hist_state_stride = base_verify_args.ple_conv_history_state_stride;
    p.rollback_args.ple_num_states =
        (base_verify_args.ple_conv_state_base != nullptr &&
         base_verify_args.ple_conv_layer_stride > 0u &&
         base_verify_args.ple_conv_slot_stride >= base_verify_args.ple_conv_layer_stride)
            ? static_cast<uint32_t>(base_verify_args.ple_conv_slot_stride /
                                    base_verify_args.ple_conv_layer_stride)
            : 0u;
    p.rollback_args.ple_history_elems =
        static_cast<uint32_t>(base_verify_args.ple_conv_history_stride * krn::kQwen4_35bPleConvHist);
    p.rollback_args.slot = tail->slot;

    p.commit_req.request_handle = tail->request_handle;
    p.commit_req.row_begin = 0u;
    p.commit_req.row_count = 0u;

    const bool has_gdn = (gdn.recurrent_base != nullptr && gdn.num_gdn_states > 0u &&
                          base_verify_args.gdn_compact_delta != nullptr);
    const bool use_gdn_pp = auto_loop && has_gdn &&
                            gdn.num_gdn_states <= 32u &&
                            gdn.num_v_heads == 32u && gdn.head_v == 128u &&
                            base_verify_args.gdn_defer_state_store != 0u;
    if (auto_loop && has_gdn && !use_gdn_pp) return false;
    const uint32_t gdn_commit_grid_x = gdn.num_v_heads * (gdn.head_v / 32u);
    if (has_gdn) {
        p.commit_args.recurrent_state = gdn.recurrent_base;
        p.commit_args.requests = &rt->dev_payload->commit_req;
        p.commit_args.num_requests = 1u;
        p.commit_args.actual_rows = rows;
        p.commit_args.max_sequences = gdn.max_sequences;
        p.commit_args.num_gdn_states = gdn.num_gdn_states;
        p.commit_args.key_heads = tail->gdn_key_heads;
        p.commit_args.num_v_heads = gdn.num_v_heads;
        p.commit_args.head_k = gdn.head_k;
        p.commit_args.head_v = gdn.head_v;
        p.commit_args.recurrent_slot_stride = gdn.recurrent_slot_stride;
        p.commit_args.recurrent_layer_stride = gdn.recurrent_layer_stride;
        if (use_gdn_pp) {
            constexpr uint64_t kPpVdim = 32ull * 128ull;
            p.verify_args.gdn_compact_delta = rt->gdn_pp_delta;
            p.verify_args.gdn_compact_k = rt->gdn_pp_k;
            p.verify_args.gdn_compact_a = rt->gdn_pp_a;
            p.verify_args.gdn_compact_delta_layer_stride = 8ull * kPpVdim;
            p.verify_args.gdn_compact_k_layer_stride = 8ull * kPpVdim;
            p.verify_args.gdn_compact_a_layer_stride = 8ull * 32ull;
            p.verify_args.gdn_defer_state_store = 1u;
            p.commit_args.compact_delta = rt->gdn_pp_delta;
            p.commit_args.compact_k = rt->gdn_pp_k;
            p.commit_args.compact_a = rt->gdn_pp_a;
            p.commit_args.compact_delta_layer_stride = 8ull * kPpVdim;
            p.commit_args.compact_k_layer_stride = 8ull * kPpVdim;
            p.commit_args.compact_a_layer_stride = 8ull * 32ull;
        } else {
            p.commit_args.compact_delta = base_verify_args.gdn_compact_delta;
            p.commit_args.compact_k = base_verify_args.gdn_compact_k;
            p.commit_args.compact_a = base_verify_args.gdn_compact_a;
            p.commit_args.compact_delta_layer_stride = base_verify_args.gdn_compact_delta_layer_stride;
            p.commit_args.compact_k_layer_stride = base_verify_args.gdn_compact_k_layer_stride;
            p.commit_args.compact_a_layer_stride = base_verify_args.gdn_compact_a_layer_stride;
        }
        p.commit_args.compact_rows = rows;
        p.commit_args.compact_exact_replay = 1u;
        p.commit_args.compact_row_capacity = p.commit_args.commit_row_limit();
    }

    p.copy_hidden_args.src = reinterpret_cast<const uint8_t*>(base_verify_args.wide_hidden_out);
    p.copy_hidden_args.dst = static_cast<uint8_t*>(tail->hidden_cache_dst);
    p.copy_hidden_args.row_bytes = tail->hidden_cache_row_bytes;
    p.copy_hidden_args.rows = rows;

    const std::size_t uc_off = head_screen_unique_count_offset(rows, vocab, hidden, hot);
    p.accept_args.verify_tokens = auto_loop
        ? rt->dev_payload->verify_tokens_dev
        : const_cast<int32_t*>(base_verify_args.token_ids);
    p.accept_args.refine_max_val = rt->refine_max_val;
    p.accept_args.refine_max_id = rt->refine_max_id;
    p.accept_args.unique_count =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rt->hs_scratch) + uc_off);
    p.accept_args.output = rt->dev_accept_out;
    p.accept_args.rollback_args = &rt->dev_payload->rollback_args;
    p.accept_args.commit_args = &rt->dev_payload->commit_args;
    p.accept_args.copy_hidden_args = &rt->dev_payload->copy_hidden_args;
    p.accept_args.ple_gather_args = (auto_loop && tail->has_ple_gather && base_verify_args.ple_external != nullptr)
        ? &rt->dev_payload->ple_gather_args : nullptr;
    p.accept_args.draft0_args = auto_loop ? &rt->dev_payload->draft0_args : nullptr;
    p.accept_args.draft0_tokens_dev = auto_loop ? rt->dev_payload->draft0_tokens_dev : nullptr;
    p.accept_args.draft0_positions_dev = auto_loop ? rt->dev_payload->draft0_positions_dev : nullptr;
    p.accept_args.verify_positions_dev = auto_loop ? rt->dev_payload->verify_positions_dev : nullptr;
    p.accept_args.emitted_ring = auto_loop ? rt->dev_emitted_ring : nullptr;
    p.accept_args.loop_continue_flag = auto_loop ? &rt->dev_payload->loop_continue_flag : nullptr;
    p.accept_args.verify_wide_hidden = base_verify_args.wide_hidden_out;
    p.accept_args.emitted_ring_capacity = std::min(kMtpEmittedRingCap, tail->host_emitted_capacity);
    p.accept_args.cur_target_pos = tail->cur_target_pos;
    p.accept_args.max_target_pos = tail->max_target_pos;
    p.accept_args.max_draft_pos = tail->max_draft_pos;
    p.accept_args.max_rounds = auto_loop ? tail->max_loop_rounds : 1u;
    p.accept_args.drafts = tail->drafts;
    p.accept_args.max_drafts = tail->drafts;
    p.accept_args.max_unique = max_unique;
    p.accept_args.remaining_tokens = tail->remaining_tokens;
    p.accept_args.stop_token_count = tail->stop_token_count;
    for (uint32_t k = 0u; k < tail->stop_token_count && k < 8u; ++k) {
        p.accept_args.stop_tokens[k] = tail->stop_tokens[k];
    }
    p.accept_args.stop_after_token = tail->stop_after_token;
    p.accept_args.rollback_node_pc = auto_loop ? 0xFFFFFFFFu : 55u;
    p.accept_args.commit_node_pc = 0xFFFFFFFFu;
    p.accept_args.exit_rollback_node_pc = auto_loop ? 39u : 0xFFFFFFFFu;
    p.accept_args.loop_mode = auto_loop ? 1u : 0u;
    p.accept_args.rollback_pending_ptr = auto_loop ? &rt->dev_payload->rollback_pending_flag : nullptr;
    if (use_gdn_pp) {
        p.accept_args.verify_gdn_defer_ptr = &rt->dev_payload->verify_args.gdn_defer_state_store;
        p.accept_args.gdn_pp_delta_base = rt->gdn_pp_delta;
        p.accept_args.gdn_pp_k_base = rt->gdn_pp_k;
        p.accept_args.gdn_pp_a_base = rt->gdn_pp_a;
        p.accept_args.gdn_pp_bank = 0u;
        p.accept_args.gdn_pp_vdim = 32u * 128u;
        p.accept_args.gdn_pp_vheads = 32u;
        p.accept_args.gdn_pp_enabled = 1u;
    }

    const uint32_t rollback_grid_x =
        48u + p.rollback_args.qsa_num_states + p.rollback_args.ple_num_states;
    const uint16_t verify_var =
        base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 0u
        : (base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 ? 13u : 1u);

    std::array<mcu::McuRuntimeNodeBinding, kMtpPlanNodes> h_bind{};
    for (uint32_t i = 0u; i < kMtpPlanNodes; ++i) {
        h_bind[i].enabled = 1u;
        h_bind[i].variant_override = 0xFFFFFFFFu;
        h_bind[i].workgroup_count_x = 1u;
        h_bind[i].workgroup_count_y = 1u;
        h_bind[i].workgroup_count_z = 1u;
    }

    if (auto_loop) {
        h_bind[0].variant_id = 10u; h_bind[0].workgroup_count_x = kMtpVerifyGrid;
        h_bind[3].variant_id = 2u;  h_bind[3].workgroup_count_x = 1u; h_bind[3].workgroup_count_y = hidden >> 7u;
        h_bind[4].variant_id = 11u; h_bind[4].workgroup_count_x = vocab >> 7u;
        h_bind[5].variant_id = 4u;  h_bind[5].workgroup_count_x = 1u;
        h_bind[6].variant_id = 6u;  h_bind[6].workgroup_count_x = draft_hot;

        h_bind[10].variant_id = 10u; h_bind[10].workgroup_count_x = kMtpVerifyGrid;
        h_bind[13].variant_id = 2u;  h_bind[13].workgroup_count_x = 1u; h_bind[13].workgroup_count_y = hidden >> 7u;
        h_bind[14].variant_id = 11u; h_bind[14].workgroup_count_x = vocab >> 7u;
        h_bind[15].variant_id = 4u;  h_bind[15].workgroup_count_x = 1u;
        h_bind[16].variant_id = 6u;  h_bind[16].workgroup_count_x = draft_hot;

        h_bind[20].variant_id = 10u; h_bind[20].workgroup_count_x = kMtpVerifyGrid;
        h_bind[23].variant_id = 2u;  h_bind[23].workgroup_count_x = 1u; h_bind[23].workgroup_count_y = hidden >> 7u;
        h_bind[24].variant_id = 11u; h_bind[24].workgroup_count_x = vocab >> 7u;
        h_bind[25].variant_id = 4u;  h_bind[25].workgroup_count_x = 1u;
        h_bind[26].variant_id = 6u;  h_bind[26].workgroup_count_x = draft_hot;

        h_bind[29].variant_id = verify_var; h_bind[29].workgroup_count_x = kMtpVerifyGrid;
        h_bind[31].variant_id = 2u; h_bind[31].workgroup_count_x = rows; h_bind[31].workgroup_count_y = hidden >> 7u;
        h_bind[32].variant_id = 3u; h_bind[32].workgroup_count_x = vocab >> 7u;
        h_bind[33].variant_id = 4u; h_bind[33].workgroup_count_x = rows;
        h_bind[34].enabled = rows > 1u ? 1u : 0u; h_bind[34].variant_id = 5u;
        h_bind[35].variant_id = 6u; h_bind[35].workgroup_count_x = max_unique;

        h_bind[39].enabled = 0u; h_bind[39].variant_id = 7u; h_bind[39].workgroup_count_x = rollback_grid_x;
        h_bind[40].enabled = has_gdn ? 1u : 0u; h_bind[40].variant_id = 8u;
        h_bind[40].workgroup_count_x = gdn_commit_grid_x; h_bind[40].workgroup_count_z = gdn.num_gdn_states;
        h_bind[41].enabled = p.copy_hidden_args.dst != nullptr ? 1u : 0u;
        h_bind[41].variant_id = 9u; h_bind[41].workgroup_count_x = 16u;
    } else {
        h_bind[46].variant_id = verify_var; h_bind[46].workgroup_count_x = kMtpVerifyGrid;
        h_bind[48].variant_id = 2u; h_bind[48].workgroup_count_x = rows; h_bind[48].workgroup_count_y = hidden >> 7u;
        h_bind[49].variant_id = 3u; h_bind[49].workgroup_count_x = vocab >> 7u;
        h_bind[50].variant_id = 4u; h_bind[50].workgroup_count_x = rows;
        h_bind[51].enabled = rows > 1u ? 1u : 0u; h_bind[51].variant_id = 5u;
        h_bind[52].variant_id = 6u; h_bind[52].workgroup_count_x = max_unique;
        h_bind[55].enabled = 0u; h_bind[55].variant_id = 7u; h_bind[55].workgroup_count_x = rollback_grid_x;
        h_bind[56].enabled = has_gdn ? 1u : 0u; h_bind[56].variant_id = 8u;
        h_bind[56].workgroup_count_x = gdn_commit_grid_x; h_bind[56].workgroup_count_z = gdn.num_gdn_states;
        h_bind[57].enabled = p.copy_hidden_args.dst != nullptr ? 1u : 0u;
        h_bind[57].variant_id = 9u; h_bind[57].workgroup_count_x = 16u;
    }

    *rt->host_accept_out = mcu::McuMtpAcceptOutput{};
    if (hipMemcpyAsync(rt->dev_payload, &p, sizeof(p), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(rt->bindings, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("hipMemcpyAsync/Sync(mcu mtp verify)", "upload failed",
                                 __FILE__, __LINE__);
    }

    const uint32_t epoch = ++rt->host_epoch;
    rt->signals_host[3] = rows;
    rt->signals_host[4] = auto_loop ? 0u : kMtpSingleStartPc;
    rt->signals_host[5] = kMtpPlanNodes;
    rt->signals_host[6] = 0u;
    std::atomic_ref<uint32_t>(rt->signals_host[0]).store(epoch, std::memory_order_release);

    const auto t_wait = std::chrono::steady_clock::now();
    while (std::atomic_ref<uint32_t>(rt->signals_host[1]).load(std::memory_order_acquire) < epoch) {
        if (std::chrono::steady_clock::now() - t_wait > std::chrono::seconds(10)) {
            uint64_t h_cc[2]{};
            krn::Qwen4_35bCtrl h_ctrl{};
            krn::Qwen4_35bCtrl h_dctrl{};
            (void)hipMemcpy(h_cc, rt->chain_counter, sizeof(h_cc), hipMemcpyDeviceToHost);
            (void)hipMemcpy(&h_ctrl, rt->dev_ctrl_g124, sizeof(h_ctrl), hipMemcpyDeviceToHost);
            (void)hipMemcpy(&h_dctrl, rt->dev_draft_ctrl, sizeof(h_dctrl), hipMemcpyDeviceToHost);
            const auto* hs = rt->fsm.host_state();
            std::fprintf(stderr,
                         "MCU_MTP_TIMEOUT: auto=%u grid=%u sig=[%u,%u,%u,%u] cc=[%llu,%llu] "
                         "vctrl=[arr=%llu,flag=%llu] dctrl=[arr=%llu,flag=%llu] "
                         "fsm=[sup=%u,fault=%u,fpc=%u,fvar=%u]\n",
                         auto_loop ? 1u : 0u, kMtpVerifyGrid, rt->signals_host[0], rt->signals_host[1],
                         rt->signals_host[2], rt->signals_host[3],
                         static_cast<unsigned long long>(h_cc[0]),
                         static_cast<unsigned long long>(h_cc[1]),
                         static_cast<unsigned long long>(h_ctrl.arrival),
                         static_cast<unsigned long long>(h_ctrl.flag),
                         static_cast<unsigned long long>(h_dctrl.arrival),
                         static_cast<unsigned long long>(h_dctrl.flag),
                         hs ? hs->supervisor : 0u, hs ? hs->fault_code : 0u,
                         hs ? hs->fault_pc : 0u, hs ? hs->fault_variant : 0u);
            return Status::invalid_state("mcu mtp host-direct timeout", __FILE__, __LINE__);
        }
    }
    const uint32_t rc = std::atomic_ref<uint32_t>(rt->signals_host[2]).load(std::memory_order_acquire);
    if (rc != 0u) {
        const auto* hs = rt->fsm.host_state();
        std::fprintf(stderr, "MCU_MTP_FSM_ERR: rc=%u sup=%u fault=%u fpc=%u fvar=%u\n",
                     rc, hs ? hs->supervisor : 0u, hs ? hs->fault_code : 0u,
                     hs ? hs->fault_pc : 0u, hs ? hs->fault_variant : 0u);
        return Status::invalid_state("mcu mtp fsm returned error", __FILE__, __LINE__);
    }

    const mcu::McuMtpAcceptOutput& out = *rt->host_accept_out;
    tail->executed = true;
    tail->accepted_drafts = out.accepted_drafts;
    tail->committed = out.committed;
    tail->emitted_count = out.emitted_count;
    tail->finished = out.finished != 0u;
    tail->pending_token = out.pending_token;
    for (uint32_t i = 0u; i < out.emitted_count && i < 16u; ++i) {
        tail->emitted[i] = out.emitted[i];
    }
    for (uint32_t i = 0u; i < rows && i < 16u; ++i) {
        tail->sampled[i] = out.sampled[i];
    }
    if (auto_loop) {
        tail->loop_rounds = out.loop_rounds;
        tail->loop_full_accepts = out.loop_full_accepts;
        tail->loop_partial_accepts = out.loop_partial_accepts;
        tail->loop_accepted_drafts = out.loop_accepted_drafts;
        tail->loop_total_emitted = out.loop_total_emitted;
        tail->loop_verify_rows = out.loop_verify_rows;
        tail->final_target_pos = out.final_target_pos;
        tail->final_last_pos = out.final_last_pos;
        tail->final_last_len = out.final_last_len;
        for (uint32_t i = 0u; i < out.final_last_len && i < 4u; ++i) {
            tail->final_last_tokens[i] = out.final_last_tokens[i];
        }
        if (tail->host_emitted_ring != nullptr) {
            const uint32_t n_copy = std::min(out.loop_total_emitted,
                                             std::min(kMtpEmittedRingCap, tail->host_emitted_capacity));
            std::memcpy(tail->host_emitted_ring, rt->host_emitted_ring, n_copy * sizeof(int32_t));
        }
    }

    ::shelf::execution::record_physical_launch(1u);
    return true;
}

}
