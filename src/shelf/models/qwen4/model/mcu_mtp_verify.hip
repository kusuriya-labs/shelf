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

constexpr uint32_t kMtpVerifyPlanNodes = 14u;
constexpr uint32_t kMtpVerifyVariants = 10u;
constexpr uint32_t kMtpVerifyGrid = 124u;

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
    mcu::GpuMcuAqlCodeObject co_hs_rot_prep;
    mcu::GpuMcuAqlCodeObject co_hs_fwd_r4;
    mcu::GpuMcuAqlCodeObject co_hs_pick;
    mcu::GpuMcuAqlCodeObject co_hs_dedup;
    mcu::GpuMcuAqlCodeObject co_hs_refine_argmax;
    mcu::GpuMcuAqlCodeObject co_rollback;
    mcu::GpuMcuAqlCodeObject co_gdn_commit;
    mcu::GpuMcuAqlCodeObject co_copy_hidden;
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
    int8_t* hs_x_codes = nullptr;
    float* hs_x_scales = nullptr;
    void* hs_scratch = nullptr;
    std::size_t hs_scratch_bytes = 0u;
    float* refine_max_val = nullptr;
    int32_t* refine_max_id = nullptr;
    mcu::McuMtpAcceptOutput* host_accept_out = nullptr;
    mcu::McuMtpAcceptOutput* dev_accept_out = nullptr;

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
        const mcu::GpuMcuWorkerImage img_hs = mcu::gpu_mcu_head_screen_image();
        const mcu::GpuMcuWorkerImage img_mtp = mcu::gpu_mcu_mtp_batch_ops_image();
        const mcu::GpuMcuWorkerImage img_rec = mcu::gpu_mcu_gdn_recurrence_image();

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
        if (!r0.ok() || !r1.ok() || !r2.ok() || !r3.ok() || !r4.ok() ||
            !r5.ok() || !r6.ok() || !r7.ok() || !r8.ok() || !r9.ok()) {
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

        constexpr uint32_t kKernargSlots = 32u;
        constexpr std::size_t kSlotStride = 512u;
        hs_scratch_bytes = krn::head_screen_scratch_bytes(8u, 262144u, 4096u, 64u);
        if (hs_scratch_bytes < 512u * 1024u) hs_scratch_bytes = 512u * 1024u;

        if (hipMalloc(&vram_kernarg, kSlotStride * kKernargSlots) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&output_dummy), 16u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&timestamps_dummy), 32u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&chain_counter), 2u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&completions), 4u * sizeof(mcu::GpuMcuDeviceCompletion)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&plan), kMtpVerifyPlanNodes * sizeof(mcu::McuPlanNode)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&variants), kMtpVerifyVariants * sizeof(mcu::McuKernelVariantDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&retained), kMtpVerifyVariants * sizeof(mcu::GpuMcuRetainedPacket)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&sources), kMtpVerifyPlanNodes * sizeof(mcu::McuKernargSourceDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&bindings), kMtpVerifyPlanNodes * sizeof(mcu::McuRuntimeNodeBinding)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&ptr_args), 8u * sizeof(mcu::McuPtrArg)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&device_run_ctx), sizeof(mcu::GpuMcuFsmRunContext)) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&signals_host), 8u * sizeof(uint32_t),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&signals_dev),
                                    signals_host, 0u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_payload), sizeof(McuMtpVerifyPayload)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&dev_ctrl_g124), sizeof(krn::Qwen4_35bCtrl)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&hs_x_codes), 8u * 4096u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&hs_x_scales), 8u * 32u * sizeof(float)) != hipSuccess ||
            hipMalloc(&hs_scratch, hs_scratch_bytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&refine_max_val), 8u * 256u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&refine_max_id), 8u * 256u * sizeof(int32_t)) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&host_accept_out), sizeof(mcu::McuMtpAcceptOutput),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_accept_out),
                                    host_accept_out, 0u) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(mcu mtp verify runtime)", "allocation failed",
                                     __FILE__, __LINE__);
        }

        (void)hipMemsetAsync(vram_kernarg, 0, kSlotStride * kKernargSlots, copy_stream);
        (void)hipMemsetAsync(output_dummy, 0, 16u * sizeof(uint32_t), copy_stream);
        (void)hipMemsetAsync(timestamps_dummy, 0, 32u * sizeof(uint64_t), copy_stream);
        (void)hipMemsetAsync(chain_counter, 0, 2u * sizeof(uint64_t), copy_stream);
        (void)hipMemsetAsync(completions, 0, 4u * sizeof(mcu::GpuMcuDeviceCompletion), copy_stream);
        (void)hipMemsetAsync(device_run_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext), copy_stream);
        (void)hipMemsetAsync(dev_ctrl_g124, 0, sizeof(krn::Qwen4_35bCtrl), copy_stream);
        std::memset(signals_host, 0, 8u * sizeof(uint32_t));
        *host_accept_out = mcu::McuMtpAcceptOutput{};

        std::array<mcu::McuPtrArg, 8> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<uint64_t>(&dev_payload->verify_args);
        h_ptrs[1].ptr = reinterpret_cast<uint64_t>(&dev_payload->head_args);
        h_ptrs[2].ptr = reinterpret_cast<uint64_t>(&dev_payload->accept_args);
        h_ptrs[3].ptr = reinterpret_cast<uint64_t>(&dev_payload->rollback_args);
        h_ptrs[4].ptr = reinterpret_cast<uint64_t>(&dev_payload->commit_args);
        h_ptrs[5].ptr = reinterpret_cast<uint64_t>(&dev_payload->copy_hidden_args);

        std::array<mcu::McuPlanNode, kMtpVerifyPlanNodes> h_plan{};
        std::array<mcu::McuKernargSourceDesc, kMtpVerifyPlanNodes> h_srcs{};
        std::array<mcu::McuRuntimeNodeBinding, kMtpVerifyPlanNodes> h_bind{};

        auto set_src = [&](uint32_t pc, uint32_t ptr_idx) {
            h_srcs[pc] = mcu::McuKernargSourceDesc{
                reinterpret_cast<uint64_t>(ptr_args + ptr_idx),
                sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        };
        const uint32_t kChain = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
        auto def = [&](uint32_t pc, uint16_t var_id, uint32_t flags, int32_t ptr_idx) {
            h_plan[pc].variant_id = var_id;
            h_plan[pc].completion_slot = 0u;
            h_plan[pc].flags = flags;
            h_plan[pc].next = static_cast<uint16_t>(pc + 1u);
            if (ptr_idx >= 0) set_src(pc, static_cast<uint32_t>(ptr_idx));
            h_bind[pc].enabled = 1u;
            h_bind[pc].variant_id = var_id;
            h_bind[pc].variant_override = 0xFFFFFFFFu;
            h_bind[pc].workgroup_count_x = 1u;
            h_bind[pc].workgroup_count_y = 1u;
            h_bind[pc].workgroup_count_z = 1u;
        };

        def(0u, 0u, kChain | mcu::kMcuNodeChainSignal, 0);
        def(1u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(2u, 2u, kChain, 1);
        def(3u, 3u, kChain, 1);
        def(4u, 4u, kChain, 1);
        def(5u, 5u, kChain, 1);
        def(6u, 6u, kChain | mcu::kMcuNodeChainSignal, 1);
        def(7u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(8u, 0u, mcu::kMcuNodeInWgpMtpAccept, 2);
        def(9u, 7u, kChain, 3);
        def(10u, 8u, kChain, 4);
        def(11u, 9u, kChain | mcu::kMcuNodeChainSignal, 5);
        def(12u, 0u, mcu::kMcuNodeWaitChain, -1);
        h_plan[13u].flags = mcu::kMcuNodeEnd;
        h_bind[13u].enabled = 1u;

        const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kMtpVerifyVariants> h_vars{
            mcu::make_kernel_variant(0u, co_verify_rotg4.metadata(), 0u, 256u, kMtpVerifyGrid, wp),
            mcu::make_kernel_variant(1u, co_verify_bf16.metadata(), 0u, 256u, kMtpVerifyGrid, wp),
            mcu::make_kernel_variant(2u, co_hs_rot_prep.metadata(), 0u, 128u, 3u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 16u, 1u),
            mcu::make_kernel_variant(3u, co_hs_fwd_r4.metadata(), 0u, 128u, 1940u, wp),
            mcu::make_kernel_variant(4u, co_hs_pick.metadata(), 0u, 512u, 3u, wp),
            mcu::make_kernel_variant(5u, co_hs_dedup.metadata(), 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(6u, co_hs_refine_argmax.metadata(), 0u, 256u, 96u, wp),
            mcu::make_kernel_variant(7u, co_rollback.metadata(), 0u, 256u, 64u, wp),
            mcu::make_kernel_variant(8u, co_gdn_commit.metadata(), 0u, 128u, 128u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 30u),
            mcu::make_kernel_variant(9u, co_copy_hidden.metadata(), 0u, 256u, 16u, wp),
        };
        std::array<mcu::GpuMcuRetainedPacket, kMtpVerifyVariants> h_ret{};
        for (uint32_t i = 0u; i < kMtpVerifyVariants; ++i) h_ret[i] = h_vars[i].packet;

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
        cfg.node_count = kMtpVerifyPlanNodes;
        cfg.plan_id = 0x4d545034u;
        cfg.variants = variants;
        cfg.variant_count = kMtpVerifyVariants;
        cfg.runtime_node_bindings = bindings;
        cfg.runtime_node_binding_count = kMtpVerifyPlanNodes;
        cfg.kernarg_sources = sources;
        cfg.kernarg_source_count = kMtpVerifyPlanNodes;
        cfg.retained = retained;
        cfg.retained_count = kMtpVerifyVariants;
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
        cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::per_packet);
        cfg.doorbell_batch = 1u;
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
        free_dev(hs_x_codes);
        free_dev(hs_x_scales);
        free_dev(hs_scratch);
        free_dev(refine_max_val);
        free_dev(refine_max_id);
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

}

bool mcu_mtp_verify_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_MCU_MTP");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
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
         base_verify_args.kv_dtype != krn::KVCacheDType::BF16)) {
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
    const uint32_t max_unique = std::min(rows * hot, vocab / 128u);
    if (max_unique > 256u) return false;
    const std::size_t need_scratch = krn::head_screen_scratch_bytes(rows, vocab, hidden, hot);
    if (need_scratch == 0u || need_scratch > rt->hs_scratch_bytes) return false;

    McuMtpVerifyPayload p{};
    p.verify_args = base_verify_args;
    p.verify_args.ctrl = rt->dev_ctrl_g124;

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
    p.rollback_args.slot = tail->slot;

    p.commit_req.request_handle = tail->request_handle;
    p.commit_req.row_begin = 0u;
    p.commit_req.row_count = 0u;

    const bool has_gdn = (gdn.recurrent_base != nullptr && gdn.num_gdn_states > 0u &&
                          base_verify_args.gdn_compact_delta != nullptr);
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
        p.commit_args.compact_delta = base_verify_args.gdn_compact_delta;
        p.commit_args.compact_k = base_verify_args.gdn_compact_k;
        p.commit_args.compact_a = base_verify_args.gdn_compact_a;
        p.commit_args.compact_delta_layer_stride = base_verify_args.gdn_compact_delta_layer_stride;
        p.commit_args.compact_k_layer_stride = base_verify_args.gdn_compact_k_layer_stride;
        p.commit_args.compact_a_layer_stride = base_verify_args.gdn_compact_a_layer_stride;
        p.commit_args.compact_rows = rows;
        p.commit_args.compact_exact_replay = 1u;
        p.commit_args.compact_row_capacity = p.commit_args.commit_row_limit();
    }

    p.copy_hidden_args.src = reinterpret_cast<const uint8_t*>(base_verify_args.wide_hidden_out);
    p.copy_hidden_args.dst = static_cast<uint8_t*>(tail->hidden_cache_dst);
    p.copy_hidden_args.row_bytes = tail->hidden_cache_row_bytes;
    p.copy_hidden_args.rows = rows;

    const std::size_t uc_off = head_screen_unique_count_offset(rows, vocab, hidden, hot);
    p.accept_args.verify_tokens = base_verify_args.token_ids;
    p.accept_args.refine_max_val = rt->refine_max_val;
    p.accept_args.refine_max_id = rt->refine_max_id;
    p.accept_args.unique_count =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rt->hs_scratch) + uc_off);
    p.accept_args.output = rt->dev_accept_out;
    p.accept_args.rollback_args = &rt->dev_payload->rollback_args;
    p.accept_args.commit_args = &rt->dev_payload->commit_args;
    p.accept_args.copy_hidden_args = &rt->dev_payload->copy_hidden_args;
    p.accept_args.drafts = tail->drafts;
    p.accept_args.max_unique = max_unique;
    p.accept_args.remaining_tokens = tail->remaining_tokens;
    p.accept_args.stop_token_count = tail->stop_token_count;
    for (uint32_t k = 0u; k < tail->stop_token_count && k < 8u; ++k) {
        p.accept_args.stop_tokens[k] = tail->stop_tokens[k];
    }
    p.accept_args.stop_after_token = tail->stop_after_token;
    p.accept_args.rollback_node_pc = 9u;

    std::array<mcu::McuRuntimeNodeBinding, kMtpVerifyPlanNodes> h_bind{};
    for (uint32_t i = 0u; i < kMtpVerifyPlanNodes; ++i) {
        h_bind[i].enabled = 1u;
        h_bind[i].variant_override = 0xFFFFFFFFu;
        h_bind[i].workgroup_count_x = 1u;
        h_bind[i].workgroup_count_y = 1u;
        h_bind[i].workgroup_count_z = 1u;
    }
    const uint16_t verify_var =
        base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 0u : 1u;
    h_bind[0].variant_id = verify_var;
    h_bind[0].workgroup_count_x = kMtpVerifyGrid;
    h_bind[2].variant_id = 2u;
    h_bind[2].workgroup_count_x = rows;
    h_bind[2].workgroup_count_y = hidden >> 7u;
    h_bind[3].variant_id = 3u;
    h_bind[3].workgroup_count_x = vocab >> 7u;
    h_bind[4].variant_id = 4u;
    h_bind[4].workgroup_count_x = rows;
    h_bind[5].enabled = rows > 1u ? 1u : 0u;
    h_bind[5].variant_id = 5u;
    h_bind[6].variant_id = 6u;
    h_bind[6].workgroup_count_x = max_unique;
    h_bind[9].enabled = 0u;
    h_bind[9].variant_id = 7u;
    h_bind[9].workgroup_count_x = 64u;
    h_bind[10].enabled = has_gdn ? 1u : 0u;
    h_bind[10].variant_id = 8u;
    h_bind[10].workgroup_count_x = gdn_commit_grid_x;
    h_bind[10].workgroup_count_z = gdn.num_gdn_states;
    h_bind[11].enabled = p.copy_hidden_args.dst != nullptr ? 1u : 0u;
    h_bind[11].variant_id = 9u;
    h_bind[11].workgroup_count_x = 16u;

    if (hipMemcpyAsync(rt->dev_payload, &p, sizeof(p), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(rt->bindings, h_bind.data(), sizeof(h_bind), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("hipMemcpyAsync/Sync(mcu mtp verify)", "upload failed",
                                 __FILE__, __LINE__);
    }

    const uint32_t epoch = ++rt->host_epoch;
    rt->signals_host[3] = rows;
    rt->signals_host[4] = 0u;
    rt->signals_host[5] = kMtpVerifyPlanNodes;
    rt->signals_host[6] = 0u;
    std::atomic_ref<uint32_t>(rt->signals_host[0]).store(epoch, std::memory_order_release);

    const auto t_wait = std::chrono::steady_clock::now();
    while (std::atomic_ref<uint32_t>(rt->signals_host[1]).load(std::memory_order_acquire) < epoch) {
        if (std::chrono::steady_clock::now() - t_wait > std::chrono::seconds(5)) {
            uint64_t h_cc[2]{};
            krn::Qwen4_35bCtrl h_ctrl{};
            (void)hipMemcpy(h_cc, rt->chain_counter, sizeof(h_cc), hipMemcpyDeviceToHost);
            (void)hipMemcpy(&h_ctrl, rt->dev_ctrl_g124, sizeof(h_ctrl), hipMemcpyDeviceToHost);
            const auto* hs = rt->fsm.host_state();
            std::fprintf(stderr,
                         "MCU_MTP_VERIFY_TIMEOUT: grid=%u sig=[%u,%u,%u,%u] cc=[%llu,%llu] "
                         "ctrl=[arr=%llu,flag=%llu] fsm=[sup=%u,fault=%u,fpc=%u,fvar=%u]\n",
                         kMtpVerifyGrid, rt->signals_host[0], rt->signals_host[1],
                         rt->signals_host[2], rt->signals_host[3],
                         static_cast<unsigned long long>(h_cc[0]),
                         static_cast<unsigned long long>(h_cc[1]),
                         static_cast<unsigned long long>(h_ctrl.arrival),
                         static_cast<unsigned long long>(h_ctrl.flag),
                         hs ? hs->supervisor : 0u, hs ? hs->fault_code : 0u,
                         hs ? hs->fault_pc : 0u, hs ? hs->fault_variant : 0u);
            return Status::invalid_state("mcu mtp verify host-direct timeout", __FILE__, __LINE__);
        }
    }
    const uint32_t rc = std::atomic_ref<uint32_t>(rt->signals_host[2]).load(std::memory_order_acquire);
    if (rc != 0u) {
        return Status::invalid_state("mcu mtp verify fsm returned error", __FILE__, __LINE__);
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

    ::shelf::execution::record_physical_launch(1u);
    return true;
}

}
