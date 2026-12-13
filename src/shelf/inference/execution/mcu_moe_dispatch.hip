#include <shelf/inference/execution/mcu_moe_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/runtime/gpu_mcu/execution/micro_fsm.h>
#include <shelf/runtime/gpu_mcu/infrastructure/aql.h>
#include <shelf/runtime/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/runtime/gpu_mcu/infrastructure/fsm_worker.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace shelf::execution {
namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;
namespace krn = ::shelf::kernel;
using ::shelf::runtime::DispatchBinding;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::Program;
using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueId;
using ::shelf::runtime::ValueRowDomain;
using ::shelf::runtime::WeightSlot;

constexpr OptimizedLaunchResult kNone{OptimizedLaunchKind::NotApplicable, 0u};
constexpr uint32_t kMcuMoeMaxSlots = 512u;
constexpr uint32_t kMcuMoeBridgeSpinLimit = 4000000000u;

uint32_t env_u32_or(const char* name, uint32_t fallback) noexcept {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (end == s) return fallback;
    return static_cast<uint32_t>(v);
}

struct CaptureRelaxedGuard {
    bool active = false;
    hipStreamCaptureMode prev = hipStreamCaptureModeGlobal;

    explicit CaptureRelaxedGuard(bool capturing) noexcept {
        if (capturing) {
            hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
            if (hipThreadExchangeStreamCaptureMode(&mode) == hipSuccess) {
                prev = mode;
                active = true;
            }
        }
    }

    ~CaptureRelaxedGuard() noexcept {
        if (active) {
            hipStreamCaptureMode mode = prev;
            (void)hipThreadExchangeStreamCaptureMode(&mode);
        }
    }
};

struct alignas(64) McuMoeSlotPayload {
    mcu::McuMoeDecodePlanArgs router{};
    mcu::McuExl3GateUpSwigluArgs gateup{};
    krn::Exl3GemmArgs down{};
};

struct McuMoeSlotKey {
    const void* logits = nullptr;
    const void* hidden = nullptr;
    const void* act = nullptr;
    const void* down_out = nullptr;
    const void* hit_count = nullptr;
    const void* gate_codes = nullptr;
    const void* up_codes = nullptr;
    const void* down_codes = nullptr;
    const void* split_partial = nullptr;
    uint32_t rows = 0;
    uint32_t splits = 1;
    uint32_t hidden_stride = 0;
    uint32_t act_stride = 0;
    uint32_t down_stride = 0;
    uint32_t bf16_intermediate = 0;
    uint32_t output_dtype = 0;

    bool operator==(const McuMoeSlotKey& o) const noexcept {
        return logits == o.logits && hidden == o.hidden && act == o.act &&
               down_out == o.down_out && hit_count == o.hit_count &&
               gate_codes == o.gate_codes && up_codes == o.up_codes &&
               down_codes == o.down_codes && split_partial == o.split_partial &&
               rows == o.rows && splits == o.splits &&
               hidden_stride == o.hidden_stride && act_stride == o.act_stride &&
               down_stride == o.down_stride &&
               bf16_intermediate == o.bf16_intermediate &&
               output_dtype == o.output_dtype;
    }
};

__global__ void gpu_mcu_moe_bridge_kernel(
    mcu::McuPtrArg* ptr_args,
    mcu::McuMoEDynamicRule* rules,
    mcu::McuRuntimeNodeBinding* bindings,
    uint32_t* epoch_counter,
    uint32_t* signals,
    uint32_t* error_word,
    uint64_t router_arg_ptr,
    uint64_t gateup_arg_ptr,
    uint64_t down_arg_ptr,
    const uint32_t* hit_count_ptr,
    const uint32_t* hit_rows_ptr,
    uint32_t group_capacity,
    uint32_t rows,
    uint32_t splits,
    uint32_t gateup_grid_x,
    uint32_t down_grid_x) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    ptr_args[0].ptr = router_arg_ptr;
    ptr_args[1].ptr = gateup_arg_ptr;
    ptr_args[2].ptr = down_arg_ptr;

    rules[0].hit_count_ptr = hit_count_ptr;
    rules[0].hit_rows_ptr = hit_rows_ptr;
    rules[0].group_capacity = group_capacity;

    bindings[0].enabled = 1u;
    bindings[0].variant_override = rows <= 8u ? 0u : 1u;

    if (splits > 1u) {
        rules[0].target_count = 3u;
        rules[0].target_pc[0] = 1u;
        rules[0].target_pc[1] = 2u;
        rules[0].target_pc[2] = 4u;
        bindings[1].enabled = 1u;
        bindings[1].workgroup_count_x = gateup_grid_x;
        bindings[1].workgroup_count_y = splits;
        bindings[1].workgroup_count_z = 1u;
        bindings[2].enabled = 1u;
        bindings[2].workgroup_count_x = gateup_grid_x;
        bindings[2].workgroup_count_y = 1u;
        bindings[2].workgroup_count_z = 1u;
        bindings[3].enabled = 0u;
    } else {
        rules[0].target_count = 2u;
        rules[0].target_pc[0] = 3u;
        rules[0].target_pc[1] = 4u;
        bindings[1].enabled = 0u;
        bindings[2].enabled = 0u;
        bindings[3].enabled = 1u;
        bindings[3].workgroup_count_x = gateup_grid_x;
        bindings[3].workgroup_count_y = 1u;
        bindings[3].workgroup_count_z = 1u;
    }
    bindings[4].enabled = 1u;
    bindings[4].workgroup_count_x = down_grid_x;
    bindings[4].workgroup_count_y = 1u;
    bindings[4].workgroup_count_z = 1u;

    signals[3] = rows;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");

    const uint32_t epoch = atomicAdd(epoch_counter, 1u) + 1u;
    __scoped_atomic_store_n(signals + 0, epoch, __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_DEVICE);

    uint64_t spins = 0u;
    while (__scoped_atomic_load_n(signals + 1, __ATOMIC_ACQUIRE,
                                  __MEMORY_SCOPE_DEVICE) < epoch) {
        __builtin_amdgcn_s_sleep(1);
        if (++spins >= kMcuMoeBridgeSpinLimit) {
            if (error_word != nullptr) {
                atomicCAS(error_word,
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
            }
            return;
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (__scoped_atomic_load_n(signals + 2, __ATOMIC_ACQUIRE,
                               __MEMORY_SCOPE_DEVICE) != 0u) {
        if (error_word != nullptr) {
            atomicCAS(error_word,
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                      static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
        }
    }
}

struct McuMoeDeviceRuntime {
    int device = -1;
    bool initialized = false;
    hipStream_t copy_stream = nullptr;
    mcu::GpuMcuCuPartition partition;
    mcu::GpuMcuAqlQueue queue;
    mcu::GpuMcuAqlCodeObject co_router256;
    mcu::GpuMcuAqlCodeObject co_router512;
    mcu::GpuMcuAqlCodeObject co_gateup;
    mcu::GpuMcuAqlCodeObject co_down;
    mcu::GpuMcuAqlCodeObject co_gateup_splitk;
    mcu::GpuMcuAqlCodeObject co_gateup_reduce;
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
    mcu::McuMoEDynamicRule* rules = nullptr;
    mcu::McuPtrArg* ptr_args = nullptr;
    McuMoeSlotPayload* slot_pool = nullptr;
    mcu::GpuMcuFsmRunContext* device_run_ctx = nullptr;

    uint32_t* signals_dev = nullptr;
    uint32_t* epoch_counter_dev = nullptr;

    std::vector<McuMoeSlotKey> slot_keys;
    uint32_t next_slot = 0u;

    Status init(int dev) {
        if (initialized) return Status::make_ok();
        device = dev;

        if (hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) != hipSuccess) {
            return Status::hip_error("hipStreamCreateWithFlags(mcu moe copy)",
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

        const mcu::GpuMcuWorkerImage img_router = mcu::gpu_mcu_moe_router_image();
        const mcu::GpuMcuWorkerImage img_exl3 = mcu::gpu_mcu_exl3_grouped_image();

        auto r0 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_router.data, img_router.bytes, mcu::kGpuMcuMoeDecodePlan256Symbol);
        auto r1 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_router.data, img_router.bytes, mcu::kGpuMcuMoeDecodePlan512Symbol);
        auto r2 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3GateUpSwigluR8Nt1Symbol);
        auto r3 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3DownR8Nt1Symbol);
        auto r4 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3GateUpSwigluSplitKR8Symbol);
        auto r5 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3GateUpSwigluReduceSymbol);
        if (!r0.ok() || !r1.ok() || !r2.ok() || !r3.ok() || !r4.ok() || !r5.ok()) {
            (void)shutdown();
            return Status::invalid_state("failed to load MoE GPU-MCU HSACO kernels",
                                         __FILE__, __LINE__);
        }
        co_router256 = r0.release();
        co_router512 = r1.release();
        co_gateup = r2.release();
        co_down = r3.release();
        co_gateup_splitk = r4.release();
        co_gateup_reduce = r5.release();

        constexpr uint32_t kNodeCount = 7u;
        constexpr uint32_t kVariantCount = 6u;
        constexpr uint32_t kKernargSlots = 16u;
        constexpr std::size_t kSlotStride = 512u;

        if (hipMalloc(&vram_kernarg, kSlotStride * kKernargSlots) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&output_dummy), 16u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&timestamps_dummy), 32u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&chain_counter), sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&completions), 4u * sizeof(mcu::GpuMcuDeviceCompletion)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&plan), kNodeCount * sizeof(mcu::McuPlanNode)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&variants), kVariantCount * sizeof(mcu::McuKernelVariantDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&retained), kVariantCount * sizeof(mcu::GpuMcuRetainedPacket)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&sources), kNodeCount * sizeof(mcu::McuKernargSourceDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&bindings), kNodeCount * sizeof(mcu::McuRuntimeNodeBinding)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&rules), sizeof(mcu::McuMoEDynamicRule)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&ptr_args), 4u * sizeof(mcu::McuPtrArg)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&slot_pool), kMcuMoeMaxSlots * sizeof(McuMoeSlotPayload)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&device_run_ctx), sizeof(mcu::GpuMcuFsmRunContext)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&signals_dev), 4u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&epoch_counter_dev), sizeof(uint32_t)) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(mcu moe runtime)", "allocation failed",
                                     __FILE__, __LINE__);
        }

        (void)hipMemsetAsync(vram_kernarg, 0, kSlotStride * kKernargSlots, copy_stream);
        (void)hipMemsetAsync(output_dummy, 0, 16u * sizeof(uint32_t), copy_stream);
        (void)hipMemsetAsync(timestamps_dummy, 0, 32u * sizeof(uint64_t), copy_stream);
        (void)hipMemsetAsync(chain_counter, 0, sizeof(uint64_t), copy_stream);
        (void)hipMemsetAsync(completions, 0, 4u * sizeof(mcu::GpuMcuDeviceCompletion), copy_stream);
        (void)hipMemsetAsync(device_run_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext), copy_stream);
        (void)hipMemsetAsync(signals_dev, 0, 4u * sizeof(uint32_t), copy_stream);
        (void)hipMemsetAsync(epoch_counter_dev, 0, sizeof(uint32_t), copy_stream);
        (void)hipMemsetAsync(ptr_args, 0, 4u * sizeof(mcu::McuPtrArg), copy_stream);

        std::array<mcu::McuPlanNode, kNodeCount> h_plan{};
        h_plan[0].variant_id = 0u;
        h_plan[0].completion_slot = 0u;
        h_plan[0].input_slot = 0u;
        h_plan[0].flags = mcu::kMcuNodeInWgpRouter;
        h_plan[0].next = 1u;

        h_plan[1].variant_id = 4u;
        h_plan[1].completion_slot = 0u;
        h_plan[1].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeDynamicMoE;
        h_plan[1].next = 2u;

        h_plan[2].variant_id = 5u;
        h_plan[2].completion_slot = 0u;
        h_plan[2].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeDynamicMoE;
        h_plan[2].next = 3u;

        h_plan[3].variant_id = 2u;
        h_plan[3].completion_slot = 0u;
        h_plan[3].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeDynamicMoE;
        h_plan[3].next = 4u;

        h_plan[4].variant_id = 3u;
        h_plan[4].completion_slot = 0u;
        h_plan[4].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeDynamicMoE | mcu::kMcuNodeChainSignal;
        h_plan[4].next = 5u;

        h_plan[5].completion_slot = 0u;
        h_plan[5].flags = mcu::kMcuNodeWaitChain;
        h_plan[5].next = 6u;

        h_plan[6].flags = mcu::kMcuNodeEnd;

        std::array<mcu::McuKernelVariantDesc, kVariantCount> h_vars{
            mcu::make_kernel_variant(0u, co_router256.metadata(), 0u, 256u, 1u,
                                     mcu::kMcuAgentAqlPolicy),
            mcu::make_kernel_variant(1u, co_router512.metadata(), 0u, 512u, 1u,
                                     mcu::kMcuAgentAqlPolicy),
            mcu::make_kernel_variant(2u, co_gateup.metadata(), 0u, 512u, 4u,
                                     mcu::kMcuAgentAqlPolicy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(3u, co_down.metadata(), 0u, 256u, 16u,
                                     mcu::kMcuAgentAqlPolicy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(4u, co_gateup_splitk.metadata(), 0u, 512u, 4u,
                                     mcu::kMcuAgentAqlPolicy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 4u, 1u),
            mcu::make_kernel_variant(5u, co_gateup_reduce.metadata(), 0u, 256u, 4u,
                                     mcu::kMcuAgentAqlPolicy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
        };
        std::array<mcu::GpuMcuRetainedPacket, kVariantCount> h_ret{};
        for (uint32_t i = 0; i < kVariantCount; ++i) h_ret[i] = h_vars[i].packet;

        std::array<mcu::McuKernargSourceDesc, kNodeCount> h_srcs{};
        h_srcs[0] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 0), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[1] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 1), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[2] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 1), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[3] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 1), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[4] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 2), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};

        std::array<mcu::McuRuntimeNodeBinding, kNodeCount> h_bind{};
        for (uint32_t i = 0; i < kNodeCount; ++i) h_bind[i].enabled = 1u;
        h_bind[0].variant_id = 0u;
        h_bind[1].variant_id = 4u;
        h_bind[1].enabled = 0u;
        h_bind[1].workgroup_count_x = 4u;
        h_bind[1].workgroup_count_y = 4u;
        h_bind[1].workgroup_count_z = 1u;
        h_bind[2].variant_id = 5u;
        h_bind[2].enabled = 0u;
        h_bind[2].workgroup_count_x = 4u;
        h_bind[2].workgroup_count_y = 1u;
        h_bind[2].workgroup_count_z = 1u;
        h_bind[3].variant_id = 2u;
        h_bind[3].workgroup_count_x = 4u;
        h_bind[3].workgroup_count_y = 1u;
        h_bind[3].workgroup_count_z = 1u;
        h_bind[4].variant_id = 3u;
        h_bind[4].workgroup_count_x = 16u;
        h_bind[4].workgroup_count_y = 1u;
        h_bind[4].workgroup_count_z = 1u;

        mcu::McuMoEDynamicRule h_rule{};
        h_rule.group_capacity = 128u;
        h_rule.dense_row_threshold = 4u;
        h_rule.target_count = 2u;
        h_rule.target_pc[0] = 3u;
        h_rule.target_pc[1] = 4u;

        if (hipMemcpyAsync(plan, h_plan.data(), sizeof(h_plan),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(variants, h_vars.data(), sizeof(h_vars),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(retained, h_ret.data(), sizeof(h_ret),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(sources, h_srcs.data(), sizeof(h_srcs),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(bindings, h_bind.data(), sizeof(h_bind),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(rules, &h_rule, sizeof(h_rule),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipStreamSynchronize(copy_stream) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMemcpyAsync(mcu moe tables)", "upload failed",
                                     __FILE__, __LINE__);
        }

        auto f = mcu::GpuMcuFsm::create_aql(dev, partition.hsa_control_cu_mask_view());
        if (!f.ok()) { (void)shutdown(); return f.status(); }
        fsm = f.release();

        mcu::GpuMcuFsmConfig cfg{};
        cfg.queue = queue.device_queue_view();
        cfg.plan = plan;
        cfg.node_count = kNodeCount;
        cfg.plan_id = 0x4d4f4531u;
        cfg.variants = variants;
        cfg.variant_count = kVariantCount;
        cfg.runtime_node_bindings = bindings;
        cfg.runtime_node_binding_count = kNodeCount;
        cfg.kernarg_sources = sources;
        cfg.kernarg_source_count = kNodeCount;
        cfg.moe_rules = rules;
        cfg.moe_rule_count = 1u;
        cfg.retained = retained;
        cfg.retained_count = kVariantCount;
        cfg.kernarg_base = reinterpret_cast<uint64_t>(vram_kernarg);
        cfg.kernarg_slot_stride = kSlotStride;
        cfg.kernarg_slot_count = kKernargSlots;
        cfg.completions = completions;
        cfg.completion_count = 4u;
        cfg.output_base = reinterpret_cast<uint64_t>(output_dummy);
        cfg.timestamps_base = reinterpret_cast<uint64_t>(timestamps_dummy);
        cfg.template_source = 1u;
        cfg.lds_budget_bytes = 4096u;
        cfg.barrier = 1u;
        cfg.prepared_enabled = 1u;
        cfg.idle_sleep = 1u;
        cfg.chain_enabled = 1u;
        cfg.chain_counter = chain_counter;
        cfg.chain_max_rows = env_u32_or("SHELF_MCU_CHAIN_MAX_ROWS", mcu::kMcuChainDefaultMaxRows);
        cfg.active_rows = 1u;
        cfg.queue_ahead_depth = 16u;
        cfg.doorbell_mode = static_cast<uint32_t>(mcu::McuDoorbellMode::per_packet);
        cfg.doorbell_batch = 1u;
        cfg.start_signal = signals_dev + 0;
        cfg.done_signal = signals_dev + 1;
        cfg.result_code = signals_dev + 2;
        cfg.external_active_rows = signals_dev + 3;
        cfg.device_run_ctx = device_run_ctx;
        cfg.external_signal_agent_scope = 1u;

        if (const Status st = fsm.configure(cfg); !st.ok()) {
            (void)shutdown();
            return st;
        }
        if (const Status st = fsm.start(); !st.ok()) {
            (void)shutdown();
            return st;
        }

        slot_keys.clear();
        next_slot = 0u;
        initialized = true;
        return Status::make_ok();
    }

    Result<McuMoeSlotPayload*> acquire_slot(const McuMoeSlotKey& key,
                                            const McuMoeSlotPayload& payload) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(slot_keys.size()); ++i) {
            if (slot_keys[i] == key) {
                return slot_pool + i;
            }
        }
        uint32_t idx = 0u;
        if (slot_keys.size() < kMcuMoeMaxSlots) {
            idx = static_cast<uint32_t>(slot_keys.size());
            slot_keys.push_back(key);
        } else {
            idx = next_slot % kMcuMoeMaxSlots;
            next_slot = (idx + 1u) % kMcuMoeMaxSlots;
            slot_keys[idx] = key;
        }
        McuMoeSlotPayload* dst = slot_pool + idx;
        if (hipMemcpyAsync(dst, &payload, sizeof(payload), hipMemcpyHostToDevice,
                           copy_stream) != hipSuccess ||
            hipStreamSynchronize(copy_stream) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(mcu moe slot)", "upload failed",
                                     __FILE__, __LINE__);
        }
        return dst;
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        auto note = [&](Status s) { if (!s.ok() && first.ok()) first = s; };
        if (fsm.valid()) {
            note(fsm.shutdown());
        }
        if (copy_stream != nullptr) {
            if (hipStreamDestroy(copy_stream) != hipSuccess) {
                note(Status::hip_error("hipStreamDestroy(mcu moe copy)", "destroy failed",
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
        free_dev(rules);
        free_dev(ptr_args);
        free_dev(slot_pool);
        free_dev(device_run_ctx);
        free_dev(signals_dev);
        free_dev(epoch_counter_dev);
        note(co_gateup_reduce.shutdown());
        note(co_gateup_splitk.shutdown());
        note(co_down.shutdown());
        note(co_gateup.shutdown());
        note(co_router512.shutdown());
        note(co_router256.shutdown());
        note(queue.shutdown());
        note(partition.shutdown());
        slot_keys.clear();
        next_slot = 0u;
        initialized = false;
        device = -1;
        return first;
    }

    ~McuMoeDeviceRuntime() { (void)shutdown(); }
};

std::mutex g_mcu_moe_mutex;
std::array<std::unique_ptr<McuMoeDeviceRuntime>, 8> g_mcu_moe_runtimes;

bool exl3_4bpw_grouped_weight_ok(const WeightSlot& w) noexcept {
    return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
           ::shelf::quantization::resolve_compute_policy(w.format, w.compute) ==
               ::shelf::quantization::ComputePolicy::Int8AccumI32 &&
           w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
           w.payload.exl3.svh != nullptr &&
           w.experts == 256u && !w.payload.exl3.cpu_nmajor &&
           w.exl3_rate_blocks() == nullptr &&
           w.payload.exl3.ka == 4u && w.payload.exl3.half_rate == 0u &&
           w.payload.exl3.exl3_mod4_packed == 0u &&
           w.output_col_total == 0u &&
           (w.rows % krn::kExl3W16A16OutBlock) == 0u &&
           (w.cols % 128u) == 0u;
}

}

bool mcu_moe_dynamic_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_MCU_MOE_DYNAMIC");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

Status shutdown_mcu_moe_runtime() noexcept {
    std::lock_guard<std::mutex> lock(g_mcu_moe_mutex);
    Status first = Status::make_ok();
    for (auto& rt : g_mcu_moe_runtimes) {
        if (rt) {
            Status s = rt->shutdown();
            if (!s.ok() && first.ok()) first = s;
            rt.reset();
        }
    }
    return first;
}

Result<OptimizedLaunchResult> try_launch_moe_mcu_dynamic(
    const Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (!mcu_moe_dynamic_enabled() ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.tp_active || ctx.weights == nullptr || ctx.workspace == nullptr ||
        ctx.actual_rows == 0u || ctx.actual_rows > 16u) {
        return kNone;
    }
    if (dispatch_index + 7u > dispatch_end || dispatch_end > program.dispatches.size()) {
        return kNone;
    }

    const DispatchBinding& d0 = program.dispatches[dispatch_index + 0u];
    const DispatchBinding& d1 = program.dispatches[dispatch_index + 1u];
    const DispatchBinding& d2 = program.dispatches[dispatch_index + 2u];
    const DispatchBinding& d3 = program.dispatches[dispatch_index + 3u];
    const DispatchBinding& d4 = program.dispatches[dispatch_index + 4u];
    const DispatchBinding& d5 = program.dispatches[dispatch_index + 5u];
    const DispatchBinding& d6 = program.dispatches[dispatch_index + 6u];

    if (d0.kernel_id != KernelId::MOE_ROUTER || d0.input_count != 1u ||
        d0.parameter_index1 != ::shelf::runtime::kNoParameter ||
        d1.kernel_id != KernelId::MOE_PLAN_SCAN || d1.input_count != 0u ||
        d1.parameter_index0 != ::shelf::runtime::kNoParameter ||
        d2.kernel_id != KernelId::MOE_PLAN_SCATTER || d2.input_count != 0u ||
        d3.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || d3.input_count != 1u ||
        d3.output_count != 1u || d3.host_weight_index != ::shelf::runtime::kNoWeight ||
        d4.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || d4.input_count != 1u ||
        d4.output_count != 1u || d4.host_weight_index != ::shelf::runtime::kNoWeight ||
        d4.input_slots[0] != d3.input_slots[0] ||
        d5.kernel_id != KernelId::SWIGLU || d5.input_count != 2u || d5.output_count != 1u ||
        d5.input_slots[0] != d3.output_slots[0] || d5.input_slots[1] != d4.output_slots[0] ||
        d6.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || d6.input_count != 1u ||
        d6.output_count != 1u || d6.host_weight_index != ::shelf::runtime::kNoWeight ||
        d6.input_slots[0] != d5.output_slots[0]) {
        return kNone;
    }

    auto same_scratch = [&](const DispatchBinding& d) {
        return d.scratch_slot == d0.scratch_slot && d.scratch_tokens == d0.scratch_tokens &&
               d.scratch_experts == d0.scratch_experts && d.scratch_top_k == d0.scratch_top_k;
    };
    if (!same_scratch(d1) || !same_scratch(d2) || !same_scratch(d3) ||
        !same_scratch(d4) || !same_scratch(d6)) {
        return kNone;
    }

    const uint32_t gate_slot = d3.output_slots[0];
    const uint32_t up_slot = d4.output_slots[0];
    for (size_t j = dispatch_index + 6u; j < program.dispatches.size(); ++j) {
        const auto& dj = program.dispatches[j];
        for (uint32_t k = 0; k < dj.input_count; ++k) {
            if (dj.input_slots[k] == gate_slot || dj.input_slots[k] == up_slot) {
                return kNone;
            }
        }
    }

    if (d3.weight_index >= ctx.weight_count || d4.weight_index >= ctx.weight_count ||
        d6.weight_index >= ctx.weight_count) {
        return kNone;
    }
    const WeightSlot& gw = ctx.weights[d3.weight_index];
    const WeightSlot& uw = ctx.weights[d4.weight_index];
    const WeightSlot& dw = ctx.weights[d6.weight_index];
    if (!exl3_4bpw_grouped_weight_ok(gw) || !exl3_4bpw_grouped_weight_ok(uw) ||
        !exl3_4bpw_grouped_weight_ok(dw)) {
        return kNone;
    }
    if (gw.rows != uw.rows || gw.cols != uw.cols || dw.cols != gw.rows ||
        (gw.cols / 128u) < 8u || (dw.cols / 128u) >= 8u) {
        return kNone;
    }

    const Result<MoePlanView> plan_res = resolve_moe_plan(program, d0, ctx);
    if (!plan_res.ok()) return plan_res.status();
    const MoePlanView& plan = plan_res.value();
    if (plan.tokens == 0u || plan.tokens > 16u || plan.experts != 256u ||
        plan.logit_experts != 256u || plan.top_k != 8u || plan.expert_begin != 0u ||
        plan.group_capacity == 0u || plan.group_capacity > 65535u) {
        return kNone;
    }

    const Result<HostResolvedValue> logits_res =
        resolve_host_value(program, ValueId{d0.input_slots[0]}, ctx);
    const Result<HostResolvedValue> hidden_res =
        resolve_host_value(program, ValueId{d3.input_slots[0]}, ctx);
    const Result<HostResolvedValue> act_res =
        resolve_host_value(program, ValueId{d5.output_slots[0]}, ctx);
    const Result<HostResolvedValue> down_res =
        resolve_host_value(program, ValueId{d6.output_slots[0]}, ctx);
    if (!logits_res.ok() || !hidden_res.ok() || !act_res.ok() || !down_res.ok()) {
        return kNone;
    }
    const HostResolvedValue& v_logits = logits_res.value();
    const HostResolvedValue& v_hidden = hidden_res.value();
    const HostResolvedValue& v_act = act_res.value();
    const HostResolvedValue& v_down = down_res.value();

    if (v_logits.ptr == nullptr || v_logits.dtype != ValueDType::F32 ||
        v_logits.row_domain != ValueRowDomain::TOKEN_ROWS || v_logits.feature_count < 256u ||
        v_hidden.ptr == nullptr || v_hidden.dtype != ValueDType::BF16 ||
        v_hidden.row_domain != ValueRowDomain::TOKEN_ROWS || v_hidden.feature_count != gw.cols ||
        v_act.ptr == nullptr || v_act.dtype != ValueDType::BF16 ||
        v_act.row_domain != ValueRowDomain::GROUPED_ROWS || v_act.feature_count != gw.rows ||
        v_down.ptr == nullptr ||
        (v_down.dtype != ValueDType::BF16 && v_down.dtype != ValueDType::F32) ||
        v_down.row_domain != ValueRowDomain::GROUPED_ROWS || v_down.feature_count != dw.rows) {
        return kNone;
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 ||
        static_cast<size_t>(device) >= g_mcu_moe_runtimes.size()) {
        return kNone;
    }

    McuMoeSlotPayload payload{};
    payload.router.logits = static_cast<const float*>(v_logits.ptr);
    payload.router.stride = v_logits.row_stride;
    payload.router.rows = plan.tokens;
    payload.router.capacity = krn::moe_group_row_capacity(plan.tokens, 256u, 8u);
    payload.router.error_word = ctx.error_word;
    payload.router.route_freq = nullptr;
    payload.router.plan = plan.arrays;

    auto fill_gate_up = [&](krn::Exl3GemmArgs& a, const WeightSlot& w) {
        a.trellis = w.payload.exl3.codes;
        a.suh = w.payload.exl3.suh;
        a.svh = w.payload.exl3.svh;
        a.input = v_hidden.ptr;
        a.output = nullptr;
        a.rows = krn::kExl3W16A16RowTile;
        a.out_features = w.rows;
        a.k = w.cols;
        a.input_row_stride = v_hidden.row_stride;
        a.output_row_stride = v_act.row_stride;
        a.output_dtype = 0u;
        a.ka = w.payload.exl3.ka;
        a.half = w.payload.exl3.half_rate;
        a.groups = 1u;
        a.group_expert = plan.arrays.hit_slot;
        a.group_rows = plan.arrays.hit_rows;
        a.group_count = plan.arrays.hit_count;
        a.group_row_base = plan.arrays.hit_base;
        a.row_token = plan.arrays.row_token;
        a.trellis_batch_stride = w.payload.exl3.codes_batch_stride_bytes;
        a.suh_batch_stride = w.payload.exl3.suh_batch_stride_bytes;
        a.svh_batch_stride = w.payload.exl3.svh_batch_stride_bytes;
    };
    fill_gate_up(payload.gateup.gate, gw);
    fill_gate_up(payload.gateup.up, uw);
    const uint32_t gateup_grid_x = gw.rows / krn::kExl3W16A16OutBlock;
    const uint32_t down_grid_x = dw.rows / krn::kExl3W16A16OutBlock;
    const uint32_t k_chunks = gw.cols / 128u;
    const uint32_t row_stride_p =
        plan.tokens < krn::kExl3W16A16RowTile ? plan.tokens : krn::kExl3W16A16RowTile;
    uint32_t splits = 1u;
    float* split_partial = nullptr;
    if (plan.tokens >= 2u && ctx.exl3_accum != nullptr && ctx.exl3_accum_bytes != 0u &&
        (reinterpret_cast<uintptr_t>(ctx.exl3_accum) & 15u) == 0u && k_chunks >= 8u) {
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ctx.exl3_accum);
        const uintptr_t p1 = p0 + ctx.exl3_accum_bytes;
        const uintptr_t i0 = reinterpret_cast<uintptr_t>(v_hidden.ptr);
        const uintptr_t i1 = i0 + static_cast<uint64_t>(plan.tokens) * v_hidden.row_stride * 2ull;
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(v_act.ptr);
        const uintptr_t a1 = a0 + static_cast<uint64_t>(plan.row_capacity) * v_act.row_stride * 2ull;
        const bool overlaps = (p0 < i1 && i0 < p1) || (p0 < a1 && a0 < p1);
        if (!overlaps) {
            const uint64_t base_blocks =
                static_cast<uint64_t>(gateup_grid_x) * plan.group_capacity;
            uint32_t target = 1u;
            if (base_blocks <= 32ull) {
                target = (k_chunks % 5u == 0u) ? 5u : 4u;
            } else if (base_blocks <= 64ull) {
                target = (k_chunks % 4u == 0u) ? 4u : 2u;
            } else if (base_blocks <= 96ull) {
                target = 2u;
            }
            const uint64_t per_split =
                base_blocks * 2ull * row_stride_p * krn::kExl3W16A16OutBlock * sizeof(float);
            while (target > 1u &&
                   (k_chunks < target * 2u || per_split * target > ctx.exl3_accum_bytes)) {
                --target;
            }
            if (target > 1u) {
                splits = target;
                split_partial = static_cast<float*>(ctx.exl3_accum);
            }
        }
    }

    payload.gateup.act_output = v_act.ptr;
    payload.gateup.split_partial = split_partial;
    payload.gateup.act_row_stride = v_act.row_stride;
    payload.gateup.bf16_intermediate = d5.flags != 0u ? 1u : 0u;
    payload.gateup.splits = splits;
    payload.gateup.row_stride_p = row_stride_p;

    payload.down.trellis = dw.payload.exl3.codes;
    payload.down.suh = dw.payload.exl3.suh;
    payload.down.svh = dw.payload.exl3.svh;
    payload.down.input = v_act.ptr;
    payload.down.output = v_down.ptr;
    payload.down.rows = krn::kExl3W16A16RowTile;
    payload.down.out_features = dw.rows;
    payload.down.k = dw.cols;
    payload.down.input_row_stride = v_act.row_stride;
    payload.down.output_row_stride = v_down.row_stride;
    payload.down.output_dtype = v_down.dtype == ValueDType::BF16 ? 0u : 1u;
    payload.down.ka = dw.payload.exl3.ka;
    payload.down.half = dw.payload.exl3.half_rate;
    payload.down.groups = 1u;
    payload.down.group_expert = plan.arrays.hit_slot;
    payload.down.group_rows = plan.arrays.hit_rows;
    payload.down.group_count = plan.arrays.hit_count;
    payload.down.group_row_base = plan.arrays.hit_base;
    payload.down.row_token = nullptr;
    payload.down.trellis_batch_stride = dw.payload.exl3.codes_batch_stride_bytes;
    payload.down.suh_batch_stride = dw.payload.exl3.suh_batch_stride_bytes;
    payload.down.svh_batch_stride = dw.payload.exl3.svh_batch_stride_bytes;

    McuMoeSlotKey key{};
    key.logits = v_logits.ptr;
    key.hidden = v_hidden.ptr;
    key.act = v_act.ptr;
    key.down_out = v_down.ptr;
    key.hit_count = plan.arrays.hit_count;
    key.gate_codes = gw.payload.exl3.codes;
    key.up_codes = uw.payload.exl3.codes;
    key.down_codes = dw.payload.exl3.codes;
    key.split_partial = split_partial;
    key.rows = plan.tokens;
    key.splits = splits;
    key.hidden_stride = v_hidden.row_stride;
    key.act_stride = v_act.row_stride;
    key.down_stride = v_down.row_stride;
    key.bf16_intermediate = payload.gateup.bf16_intermediate;
    key.output_dtype = payload.down.output_dtype;

    McuMoeDeviceRuntime* rt = nullptr;
    McuMoeSlotPayload* dev_slot = nullptr;
    {
        CaptureRelaxedGuard capture_guard(ctx.capturing_graph);
        std::lock_guard<std::mutex> lock(g_mcu_moe_mutex);
        auto& slot_ptr = g_mcu_moe_runtimes[static_cast<size_t>(device)];
        if (!slot_ptr) {
            slot_ptr = std::make_unique<McuMoeDeviceRuntime>();
        }
        rt = slot_ptr.get();
        if (!rt->initialized) {
            const Status st = rt->init(device);
            if (!st.ok()) return st;
        }
        auto slot_res = rt->acquire_slot(key, payload);
        if (!slot_res.ok()) return slot_res.status();
        dev_slot = slot_res.value();
    }

    const uint64_t router_ptr = reinterpret_cast<uint64_t>(&dev_slot->router);
    const uint64_t gateup_ptr = reinterpret_cast<uint64_t>(&dev_slot->gateup);
    const uint64_t down_ptr = reinterpret_cast<uint64_t>(&dev_slot->down);

    gpu_mcu_moe_bridge_kernel<<<1u, 32u, 0u, stream>>>(
        rt->ptr_args,
        rt->rules,
        rt->bindings,
        rt->epoch_counter_dev,
        rt->signals_dev,
        ctx.error_word,
        router_ptr,
        gateup_ptr,
        down_ptr,
        plan.arrays.hit_count,
        plan.arrays.hit_rows,
        plan.group_capacity,
        plan.tokens,
        splits,
        gateup_grid_x,
        down_grid_x);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("gpu_mcu_moe_bridge_kernel launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }

    record_physical_launch(1u);
    for (uint32_t i = 0u; i < 7u; ++i) record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 7u};
}

}
