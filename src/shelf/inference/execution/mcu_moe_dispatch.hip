#include <shelf/inference/execution/mcu_moe_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/moe/combine.h>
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

bool env_flag_disabled(const char* name) noexcept {
    const char* s = std::getenv(name);
    return s != nullptr && s[0] != '\0' && std::strcmp(s, "0") != 0;
}

uint64_t row_span_bytes_local(uint32_t rows, uint32_t stride, uint32_t width,
                              uint32_t elem_bytes) noexcept {
    if (rows == 0u) return 0u;
    return (static_cast<uint64_t>(rows - 1u) * stride + width) * elem_bytes;
}

bool spans_disjoint_local(const void* a, uint64_t a_bytes,
                          const void* b, uint64_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0u || b_bytes == 0u) return true;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t b1 = b0 + b_bytes;
    return a1 <= b0 || b1 <= a0;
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
    mcu::McuExl3GateUpSwigluArgs shared_gateup{};
    krn::Exl3GemmArgs shared_down{};
    mcu::McuExl3GateUpSwigluArgs gateup{};
    krn::Exl3GemmArgs down{};
    krn::MoeCombineHyperApplyArgs combine{};
};

struct McuMoeSlotKey {
    const void* logits = nullptr;
    const void* shared_logit = nullptr;
    const void* hidden = nullptr;
    const void* act = nullptr;
    const void* down_out = nullptr;
    const void* raw = nullptr;
    const void* injection = nullptr;
    const void* apply_out = nullptr;
    const void* norm_out = nullptr;
    const void* norm_weight = nullptr;
    const void* hit_count = nullptr;
    const void* gate_codes = nullptr;
    const void* up_codes = nullptr;
    const void* down_codes = nullptr;
    const void* shared_gate_codes = nullptr;
    const void* shared_up_codes = nullptr;
    const void* shared_down_codes = nullptr;
    const void* split_partial = nullptr;
    uint32_t rows = 0;
    uint32_t splits = 1;
    uint32_t shared_splits = 1;
    uint32_t hidden_stride = 0;
    uint32_t act_stride = 0;
    uint32_t down_stride = 0;
    uint32_t bf16_intermediate = 0;
    uint32_t output_dtype = 0;
    uint32_t full_subblock = 0;
    uint32_t with_rmsnorm = 0;

    bool operator==(const McuMoeSlotKey& o) const noexcept {
        return logits == o.logits && shared_logit == o.shared_logit &&
               hidden == o.hidden && act == o.act && down_out == o.down_out &&
               raw == o.raw && injection == o.injection &&
               apply_out == o.apply_out && norm_out == o.norm_out &&
               norm_weight == o.norm_weight && hit_count == o.hit_count &&
               gate_codes == o.gate_codes && up_codes == o.up_codes &&
               down_codes == o.down_codes &&
               shared_gate_codes == o.shared_gate_codes &&
               shared_up_codes == o.shared_up_codes &&
               shared_down_codes == o.shared_down_codes &&
               split_partial == o.split_partial && rows == o.rows &&
               splits == o.splits && shared_splits == o.shared_splits &&
               hidden_stride == o.hidden_stride && act_stride == o.act_stride &&
               down_stride == o.down_stride &&
               bf16_intermediate == o.bf16_intermediate &&
               output_dtype == o.output_dtype &&
               full_subblock == o.full_subblock &&
               with_rmsnorm == o.with_rmsnorm;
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
    uint64_t shared_gu_arg_ptr,
    uint64_t shared_down_arg_ptr,
    uint64_t combine_arg_ptr,
    const uint32_t* hit_count_ptr,
    const uint32_t* hit_rows_ptr,
    uint32_t group_capacity,
    uint32_t rows,
    uint32_t splits,
    uint32_t shared_splits,
    uint32_t gateup_grid_x,
    uint32_t down_grid_x,
    uint32_t shared_gu_grid_x,
    uint32_t shared_down_grid_x,
    uint32_t full_subblock,
    uint32_t with_rmsnorm) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    ptr_args[0].ptr = router_arg_ptr;
    ptr_args[1].ptr = gateup_arg_ptr;
    ptr_args[2].ptr = down_arg_ptr;
    ptr_args[4].ptr = shared_gu_arg_ptr;
    ptr_args[5].ptr = shared_down_arg_ptr;
    ptr_args[6].ptr = combine_arg_ptr;

    rules[0].hit_count_ptr = hit_count_ptr;
    rules[0].hit_rows_ptr = hit_rows_ptr;
    rules[0].group_capacity = group_capacity;

    if (full_subblock != 0u) {
        if (shared_splits > 1u) {
            bindings[0].enabled = 1u;
            bindings[0].workgroup_count_x = shared_gu_grid_x;
            bindings[0].workgroup_count_y = shared_splits;
            bindings[0].workgroup_count_z = 1u;
            bindings[1].enabled = 1u;
            bindings[1].workgroup_count_x = shared_gu_grid_x;
            bindings[1].workgroup_count_y = 1u;
            bindings[1].workgroup_count_z = 1u;
            bindings[2].enabled = 0u;
        } else {
            bindings[0].enabled = 0u;
            bindings[1].enabled = 0u;
            bindings[2].enabled = 1u;
            bindings[2].workgroup_count_x = shared_gu_grid_x;
            bindings[2].workgroup_count_y = 1u;
            bindings[2].workgroup_count_z = 1u;
        }
        bindings[7].enabled = 1u;
        bindings[7].workgroup_count_x = shared_down_grid_x;
        bindings[7].workgroup_count_y = 1u;
        bindings[7].workgroup_count_z = 1u;
        bindings[9].enabled = 1u;
        if (rows == 1u) {
            bindings[10].enabled = 0u;
            bindings[12].enabled = 1u;
        } else {
            bindings[10].enabled = 1u;
            bindings[10].variant_override = with_rmsnorm != 0u ? 11u : 10u;
            bindings[10].workgroup_count_x = rows;
            bindings[10].workgroup_count_y = 1u;
            bindings[10].workgroup_count_z = 1u;
            bindings[12].enabled = 0u;
        }
    } else {
        bindings[0].enabled = 0u;
        bindings[1].enabled = 0u;
        bindings[2].enabled = 0u;
        bindings[7].enabled = 0u;
        bindings[9].enabled = 0u;
        bindings[10].enabled = 0u;
        bindings[12].enabled = 0u;
    }

    bindings[3].enabled = 1u;
    bindings[3].variant_override = rows <= 8u ? 0u : 1u;

    if (splits > 1u) {
        rules[0].target_count = 3u;
        rules[0].target_pc[0] = 4u;
        rules[0].target_pc[1] = 5u;
        rules[0].target_pc[2] = 8u;
        bindings[4].enabled = 1u;
        bindings[4].workgroup_count_x = gateup_grid_x;
        bindings[4].workgroup_count_y = splits;
        bindings[4].workgroup_count_z = 1u;
        bindings[5].enabled = 1u;
        bindings[5].workgroup_count_x = gateup_grid_x;
        bindings[5].workgroup_count_y = 1u;
        bindings[5].workgroup_count_z = 1u;
        bindings[6].enabled = 0u;
    } else {
        rules[0].target_count = 2u;
        rules[0].target_pc[0] = 6u;
        rules[0].target_pc[1] = 8u;
        bindings[4].enabled = 0u;
        bindings[5].enabled = 0u;
        bindings[6].enabled = 1u;
        bindings[6].workgroup_count_x = gateup_grid_x;
        bindings[6].workgroup_count_y = 1u;
        bindings[6].workgroup_count_z = 1u;
    }
    bindings[8].enabled = 1u;
    bindings[8].workgroup_count_x = down_grid_x;
    bindings[8].workgroup_count_y = 1u;
    bindings[8].workgroup_count_z = 1u;
    bindings[11].enabled = 1u;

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
    mcu::GpuMcuAqlCodeObject co_gateup_splitk_nmajor;
    mcu::GpuMcuAqlCodeObject co_gateup_nmajor;
    mcu::GpuMcuAqlCodeObject co_down_nmajor;
    mcu::GpuMcuAqlCodeObject co_combine_hc4;
    mcu::GpuMcuAqlCodeObject co_combine_hc4_norm;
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
    uint32_t* shared_plan_table = nullptr;
    void* shared_act_buf = nullptr;
    void* shared_out_buf = nullptr;
    float* shared_split_partial_buf = nullptr;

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
        const mcu::GpuMcuWorkerImage img_combine = mcu::gpu_mcu_moe_combine_image();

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
        auto r6 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes,
            mcu::kGpuMcuExl3GateUpSwigluSplitKR8NMajorSymbol);
        auto r8 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3GateUpSwigluR8Nt1NMajorSymbol);
        auto r9 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3DownR8Nt1NMajorSymbol);
        auto r10 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_combine.data, img_combine.bytes, mcu::kGpuMcuMoeCombineHyperApplyHc4Symbol);
        auto r11 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_combine.data, img_combine.bytes,
            mcu::kGpuMcuMoeCombineHyperApplyHc4RmsNormSymbol);
        if (!r0.ok() || !r1.ok() || !r2.ok() || !r3.ok() || !r4.ok() || !r5.ok() ||
            !r6.ok() || !r8.ok() || !r9.ok() || !r10.ok() || !r11.ok()) {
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
        co_gateup_splitk_nmajor = r6.release();
        co_gateup_nmajor = r8.release();
        co_down_nmajor = r9.release();
        co_combine_hc4 = r10.release();
        co_combine_hc4_norm = r11.release();

        constexpr uint32_t kNodeCount = 14u;
        constexpr uint32_t kVariantCount = 12u;
        constexpr uint32_t kKernargSlots = 32u;
        constexpr std::size_t kSlotStride = 512u;

        if (hipMalloc(&vram_kernarg, kSlotStride * kKernargSlots) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&output_dummy), 16u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&timestamps_dummy), 32u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&chain_counter), 2u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&completions), 4u * sizeof(mcu::GpuMcuDeviceCompletion)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&plan), kNodeCount * sizeof(mcu::McuPlanNode)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&variants), kVariantCount * sizeof(mcu::McuKernelVariantDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&retained), kVariantCount * sizeof(mcu::GpuMcuRetainedPacket)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&sources), kNodeCount * sizeof(mcu::McuKernargSourceDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&bindings), kNodeCount * sizeof(mcu::McuRuntimeNodeBinding)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&rules), sizeof(mcu::McuMoEDynamicRule)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&ptr_args), 8u * sizeof(mcu::McuPtrArg)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&slot_pool), kMcuMoeMaxSlots * sizeof(McuMoeSlotPayload)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&device_run_ctx), sizeof(mcu::GpuMcuFsmRunContext)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&shared_plan_table), 20u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&shared_act_buf, 16u * 2048u * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(&shared_out_buf, 16u * 4096u * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&shared_split_partial_buf),
                      16u * 2u * 4u * 16u * 128u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&signals_dev), 4u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&epoch_counter_dev), sizeof(uint32_t)) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(mcu moe runtime)", "allocation failed",
                                     __FILE__, __LINE__);
        }

        (void)hipMemsetAsync(vram_kernarg, 0, kSlotStride * kKernargSlots, copy_stream);
        (void)hipMemsetAsync(output_dummy, 0, 16u * sizeof(uint32_t), copy_stream);
        (void)hipMemsetAsync(timestamps_dummy, 0, 32u * sizeof(uint64_t), copy_stream);
        (void)hipMemsetAsync(chain_counter, 0, 2u * sizeof(uint64_t), copy_stream);
        (void)hipMemsetAsync(completions, 0, 4u * sizeof(mcu::GpuMcuDeviceCompletion), copy_stream);
        (void)hipMemsetAsync(device_run_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext), copy_stream);
        (void)hipMemsetAsync(signals_dev, 0, 4u * sizeof(uint32_t), copy_stream);
        (void)hipMemsetAsync(epoch_counter_dev, 0, sizeof(uint32_t), copy_stream);
        (void)hipMemsetAsync(ptr_args, 0, 8u * sizeof(mcu::McuPtrArg), copy_stream);

        std::array<uint32_t, 20u> h_shared_plan{};
        h_shared_plan[0] = 0u;
        h_shared_plan[1] = 1u;
        for (uint32_t r = 1u; r <= 16u; ++r) {
            h_shared_plan[1u + r] = r;
        }

        std::array<mcu::McuPlanNode, kNodeCount> h_plan{};
        h_plan[0].variant_id = 6u;
        h_plan[0].completion_slot = 0u;
        h_plan[0].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeChainLane1;
        h_plan[0].next = 1u;

        h_plan[1].variant_id = 5u;
        h_plan[1].completion_slot = 0u;
        h_plan[1].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeChainLane1;
        h_plan[1].next = 2u;

        h_plan[2].variant_id = 8u;
        h_plan[2].completion_slot = 0u;
        h_plan[2].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeChainLane1;
        h_plan[2].next = 3u;

        h_plan[3].variant_id = 0u;
        h_plan[3].completion_slot = 0u;
        h_plan[3].input_slot = 0u;
        h_plan[3].flags = mcu::kMcuNodeInWgpRouter;
        h_plan[3].next = 4u;

        h_plan[4].variant_id = 4u;
        h_plan[4].completion_slot = 0u;
        h_plan[4].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeDynamicMoE;
        h_plan[4].next = 5u;

        h_plan[5].variant_id = 5u;
        h_plan[5].completion_slot = 0u;
        h_plan[5].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeDynamicMoE;
        h_plan[5].next = 6u;

        h_plan[6].variant_id = 2u;
        h_plan[6].completion_slot = 0u;
        h_plan[6].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeDynamicMoE;
        h_plan[6].next = 7u;

        h_plan[7].variant_id = 9u;
        h_plan[7].completion_slot = 0u;
        h_plan[7].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeChainLane1 | mcu::kMcuNodeChainSignal;
        h_plan[7].next = 8u;

        h_plan[8].variant_id = 3u;
        h_plan[8].completion_slot = 0u;
        h_plan[8].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeDynamicMoE | mcu::kMcuNodeChainSignal;
        h_plan[8].next = 9u;

        h_plan[9].completion_slot = 0u;
        h_plan[9].flags = mcu::kMcuNodeWaitChain | mcu::kMcuNodeChainLane1;
        h_plan[9].next = 10u;

        h_plan[10].variant_id = 10u;
        h_plan[10].completion_slot = 0u;
        h_plan[10].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                           mcu::kMcuNodeChainSignal;
        h_plan[10].next = 11u;

        h_plan[11].completion_slot = 0u;
        h_plan[11].flags = mcu::kMcuNodeWaitChain;
        h_plan[11].next = 12u;

        h_plan[12].completion_slot = 0u;
        h_plan[12].flags = mcu::kMcuNodeInWgpCombineHc4;
        h_plan[12].next = 13u;

        h_plan[13].flags = mcu::kMcuNodeEnd;

        const mcu::AqlMemoryPolicy worker_policy =
            env_u32_or("SHELF_MCU_FAST_AQL_POLICY", 0u) != 0u
                ? mcu::kMcuAqlFastPolicy
                : mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kVariantCount> h_vars{
            mcu::make_kernel_variant(0u, co_router256.metadata(), 0u, 256u, 1u,
                                     worker_policy),
            mcu::make_kernel_variant(1u, co_router512.metadata(), 0u, 512u, 1u,
                                     worker_policy),
            mcu::make_kernel_variant(2u, co_gateup.metadata(), 0u, 512u, 4u,
                                     worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(3u, co_down.metadata(), 0u, 256u, 16u,
                                     worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(4u, co_gateup_splitk.metadata(), 0u, 512u, 4u,
                                     worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 4u, 1u),
            mcu::make_kernel_variant(5u, co_gateup_reduce.metadata(), 0u, 256u, 4u,
                                     worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(6u, co_gateup_splitk_nmajor.metadata(), 0u, 512u, 4u,
                                     worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 4u, 1u),
            mcu::make_kernel_variant(7u, co_gateup_reduce.metadata(), 0u, 256u, 4u,
                                     worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(8u, co_gateup_nmajor.metadata(), 0u, 512u, 4u,
                                     worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(9u, co_down_nmajor.metadata(), 0u, 256u, 16u,
                                     worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(10u, co_combine_hc4.metadata(), 0u, 256u, 1u,
                                     worker_policy),
            mcu::make_kernel_variant(11u, co_combine_hc4_norm.metadata(), 0u, 256u, 1u,
                                     worker_policy),
        };
        std::array<mcu::GpuMcuRetainedPacket, kVariantCount> h_ret{};
        for (uint32_t i = 0; i < kVariantCount; ++i) h_ret[i] = h_vars[i].packet;

        std::array<mcu::McuKernargSourceDesc, kNodeCount> h_srcs{};
        h_srcs[0] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 4), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[1] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 4), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[2] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 4), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[3] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 0), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[4] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 1), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[5] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 1), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[6] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 1), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[7] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 5), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[8] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 2), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[10] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 6), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};
        h_srcs[12] = mcu::McuKernargSourceDesc{
            reinterpret_cast<uint64_t>(ptr_args + 6), sizeof(mcu::McuPtrArg),
            mcu::kMcuKernargSourcePrepared};

        std::array<mcu::McuRuntimeNodeBinding, kNodeCount> h_bind{};
        for (uint32_t i = 0; i < kNodeCount; ++i) h_bind[i].enabled = 1u;
        h_bind[0].variant_id = 6u;
        h_bind[0].enabled = 0u;
        h_bind[1].variant_id = 5u;
        h_bind[1].enabled = 0u;
        h_bind[2].variant_id = 8u;
        h_bind[2].enabled = 0u;
        h_bind[3].variant_id = 0u;
        h_bind[4].variant_id = 4u;
        h_bind[4].enabled = 0u;
        h_bind[4].workgroup_count_x = 4u;
        h_bind[4].workgroup_count_y = 4u;
        h_bind[4].workgroup_count_z = 1u;
        h_bind[5].variant_id = 5u;
        h_bind[5].enabled = 0u;
        h_bind[5].workgroup_count_x = 4u;
        h_bind[5].workgroup_count_y = 1u;
        h_bind[5].workgroup_count_z = 1u;
        h_bind[6].variant_id = 2u;
        h_bind[6].workgroup_count_x = 4u;
        h_bind[6].workgroup_count_y = 1u;
        h_bind[6].workgroup_count_z = 1u;
        h_bind[7].variant_id = 9u;
        h_bind[7].enabled = 0u;
        h_bind[8].variant_id = 3u;
        h_bind[8].workgroup_count_x = 16u;
        h_bind[8].workgroup_count_y = 1u;
        h_bind[8].workgroup_count_z = 1u;
        h_bind[9].enabled = 0u;
        h_bind[10].variant_id = 10u;
        h_bind[10].enabled = 0u;
        h_bind[12].enabled = 0u;

        mcu::McuMoEDynamicRule h_rule{};
        h_rule.group_capacity = 128u;
        h_rule.dense_row_threshold = 4u;
        h_rule.target_count = 2u;
        h_rule.target_pc[0] = 6u;
        h_rule.target_pc[1] = 8u;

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
            hipMemcpyAsync(shared_plan_table, h_shared_plan.data(), sizeof(h_shared_plan),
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
        cfg.plan_id = 0x4d4f4533u;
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
        free_dev(shared_plan_table);
        free_dev(shared_act_buf);
        free_dev(shared_out_buf);
        free_dev(shared_split_partial_buf);
        free_dev(signals_dev);
        free_dev(epoch_counter_dev);
        note(co_combine_hc4_norm.shutdown());
        note(co_combine_hc4.shutdown());
        note(co_down_nmajor.shutdown());
        note(co_gateup_nmajor.shutdown());
        note(co_gateup_splitk_nmajor.shutdown());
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

bool exl3_4bpw_dense_weight_ok(const WeightSlot& w) noexcept {
    return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
           ::shelf::quantization::resolve_compute_policy(w.format, w.compute) ==
               ::shelf::quantization::ComputePolicy::Int8AccumI32 &&
           w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
           w.payload.exl3.svh != nullptr &&
           w.experts == 1u && w.exl3_rate_blocks() == nullptr &&
           !w.has_exl3_linear_dense2b() &&
           w.payload.exl3.ka == 4u && w.payload.exl3.half_rate == 0u &&
           w.payload.exl3.exl3_mod4_packed == 0u &&
           w.output_col_total == 0u && w.output_col_offset == 0u &&
           w.k_padded == w.cols &&
           (w.rows % krn::kExl3W16A16OutBlock) == 0u &&
           (w.cols % 128u) == 0u;
}

uint32_t choose_routed_splits(
    const HostExecutionContext& ctx,
    const MoePlanView& plan,
    const HostResolvedValue& v_hidden,
    const HostResolvedValue& v_act,
    uint32_t gateup_grid_x,
    uint32_t k_chunks,
    uint32_t row_stride_p,
    float*& split_partial_out) noexcept {
    split_partial_out = nullptr;
    if (plan.tokens < 2u || ctx.exl3_accum == nullptr || ctx.exl3_accum_bytes == 0u ||
        (reinterpret_cast<uintptr_t>(ctx.exl3_accum) & 15u) != 0u || k_chunks < 8u) {
        return 1u;
    }
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(ctx.exl3_accum);
    const uintptr_t p1 = p0 + ctx.exl3_accum_bytes;
    const uintptr_t i0 = reinterpret_cast<uintptr_t>(v_hidden.ptr);
    const uintptr_t i1 = i0 + static_cast<uint64_t>(plan.tokens) * v_hidden.row_stride * 2ull;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(v_act.ptr);
    const uintptr_t a1 = a0 + static_cast<uint64_t>(plan.row_capacity) * v_act.row_stride * 2ull;
    if ((p0 < i1 && i0 < p1) || (p0 < a1 && a0 < p1)) {
        return 1u;
    }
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
        split_partial_out = static_cast<float*>(ctx.exl3_accum);
        return target;
    }
    return 1u;
}

Result<McuMoeDeviceRuntime*> acquire_runtime(int device, bool capturing) {
    CaptureRelaxedGuard capture_guard(capturing);
    std::lock_guard<std::mutex> lock(g_mcu_moe_mutex);
    auto& slot_ptr = g_mcu_moe_runtimes[static_cast<size_t>(device)];
    if (!slot_ptr) {
        slot_ptr = std::make_unique<McuMoeDeviceRuntime>();
    }
    McuMoeDeviceRuntime* rt = slot_ptr.get();
    if (!rt->initialized) {
        const Status st = rt->init(device);
        if (!st.ok()) return st;
    }
    return rt;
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

Result<OptimizedLaunchResult> try_launch_moe_subblock_mcu(
    const Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    static const bool subblock_disabled =
        env_flag_disabled("SHELF_MCU_DISABLE_SUBBLOCK") ||
        std::getenv("SHELF_OP_DUMP") != nullptr ||
        std::getenv("SHELF_OP_SYNC") != nullptr ||
        std::getenv("SHELF_LINEAR_INPUT_DUMP") != nullptr;
    static const uint32_t subblock_max_rows =
        env_u32_or("SHELF_MCU_SUBBLOCK_MAX_ROWS", 1u);
    if (!mcu_moe_dynamic_enabled() || subblock_disabled ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.tp_active || ctx.cpu_projection != 0 ||
        ctx.weights == nullptr || ctx.workspace == nullptr ||
        ctx.actual_rows == 0u || ctx.actual_rows > subblock_max_rows ||
        ctx.actual_rows > 16u) {
        return kNone;
    }
    if (dispatch_index + 14u > dispatch_end || dispatch_end > program.dispatches.size()) {
        return kNone;
    }

    const DispatchBinding& d0 = program.dispatches[dispatch_index + 0u];
    const DispatchBinding& d1 = program.dispatches[dispatch_index + 1u];
    const DispatchBinding& d2 = program.dispatches[dispatch_index + 2u];
    const DispatchBinding& d3 = program.dispatches[dispatch_index + 3u];
    const DispatchBinding& d4 = program.dispatches[dispatch_index + 4u];
    const DispatchBinding& d5 = program.dispatches[dispatch_index + 5u];
    const DispatchBinding& d6 = program.dispatches[dispatch_index + 6u];
    const DispatchBinding& d7 = program.dispatches[dispatch_index + 7u];
    const DispatchBinding& d8 = program.dispatches[dispatch_index + 8u];
    const DispatchBinding& d9 = program.dispatches[dispatch_index + 9u];
    const DispatchBinding& d10 = program.dispatches[dispatch_index + 10u];
    const DispatchBinding& d11 = program.dispatches[dispatch_index + 11u];
    const DispatchBinding& d12 = program.dispatches[dispatch_index + 12u];
    const DispatchBinding& d13 = program.dispatches[dispatch_index + 13u];

    if (d0.kernel_id != KernelId::MOE_ROUTER || d0.input_count != 1u ||
        d0.parameter_index1 != ::shelf::runtime::kNoParameter ||
        d1.kernel_id != KernelId::MOE_PLAN_SCAN || d1.input_count != 0u ||
        d1.parameter_index0 != ::shelf::runtime::kNoParameter ||
        d2.kernel_id != KernelId::MOE_PLAN_SCATTER || d2.input_count != 0u ||
        d3.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || d3.input_count != 1u ||
        d3.output_count != 1u || d3.host_weight_index != ::shelf::runtime::kNoWeight ||
        d4.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || d4.input_count != 1u ||
        d4.output_count != 1u || d4.input_slots[0] != d3.input_slots[0] ||
        d4.host_weight_index != ::shelf::runtime::kNoWeight ||
        d5.kernel_id != KernelId::SWIGLU || d5.input_count != 2u || d5.output_count != 1u ||
        d5.input_slots[0] != d3.output_slots[0] || d5.input_slots[1] != d4.output_slots[0] ||
        d6.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || d6.input_count != 1u ||
        d6.output_count != 1u || d6.input_slots[0] != d5.output_slots[0] ||
        d6.host_weight_index != ::shelf::runtime::kNoWeight ||
        d7.kernel_id != KernelId::LINEAR_EXL3_INT8 || d7.input_count != 1u ||
        d7.output_count != 1u || d7.input_slots[0] != d3.input_slots[0] ||
        d8.kernel_id != KernelId::LINEAR_EXL3_INT8 || d8.input_count != 1u ||
        d8.output_count != 1u || d8.input_slots[0] != d3.input_slots[0] ||
        d9.kernel_id != KernelId::SWIGLU || d9.input_count != 2u || d9.output_count != 1u ||
        d9.input_slots[0] != d7.output_slots[0] || d9.input_slots[1] != d8.output_slots[0] ||
        d10.kernel_id != KernelId::LINEAR_EXL3_INT8 || d10.input_count != 1u ||
        d10.output_count != 1u || d10.input_slots[0] != d9.output_slots[0] ||
        d11.kernel_id != KernelId::SIGMOID || d11.input_count != 1u || d11.output_count != 1u ||
        d12.kernel_id != KernelId::MOE_COMBINE || d12.input_count != 3u || d12.output_count != 1u ||
        d12.flags != 3u ||
        d12.input_slots[0] != d6.output_slots[0] || d12.input_slots[1] != d10.output_slots[0] ||
        d12.input_slots[2] != d11.output_slots[0] ||
        d13.kernel_id != KernelId::HYPER_APPLY || d13.input_count != 3u || d13.output_count != 1u ||
        d13.input_slots[1] != d12.output_slots[0]) {
        return kNone;
    }

    auto same_scratch = [&](const DispatchBinding& d) {
        return d.scratch_slot == d0.scratch_slot && d.scratch_tokens == d0.scratch_tokens &&
               d.scratch_experts == d0.scratch_experts && d.scratch_top_k == d0.scratch_top_k;
    };
    if (!same_scratch(d1) || !same_scratch(d2) || !same_scratch(d3) ||
        !same_scratch(d4) || !same_scratch(d6) || !same_scratch(d12)) {
        return kNone;
    }

    const uint32_t skipped_slots[8] = {
        d3.output_slots[0], d4.output_slots[0], d7.output_slots[0],
        d8.output_slots[0], d9.output_slots[0], d10.output_slots[0],
        d11.output_slots[0], d12.output_slots[0],
    };
    for (size_t j = dispatch_index + 14u; j < program.dispatches.size(); ++j) {
        const auto& dj = program.dispatches[j];
        for (uint32_t k = 0u; k < dj.input_count; ++k) {
            for (uint32_t s = 0u; s < 8u; ++s) {
                if (dj.input_slots[k] == skipped_slots[s]) return kNone;
            }
        }
    }

    if (d3.weight_index >= ctx.weight_count || d4.weight_index >= ctx.weight_count ||
        d6.weight_index >= ctx.weight_count || d7.weight_index >= ctx.weight_count ||
        d8.weight_index >= ctx.weight_count || d10.weight_index >= ctx.weight_count) {
        return kNone;
    }
    const WeightSlot& gw = ctx.weights[d3.weight_index];
    const WeightSlot& uw = ctx.weights[d4.weight_index];
    const WeightSlot& dw = ctx.weights[d6.weight_index];
    const WeightSlot& sgw = ctx.weights[d7.weight_index];
    const WeightSlot& suw = ctx.weights[d8.weight_index];
    const WeightSlot& sdw = ctx.weights[d10.weight_index];
    if (!exl3_4bpw_grouped_weight_ok(gw) || !exl3_4bpw_grouped_weight_ok(uw) ||
        !exl3_4bpw_grouped_weight_ok(dw) || !exl3_4bpw_dense_weight_ok(sgw) ||
        !exl3_4bpw_dense_weight_ok(suw) || !exl3_4bpw_dense_weight_ok(sdw)) {
        return kNone;
    }
    if (gw.rows != uw.rows || gw.cols != uw.cols || dw.cols != gw.rows ||
        (gw.cols / 128u) < 8u || (dw.cols / 128u) >= 8u ||
        sgw.rows != suw.rows || sgw.cols != suw.cols || sdw.cols != sgw.rows ||
        sgw.cols != gw.cols || sdw.rows != dw.rows ||
        sgw.rows > 2048u || sdw.rows > 4096u) {
        return kNone;
    }

    const Result<MoePlanView> plan_res = resolve_moe_plan(program, d0, ctx);
    if (!plan_res.ok()) return plan_res.status();
    const MoePlanView& plan = plan_res.value();
    if (plan.tokens == 0u || plan.tokens > 16u ||
        plan.experts != 256u || plan.logit_experts != 256u || plan.top_k != 8u ||
        plan.expert_begin != 0u || plan.group_capacity == 0u ||
        plan.group_capacity > 65535u) {
        return kNone;
    }

    const uint32_t hc = d13.group_size;
    const uint32_t hidden = d13.flags;
    if (hc != 4u || hidden != dw.rows || hidden > 2048u || (hidden & 7u) != 0u) {
        return kNone;
    }
    const uint32_t width = hc * hidden;

    auto get_val = [&](uint32_t slot, HostResolvedValue& out) -> bool {
        const auto r = resolve_host_value(program, ValueId{slot}, ctx);
        if (!r.ok()) return false;
        out = r.value();
        return out.ptr != nullptr;
    };
    HostResolvedValue v_logits{}, v_slogit{}, v_hidden{}, v_act{}, v_down{};
    HostResolvedValue v_raw{}, v_inj{}, v_apply{};
    if (!get_val(d0.input_slots[0], v_logits) ||
        !get_val(d11.input_slots[0], v_slogit) ||
        !get_val(d3.input_slots[0], v_hidden) ||
        !get_val(d5.output_slots[0], v_act) ||
        !get_val(d6.output_slots[0], v_down) ||
        !get_val(d13.input_slots[0], v_raw) ||
        !get_val(d13.input_slots[2], v_inj) ||
        !get_val(d13.output_slots[0], v_apply)) {
        return kNone;
    }

    if (v_logits.dtype != ValueDType::F32 ||
        v_logits.row_domain != ValueRowDomain::TOKEN_ROWS || v_logits.feature_count < 256u ||
        (v_slogit.dtype != ValueDType::F32 && v_slogit.dtype != ValueDType::BF16) ||
        v_slogit.row_domain != ValueRowDomain::TOKEN_ROWS || v_slogit.feature_count != 1u ||
        v_slogit.row_stride == 0u ||
        v_hidden.dtype != ValueDType::BF16 ||
        v_hidden.row_domain != ValueRowDomain::TOKEN_ROWS || v_hidden.feature_count != gw.cols ||
        v_act.dtype != ValueDType::BF16 ||
        v_act.row_domain != ValueRowDomain::GROUPED_ROWS || v_act.feature_count != gw.rows ||
        v_down.dtype != ValueDType::BF16 ||
        v_down.row_domain != ValueRowDomain::GROUPED_ROWS || v_down.feature_count != hidden ||
        v_raw.dtype != ValueDType::BF16 || v_raw.row_domain != ValueRowDomain::TOKEN_ROWS ||
        v_raw.feature_count != width || v_raw.row_stride < width ||
        v_inj.dtype != ValueDType::BF16 || v_inj.row_domain != ValueRowDomain::TOKEN_ROWS ||
        v_inj.feature_count != hc || v_inj.row_stride < hc ||
        v_apply.dtype != ValueDType::BF16 || v_apply.row_domain != ValueRowDomain::TOKEN_ROWS ||
        v_apply.feature_count != width || v_apply.row_stride < width) {
        return kNone;
    }

    const uint64_t raw_bytes = row_span_bytes_local(plan.tokens, v_raw.row_stride, width, 2u);
    const uint64_t inj_bytes = row_span_bytes_local(plan.tokens, v_inj.row_stride, hc, 2u);
    const uint64_t apply_bytes = row_span_bytes_local(plan.tokens, v_apply.row_stride, width, 2u);
    const uint64_t expert_bytes =
        static_cast<uint64_t>(plan.row_capacity) * v_down.row_stride * 2u;
    const uint64_t gate_bytes = row_span_bytes_local(
        plan.tokens, v_slogit.row_stride, 1u, v_slogit.dtype == ValueDType::BF16 ? 2u : 4u);
    const bool raw_alias_ok =
        spans_disjoint_local(v_apply.ptr, apply_bytes, v_raw.ptr, raw_bytes) ||
        (v_apply.ptr == v_raw.ptr && v_apply.row_stride == v_raw.row_stride);
    if (!raw_alias_ok ||
        !spans_disjoint_local(v_apply.ptr, apply_bytes, v_inj.ptr, inj_bytes) ||
        !spans_disjoint_local(v_apply.ptr, apply_bytes, v_down.ptr, expert_bytes) ||
        !spans_disjoint_local(v_apply.ptr, apply_bytes, v_slogit.ptr, gate_bytes)) {
        return kNone;
    }

    bool with_rmsnorm = false;
    PhysicalRmsNormLaunch norm{};
    static const bool rmsnorm_enabled =
        std::getenv("SHELF_DISABLE_HYPER_APPLY_RMSNORM") == nullptr;
    if (rmsnorm_enabled && dispatch_index + 14u < dispatch_end) {
        const DispatchBinding& d14 = program.dispatches[dispatch_index + 14u];
        if (d14.kernel_id == KernelId::RMS_NORM &&
            d14.input_count == 1u && d14.output_count == 1u &&
            d14.input_slots[0] == d13.output_slots[0] &&
            d14.flags == static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::ONE_PLUS)) {
            const auto* norm_spec = program.find_value(ValueId{d14.output_slots[0]});
            if (norm_spec != nullptr && norm_spec->row_domain == ValueRowDomain::TOKEN_ROWS) {
                const auto resolved = resolve_rmsnorm_physical(program, d14, ctx, norm);
                if (!resolved.ok()) return resolved.status();
                if (resolved.value() == PhysicalResolveStatus::Applicable &&
                    norm.variant == PhysicalRmsNormVariant::Bf16PfOnePlus &&
                    norm.rows == plan.tokens && norm.features == width &&
                    norm.group_size == hidden &&
                    norm.input == reinterpret_cast<uint64_t>(v_apply.ptr) &&
                    norm.input_row_stride == v_apply.row_stride &&
                    norm.weight != 0u && norm.output != 0u &&
                    norm.output_row_stride >= width) {
                    const void* norm_ptr = reinterpret_cast<const void*>(norm.output);
                    const uint64_t norm_bytes =
                        row_span_bytes_local(plan.tokens, norm.output_row_stride, width, 2u);
                    if (spans_disjoint_local(norm_ptr, norm_bytes, v_raw.ptr, raw_bytes) &&
                        spans_disjoint_local(norm_ptr, norm_bytes, v_inj.ptr, inj_bytes) &&
                        spans_disjoint_local(norm_ptr, norm_bytes, v_apply.ptr, apply_bytes) &&
                        spans_disjoint_local(norm_ptr, norm_bytes, v_down.ptr, expert_bytes) &&
                        spans_disjoint_local(norm_ptr, norm_bytes, v_slogit.ptr, gate_bytes)) {
                        with_rmsnorm = true;
                    }
                }
            }
        }
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 ||
        static_cast<size_t>(device) >= g_mcu_moe_runtimes.size()) {
        return kNone;
    }

    auto rt_res = acquire_runtime(device, ctx.capturing_graph);
    if (!rt_res.ok()) return rt_res.status();
    McuMoeDeviceRuntime* rt = rt_res.value();

    void* const sact_ptr = rt->shared_act_buf;
    void* const sout_ptr = rt->shared_out_buf;
    const uint32_t sact_stride = sgw.rows;
    const uint32_t sout_stride = sdw.rows;

    krn::MoeCombineHyperApplyArgs comb_args{};
    comb_args.expert_output = static_cast<const ::shelf::bf16_t*>(v_down.ptr);
    comb_args.sel_weight = plan.arrays.sel_weight;
    comb_args.slot_row_of = plan.arrays.slot_row_of;
    comb_args.shared_output = static_cast<const ::shelf::bf16_t*>(sout_ptr);
    comb_args.shared_gate_weight = v_slogit.ptr;
    comb_args.raw = static_cast<const ::shelf::bf16_t*>(v_raw.ptr);
    comb_args.injection = static_cast<const ::shelf::bf16_t*>(v_inj.ptr);
    comb_args.norm_weight =
        with_rmsnorm ? reinterpret_cast<const ::shelf::bf16_t*>(norm.weight) : nullptr;
    comb_args.apply_output = static_cast<::shelf::bf16_t*>(v_apply.ptr);
    comb_args.norm_output =
        with_rmsnorm ? reinterpret_cast<::shelf::bf16_t*>(norm.output) : nullptr;
    comb_args.rows = plan.tokens;
    comb_args.top_k = plan.top_k;
    comb_args.hc = hc;
    comb_args.hidden = hidden;
    comb_args.expert_row_stride = v_down.row_stride;
    comb_args.shared_row_stride = sout_stride;
    comb_args.shared_gate_row_stride = v_slogit.row_stride;
    comb_args.raw_stride = v_raw.row_stride;
    comb_args.injection_stride = v_inj.row_stride;
    comb_args.apply_output_stride = v_apply.row_stride;
    comb_args.norm_output_stride = with_rmsnorm ? norm.output_row_stride : 0u;
    comb_args.eps = with_rmsnorm ? norm.eps : 1e-6f;
    comb_args.include_experts = true;
    comb_args.gate_sigmoid = true;
    comb_args.gate_bf16 = v_slogit.dtype == ValueDType::BF16;
    comb_args.with_rmsnorm = with_rmsnorm;

    if (!krn::moe_combine_hyper_apply_eligible(comb_args)) {
        if (with_rmsnorm) {
            comb_args.with_rmsnorm = false;
            comb_args.norm_weight = nullptr;
            comb_args.norm_output = nullptr;
            comb_args.norm_output_stride = 0u;
            with_rmsnorm = false;
            if (!krn::moe_combine_hyper_apply_eligible(comb_args)) return kNone;
        } else {
            return kNone;
        }
    }

    const uint32_t gateup_grid_x = gw.rows / krn::kExl3W16A16OutBlock;
    const uint32_t down_grid_x = dw.rows / krn::kExl3W16A16OutBlock;
    const uint32_t shared_gu_grid_x = sgw.rows / krn::kExl3W16A16OutBlock;
    const uint32_t shared_down_grid_x = sdw.rows / krn::kExl3W16A16OutBlock;
    const uint32_t k_chunks = gw.cols / 128u;
    const uint32_t row_stride_p =
        plan.tokens < krn::kExl3W16A16RowTile ? plan.tokens : krn::kExl3W16A16RowTile;

    float* split_partial = nullptr;
    const uint32_t splits = choose_routed_splits(
        ctx, plan, v_hidden, v_act, gateup_grid_x, k_chunks, row_stride_p, split_partial);

    static const uint32_t shared_splitk_env = env_u32_or("SHELF_MCU_SHARED_SPLITK", 4u);
    const uint32_t shared_splits =
        (plan.tokens >= 2u && k_chunks >= 8u && shared_splitk_env > 1u &&
         shared_gu_grid_x <= 16u)
            ? (shared_splitk_env <= 4u ? shared_splitk_env : 4u)
            : 1u;

    McuMoeSlotPayload payload{};
    payload.router.logits = static_cast<const float*>(v_logits.ptr);
    payload.router.stride = v_logits.row_stride;
    payload.router.rows = plan.tokens;
    payload.router.capacity = krn::moe_group_row_capacity(plan.tokens, 256u, 8u);
    payload.router.error_word = ctx.error_word;
    payload.router.route_freq = nullptr;
    payload.router.plan = plan.arrays;

    const uint32_t* sp_zero = rt->shared_plan_table + 0u;
    const uint32_t* sp_one = rt->shared_plan_table + 1u;
    const uint32_t* sp_rows = rt->shared_plan_table + 1u + plan.tokens;

    auto fill_shared_gu = [&](krn::Exl3GemmArgs& a, const WeightSlot& w) {
        a.trellis = w.payload.exl3.codes;
        a.suh = w.payload.exl3.suh;
        a.svh = w.payload.exl3.svh;
        a.input = v_hidden.ptr;
        a.output = nullptr;
        a.rows = krn::kExl3W16A16RowTile;
        a.out_features = w.rows;
        a.k = w.cols;
        a.input_row_stride = v_hidden.row_stride;
        a.output_row_stride = sact_stride;
        a.output_dtype = 0u;
        a.ka = w.payload.exl3.ka;
        a.half = w.payload.exl3.half_rate;
        a.groups = 1u;
        a.group_expert = sp_zero;
        a.group_rows = sp_rows;
        a.group_count = sp_one;
        a.group_row_base = sp_zero;
        a.row_token = nullptr;
        a.nmajor = true;
    };
    fill_shared_gu(payload.shared_gateup.gate, sgw);
    fill_shared_gu(payload.shared_gateup.up, suw);
    payload.shared_gateup.act_output = sact_ptr;
    payload.shared_gateup.split_partial =
        shared_splits > 1u ? rt->shared_split_partial_buf : nullptr;
    payload.shared_gateup.act_row_stride = sact_stride;
    payload.shared_gateup.bf16_intermediate = d9.flags != 0u ? 1u : 0u;
    payload.shared_gateup.splits = shared_splits;
    payload.shared_gateup.row_stride_p = row_stride_p;

    payload.shared_down.trellis = sdw.payload.exl3.codes;
    payload.shared_down.suh = sdw.payload.exl3.suh;
    payload.shared_down.svh = sdw.payload.exl3.svh;
    payload.shared_down.input = sact_ptr;
    payload.shared_down.output = sout_ptr;
    payload.shared_down.rows = krn::kExl3W16A16RowTile;
    payload.shared_down.out_features = sdw.rows;
    payload.shared_down.k = sdw.cols;
    payload.shared_down.input_row_stride = sact_stride;
    payload.shared_down.output_row_stride = sout_stride;
    payload.shared_down.output_dtype = 0u;
    payload.shared_down.ka = sdw.payload.exl3.ka;
    payload.shared_down.half = sdw.payload.exl3.half_rate;
    payload.shared_down.groups = 1u;
    payload.shared_down.group_expert = sp_zero;
    payload.shared_down.group_rows = sp_rows;
    payload.shared_down.group_count = sp_one;
    payload.shared_down.group_row_base = sp_zero;
    payload.shared_down.row_token = nullptr;
    payload.shared_down.nmajor = true;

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
    payload.down.output_dtype = 0u;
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

    payload.combine = comb_args;

    McuMoeSlotKey key{};
    key.logits = v_logits.ptr;
    key.shared_logit = v_slogit.ptr;
    key.hidden = v_hidden.ptr;
    key.act = v_act.ptr;
    key.down_out = v_down.ptr;
    key.raw = v_raw.ptr;
    key.injection = v_inj.ptr;
    key.apply_out = v_apply.ptr;
    key.norm_out = comb_args.norm_output;
    key.norm_weight = comb_args.norm_weight;
    key.hit_count = plan.arrays.hit_count;
    key.gate_codes = gw.payload.exl3.codes;
    key.up_codes = uw.payload.exl3.codes;
    key.down_codes = dw.payload.exl3.codes;
    key.shared_gate_codes = sgw.payload.exl3.codes;
    key.shared_up_codes = suw.payload.exl3.codes;
    key.shared_down_codes = sdw.payload.exl3.codes;
    key.split_partial = split_partial;
    key.rows = plan.tokens;
    key.splits = splits;
    key.shared_splits = shared_splits;
    key.hidden_stride = v_hidden.row_stride;
    key.act_stride = v_act.row_stride;
    key.down_stride = v_down.row_stride;
    key.bf16_intermediate = payload.gateup.bf16_intermediate;
    key.output_dtype = 0u;
    key.full_subblock = 1u;
    key.with_rmsnorm = with_rmsnorm ? 1u : 0u;

    McuMoeSlotPayload* dev_slot = nullptr;
    {
        CaptureRelaxedGuard capture_guard(ctx.capturing_graph);
        std::lock_guard<std::mutex> lock(g_mcu_moe_mutex);
        auto slot_res = rt->acquire_slot(key, payload);
        if (!slot_res.ok()) return slot_res.status();
        dev_slot = slot_res.value();
    }

    gpu_mcu_moe_bridge_kernel<<<1u, 32u, 0u, stream>>>(
        rt->ptr_args,
        rt->rules,
        rt->bindings,
        rt->epoch_counter_dev,
        rt->signals_dev,
        ctx.error_word,
        reinterpret_cast<uint64_t>(&dev_slot->router),
        reinterpret_cast<uint64_t>(&dev_slot->gateup),
        reinterpret_cast<uint64_t>(&dev_slot->down),
        reinterpret_cast<uint64_t>(&dev_slot->shared_gateup),
        reinterpret_cast<uint64_t>(&dev_slot->shared_down),
        reinterpret_cast<uint64_t>(&dev_slot->combine),
        plan.arrays.hit_count,
        plan.arrays.hit_rows,
        plan.group_capacity,
        plan.tokens,
        splits,
        shared_splits,
        gateup_grid_x,
        down_grid_x,
        shared_gu_grid_x,
        shared_down_grid_x,
        1u,
        with_rmsnorm ? 1u : 0u);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("gpu_mcu_moe_bridge_kernel(subblock) launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }

    const uint32_t consumed = with_rmsnorm ? 15u : 14u;
    record_physical_launch(1u);
    for (uint32_t i = 0u; i < consumed; ++i) record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, consumed};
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

    const uint32_t gateup_grid_x = gw.rows / krn::kExl3W16A16OutBlock;
    const uint32_t down_grid_x = dw.rows / krn::kExl3W16A16OutBlock;
    const uint32_t k_chunks = gw.cols / 128u;
    const uint32_t row_stride_p =
        plan.tokens < krn::kExl3W16A16RowTile ? plan.tokens : krn::kExl3W16A16RowTile;
    float* split_partial = nullptr;
    const uint32_t splits = choose_routed_splits(
        ctx, plan, v_hidden, v_act, gateup_grid_x, k_chunks, row_stride_p, split_partial);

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
    key.shared_splits = 1u;
    key.hidden_stride = v_hidden.row_stride;
    key.act_stride = v_act.row_stride;
    key.down_stride = v_down.row_stride;
    key.bf16_intermediate = payload.gateup.bf16_intermediate;
    key.output_dtype = payload.down.output_dtype;
    key.full_subblock = 0u;
    key.with_rmsnorm = 0u;

    auto rt_res = acquire_runtime(device, ctx.capturing_graph);
    if (!rt_res.ok()) return rt_res.status();
    McuMoeDeviceRuntime* rt = rt_res.value();

    McuMoeSlotPayload* dev_slot = nullptr;
    {
        CaptureRelaxedGuard capture_guard(ctx.capturing_graph);
        std::lock_guard<std::mutex> lock(g_mcu_moe_mutex);
        auto slot_res = rt->acquire_slot(key, payload);
        if (!slot_res.ok()) return slot_res.status();
        dev_slot = slot_res.value();
    }

    gpu_mcu_moe_bridge_kernel<<<1u, 32u, 0u, stream>>>(
        rt->ptr_args,
        rt->rules,
        rt->bindings,
        rt->epoch_counter_dev,
        rt->signals_dev,
        ctx.error_word,
        reinterpret_cast<uint64_t>(&dev_slot->router),
        reinterpret_cast<uint64_t>(&dev_slot->gateup),
        reinterpret_cast<uint64_t>(&dev_slot->down),
        0ull,
        0ull,
        0ull,
        plan.arrays.hit_count,
        plan.arrays.hit_rows,
        plan.group_capacity,
        plan.tokens,
        splits,
        1u,
        gateup_grid_x,
        down_grid_x,
        0u,
        0u,
        0u,
        0u);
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
