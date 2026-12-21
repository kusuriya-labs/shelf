#include <shelf/models/qwen4/model/mcu_moe_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/arch/hyper_connection/hyper_connection.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/kernels/arch/qsa/qsa_sparse.h>
#include <shelf/kernels/arch/gdn/conv1d.h>
#include <shelf/kernels/arch/gdn/recurrence.h>
#include <shelf/kernels/optimized/linear/config.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/fsm_worker.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>

#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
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
constexpr uint32_t kMcuGdnMaxChainSlots = 16u;
constexpr uint32_t kMcuMaxChainLayers = 40u;
constexpr uint32_t kMcuMoeBaseNodes = 13u;
constexpr uint32_t kMcuGdnLayerNodes = 21u;
constexpr uint32_t kMcuGdnTemplatePc = kMcuMoeBaseNodes;
constexpr uint32_t kMcuQsaTemplatePc = kMcuMoeBaseNodes + kMcuGdnLayerNodes;
constexpr uint32_t kMcuGdnLayerPtrs = 20u;
constexpr uint32_t kMcuTotalPlanNodes =
    kMcuMoeBaseNodes + 2u * kMcuGdnLayerNodes + 1u;
constexpr uint32_t kMcuTotalBindings =
    kMcuMoeBaseNodes + kMcuMaxChainLayers * kMcuGdnLayerNodes;
constexpr uint32_t kMcuTotalPtrArgs = 8u + kMcuMaxChainLayers * kMcuGdnLayerPtrs;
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

bool value_is_view_of_local(const Program& program, uint32_t view_slot,
                            uint32_t base_slot, uint32_t elem_offset,
                            uint32_t expected_features) noexcept {
    const auto* vb = program.find_value(ValueId{view_slot});
    const auto* bb = program.find_value(ValueId{base_slot});
    if (vb == nullptr || bb == nullptr) return false;
    if (vb->dtype != bb->dtype || vb->row_domain != bb->row_domain ||
        vb->feature_count != expected_features || vb->slot != bb->slot) {
        return false;
    }
    const uint64_t elem_bytes = ::shelf::runtime::value_dtype_bytes(vb->dtype);
    return vb->offset == bb->offset + static_cast<uint64_t>(elem_offset) * elem_bytes;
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

struct alignas(64) McuGdnMoeLayerPayload {
    krn::HyperReadFusedArgs attn_hc{};
    mcu::McuExl3B1RotatePairArgs rot_pair{};
    mcu::McuExl3B1LinearPairArgs in_qkv_z{};
    mcu::McuBf16LinearPairArgs in_ba{};
    krn::GdnConv1dSiluQkFusedArgs conv1d{};
    krn::GdnRecurrenceArgs recurrence{};
    mcu::McuGdnNormGateRotateArgs norm_gate_rot{};
    mcu::McuExl3B1RotateQuadArgs qsa_rot_quad{};
    mcu::McuExl3B1LinearQuadArgs qsa_qkv_idx{};
    mcu::McuQsaPrepQkvKvAppendArgs qsa_prep_qkv{};
    mcu::McuQsaSelectB1Args qsa_select{};
    mcu::McuQsaSparseAttnB1Args qsa_attn{};
    mcu::McuQsaReduceGateRotateArgs qsa_reduce_rot{};
    mcu::McuExl3B1LinearArgs out_proj{};
    krn::HyperApplyRmsNormArgs attn_apply{};
    krn::HyperReadFusedArgs mlp_hc{};
    mcu::McuBf16LinearPairArgs router_pair{};
    mcu::McuExl3GateUpSwigluArgs shared_gateup{};
    mcu::McuMoeDecodePlanArgs router{};
    mcu::McuExl3GateUpSwigluArgs routed_gateup{};
    krn::Exl3GemmArgs shared_down{};
    krn::Exl3GemmArgs routed_down{};
    krn::MoeCombineHyperApplyArgs combine{};
    const uint32_t* hit_count_ptr = nullptr;
    const uint32_t* hit_rows_ptr = nullptr;
    uint32_t group_capacity = 128u;
    uint32_t is_qsa = 0u;
    uint32_t qsa_attn_variant = 30u;
    uint32_t qsa_attn_splits = 16u;
    uint32_t qkv_z_grid_x = 96u;
    uint32_t ba_grid_x = 8u;
    uint32_t conv_grid_x = 8u;
    uint32_t rec_grid_x = 128u;
    uint32_t norm_mul_grid_x = 4u;
    uint32_t out_proj_grid_x = 32u;
    uint32_t out_proj_reduce_grid_x = 16u;
    uint32_t out_proj_splits = 4u;
    uint32_t pair_grid_x = 33u;
    uint32_t shared_gu_grid_x = 4u;
    uint32_t shared_down_grid_x = 16u;
    uint32_t gateup_grid_x = 4u;
    uint32_t down_grid_x = 16u;
    uint32_t reserved0 = 0u;
};

struct alignas(64) McuGdnMoeChainPayload {
    uint32_t layer_count = 0u;
    uint32_t reserved[15]{};
    McuGdnMoeLayerPayload layers[kMcuMaxChainLayers]{};
};

struct McuGdnMoeChainKey {
    const void* program_ptr = nullptr;
    uint32_t layer_count = 0u;
    const void* first_raw_or_normed = nullptr;
    const void* last_apply_out = nullptr;
    const void* last_norm_out = nullptr;
    const void* requests = nullptr;
    const void* conv_state = nullptr;
    const void* rec_state = nullptr;
    const void* qsa_pooled_base = nullptr;
    const void* kv_k_pool = nullptr;
    const void* block_tables = nullptr;
    const void* row_positions = nullptr;
    const void* qkv_codes[kMcuMaxChainLayers]{};
    const void* gate_codes[kMcuMaxChainLayers]{};
    uint32_t qsa_splits_first = 0u;
    uint32_t starts_with_rmsnorm = 0u;

    bool operator==(const McuGdnMoeChainKey& o) const noexcept {
        if (program_ptr != o.program_ptr ||
            layer_count != o.layer_count ||
            first_raw_or_normed != o.first_raw_or_normed ||
            last_apply_out != o.last_apply_out ||
            last_norm_out != o.last_norm_out ||
            requests != o.requests || conv_state != o.conv_state ||
            rec_state != o.rec_state ||
            qsa_pooled_base != o.qsa_pooled_base ||
            kv_k_pool != o.kv_k_pool ||
            block_tables != o.block_tables ||
            row_positions != o.row_positions ||
            qsa_splits_first != o.qsa_splits_first ||
            starts_with_rmsnorm != o.starts_with_rmsnorm) {
            return false;
        }
        for (uint32_t i = 0u; i < layer_count; ++i) {
            if (qkv_codes[i] != o.qkv_codes[i] || gate_codes[i] != o.gate_codes[i]) {
                return false;
            }
        }
        return true;
    }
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

__device__ __forceinline__ void bridge_ring_and_wait(
    uint32_t* epoch_counter,
    uint32_t* signals,
    uint32_t* error_word,
    uint32_t rows,
    uint32_t entry_pc,
    uint32_t stop_pc,
    uint32_t layer_count = 0u) {
    signals[3] = rows;
    signals[4] = entry_pc;
    signals[5] = stop_pc;
    signals[6] = layer_count;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");

    const uint32_t epoch = atomicAdd(epoch_counter, 1u) + 1u;
    __scoped_atomic_store_n(signals + 0, epoch, __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_DEVICE);

    uint64_t spins = 0u;
    while (__scoped_atomic_load_n(signals + 1, __ATOMIC_ACQUIRE,
                                  __MEMORY_SCOPE_DEVICE) != epoch) {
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
    {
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
        bindings[8].variant_override =
            (rows == 1u && full_subblock != 0u) ? 24u : 0xFFFFFFFFu;
        bindings[8].workgroup_count_x = down_grid_x;
        bindings[8].workgroup_count_y = 1u;
        bindings[8].workgroup_count_z = 1u;
        if (full_subblock != 0u) {
            bindings[7].variant_override = rows == 1u ? 25u : 0xFFFFFFFFu;
        }
        bindings[11].enabled = 1u;
    }
    bridge_ring_and_wait(epoch_counter, signals, error_word, rows,
                         0u, kMcuMoeBaseNodes);
}

__global__ void gpu_mcu_gdn_moe_bridge_kernel(
    mcu::McuPtrArg* ptr_args,
    mcu::McuMoEDynamicRule* rules,
    mcu::McuRuntimeNodeBinding* bindings,
    mcu::McuLayerScheduleEntry* layer_schedule,
    uint64_t* last_chain_ptr,
    uint32_t* epoch_counter,
    uint32_t* signals,
    uint32_t* error_word,
    const McuGdnMoeChainPayload* chain) {
    if (blockIdx.x != 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_layers = chain->layer_count;
    const uint64_t cur_chain = reinterpret_cast<uint64_t>(chain);
    const bool same_chain = (*last_chain_ptr == cur_chain);

    if (tid < n_layers) {
        const uint32_t l = tid;
        const uint32_t b0 = kMcuMoeBaseNodes + l * kMcuGdnLayerNodes;
        if (same_chain) {
            bindings[b0 + 15u].enabled = 1u;
            bindings[b0 + 17u].enabled = 1u;
        } else {
            const McuGdnMoeLayerPayload& lp = chain->layers[l];
            const uint32_t p0 = 8u + l * kMcuGdnLayerPtrs;

            mcu::McuLayerScheduleEntry& sched = layer_schedule[l];
            sched.entry_pc = lp.is_qsa != 0u ? kMcuQsaTemplatePc : kMcuGdnTemplatePc;
            sched.stop_pc = sched.entry_pc + kMcuGdnLayerNodes;
            sched.ptr_args_byte_offset =
                l * kMcuGdnLayerPtrs * static_cast<uint32_t>(sizeof(mcu::McuPtrArg));
            sched.bindings_offset = b0;
            sched.rule_idx = 1u + l;

            ptr_args[p0 + 0u].ptr = reinterpret_cast<uint64_t>(&lp.attn_hc);
            if (lp.is_qsa != 0u) {
                ptr_args[p0 + 1u].ptr = reinterpret_cast<uint64_t>(&lp.qsa_rot_quad);
                ptr_args[p0 + 2u].ptr = reinterpret_cast<uint64_t>(&lp.qsa_qkv_idx);
                ptr_args[p0 + 3u].ptr = reinterpret_cast<uint64_t>(&lp.qsa_prep_qkv);
                ptr_args[p0 + 4u].ptr = reinterpret_cast<uint64_t>(&lp.qsa_select);
                ptr_args[p0 + 5u].ptr = reinterpret_cast<uint64_t>(&lp.qsa_attn);
                ptr_args[p0 + 6u].ptr = reinterpret_cast<uint64_t>(&lp.qsa_reduce_rot);
            } else {
                ptr_args[p0 + 1u].ptr = reinterpret_cast<uint64_t>(&lp.in_qkv_z);
                ptr_args[p0 + 3u].ptr = reinterpret_cast<uint64_t>(&lp.in_ba);
                ptr_args[p0 + 4u].ptr = reinterpret_cast<uint64_t>(&lp.conv1d);
                ptr_args[p0 + 5u].ptr = reinterpret_cast<uint64_t>(&lp.recurrence);
                ptr_args[p0 + 6u].ptr = reinterpret_cast<uint64_t>(&lp.norm_gate_rot);
                ptr_args[p0 + 17u].ptr = reinterpret_cast<uint64_t>(&lp.rot_pair);
            }
            ptr_args[p0 + 7u].ptr = reinterpret_cast<uint64_t>(&lp.out_proj);
            ptr_args[p0 + 8u].ptr = reinterpret_cast<uint64_t>(&lp.attn_apply);
            ptr_args[p0 + 9u].ptr = reinterpret_cast<uint64_t>(&lp.mlp_hc);
            ptr_args[p0 + 10u].ptr = reinterpret_cast<uint64_t>(&lp.router_pair);
            ptr_args[p0 + 11u].ptr = reinterpret_cast<uint64_t>(&lp.shared_gateup);
            ptr_args[p0 + 12u].ptr = reinterpret_cast<uint64_t>(&lp.router);
            ptr_args[p0 + 13u].ptr = reinterpret_cast<uint64_t>(&lp.routed_gateup);
            ptr_args[p0 + 14u].ptr = reinterpret_cast<uint64_t>(&lp.shared_down);
            ptr_args[p0 + 15u].ptr = reinterpret_cast<uint64_t>(&lp.routed_down);
            ptr_args[p0 + 16u].ptr = reinterpret_cast<uint64_t>(&lp.combine);

            mcu::McuMoEDynamicRule& rule = rules[1u + l];
            rule.hit_count_ptr = lp.hit_count_ptr;
            rule.hit_rows_ptr = lp.hit_rows_ptr;
            rule.group_capacity = lp.group_capacity;
            rule.dense_row_threshold = 4u;
            rule.target_count = 2u;
            rule.target_pc[0] = b0 + 15u;
            rule.target_pc[1] = b0 + 17u;

            auto set_b = [&](uint32_t off, uint16_t var_id, uint32_t gx, uint32_t gy = 1u) {
                mcu::McuRuntimeNodeBinding& b = bindings[b0 + off];
                b.enabled = 1u;
                b.variant_id = var_id;
                b.variant_override = 0xFFFFFFFFu;
                b.workgroup_count_x = gx;
                b.workgroup_count_y = gy;
                b.workgroup_count_z = 1u;
            };
            set_b(0u, 14u, 62u);
            if (lp.is_qsa != 0u) {
                set_b(1u, 26u, 4u);
                set_b(2u, 27u, 77u);
                set_b(3u, 28u, 23u);
                set_b(4u, 29u, 1u);
                set_b(5u, static_cast<uint16_t>(lp.qsa_attn_variant), lp.qsa_attn_splits, 2u);
                set_b(6u, 33u, 16u);
            } else {
                set_b(1u, 19u, 2u);
                set_b(2u, 21u, lp.qkv_z_grid_x);
                set_b(3u, 12u, lp.ba_grid_x);
                set_b(4u, 16u, lp.conv_grid_x);
                set_b(5u, 17u, lp.rec_grid_x);
                set_b(6u, 20u, lp.norm_mul_grid_x);
            }
            set_b(7u, 22u, lp.out_proj_grid_x, lp.out_proj_splits);
            set_b(8u, 23u, lp.out_proj_reduce_grid_x);
            set_b(9u, 15u, 4u);
            set_b(10u, 14u, 62u);
            set_b(11u, 12u, lp.pair_grid_x);
            set_b(12u, 0u, 1u);
            set_b(13u, 8u, lp.shared_gu_grid_x);
            set_b(14u, 0u, 1u);
            set_b(15u, 2u, lp.gateup_grid_x);
            set_b(16u, 25u, lp.shared_down_grid_x);
            set_b(17u, 24u, lp.down_grid_x);
            set_b(18u, 0u, 1u);
            set_b(19u, 0u, 1u);
            set_b(20u, 0u, 1u);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        if (!same_chain) *last_chain_ptr = cur_chain;
        bridge_ring_and_wait(epoch_counter, signals, error_word, 1u,
                             0u, 0u, n_layers);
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
    mcu::GpuMcuAqlCodeObject co_bf16_pair_r1;
    mcu::GpuMcuAqlCodeObject co_linear_pk_nmajor;
    mcu::GpuMcuAqlCodeObject co_hc_read_r1;
    mcu::GpuMcuAqlCodeObject co_hc_apply_norm;
    mcu::GpuMcuAqlCodeObject co_gdn_conv1d;
    mcu::GpuMcuAqlCodeObject co_gdn_rec;
    mcu::GpuMcuAqlCodeObject co_gdn_norm_mul;
    mcu::GpuMcuAqlCodeObject co_b1_rot_pair;
    mcu::GpuMcuAqlCodeObject co_b1_gdn_norm_rot;
    mcu::GpuMcuAqlCodeObject co_b1_r8_s1;
    mcu::GpuMcuAqlCodeObject co_b1_r8_splitk;
    mcu::GpuMcuAqlCodeObject co_b1_r8_reduce;
    mcu::GpuMcuAqlCodeObject co_b1_routed_down;
    mcu::GpuMcuAqlCodeObject co_b1_shared_down;
    mcu::GpuMcuAqlCodeObject co_b1_rot_quad;
    mcu::GpuMcuAqlCodeObject co_b1_r8_quad_s1;
    mcu::GpuMcuAqlCodeObject co_qsa_prep_qkv;
    mcu::GpuMcuAqlCodeObject co_qsa_select;
    mcu::GpuMcuAqlCodeObject co_qsa_attn_rotg4;
    mcu::GpuMcuAqlCodeObject co_qsa_attn_bf16;
    mcu::GpuMcuAqlCodeObject co_qsa_attn_fp8;
    mcu::GpuMcuAqlCodeObject co_qsa_reduce_gate_rot;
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
    mcu::McuLayerScheduleEntry* layer_schedule = nullptr;
    mcu::McuMoEDynamicRule* rules = nullptr;
    mcu::McuPtrArg* ptr_args = nullptr;
    McuMoeSlotPayload* slot_pool = nullptr;
    McuGdnMoeChainPayload* chain_slot_pool = nullptr;
    mcu::GpuMcuFsmRunContext* device_run_ctx = nullptr;
    uint32_t* shared_plan_table = nullptr;
    void* shared_act_buf = nullptr;
    void* shared_out_buf = nullptr;
    float* shared_split_partial_buf = nullptr;
    krn::HyperReadWorkState* hc_work_dev = nullptr;
    int8_t* b1_codes0 = nullptr;
    float* b1_scales0 = nullptr;
    int8_t* b1_codes1 = nullptr;
    float* b1_scales1 = nullptr;
    int8_t* b1_codes2 = nullptr;
    float* b1_scales2 = nullptr;
    int8_t* b1_codes3 = nullptr;
    float* b1_scales3 = nullptr;
    float* b1_yprime = nullptr;
    int32_t* qsa_dense_blocks = nullptr;
    uint32_t* qsa_dense_counts = nullptr;
    float* qsa_partials = nullptr;
    ::shelf::bf16_t* qsa_scratch_bf16 = nullptr;

    uint32_t* signals_dev = nullptr;
    uint32_t* epoch_counter_dev = nullptr;
    uint64_t* last_chain_dev = nullptr;

    struct FastChainCacheEntry {
        const Program* program = nullptr;
        size_t dispatch_index = 0u;
        size_t dispatch_end = 0u;
        bool starts_with_rmsnorm = false;
        const void* workspace = nullptr;
        const void* weights = nullptr;
        const void* row_sequence_slots = nullptr;
        const void* row_positions = nullptr;
        const void* requests = nullptr;
        const void* error_word = nullptr;
        uint32_t qsa_splits = 0u;
        uint32_t out_proj_splits = 0u;
        uint32_t consumed = 0u;
        McuGdnMoeChainPayload* dev_chain = nullptr;
    };
    std::vector<FastChainCacheEntry> fast_chain_cache;

    std::vector<McuMoeSlotKey> slot_keys;
    uint32_t next_slot = 0u;
    std::vector<McuGdnMoeChainKey> chain_slot_keys;
    uint32_t next_chain_slot = 0u;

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
        const mcu::GpuMcuWorkerImage img_pair = mcu::gpu_mcu_bf16_linear_pair_image();
        const mcu::GpuMcuWorkerImage img_hc = mcu::gpu_mcu_hyper_connection_image();
        const mcu::GpuMcuWorkerImage img_conv = mcu::gpu_mcu_gdn_conv1d_image();
        const mcu::GpuMcuWorkerImage img_rec = mcu::gpu_mcu_gdn_recurrence_image();
        const mcu::GpuMcuWorkerImage img_qsa_kc = mcu::gpu_mcu_qsa_key_cache_image();
        const mcu::GpuMcuWorkerImage img_qsa_sel = mcu::gpu_mcu_qsa_select_image();
        const mcu::GpuMcuWorkerImage img_qsa_sp = mcu::gpu_mcu_qsa_sparse_image();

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
        auto r12 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_pair.data, img_pair.bytes, mcu::kGpuMcuBf16LinearPairR1Symbol);
        auto r13 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3LinearR8Nt1PkNMajorSymbol);
        auto r14 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hc.data, img_hc.bytes, mcu::kGpuMcuHyperReadFusedR1Symbol);
        auto r15 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_hc.data, img_hc.bytes, mcu::kGpuMcuHyperApplyRmsNorm256Symbol);
        auto r16 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_conv.data, img_conv.bytes, mcu::kGpuMcuGdnConv1dSiluQkSymbol);
        auto r17 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_rec.data, img_rec.bytes, mcu::kGpuMcuGdnRecurrenceDecodeVecSymbol);
        auto r18 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_rec.data, img_rec.bytes, mcu::kGpuMcuGdnNormSigmoidMulSymbol);
        auto r19 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3B1RotatePairSymbol);
        auto r20 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3B1GdnNormGateRotateSymbol);
        auto r21 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3B1R8NMajorPairS1Symbol);
        auto r22 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3B1R8NMajorSplitKSymbol);
        auto r23 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3B1R8ReduceBf16Symbol);
        auto r24 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3B1RoutedDownR8Symbol);
        auto r25 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3B1SharedDownR8Symbol);
        auto r26 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3B1RotateQuadSymbol);
        auto r27 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuExl3B1R8NMajorQuadS1Symbol);
        auto r28 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_qsa_kc.data, img_qsa_kc.bytes, mcu::kGpuMcuQsaPrepQkvKvAppendB1Symbol);
        auto r29 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_qsa_sel.data, img_qsa_sel.bytes, mcu::kGpuMcuQsaSelectB1Symbol);
        auto r30 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_qsa_sp.data, img_qsa_sp.bytes, mcu::kGpuMcuQsaSparseAttnRotG4B1Symbol);
        auto r31 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_qsa_sp.data, img_qsa_sp.bytes, mcu::kGpuMcuQsaSparseAttnBf16B1Symbol);
        auto r32 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_qsa_sp.data, img_qsa_sp.bytes, mcu::kGpuMcuQsaSparseAttnFp8B1Symbol);
        auto r33 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img_exl3.data, img_exl3.bytes, mcu::kGpuMcuQsaReduceGateRotateB1Symbol);
        if (!r0.ok() || !r1.ok() || !r2.ok() || !r3.ok() || !r4.ok() || !r5.ok() ||
            !r6.ok() || !r8.ok() || !r9.ok() || !r10.ok() || !r11.ok() || !r12.ok() ||
            !r13.ok() || !r14.ok() || !r15.ok() || !r16.ok() || !r17.ok() || !r18.ok() ||
            !r19.ok() || !r20.ok() || !r21.ok() || !r22.ok() || !r23.ok() ||
            !r24.ok() || !r25.ok() || !r26.ok() || !r27.ok() || !r28.ok() ||
            !r29.ok() || !r30.ok() || !r31.ok() || !r32.ok() || !r33.ok()) {
            (void)shutdown();
            return Status::invalid_state("failed to load MoE/GDN/QSA GPU-MCU HSACO kernels",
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
        co_bf16_pair_r1 = r12.release();
        co_linear_pk_nmajor = r13.release();
        co_hc_read_r1 = r14.release();
        co_hc_apply_norm = r15.release();
        co_gdn_conv1d = r16.release();
        co_gdn_rec = r17.release();
        co_gdn_norm_mul = r18.release();
        co_b1_rot_pair = r19.release();
        co_b1_gdn_norm_rot = r20.release();
        co_b1_r8_s1 = r21.release();
        co_b1_r8_splitk = r22.release();
        co_b1_r8_reduce = r23.release();
        co_b1_routed_down = r24.release();
        co_b1_shared_down = r25.release();
        co_b1_rot_quad = r26.release();
        co_b1_r8_quad_s1 = r27.release();
        co_qsa_prep_qkv = r28.release();
        co_qsa_select = r29.release();
        co_qsa_attn_rotg4 = r30.release();
        co_qsa_attn_bf16 = r31.release();
        co_qsa_attn_fp8 = r32.release();
        co_qsa_reduce_gate_rot = r33.release();

        constexpr uint32_t kNodeCount = kMcuTotalPlanNodes;
        constexpr uint32_t kVariantCount = 34u;
        constexpr uint32_t kKernargSlots = 64u;
        constexpr uint32_t kRuleCount = 1u + kMcuMaxChainLayers;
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
            hipMalloc(reinterpret_cast<void**>(&bindings), kMcuTotalBindings * sizeof(mcu::McuRuntimeNodeBinding)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&layer_schedule), kMcuMaxChainLayers * sizeof(mcu::McuLayerScheduleEntry)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&rules), kRuleCount * sizeof(mcu::McuMoEDynamicRule)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&ptr_args), kMcuTotalPtrArgs * sizeof(mcu::McuPtrArg)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&slot_pool), kMcuMoeMaxSlots * sizeof(McuMoeSlotPayload)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&chain_slot_pool), kMcuGdnMaxChainSlots * sizeof(McuGdnMoeChainPayload)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&device_run_ctx), sizeof(mcu::GpuMcuFsmRunContext)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&shared_plan_table), 20u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&shared_act_buf, 16u * 2048u * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(&shared_out_buf, 16u * 4096u * sizeof(uint16_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&shared_split_partial_buf),
                      16u * 2u * 4u * 16u * 128u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&hc_work_dev), sizeof(krn::HyperReadWorkState)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b1_codes0), 8192u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b1_scales0), 64u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b1_codes1), 8192u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b1_scales1), 64u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b1_codes2), 8192u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b1_scales2), 64u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b1_codes3), 8192u) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b1_scales3), 64u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&b1_yprime), 4u * 8192u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&qsa_dense_blocks), 512u * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&qsa_dense_counts), 4u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&qsa_partials), 2u * 32u * 2064u * sizeof(float)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&qsa_scratch_bf16), 32768u * sizeof(::shelf::bf16_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&signals_dev), 8u * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&epoch_counter_dev), sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&last_chain_dev), sizeof(uint64_t)) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(mcu moe runtime)", "allocation failed",
                                     __FILE__, __LINE__);
        }

        if (hipMemsetAsync(vram_kernarg, 0, kSlotStride * kKernargSlots, copy_stream) != hipSuccess ||
            hipMemsetAsync(output_dummy, 0, 16u * sizeof(uint32_t), copy_stream) != hipSuccess ||
            hipMemsetAsync(timestamps_dummy, 0, 32u * sizeof(uint64_t), copy_stream) != hipSuccess ||
            hipMemsetAsync(chain_counter, 0, 2u * sizeof(uint64_t), copy_stream) != hipSuccess ||
            hipMemsetAsync(completions, 0, 4u * sizeof(mcu::GpuMcuDeviceCompletion), copy_stream) != hipSuccess ||
            hipMemsetAsync(device_run_ctx, 0, sizeof(mcu::GpuMcuFsmRunContext), copy_stream) != hipSuccess ||
            hipMemsetAsync(hc_work_dev, 0, sizeof(krn::HyperReadWorkState), copy_stream) != hipSuccess ||
            hipMemsetAsync(signals_dev, 0, 8u * sizeof(uint32_t), copy_stream) != hipSuccess ||
            hipMemsetAsync(epoch_counter_dev, 0, sizeof(uint32_t), copy_stream) != hipSuccess ||
            hipMemsetAsync(last_chain_dev, 0, sizeof(uint64_t), copy_stream) != hipSuccess ||
            hipMemsetAsync(ptr_args, 0, kMcuTotalPtrArgs * sizeof(mcu::McuPtrArg), copy_stream) != hipSuccess ||
            hipMemsetAsync(layer_schedule, 0,
                             kMcuMaxChainLayers * sizeof(mcu::McuLayerScheduleEntry), copy_stream) != hipSuccess ||
            hipMemsetAsync(qsa_dense_counts, 0, 4u * sizeof(uint32_t), copy_stream) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMemsetAsync(MCU)", "initialization failed", __FILE__, __LINE__);
        }
        std::array<uint32_t, 20u> h_shared_plan{};
        h_shared_plan[0] = 0u;
        h_shared_plan[1] = 1u;
        for (uint32_t r = 1u; r <= 16u; ++r) {
            h_shared_plan[1u + r] = r;
        }

        std::array<mcu::McuPlanNode, kNodeCount> h_plan{};
        std::array<mcu::McuKernargSourceDesc, kNodeCount> h_srcs{};
        std::vector<mcu::McuRuntimeNodeBinding> h_bind(kMcuTotalBindings);

        auto set_src = [&](uint32_t pc, uint32_t ptr_idx) {
            h_srcs[pc] = mcu::McuKernargSourceDesc{
                reinterpret_cast<uint64_t>(ptr_args + ptr_idx),
                sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        };

        h_plan[0].variant_id = 6u;
        h_plan[0].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeChainLane1;
        h_plan[0].next = 1u;
        set_src(0u, 4u);

        h_plan[1].variant_id = 5u;
        h_plan[1].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeChainLane1;
        h_plan[1].next = 2u;
        set_src(1u, 4u);

        h_plan[2].variant_id = 8u;
        h_plan[2].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeChainLane1;
        h_plan[2].next = 3u;
        set_src(2u, 4u);

        h_plan[3].variant_id = 0u;
        h_plan[3].input_slot = 0u;
        h_plan[3].flags = mcu::kMcuNodeInWgpRouter;
        h_plan[3].next = 4u;
        set_src(3u, 0u);

        h_plan[4].variant_id = 4u;
        h_plan[4].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeDynamicMoE;
        h_plan[4].next = 5u;
        set_src(4u, 1u);

        h_plan[5].variant_id = 5u;
        h_plan[5].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeDynamicMoE;
        h_plan[5].next = 6u;
        set_src(5u, 1u);

        h_plan[6].variant_id = 2u;
        h_plan[6].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeDynamicMoE;
        h_plan[6].next = 7u;
        set_src(6u, 1u);

        h_plan[7].variant_id = 9u;
        h_plan[7].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeChainLane1 | mcu::kMcuNodeChainSignal;
        h_plan[7].next = 8u;
        set_src(7u, 5u);

        h_plan[8].variant_id = 3u;
        h_plan[8].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
                          mcu::kMcuNodeDynamicMoE | mcu::kMcuNodeChainSignal;
        h_plan[8].next = 9u;
        set_src(8u, 2u);

        h_plan[9].flags = mcu::kMcuNodeWaitChain | mcu::kMcuNodeChainLane1;
        h_plan[9].next = 10u;

        h_plan[10].variant_id = 10u;
        h_plan[10].flags = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable | mcu::kMcuNodeChainSignal;
        h_plan[10].next = 11u;
        set_src(10u, 6u);

        h_plan[11].flags = mcu::kMcuNodeWaitChain;
        h_plan[11].next = 12u;

        h_plan[12].flags = mcu::kMcuNodeInWgpCombineHc4;
        h_plan[12].next = kMcuMoeBaseNodes;
        set_src(12u, 6u);

        for (uint32_t i = 0u; i < kMcuMoeBaseNodes; ++i) h_bind[i].enabled = 0u;
        h_bind[0].variant_id = 6u;
        h_bind[1].variant_id = 5u;
        h_bind[2].variant_id = 8u;
        h_bind[3].variant_id = 0u;
        h_bind[4].variant_id = 4u;
        h_bind[5].variant_id = 5u;
        h_bind[6].variant_id = 2u;
        h_bind[7].variant_id = 9u;
        h_bind[8].variant_id = 3u;
        h_bind[10].variant_id = 10u;

        {
            const uint32_t p0 = 8u;
            const uint32_t kChain = mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable;
            const uint32_t kChainL1 = kChain | mcu::kMcuNodeChainLane1;
            auto def_node = [&](uint32_t base_pc, uint32_t off, uint16_t var_id, uint32_t flags,
                                int32_t ptr_off) {
                const uint32_t pc = base_pc + off;
                h_plan[pc].variant_id = var_id;
                h_plan[pc].completion_slot = 0u;
                h_plan[pc].flags = flags;
                h_plan[pc].next = static_cast<uint16_t>(pc + 1u);
                if (ptr_off >= 0) set_src(pc, p0 + static_cast<uint32_t>(ptr_off));
            };

            const uint32_t g = kMcuGdnTemplatePc;
            def_node(g, 0u, 14u, kChain, 0);
            def_node(g, 1u, 19u, kChain, 17);
            def_node(g, 2u, 21u, kChain, 1);
            def_node(g, 3u, 12u, kChain, 3);
            def_node(g, 4u, 16u, kChain, 4);
            def_node(g, 5u, 17u, kChain, 5);
            def_node(g, 6u, 20u, kChain, 6);
            def_node(g, 7u, 22u, kChain, 7);
            def_node(g, 8u, 23u, kChain, 7);
            def_node(g, 9u, 15u, kChain, 8);
            def_node(g, 10u, 14u, kChain, 9);
            def_node(g, 11u, 12u, kChain | mcu::kMcuNodeChainSignal, 10);
            def_node(g, 12u, 0u, mcu::kMcuNodeWaitChain, -1);
            def_node(g, 13u, 8u, kChainL1, 11);
            def_node(g, 14u, 0u, mcu::kMcuNodeInWgpRouter, 12);
            h_plan[g + 14u].input_slot = 0u;
            def_node(g, 15u, 2u, kChain | mcu::kMcuNodeDynamicMoE, 13);
            def_node(g, 16u, 25u, kChainL1 | mcu::kMcuNodeChainSignal, 14);
            def_node(g, 17u, 24u, kChain | mcu::kMcuNodeDynamicMoE | mcu::kMcuNodeChainSignal, 15);
            def_node(g, 18u, 0u, mcu::kMcuNodeWaitChain | mcu::kMcuNodeChainLane1, -1);
            def_node(g, 19u, 0u, mcu::kMcuNodeWaitChain, -1);
            def_node(g, 20u, 0u, mcu::kMcuNodeInWgpCombineHc4, 16);

            const uint32_t q = kMcuQsaTemplatePc;
            def_node(q, 0u, 14u, kChain, 0);
            def_node(q, 1u, 26u, kChain, 1);
            def_node(q, 2u, 27u, kChain, 2);
            def_node(q, 3u, 28u, kChain, 3);
            def_node(q, 4u, 29u, kChain, 4);
            def_node(q, 5u, 30u, kChain, 5);
            def_node(q, 6u, 33u, kChain, 6);
            def_node(q, 7u, 22u, kChain, 7);
            def_node(q, 8u, 23u, kChain, 7);
            def_node(q, 9u, 15u, kChain, 8);
            def_node(q, 10u, 14u, kChain, 9);
            def_node(q, 11u, 12u, kChain | mcu::kMcuNodeChainSignal, 10);
            def_node(q, 12u, 0u, mcu::kMcuNodeWaitChain, -1);
            def_node(q, 13u, 8u, kChainL1, 11);
            def_node(q, 14u, 0u, mcu::kMcuNodeInWgpRouter, 12);
            h_plan[q + 14u].input_slot = 0u;
            def_node(q, 15u, 2u, kChain | mcu::kMcuNodeDynamicMoE, 13);
            def_node(q, 16u, 25u, kChainL1 | mcu::kMcuNodeChainSignal, 14);
            def_node(q, 17u, 24u, kChain | mcu::kMcuNodeDynamicMoE | mcu::kMcuNodeChainSignal, 15);
            def_node(q, 18u, 0u, mcu::kMcuNodeWaitChain | mcu::kMcuNodeChainLane1, -1);
            def_node(q, 19u, 0u, mcu::kMcuNodeWaitChain, -1);
            def_node(q, 20u, 0u, mcu::kMcuNodeInWgpCombineHc4, 16);
        }

        h_plan[kNodeCount - 1u].flags = mcu::kMcuNodeEnd;

        const mcu::AqlMemoryPolicy worker_policy =
            env_u32_or("SHELF_MCU_FAST_AQL_POLICY", 0u) != 0u
                ? mcu::kMcuAqlFastPolicy
                : mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kVariantCount> h_vars{
            mcu::make_kernel_variant(0u, co_router256.metadata(), 0u, 256u, 1u, worker_policy),
            mcu::make_kernel_variant(1u, co_router512.metadata(), 0u, 512u, 1u, worker_policy),
            mcu::make_kernel_variant(2u, co_gateup.metadata(), 0u, 512u, 4u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(3u, co_down.metadata(), 0u, 256u, 16u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(4u, co_gateup_splitk.metadata(), 0u, 512u, 4u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 4u, 1u),
            mcu::make_kernel_variant(5u, co_gateup_reduce.metadata(), 0u, 256u, 4u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(6u, co_gateup_splitk_nmajor.metadata(), 0u, 512u, 4u,
                                     worker_policy, mcu::AqlHiddenArgsPolicy::IfFits, 4u, 1u),
            mcu::make_kernel_variant(7u, co_gateup_reduce.metadata(), 0u, 256u, 4u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(8u, co_gateup_nmajor.metadata(), 0u, 512u, 4u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(9u, co_down_nmajor.metadata(), 0u, 256u, 16u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(10u, co_combine_hc4.metadata(), 0u, 256u, 1u, worker_policy),
            mcu::make_kernel_variant(11u, co_combine_hc4_norm.metadata(), 0u, 256u, 1u, worker_policy),
            mcu::make_kernel_variant(12u, co_bf16_pair_r1.metadata(), 0u, 256u, 33u, worker_policy),
            mcu::make_kernel_variant(13u, co_linear_pk_nmajor.metadata(), 0u, 256u, 64u,
                                     worker_policy, mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(14u, co_hc_read_r1.metadata(), 0u, 256u, 62u, worker_policy),
            mcu::make_kernel_variant(15u, co_hc_apply_norm.metadata(), 0u, 256u, 4u, worker_policy),
            mcu::make_kernel_variant(16u, co_gdn_conv1d.metadata(), 0u, 256u, 8u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(17u, co_gdn_rec.metadata(), 0u, 128u, 128u, worker_policy),
            mcu::make_kernel_variant(18u, co_gdn_norm_mul.metadata(), 0u, 256u, 4u, worker_policy),
            mcu::make_kernel_variant(19u, co_b1_rot_pair.metadata(), 0u, 256u, 2u, worker_policy),
            mcu::make_kernel_variant(20u, co_b1_gdn_norm_rot.metadata(), 0u, 256u, 4u, worker_policy),
            mcu::make_kernel_variant(21u, co_b1_r8_s1.metadata(), 0u, 256u, 96u, worker_policy),
            mcu::make_kernel_variant(22u, co_b1_r8_splitk.metadata(), 0u, 128u, 32u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 4u, 1u),
            mcu::make_kernel_variant(23u, co_b1_r8_reduce.metadata(), 0u, 32u, 16u, worker_policy),
            mcu::make_kernel_variant(24u, co_b1_routed_down.metadata(), 0u, 256u, 16u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(25u, co_b1_shared_down.metadata(), 0u, 256u, 16u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 1u),
            mcu::make_kernel_variant(26u, co_b1_rot_quad.metadata(), 0u, 256u, 4u, worker_policy),
            mcu::make_kernel_variant(27u, co_b1_r8_quad_s1.metadata(), 0u, 256u, 77u, worker_policy),
            mcu::make_kernel_variant(28u, co_qsa_prep_qkv.metadata(), 0u, 128u, 23u, worker_policy),
            mcu::make_kernel_variant(29u, co_qsa_select.metadata(), 0u, 128u, 1u, worker_policy),
            mcu::make_kernel_variant(30u, co_qsa_attn_rotg4.metadata(), 0u, 128u, 16u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 2u, 1u),
            mcu::make_kernel_variant(31u, co_qsa_attn_bf16.metadata(), 0u, 128u, 16u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 2u, 1u),
            mcu::make_kernel_variant(32u, co_qsa_attn_fp8.metadata(), 0u, 128u, 16u, worker_policy,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 2u, 1u),
            mcu::make_kernel_variant(33u, co_qsa_reduce_gate_rot.metadata(), 0u, 256u, 16u, worker_policy),
        };
        std::array<mcu::GpuMcuRetainedPacket, kVariantCount> h_ret{};
        for (uint32_t i = 0; i < kVariantCount; ++i) h_ret[i] = h_vars[i].packet;

        std::array<mcu::McuMoEDynamicRule, kRuleCount> h_rules{};
        h_rules[0].group_capacity = 128u;
        h_rules[0].dense_row_threshold = 4u;
        h_rules[0].target_count = 2u;
        h_rules[0].target_pc[0] = 6u;
        h_rules[0].target_pc[1] = 8u;
        for (uint32_t l = 0u; l < kMcuMaxChainLayers; ++l) {
            const uint32_t b0 = kMcuMoeBaseNodes + l * kMcuGdnLayerNodes;
            h_rules[1u + l].group_capacity = 128u;
            h_rules[1u + l].dense_row_threshold = 4u;
            h_rules[1u + l].target_count = 2u;
            h_rules[1u + l].target_pc[0] = b0 + 15u;
            h_rules[1u + l].target_pc[1] = b0 + 17u;
        }

        if (hipMemcpyAsync(plan, h_plan.data(), sizeof(h_plan),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(variants, h_vars.data(), sizeof(h_vars),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(retained, h_ret.data(), sizeof(h_ret),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(sources, h_srcs.data(), sizeof(h_srcs),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(bindings, h_bind.data(),
                           h_bind.size() * sizeof(mcu::McuRuntimeNodeBinding),
                           hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
            hipMemcpyAsync(rules, h_rules.data(), sizeof(h_rules),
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
        cfg.plan_id = 0x4d4f4534u;
        cfg.variants = variants;
        cfg.variant_count = kVariantCount;
        cfg.runtime_node_bindings = bindings;
        cfg.runtime_node_binding_count = kMcuTotalBindings;
        cfg.layer_schedule = layer_schedule;
        cfg.layer_schedule_count = kMcuMaxChainLayers;
        cfg.kernarg_sources = sources;
        cfg.kernarg_source_count = kNodeCount;
        cfg.moe_rules = rules;
        cfg.moe_rule_count = kRuleCount;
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
        cfg.queue_ahead_depth = 32u;
        const uint32_t db_batch = env_u32_or("SHELF_MCU_DOORBELL_BATCH", 1u);
        cfg.doorbell_mode = static_cast<uint32_t>(
            db_batch > 1u ? mcu::McuDoorbellMode::coalesce
                          : mcu::McuDoorbellMode::per_packet);
        cfg.doorbell_batch = db_batch;
        cfg.start_signal = signals_dev + 0;
        cfg.done_signal = signals_dev + 1;
        cfg.result_code = signals_dev + 2;
        cfg.external_active_rows = signals_dev + 3;
        cfg.external_pc_range = signals_dev + 4;
        cfg.external_layer_count = signals_dev + 6;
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
        chain_slot_keys.clear();
        next_chain_slot = 0u;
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

    Result<McuGdnMoeChainPayload*> acquire_chain_slot(
        const McuGdnMoeChainKey& key,
        const McuGdnMoeChainPayload& payload) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(chain_slot_keys.size()); ++i) {
            if (chain_slot_keys[i] == key) {
                return chain_slot_pool + i;
            }
        }
        uint32_t idx = 0u;
        if (chain_slot_keys.size() < kMcuGdnMaxChainSlots) {
            idx = static_cast<uint32_t>(chain_slot_keys.size());
            chain_slot_keys.push_back(key);
        } else {
            idx = next_chain_slot % kMcuGdnMaxChainSlots;
            next_chain_slot = (idx + 1u) % kMcuGdnMaxChainSlots;
            chain_slot_keys[idx] = key;
        }
        McuGdnMoeChainPayload* dst = chain_slot_pool + idx;
        if (hipMemcpyAsync(dst, &payload, sizeof(payload), hipMemcpyHostToDevice,
                           copy_stream) != hipSuccess ||
            hipStreamSynchronize(copy_stream) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(mcu gdn chain slot)", "upload failed",
                                     __FILE__, __LINE__);
        }
        return dst;
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        auto note = [&](Status s) { if (!s.ok() && first.ok()) first = s; };
        if (fsm.valid()) {
            note(fsm.shutdown());
            if (fsm.valid()) return first;
        }
        if (copy_stream != nullptr) {
            if (hipStreamDestroy(copy_stream) != hipSuccess) {
                note(Status::hip_error("hipStreamDestroy(mcu moe copy)", "destroy failed",
                                       __FILE__, __LINE__));
            }
            copy_stream = nullptr;
        }
        auto free_dev = [&](auto*& p) {
            if (p != nullptr) {
                if (hipFree(p) != hipSuccess) {
                    note(Status::hip_error("hipFree(MCU)", "free failed", __FILE__, __LINE__));
                }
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
        free_dev(layer_schedule);
        free_dev(rules);
        free_dev(ptr_args);
        free_dev(slot_pool);
        free_dev(chain_slot_pool);
        free_dev(device_run_ctx);
        free_dev(shared_plan_table);
        free_dev(shared_act_buf);
        free_dev(shared_out_buf);
        free_dev(shared_split_partial_buf);
        free_dev(hc_work_dev);
        free_dev(b1_codes0);
        free_dev(b1_scales0);
        free_dev(b1_codes1);
        free_dev(b1_scales1);
        free_dev(b1_codes2);
        free_dev(b1_scales2);
        free_dev(b1_codes3);
        free_dev(b1_scales3);
        free_dev(b1_yprime);
        free_dev(qsa_dense_blocks);
        free_dev(qsa_dense_counts);
        free_dev(qsa_partials);
        free_dev(qsa_scratch_bf16);
        free_dev(signals_dev);
        free_dev(epoch_counter_dev);
        free_dev(last_chain_dev);
        fast_chain_cache.clear();
        note(co_qsa_reduce_gate_rot.shutdown());
        note(co_qsa_attn_fp8.shutdown());
        note(co_qsa_attn_bf16.shutdown());
        note(co_qsa_attn_rotg4.shutdown());
        note(co_qsa_select.shutdown());
        note(co_qsa_prep_qkv.shutdown());
        note(co_b1_r8_quad_s1.shutdown());
        note(co_b1_rot_quad.shutdown());
        note(co_b1_shared_down.shutdown());
        note(co_b1_routed_down.shutdown());
        note(co_b1_r8_reduce.shutdown());
        note(co_b1_r8_splitk.shutdown());
        note(co_b1_r8_s1.shutdown());
        note(co_b1_gdn_norm_rot.shutdown());
        note(co_b1_rot_pair.shutdown());
        note(co_gdn_norm_mul.shutdown());
        note(co_gdn_rec.shutdown());
        note(co_gdn_conv1d.shutdown());
        note(co_hc_apply_norm.shutdown());
        note(co_hc_read_r1.shutdown());
        note(co_linear_pk_nmajor.shutdown());
        note(co_bf16_pair_r1.shutdown());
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
        chain_slot_keys.clear();
        next_chain_slot = 0u;
        initialized = false;
        device = -1;
        return first;
    }

    ~McuMoeDeviceRuntime() { (void)shutdown(); }
};

std::mutex g_mcu_moe_mutex;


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

bool exl3_4_or_6bpw_dense_weight_ok(const WeightSlot& w) noexcept {
    return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
           ::shelf::quantization::resolve_compute_policy(w.format, w.compute) ==
               ::shelf::quantization::ComputePolicy::Int8AccumI32 &&
           w.payload.exl3.codes != nullptr && w.payload.exl3.suh != nullptr &&
           w.payload.exl3.svh != nullptr &&
           w.experts == 1u && w.exl3_rate_blocks() == nullptr &&
           !w.has_exl3_linear_dense2b() &&
           (w.payload.exl3.ka == 4u || w.payload.exl3.ka == 6u) &&
           w.payload.exl3.half_rate == 0u &&
           w.payload.exl3.exl3_mod4_packed == 0u &&
           w.output_col_total == 0u && w.output_col_offset == 0u &&
           w.k_padded == w.cols &&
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

Result<McuMoeDeviceRuntime*> acquire_runtime(int device, bool capturing, MoeAuxStream& owner) {
    CaptureRelaxedGuard capture_guard(capturing);
    auto* rt = static_cast<McuMoeDeviceRuntime*>(owner.mcu_runtime);
    if (rt == nullptr) {
        auto instance = std::make_unique<McuMoeDeviceRuntime>();
        const Status st = instance->init(device);
        if (!st.ok()) {
            if (instance->fsm.valid()) {
                owner.mcu_runtime = instance.release();
                owner.shutdown_mcu_runtime = &shutdown_mcu_moe_runtime;
            }
            return st;
        }
        rt = instance.release();
        owner.mcu_runtime = rt;
        owner.shutdown_mcu_runtime = &shutdown_mcu_moe_runtime;
    }
    if (!rt->initialized || rt->device != device) {
        return Status::invalid_state("invalid MCU MoE runtime", __FILE__, __LINE__);
    }
    return rt;
}

bool match_hc_read_r1(
    const Program& program,
    size_t pos,
    size_t end,
    const HostExecutionContext& ctx,
    bool starts_with_rmsnorm,
    krn::HyperReadWorkState* hc_work,
    krn::HyperReadFusedArgs& out_args,
    uint32_t& out_mixed_slot,
    uint32_t& out_inj_slot,
    size_t& out_next_pos) {
    const size_t idx_down = starts_with_rmsnorm ? (pos + 1u) : pos;
    if (idx_down + 6u > end) return false;
    if (starts_with_rmsnorm && program.dispatches[pos].kernel_id != KernelId::RMS_NORM) {
        return false;
    }
    const auto& b_down = program.dispatches[idx_down + 0u];
    const auto& b_inj = program.dispatches[idx_down + 1u];
    const auto& b_silu = program.dispatches[idx_down + 2u];
    const auto& b_up = program.dispatches[idx_down + 3u];
    const auto& b_mix = program.dispatches[idx_down + 4u];
    const auto& b_hinj = program.dispatches[idx_down + 5u];
    if (b_down.kernel_id != KernelId::LINEAR_INT8_W32 || b_down.input_count != 1u ||
        b_down.output_count != 1u ||
        b_inj.kernel_id != KernelId::LINEAR_BF16 || b_inj.input_count != 1u ||
        b_inj.output_count != 1u ||
        b_silu.kernel_id != KernelId::SILU || b_silu.input_count != 1u ||
        b_silu.output_count != 1u ||
        b_up.kernel_id != KernelId::LINEAR_INT8_W32 || b_up.input_count != 1u ||
        b_up.output_count != 1u ||
        b_mix.kernel_id != KernelId::HYPER_MIX || b_mix.input_count != 2u ||
        b_mix.output_count != 1u ||
        b_hinj.kernel_id != KernelId::HYPER_INJECT || b_hinj.input_count != 1u ||
        b_hinj.output_count != 1u) {
        return false;
    }
    const uint32_t normed_slot = b_down.input_slots[0];
    if (starts_with_rmsnorm) {
        const auto& b_norm = program.dispatches[pos];
        if (b_norm.input_count != 1u || b_norm.output_count != 1u ||
            b_norm.output_slots[0] != normed_slot) {
            return false;
        }
    }
    if (b_inj.input_slots[0] != normed_slot ||
        b_silu.input_slots[0] != b_down.output_slots[0] ||
        b_up.input_slots[0] != b_silu.output_slots[0] ||
        b_mix.input_slots[0] != b_up.output_slots[0] ||
        b_mix.input_slots[1] != normed_slot ||
        b_hinj.input_slots[0] != b_inj.output_slots[0]) {
        return false;
    }
    if (!program.has_exclusive_workspace_input(idx_down + 2u, 0u) ||
        !program.has_exclusive_workspace_input(idx_down + 4u, 0u) ||
        !program.has_exclusive_workspace_input(idx_down + 5u, 0u)) {
        return false;
    }
    const uint32_t hc = b_mix.group_size;
    const uint32_t hidden = b_mix.flags;
    if (hc != 4u || hidden != 2048u || b_hinj.group_size != 4u) return false;
    const uint32_t width = hc * hidden;
    if (b_down.weight_index >= ctx.weight_count || b_up.weight_index >= ctx.weight_count ||
        b_inj.weight_index >= ctx.weight_count) {
        return false;
    }
    const WeightSlot& e_down = ctx.weights[b_down.weight_index];
    const WeightSlot& e_up = ctx.weights[b_up.weight_index];
    const WeightSlot& e_inj = ctx.weights[b_inj.weight_index];
    if (!e_down.prefill_w8a8 || !e_up.prefill_w8a8 ||
        e_down.format != ::shelf::quantization::WeightFormat::Int8W32 ||
        e_up.format != ::shelf::quantization::WeightFormat::Int8W32 ||
        e_inj.format != ::shelf::quantization::WeightFormat::Bf16) {
        return false;
    }
    const uint32_t lowrank = e_down.rows;
    if (lowrank == 0u || (lowrank & 31u) != 0u || e_down.cols != width ||
        e_down.k_padded != width || e_down.output_col_total != 0u ||
        e_down.payload.block.codes == nullptr || e_down.payload.block.scales == nullptr ||
        e_up.rows != width || e_up.cols != lowrank || e_up.k_padded != lowrank ||
        e_up.output_col_total != 0u ||
        e_up.payload.block.codes == nullptr || e_up.payload.block.scales == nullptr ||
        e_inj.rows != hc || e_inj.cols != width || e_inj.output_col_total != 0u ||
        e_inj.payload.bf16.data == nullptr) {
        return false;
    }
    auto normed_res = resolve_host_value(program, ValueId{normed_slot}, ctx);
    auto act_res = resolve_host_value(program, ValueId{b_silu.output_slots[0]}, ctx);
    auto up_out_res = resolve_host_value(program, ValueId{b_up.output_slots[0]}, ctx);
    auto out_res = resolve_host_value(program, ValueId{b_mix.output_slots[0]}, ctx);
    auto inj_res = resolve_host_value(program, ValueId{b_hinj.output_slots[0]}, ctx);
    if (!normed_res.ok() || !act_res.ok() || !up_out_res.ok() || !out_res.ok() || !inj_res.ok()) {
        return false;
    }
    const HostResolvedValue& normed = normed_res.value();
    const HostResolvedValue& down_act = act_res.value();
    const HostResolvedValue& up_out = up_out_res.value();
    const HostResolvedValue& out = out_res.value();
    const HostResolvedValue& inj_out = inj_res.value();
    if (normed.ptr == nullptr || down_act.ptr == nullptr || out.ptr == nullptr ||
        inj_out.ptr == nullptr || normed.dtype != ValueDType::BF16 ||
        down_act.dtype != ValueDType::BF16 || out.dtype != ValueDType::BF16 ||
        inj_out.dtype != ValueDType::BF16 ||
        normed.row_domain != ValueRowDomain::TOKEN_ROWS ||
        out.row_domain != ValueRowDomain::TOKEN_ROWS ||
        inj_out.row_domain != ValueRowDomain::TOKEN_ROWS ||
        normed.feature_count != width || down_act.feature_count != lowrank ||
        out.feature_count != hidden || inj_out.feature_count != hc) {
        return false;
    }
    const uint64_t normed_bytes = row_span_bytes_local(1u, normed.row_stride, width, 2u);
    const uint64_t out_bytes = row_span_bytes_local(1u, out.row_stride, hidden, 2u);
    const uint64_t inj_bytes = row_span_bytes_local(1u, inj_out.row_stride, hc, 2u);
    if (!spans_disjoint_local(out.ptr, out_bytes, normed.ptr, normed_bytes) ||
        !spans_disjoint_local(inj_out.ptr, inj_bytes, normed.ptr, normed_bytes) ||
        !spans_disjoint_local(inj_out.ptr, inj_bytes, out.ptr, out_bytes)) {
        return false;
    }
    void* act_ptr = down_act.ptr;
    uint32_t act_stride = down_act.row_stride;
    uint64_t act_bytes = row_span_bytes_local(1u, act_stride, lowrank, 2u);
    if (!spans_disjoint_local(act_ptr, act_bytes, normed.ptr, normed_bytes) ||
        !spans_disjoint_local(act_ptr, act_bytes, out.ptr, out_bytes) ||
        !spans_disjoint_local(act_ptr, act_bytes, inj_out.ptr, inj_bytes)) {
        if (!program.has_exclusive_workspace_input(idx_down + 3u, 0u) || up_out.ptr == nullptr ||
            up_out.feature_count < lowrank) {
            return false;
        }
        act_ptr = up_out.ptr;
        act_stride = lowrank;
        act_bytes = static_cast<uint64_t>(lowrank) * 2ull;
        if (!spans_disjoint_local(act_ptr, act_bytes, normed.ptr, normed_bytes) ||
            !spans_disjoint_local(act_ptr, act_bytes, out.ptr, out_bytes) ||
            !spans_disjoint_local(act_ptr, act_bytes, inj_out.ptr, inj_bytes)) {
            return false;
        }
    }

    krn::HyperReadFusedArgs args{};
    args.work = hc_work;
    args.normed = normed.ptr;
    args.down_codes = e_down.payload.block.codes;
    args.down_scales = e_down.payload.block.scales;
    args.down_act = act_ptr;
    args.up_codes = e_up.payload.block.codes;
    args.up_scales = e_up.payload.block.scales;
    args.output = out.ptr;
    args.inject_weight = e_inj.payload.bf16.data;
    args.injection = inj_out.ptr;
    args.rows = 1u;
    args.hc = hc;
    args.hidden = hidden;
    args.lowrank = lowrank;
    args.normed_stride = normed.row_stride;
    args.down_act_stride = act_stride;
    args.output_stride = out.row_stride;
    args.injection_stride = inj_out.row_stride;
    args.silu_scale = b_silu.scalar_a;
    args.sigmoid_gate = b_mix.compute_spec != 0u ? 1u : 0u;
    args.inject_scale = b_hinj.scalar_a;
    args.inject_inv_hc = 1.0f / static_cast<float>(hc);

    if (starts_with_rmsnorm) {
        const auto& b_norm = program.dispatches[pos];
        PhysicalRmsNormLaunch norm{};
        const auto resolved = resolve_rmsnorm_physical(program, b_norm, ctx, norm);
        if (!resolved.ok() || resolved.value() != PhysicalResolveStatus::Applicable ||
            b_norm.flags != static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::ONE_PLUS) ||
            norm.variant != PhysicalRmsNormVariant::Bf16PfOnePlus ||
            norm.rows != 1u || norm.features != width || norm.group_size != hidden ||
            norm.output != reinterpret_cast<uint64_t>(normed.ptr) ||
            norm.output_row_stride != normed.row_stride ||
            norm.input == 0u || norm.weight == 0u) {
            return false;
        }
        const void* raw_ptr = reinterpret_cast<const void*>(norm.input);
        const uint64_t raw_bytes = row_span_bytes_local(1u, norm.input_row_stride, width, 2u);
        if (!spans_disjoint_local(normed.ptr, normed_bytes, raw_ptr, raw_bytes) ||
            !spans_disjoint_local(act_ptr, act_bytes, raw_ptr, raw_bytes) ||
            !spans_disjoint_local(out.ptr, out_bytes, raw_ptr, raw_bytes) ||
            !spans_disjoint_local(inj_out.ptr, inj_bytes, raw_ptr, raw_bytes)) {
            return false;
        }
        args.raw_input = raw_ptr;
        args.norm_weight = reinterpret_cast<const void*>(norm.weight);
        args.raw_stride = norm.input_row_stride;
        args.eps = norm.eps;
    }

    if (!krn::hyper_read_fused_eligible(args)) return false;
    out_args = args;
    out_mixed_slot = b_mix.output_slots[0];
    out_inj_slot = b_hinj.output_slots[0];
    out_next_pos = idx_down + 6u;
    return true;
}

uint32_t choose_qsa_splits(const HostExecutionContext& ctx) noexcept {
    static const uint32_t env_sp = env_u32_or("SHELF_MCU_QSA_SPLITS", 0u);
    if (env_sp >= 1u && env_sp <= 32u) return env_sp;
    const uint32_t vis = ctx.spec.max_visible_tokens;
    const uint32_t vis_blocks = (vis + 3u) / 4u;
    if (vis != 0u && vis_blocks <= 64u) return 4u;
    if (vis != 0u && vis_blocks <= 256u) return 8u;
    return 16u;
}

uint32_t choose_out_proj_splits() noexcept {
    static const uint32_t sp = [] {
        const uint32_t v = env_u32_or("SHELF_MCU_OUT_PROJ_SPLITS", 4u);
        return (v == 2u || v == 4u) ? v : 4u;
    }();
    return sp;
}

const ::shelf::runtime::StateBinding* find_state_binding_local(
    const Program& program,
    uint32_t descriptor_slot) noexcept {
    if (descriptor_slot == 0u) return nullptr;
    for (const auto& state : program.states) {
        if (state.slot + 1u == descriptor_slot) return &state;
    }
    return nullptr;
}

bool match_attn_apply_and_moe_r1(
    const Program& program,
    size_t ha_pos,
    size_t end,
    const HostExecutionContext& ctx,
    McuMoeDeviceRuntime* rt,
    uint32_t attn_out_slot,
    uint32_t attn_inj_slot,
    const HostResolvedValue& v_aout,
    McuGdnMoeLayerPayload& out,
    bool& out_ended_with_rmsnorm,
    size_t& out_next_pos) {
    if (ha_pos + 2u + 5u + 16u > end) return false;
    auto get_val = [&](uint32_t slot, HostResolvedValue& v) -> bool {
        auto r = resolve_host_value(program, ValueId{slot}, ctx);
        if (!r.ok()) return false;
        v = r.value();
        return v.ptr != nullptr;
    };

    const auto& d_ha = program.dispatches[ha_pos + 0u];
    const auto& d_hnorm = program.dispatches[ha_pos + 1u];
    if (d_ha.kernel_id != KernelId::HYPER_APPLY || d_ha.input_count != 3u ||
        d_ha.output_count != 1u || d_ha.input_slots[1] != attn_out_slot ||
        d_ha.input_slots[2] != attn_inj_slot || d_ha.group_size != 4u || d_ha.flags != 2048u ||
        d_hnorm.kernel_id != KernelId::RMS_NORM || d_hnorm.input_count != 1u ||
        d_hnorm.output_count != 1u || d_hnorm.input_slots[0] != d_ha.output_slots[0] ||
        d_hnorm.flags != static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::ONE_PLUS)) {
        return false;
    }
    HostResolvedValue v_ha_raw{}, v_ha_inj{}, v_ha_out{};
    if (!get_val(d_ha.input_slots[0], v_ha_raw) || !get_val(d_ha.input_slots[2], v_ha_inj) ||
        !get_val(d_ha.output_slots[0], v_ha_out)) {
        return false;
    }
    PhysicalRmsNormLaunch ha_norm{};
    auto rha_norm = resolve_rmsnorm_physical(program, d_hnorm, ctx, ha_norm);
    if (!rha_norm.ok() || rha_norm.value() != PhysicalResolveStatus::Applicable ||
        ha_norm.variant != PhysicalRmsNormVariant::Bf16PfOnePlus ||
        ha_norm.rows != 1u || ha_norm.features != 8192u || ha_norm.group_size != 2048u ||
        ha_norm.input != reinterpret_cast<uint64_t>(v_ha_out.ptr) ||
        ha_norm.weight == 0u || ha_norm.output == 0u) {
        return false;
    }

    uint32_t mlp_mixed_slot = 0u;
    uint32_t mlp_inj_slot = 0u;
    size_t moe_pos = ha_pos + 2u;
    if (!match_hc_read_r1(program, moe_pos, end, ctx, false,
                          rt->hc_work_dev, out.mlp_hc, mlp_mixed_slot,
                          mlp_inj_slot, moe_pos)) {
        return false;
    }

    if (moe_pos + 16u > end) return false;
    const auto& m0 = program.dispatches[moe_pos + 0u];
    const auto& m1 = program.dispatches[moe_pos + 1u];
    const auto& m2 = program.dispatches[moe_pos + 2u];
    const auto& m3 = program.dispatches[moe_pos + 3u];
    const auto& m4 = program.dispatches[moe_pos + 4u];
    const auto& m5 = program.dispatches[moe_pos + 5u];
    const auto& m6 = program.dispatches[moe_pos + 6u];
    const auto& m7 = program.dispatches[moe_pos + 7u];
    const auto& m8 = program.dispatches[moe_pos + 8u];
    const auto& m9 = program.dispatches[moe_pos + 9u];
    const auto& m10 = program.dispatches[moe_pos + 10u];
    const auto& m11 = program.dispatches[moe_pos + 11u];
    const auto& m12 = program.dispatches[moe_pos + 12u];
    const auto& m13 = program.dispatches[moe_pos + 13u];
    const auto& m14 = program.dispatches[moe_pos + 14u];
    const auto& m15 = program.dispatches[moe_pos + 15u];

    if (m0.kernel_id != KernelId::LINEAR_BF16 || m0.input_count != 1u || m0.output_count != 1u ||
        m0.input_slots[0] != mlp_mixed_slot ||
        m1.kernel_id != KernelId::LINEAR_BF16 || m1.input_count != 1u || m1.output_count != 1u ||
        m1.input_slots[0] != mlp_mixed_slot ||
        m2.kernel_id != KernelId::MOE_ROUTER || m2.input_count != 1u ||
        m2.input_slots[0] != m0.output_slots[0] ||
        m2.parameter_index1 != ::shelf::runtime::kNoParameter ||
        m3.kernel_id != KernelId::MOE_PLAN_SCAN || m3.input_count != 0u ||
        m3.parameter_index0 != ::shelf::runtime::kNoParameter ||
        m4.kernel_id != KernelId::MOE_PLAN_SCATTER || m4.input_count != 0u ||
        m5.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || m5.input_count != 1u ||
        m5.output_count != 1u || m5.input_slots[0] != mlp_mixed_slot ||
        m5.host_weight_index != ::shelf::runtime::kNoWeight ||
        m6.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || m6.input_count != 1u ||
        m6.output_count != 1u || m6.input_slots[0] != mlp_mixed_slot ||
        m6.host_weight_index != ::shelf::runtime::kNoWeight ||
        m7.kernel_id != KernelId::SWIGLU || m7.input_count != 2u || m7.output_count != 1u ||
        m7.input_slots[0] != m5.output_slots[0] || m7.input_slots[1] != m6.output_slots[0] ||
        m8.kernel_id != KernelId::LINEAR_EXL3_INT8_GROUPED || m8.input_count != 1u ||
        m8.output_count != 1u || m8.input_slots[0] != m7.output_slots[0] ||
        m8.host_weight_index != ::shelf::runtime::kNoWeight ||
        m9.kernel_id != KernelId::LINEAR_EXL3_INT8 || m9.input_count != 1u ||
        m9.output_count != 1u || m9.input_slots[0] != mlp_mixed_slot ||
        m10.kernel_id != KernelId::LINEAR_EXL3_INT8 || m10.input_count != 1u ||
        m10.output_count != 1u || m10.input_slots[0] != mlp_mixed_slot ||
        m11.kernel_id != KernelId::SWIGLU || m11.input_count != 2u || m11.output_count != 1u ||
        m11.input_slots[0] != m9.output_slots[0] || m11.input_slots[1] != m10.output_slots[0] ||
        m12.kernel_id != KernelId::LINEAR_EXL3_INT8 || m12.input_count != 1u ||
        m12.output_count != 1u || m12.input_slots[0] != m11.output_slots[0] ||
        m13.kernel_id != KernelId::SIGMOID || m13.input_count != 1u || m13.output_count != 1u ||
        m13.input_slots[0] != m1.output_slots[0] ||
        m14.kernel_id != KernelId::MOE_COMBINE || m14.input_count != 3u || m14.output_count != 1u ||
        m14.flags != 3u ||
        m14.input_slots[0] != m8.output_slots[0] || m14.input_slots[1] != m12.output_slots[0] ||
        m14.input_slots[2] != m13.output_slots[0] ||
        m15.kernel_id != KernelId::HYPER_APPLY || m15.input_count != 3u || m15.output_count != 1u ||
        m15.input_slots[1] != m14.output_slots[0] || m15.input_slots[2] != mlp_inj_slot ||
        m15.group_size != 4u || m15.flags != 2048u) {
        return false;
    }
    if (m15.cvec_layer != UINT32_MAX && ctx.cvec.covers(m15.cvec_layer, m15.flags)) {
        return false;
    }

    PhysicalBf16Launch l_r0{};
    PhysicalBf16Launch l_r1{};
    auto rr0 = resolve_bf16_physical(program, m0, ctx, l_r0);
    auto rr1 = resolve_bf16_physical(program, m1, ctx, l_r1);
    if (!rr0.ok() || rr0.value() != PhysicalResolveStatus::Applicable ||
        !rr1.ok() || rr1.value() != PhysicalResolveStatus::Applicable ||
        l_r0.variant != PhysicalBf16Variant::ExactRows ||
        l_r1.variant != PhysicalBf16Variant::ExactRows ||
        l_r0.rows != 1u || l_r1.rows != 1u || l_r0.k != 2048u || l_r1.k != 2048u ||
        l_r0.input != l_r1.input || l_r0.input_row_stride != l_r1.input_row_stride) {
        return false;
    }

    if (m5.weight_index >= ctx.weight_count || m6.weight_index >= ctx.weight_count ||
        m8.weight_index >= ctx.weight_count || m9.weight_index >= ctx.weight_count ||
        m10.weight_index >= ctx.weight_count || m12.weight_index >= ctx.weight_count) {
        return false;
    }
    const WeightSlot& gw = ctx.weights[m5.weight_index];
    const WeightSlot& uw = ctx.weights[m6.weight_index];
    const WeightSlot& dw = ctx.weights[m8.weight_index];
    const WeightSlot& sgw = ctx.weights[m9.weight_index];
    const WeightSlot& suw = ctx.weights[m10.weight_index];
    const WeightSlot& sdw = ctx.weights[m12.weight_index];
    if (!exl3_4bpw_grouped_weight_ok(gw) || !exl3_4bpw_grouped_weight_ok(uw) ||
        !exl3_4bpw_grouped_weight_ok(dw) || !exl3_4bpw_dense_weight_ok(sgw) ||
        !exl3_4bpw_dense_weight_ok(suw) || !exl3_4bpw_dense_weight_ok(sdw) ||
        gw.rows != 512u || gw.cols != 2048u || uw.rows != 512u || uw.cols != 2048u ||
        dw.rows != 2048u || dw.cols != 512u ||
        sgw.rows != 512u || sgw.cols != 2048u || suw.rows != 512u || suw.cols != 2048u ||
        sdw.rows != 2048u || sdw.cols != 512u) {
        return false;
    }

    const auto plan_res = resolve_moe_plan(program, m2, ctx);
    if (!plan_res.ok()) return false;
    const MoePlanView& plan = plan_res.value();
    if (plan.tokens != 1u || plan.experts != 256u ||
        plan.top_k != 8u || plan.group_capacity == 0u) {
        return false;
    }

    HostResolvedValue v_logits{}, v_slogit{}, v_mhidden{}, v_act{}, v_down{};
    HostResolvedValue v_mraw{}, v_minj{}, v_mapply{};
    if (!get_val(m0.output_slots[0], v_logits) || !get_val(m1.output_slots[0], v_slogit) ||
        !get_val(mlp_mixed_slot, v_mhidden) || !get_val(m7.output_slots[0], v_act) ||
        !get_val(m8.output_slots[0], v_down) || !get_val(m15.input_slots[0], v_mraw) ||
        !get_val(m15.input_slots[2], v_minj) || !get_val(m15.output_slots[0], v_mapply)) {
        return false;
    }

    bool with_rmsnorm = false;
    PhysicalRmsNormLaunch next_norm{};
    if (moe_pos + 16u < end) {
        const auto& m16 = program.dispatches[moe_pos + 16u];
        if (m16.kernel_id == KernelId::RMS_NORM &&
            m16.input_count == 1u && m16.output_count == 1u &&
            m16.input_slots[0] == m15.output_slots[0] &&
            m16.flags == static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::ONE_PLUS)) {
            const auto r = resolve_rmsnorm_physical(program, m16, ctx, next_norm);
            if (r.ok() && r.value() == PhysicalResolveStatus::Applicable &&
                next_norm.variant == PhysicalRmsNormVariant::Bf16PfOnePlus &&
                next_norm.rows == 1u && next_norm.features == 8192u &&
                next_norm.group_size == 2048u &&
                next_norm.input == reinterpret_cast<uint64_t>(v_mapply.ptr) &&
                next_norm.weight != 0u && next_norm.output != 0u) {
                with_rmsnorm = true;
            }
        }
    }

    const uint32_t* sp_zero = rt->shared_plan_table + 0u;
    const uint32_t* sp_one = rt->shared_plan_table + 1u;
    const uint32_t* sp_rows1 = rt->shared_plan_table + 2u;

    auto fill_dense_exl3 = [&](krn::Exl3GemmArgs& a, const WeightSlot& w,
                               const void* in_p, uint32_t in_s,
                               void* out_p, uint32_t out_s) {
        a.trellis = w.payload.exl3.codes;
        a.suh = w.payload.exl3.suh;
        a.svh = w.payload.exl3.svh;
        a.input = in_p;
        a.output = out_p;
        a.rows = krn::kExl3W16A16RowTile;
        a.out_features = w.rows;
        a.k = w.cols;
        a.input_row_stride = in_s;
        a.output_row_stride = out_s;
        a.output_dtype = 0u;
        a.ka = w.payload.exl3.ka;
        a.half = w.payload.exl3.half_rate;
        a.groups = 1u;
        a.group_expert = sp_zero;
        a.group_rows = sp_rows1;
        a.group_count = sp_one;
        a.group_row_base = sp_zero;
        a.row_token = nullptr;
        a.nmajor = true;
    };

    out.attn_apply.raw = v_ha_raw.ptr;
    out.attn_apply.y = v_aout.ptr;
    out.attn_apply.injection = v_ha_inj.ptr;
    out.attn_apply.weight = reinterpret_cast<const void*>(ha_norm.weight);
    out.attn_apply.apply_output = v_ha_out.ptr;
    out.attn_apply.norm_output = reinterpret_cast<void*>(ha_norm.output);
    out.attn_apply.rows = 1u;
    out.attn_apply.hc = 4u;
    out.attn_apply.hidden = 2048u;
    out.attn_apply.raw_stride = v_ha_raw.row_stride;
    out.attn_apply.y_stride = v_aout.row_stride;
    out.attn_apply.injection_stride = v_ha_inj.row_stride;
    out.attn_apply.apply_output_stride = v_ha_out.row_stride;
    out.attn_apply.norm_output_stride = ha_norm.output_row_stride;
    out.attn_apply.eps = ha_norm.eps;

    const uint32_t r0_blks = krn::bf16_exact_rows_grid_x(l_r0.out_features);
    const uint32_t r1_blks = krn::bf16_exact_rows_grid_x(l_r1.out_features);
    out.router_pair.weight0 = reinterpret_cast<const ::shelf::bf16_t*>(l_r0.weight);
    out.router_pair.output0 = reinterpret_cast<void*>(l_r0.output);
    out.router_pair.output_dtype0 = static_cast<uint32_t>(l_r0.output_dtype);
    out.router_pair.n0 = l_r0.out_features;
    out.router_pair.output_row_stride0 = l_r0.output_row_stride;
    out.router_pair.blocks0 = r0_blks;
    out.router_pair.weight1 = reinterpret_cast<const ::shelf::bf16_t*>(l_r1.weight);
    out.router_pair.output1 = reinterpret_cast<void*>(l_r1.output);
    out.router_pair.output_dtype1 = static_cast<uint32_t>(l_r1.output_dtype);
    out.router_pair.n1 = l_r1.out_features;
    out.router_pair.output_row_stride1 = l_r1.output_row_stride;
    out.router_pair.rows = 1u;
    out.router_pair.input = reinterpret_cast<const ::shelf::bf16_t*>(l_r0.input);
    out.router_pair.k = l_r0.k;
    out.router_pair.input_row_stride = l_r0.input_row_stride;
    out.pair_grid_x = r0_blks + r1_blks;

    void* const sact_ptr = rt->shared_act_buf;
    void* const sout_ptr = rt->shared_out_buf;
    fill_dense_exl3(out.shared_gateup.gate, sgw, v_mhidden.ptr, v_mhidden.row_stride, nullptr, 512u);
    fill_dense_exl3(out.shared_gateup.up, suw, v_mhidden.ptr, v_mhidden.row_stride, nullptr, 512u);
    out.shared_gateup.act_output = sact_ptr;
    out.shared_gateup.act_row_stride = 512u;
    out.shared_gateup.bf16_intermediate = m11.flags != 0u ? 1u : 0u;
    fill_dense_exl3(out.shared_down, sdw, sact_ptr, 512u, sout_ptr, 2048u);

    out.router.logits = static_cast<const float*>(v_logits.ptr);
    out.router.stride = v_logits.row_stride;
    out.router.rows = 1u;
    out.router.capacity = krn::moe_group_row_capacity(1u, 256u, 8u);
    out.router.error_word = ctx.error_word;
    out.router.route_freq = nullptr;
    out.router.plan = plan.arrays;

    auto fill_routed_gu = [&](krn::Exl3GemmArgs& a, const WeightSlot& w) {
        a.trellis = w.payload.exl3.codes;
        a.suh = w.payload.exl3.suh;
        a.svh = w.payload.exl3.svh;
        a.input = v_mhidden.ptr;
        a.output = nullptr;
        a.rows = krn::kExl3W16A16RowTile;
        a.out_features = w.rows;
        a.k = w.cols;
        a.input_row_stride = v_mhidden.row_stride;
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
    fill_routed_gu(out.routed_gateup.gate, gw);
    fill_routed_gu(out.routed_gateup.up, uw);
    out.routed_gateup.act_output = v_act.ptr;
    out.routed_gateup.act_row_stride = v_act.row_stride;
    out.routed_gateup.bf16_intermediate = m7.flags != 0u ? 1u : 0u;

    out.routed_down.trellis = dw.payload.exl3.codes;
    out.routed_down.suh = dw.payload.exl3.suh;
    out.routed_down.svh = dw.payload.exl3.svh;
    out.routed_down.input = v_act.ptr;
    out.routed_down.output = v_down.ptr;
    out.routed_down.rows = krn::kExl3W16A16RowTile;
    out.routed_down.out_features = dw.rows;
    out.routed_down.k = dw.cols;
    out.routed_down.input_row_stride = v_act.row_stride;
    out.routed_down.output_row_stride = v_down.row_stride;
    out.routed_down.output_dtype = 0u;
    out.routed_down.ka = dw.payload.exl3.ka;
    out.routed_down.half = dw.payload.exl3.half_rate;
    out.routed_down.groups = 1u;
    out.routed_down.group_expert = plan.arrays.hit_slot;
    out.routed_down.group_rows = plan.arrays.hit_rows;
    out.routed_down.group_count = plan.arrays.hit_count;
    out.routed_down.group_row_base = plan.arrays.hit_base;
    out.routed_down.row_token = nullptr;
    out.routed_down.trellis_batch_stride = dw.payload.exl3.codes_batch_stride_bytes;
    out.routed_down.suh_batch_stride = dw.payload.exl3.suh_batch_stride_bytes;
    out.routed_down.svh_batch_stride = dw.payload.exl3.svh_batch_stride_bytes;

    out.combine.expert_output = static_cast<const ::shelf::bf16_t*>(v_down.ptr);
    out.combine.sel_weight = plan.arrays.sel_weight;
    out.combine.slot_row_of = plan.arrays.slot_row_of;
    out.combine.shared_output = static_cast<const ::shelf::bf16_t*>(sout_ptr);
    out.combine.shared_gate_weight = v_slogit.ptr;
    out.combine.raw = static_cast<const ::shelf::bf16_t*>(v_mraw.ptr);
    out.combine.injection = static_cast<const ::shelf::bf16_t*>(v_minj.ptr);
    out.combine.norm_weight =
        with_rmsnorm ? reinterpret_cast<const ::shelf::bf16_t*>(next_norm.weight) : nullptr;
    out.combine.apply_output = static_cast<::shelf::bf16_t*>(v_mapply.ptr);
    out.combine.norm_output =
        with_rmsnorm ? reinterpret_cast<::shelf::bf16_t*>(next_norm.output) : nullptr;
    out.combine.rows = 1u;
    out.combine.top_k = 8u;
    out.combine.hc = 4u;
    out.combine.hidden = 2048u;
    out.combine.expert_row_stride = v_down.row_stride;
    out.combine.shared_row_stride = 2048u;
    out.combine.shared_gate_row_stride = v_slogit.row_stride;
    out.combine.raw_stride = v_mraw.row_stride;
    out.combine.injection_stride = v_minj.row_stride;
    out.combine.apply_output_stride = v_mapply.row_stride;
    out.combine.norm_output_stride = with_rmsnorm ? next_norm.output_row_stride : 0u;
    out.combine.eps = with_rmsnorm ? next_norm.eps : 1e-6f;
    out.combine.include_experts = true;
    out.combine.gate_sigmoid = true;
    out.combine.gate_bf16 = v_slogit.dtype == ValueDType::BF16;
    out.combine.with_rmsnorm = with_rmsnorm;

    if (!krn::moe_combine_hyper_apply_eligible(out.combine)) return false;

    out.hit_count_ptr = plan.arrays.hit_count;
    out.hit_rows_ptr = plan.arrays.hit_rows;
    out.group_capacity = plan.group_capacity;
    out.out_proj_grid_x = 32u;
    out.out_proj_reduce_grid_x = 16u;
    out.out_proj_splits = choose_out_proj_splits();
    out.shared_gu_grid_x = 4u;
    out.shared_down_grid_x = 16u;
    out.gateup_grid_x = 4u;
    out.down_grid_x = 16u;

    out_ended_with_rmsnorm = with_rmsnorm;
    out_next_pos = moe_pos + (with_rmsnorm ? 17u : 16u);
    return true;
}

bool match_one_qsa_moe_layer_r1(
    const Program& program,
    size_t pos,
    size_t end,
    const HostExecutionContext& ctx,
    McuMoeDeviceRuntime* rt,
    bool starts_with_rmsnorm,
    McuGdnMoeLayerPayload& out,
    bool& out_ended_with_rmsnorm,
    size_t& out_next_pos) {
    if (ctx.spec.qsa_spec_history.partial != nullptr ||
        ctx.spec.qsa_spec_history.key_journal != nullptr ||
        ctx.spec.qsa_replay.rows != 0u ||
        ctx.prefix_capture_count != 0u ||
        ctx.spec.tree_anc_offsets != nullptr ||
        ctx.spec.tree_anc_positions != nullptr ||
        ctx.spec.tree_committed_end != 0u ||
        ctx.row_sequence_slots == nullptr || ctx.row_positions == nullptr) {
        return false;
    }
    const auto* requests =
        ctx.device_requests != nullptr ? ctx.device_requests : ctx.staged_requests;
    if (requests == nullptr || ctx.staged_request_count != 1u) return false;
    if (ctx.staged_requests != nullptr && ctx.staged_requests[0].row_count != 1u) return false;

    out = McuGdnMoeLayerPayload{};
    out.is_qsa = 1u;
    out_ended_with_rmsnorm = false;

    uint32_t attn_mixed_slot = 0u;
    uint32_t attn_inj_slot = 0u;
    size_t cur = pos;
    if (!match_hc_read_r1(program, pos, end, ctx, starts_with_rmsnorm,
                          rt->hc_work_dev, out.attn_hc, attn_mixed_slot,
                          attn_inj_slot, cur)) {
        return false;
    }

    if (cur + 18u + 2u + 5u + 16u > end) return false;
    const auto& q0 = program.dispatches[cur + 0u];
    const auto& q1 = program.dispatches[cur + 1u];
    const auto& q2 = program.dispatches[cur + 2u];
    const auto& q3 = program.dispatches[cur + 3u];
    const auto& q4 = program.dispatches[cur + 4u];
    const auto& q5 = program.dispatches[cur + 5u];
    const auto& q6 = program.dispatches[cur + 6u];
    const auto& q7 = program.dispatches[cur + 7u];
    const auto& q8 = program.dispatches[cur + 8u];
    const auto& q9 = program.dispatches[cur + 9u];
    const auto& q10 = program.dispatches[cur + 10u];
    const auto& q11 = program.dispatches[cur + 11u];
    const auto& q12 = program.dispatches[cur + 12u];
    const auto& q13 = program.dispatches[cur + 13u];
    const auto& q14 = program.dispatches[cur + 14u];
    const auto& q15 = program.dispatches[cur + 15u];
    const auto& q16 = program.dispatches[cur + 16u];
    const auto& q17 = program.dispatches[cur + 17u];

    if (q0.kernel_id != KernelId::LINEAR_EXL3_INT8 || q0.input_count != 1u ||
        q0.output_count != 1u || q0.input_slots[0] != attn_mixed_slot ||
        q1.kernel_id != KernelId::RMS_NORM || q1.input_count != 1u || q1.output_count != 1u ||
        !value_is_view_of_local(program, q1.input_slots[0], q0.output_slots[0], 0u, 512u) ||
        q1.group_size != 128u ||
        q1.flags != static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::ONE_PLUS) ||
        q2.kernel_id != KernelId::QSA_ROPE || q2.input_count != 1u || q2.output_count != 1u ||
        q2.input_slots[0] != q1.output_slots[0] || q2.group_size != 4u || q2.flags != 128u ||
        q3.kernel_id != KernelId::QSA_KEY_CACHE || q3.input_count != 1u || q3.output_count != 0u ||
        !value_is_view_of_local(program, q3.input_slots[0], q0.output_slots[0], 512u, 128u) ||
        q3.group_size != 4u || q3.rotary_dim != q2.rotary_dim ||
        q3.scalar_a != q2.scalar_a || q3.scalar_b != q2.scalar_b ||
        q4.kernel_id != KernelId::QSA_SELECT || q4.input_count != 1u || q4.output_count != 1u ||
        q4.input_slots[0] != q2.output_slots[0] || q4.group_size != 4u ||
        q4.rotary_dim != 128u || q4.flags != q3.flags ||
        q5.kernel_id != KernelId::LINEAR_EXL3_INT8 || q5.input_count != 1u ||
        q5.output_count != 1u || q5.input_slots[0] != attn_mixed_slot ||
        q6.kernel_id != KernelId::LINEAR_EXL3_INT8 || q6.input_count != 1u ||
        q6.output_count != 1u || q6.input_slots[0] != attn_mixed_slot ||
        q7.kernel_id != KernelId::LINEAR_EXL3_INT8 || q7.input_count != 1u ||
        q7.output_count != 1u || q7.input_slots[0] != attn_mixed_slot ||
        q8.kernel_id != KernelId::SPLIT || q8.input_count != 1u || q8.output_count != 2u ||
        q8.input_slots[0] != q5.output_slots[0] || q8.group_size != 256u ||
        q8.flags != static_cast<uint32_t>(::shelf::runtime::SplitLayout::INTERLEAVED_HEADS) ||
        q9.kernel_id != KernelId::RMS_NORM || q9.input_count != 1u || q9.output_count != 1u ||
        q9.input_slots[0] != q8.output_slots[0] || q9.group_size != 256u ||
        q9.flags != static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::ONE_PLUS) ||
        q10.kernel_id != KernelId::ROPE || q10.input_count != 1u || q10.output_count != 1u ||
        q10.input_slots[0] != q9.output_slots[0] || q10.flags != 0u ||
        q10.group_size != 256u || q10.rotary_dim != 64u ||
        q11.kernel_id != KernelId::RMS_NORM || q11.input_count != 1u || q11.output_count != 1u ||
        q11.input_slots[0] != q6.output_slots[0] || q11.group_size != 256u ||
        q11.flags != static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::ONE_PLUS) ||
        q12.kernel_id != KernelId::ROPE || q12.input_count != 1u || q12.output_count != 1u ||
        q12.input_slots[0] != q11.output_slots[0] || q12.flags != 0u ||
        q12.group_size != 256u || q12.rotary_dim != 64u ||
        q12.scalar_a != q10.scalar_a || q12.scalar_b != q10.scalar_b ||
        q12.rope_table_index != q10.rope_table_index ||
        q13.kernel_id != KernelId::KV_APPEND || q13.input_count != 2u || q13.output_count != 0u ||
        q13.input_slots[0] != q12.output_slots[0] || q13.input_slots[1] != q7.output_slots[0] ||
        q13.group_size != 256u ||
        q14.kernel_id != KernelId::PAGED_ATTENTION || q14.input_count != 2u ||
        q14.output_count != 1u || q14.input_slots[0] != q10.output_slots[0] ||
        q14.input_slots[1] != q4.output_slots[0] || q14.group_size != 256u ||
        q15.kernel_id != KernelId::SIGMOID || q15.input_count != 1u || q15.output_count != 1u ||
        q15.input_slots[0] != q8.output_slots[1] ||
        q16.kernel_id != KernelId::MUL || q16.input_count != 2u || q16.output_count != 1u ||
        q16.input_slots[0] != q14.output_slots[0] || q16.input_slots[1] != q15.output_slots[0] ||
        q17.kernel_id != KernelId::LINEAR_EXL3_INT8 || q17.input_count != 1u ||
        q17.output_count != 1u || q17.input_slots[0] != q16.output_slots[0]) {
        return false;
    }

    if (q0.weight_index >= ctx.weight_count || q5.weight_index >= ctx.weight_count ||
        q6.weight_index >= ctx.weight_count || q7.weight_index >= ctx.weight_count ||
        q17.weight_index >= ctx.weight_count) {
        return false;
    }
    const WeightSlot& w_idx = ctx.weights[q0.weight_index];
    const WeightSlot& w_q = ctx.weights[q5.weight_index];
    const WeightSlot& w_k = ctx.weights[q6.weight_index];
    const WeightSlot& w_v = ctx.weights[q7.weight_index];
    const WeightSlot& w_o = ctx.weights[q17.weight_index];
    if (!exl3_4_or_6bpw_dense_weight_ok(w_idx) || !exl3_4_or_6bpw_dense_weight_ok(w_q) ||
        !exl3_4_or_6bpw_dense_weight_ok(w_k) || !exl3_4_or_6bpw_dense_weight_ok(w_v) ||
        !exl3_4_or_6bpw_dense_weight_ok(w_o) ||
        w_idx.rows != 640u || w_idx.cols != 2048u ||
        w_q.rows != 8192u || w_q.cols != 2048u ||
        w_k.rows != 512u || w_k.cols != 2048u ||
        w_v.rows != 512u || w_v.cols != 2048u ||
        w_o.rows != 2048u || w_o.cols != 4096u) {
        return false;
    }

    const auto* qsa_sb = find_state_binding_local(program, q3.descriptor_slot);
    if (qsa_sb == nullptr ||
        qsa_sb->kind != ::shelf::runtime::PrimitiveStateKind::QSA_KEY_STATE ||
        q4.descriptor_slot != q3.descriptor_slot) {
        return false;
    }
    const auto* qsa_table_view =
        ctx.state_views.device_view_as<::shelf::state::QsaKeyStatePoolDeviceView>(
            ::shelf::state::kStateIdQsaKey);
    const ::shelf::state::QsaKeyStatePoolDeviceView& qsa_view =
        qsa_table_view != nullptr ? *qsa_table_view : ctx.model_state.qsa;
    if (qsa_view.pooled_base == nullptr || qsa_view.partial_base == nullptr ||
        qsa_view.pool_count_base == nullptr || qsa_view.partial_count_base == nullptr ||
        qsa_view.max_sequences == 0u || qsa_view.max_blocks == 0u ||
        qsa_view.head_dim != 128u || qsa_view.compress_ratio != 4u ||
        qsa_sb->state_index >= qsa_view.num_qsa_states ||
        q3.flags != qsa_view.max_blocks ||
        (::shelf::state::qsa_index_has_scale(qsa_view.index_dtype) &&
         qsa_view.pooled_scales_base == nullptr)) {
        return false;
    }
    if (q3.parameter_index0 >= ctx.host_parameter_count || ctx.host_parameters == nullptr) {
        return false;
    }
    const auto& idx_k_norm = ctx.host_parameters[q3.parameter_index0];
    if (idx_k_norm.device_ptr == nullptr || idx_k_norm.dtype != ValueDType::BF16 ||
        idx_k_norm.elements < 128u) {
        return false;
    }

    PhysicalRmsNormLaunch idx_q_norm{}, q_norm{}, k_norm{};
    auto riqn = resolve_rmsnorm_physical(program, q1, ctx, idx_q_norm);
    auto rqn = resolve_rmsnorm_physical(program, q9, ctx, q_norm);
    auto rkn = resolve_rmsnorm_physical(program, q11, ctx, k_norm);
    if (!riqn.ok() || riqn.value() != PhysicalResolveStatus::Applicable ||
        !rqn.ok() || rqn.value() != PhysicalResolveStatus::Applicable ||
        !rkn.ok() || rkn.value() != PhysicalResolveStatus::Applicable ||
        idx_q_norm.weight == 0u || q_norm.weight == 0u || k_norm.weight == 0u ||
        q_norm.eps != k_norm.eps) {
        return false;
    }

    PhysicalKvAppendLaunch kv{};
    auto rkv = resolve_kv_append_physical(program, cur + 13u, ctx, kv);
    if (!rkv.ok() || rkv.value() != PhysicalResolveStatus::Applicable ||
        kv.common.rows != 1u || kv.common.kv_heads != 2u || kv.common.head_dim != 256u ||
        (kv.variant != PhysicalKvAppendVariant::RotG4 &&
         kv.variant != PhysicalKvAppendVariant::Bf16 &&
         kv.variant != PhysicalKvAppendVariant::Fp8E4M3)) {
        return false;
    }
    if (kv.variant == PhysicalKvAppendVariant::RotG4 && kv.host_num_pages != 0u) {
        return false;
    }

    auto get_val = [&](uint32_t slot, HostResolvedValue& v) -> bool {
        auto r = resolve_host_value(program, ValueId{slot}, ctx);
        if (!r.ok()) return false;
        v = r.value();
        return v.ptr != nullptr;
    };
    HostResolvedValue v_amix{}, v_idx_qk{}, v_idx_q_rope{}, v_idx_k{};
    HostResolvedValue v_mask{}, v_q_raw{}, v_k_raw{}, v_v_raw{};
    HostResolvedValue v_q_out{}, v_gate{}, v_aout{};
    if (!get_val(attn_mixed_slot, v_amix) || !get_val(q0.output_slots[0], v_idx_qk) ||
        !get_val(q2.output_slots[0], v_idx_q_rope) || !get_val(q3.input_slots[0], v_idx_k) ||
        !get_val(q4.output_slots[0], v_mask) || !get_val(q5.output_slots[0], v_q_raw) ||
        !get_val(q6.output_slots[0], v_k_raw) || !get_val(q7.output_slots[0], v_v_raw) ||
        !get_val(q10.output_slots[0], v_q_out) || !get_val(q8.output_slots[1], v_gate) ||
        !get_val(q17.output_slots[0], v_aout)) {
        return false;
    }
    if (v_mask.dtype != ValueDType::U8 || (v_mask.row_stride & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(v_mask.ptr) & 3u) != 0u) {
        return false;
    }

    const double* rope_table = nullptr;
    if (ctx.rope_inv_freq != nullptr) {
        if (q10.rope_table_index >= ctx.rope_table_count ||
            ctx.rope_table_stride < (q10.rotary_dim >> 1u)) {
            return false;
        }
        rope_table = ctx.rope_inv_freq +
                     static_cast<size_t>(q10.rope_table_index) * ctx.rope_table_stride;
    }

    out.qsa_rot_quad.input = static_cast<const ::shelf::bf16_t*>(v_amix.ptr);
    out.qsa_rot_quad.suh[0] = static_cast<const uint16_t*>(w_q.payload.exl3.suh);
    out.qsa_rot_quad.suh[1] = static_cast<const uint16_t*>(w_idx.payload.exl3.suh);
    out.qsa_rot_quad.suh[2] = static_cast<const uint16_t*>(w_k.payload.exl3.suh);
    out.qsa_rot_quad.suh[3] = static_cast<const uint16_t*>(w_v.payload.exl3.suh);
    out.qsa_rot_quad.codes[0] = rt->b1_codes0;
    out.qsa_rot_quad.codes[1] = rt->b1_codes1;
    out.qsa_rot_quad.codes[2] = rt->b1_codes2;
    out.qsa_rot_quad.codes[3] = rt->b1_codes3;
    out.qsa_rot_quad.scales[0] = rt->b1_scales0;
    out.qsa_rot_quad.scales[1] = rt->b1_scales1;
    out.qsa_rot_quad.scales[2] = rt->b1_scales2;
    out.qsa_rot_quad.scales[3] = rt->b1_scales3;
    out.qsa_rot_quad.k = 2048u;

    out.qsa_qkv_idx.trellis[0] = static_cast<const uint32_t*>(w_q.payload.exl3.codes);
    out.qsa_qkv_idx.trellis[1] = static_cast<const uint32_t*>(w_idx.payload.exl3.codes);
    out.qsa_qkv_idx.trellis[2] = static_cast<const uint32_t*>(w_k.payload.exl3.codes);
    out.qsa_qkv_idx.trellis[3] = static_cast<const uint32_t*>(w_v.payload.exl3.codes);
    out.qsa_qkv_idx.svh[0] = static_cast<const uint16_t*>(w_q.payload.exl3.svh);
    out.qsa_qkv_idx.svh[1] = static_cast<const uint16_t*>(w_idx.payload.exl3.svh);
    out.qsa_qkv_idx.svh[2] = static_cast<const uint16_t*>(w_k.payload.exl3.svh);
    out.qsa_qkv_idx.svh[3] = static_cast<const uint16_t*>(w_v.payload.exl3.svh);
    out.qsa_qkv_idx.codes[0] = rt->b1_codes0;
    out.qsa_qkv_idx.codes[1] = rt->b1_codes1;
    out.qsa_qkv_idx.codes[2] = rt->b1_codes2;
    out.qsa_qkv_idx.codes[3] = rt->b1_codes3;
    out.qsa_qkv_idx.scales[0] = rt->b1_scales0;
    out.qsa_qkv_idx.scales[1] = rt->b1_scales1;
    out.qsa_qkv_idx.scales[2] = rt->b1_scales2;
    out.qsa_qkv_idx.scales[3] = rt->b1_scales3;
    ::shelf::bf16_t* const s_q_raw = rt->qsa_scratch_bf16 + 0u;
    ::shelf::bf16_t* const s_idx_qk = rt->qsa_scratch_bf16 + 8192u;
    ::shelf::bf16_t* const s_idx_k = s_idx_qk + 512u;
    ::shelf::bf16_t* const s_k_raw = rt->qsa_scratch_bf16 + 8960u;
    ::shelf::bf16_t* const s_v_raw = rt->qsa_scratch_bf16 + 9472u;
    ::shelf::bf16_t* const s_q_out = rt->qsa_scratch_bf16 + 10240u;
    ::shelf::bf16_t* const s_gate = rt->qsa_scratch_bf16 + 14336u;
    ::shelf::bf16_t* const s_idx_q_rope = rt->qsa_scratch_bf16 + 18432u;

    out.qsa_qkv_idx.output[0] = s_q_raw;
    out.qsa_qkv_idx.output[1] = s_idx_qk;
    out.qsa_qkv_idx.output[2] = s_k_raw;
    out.qsa_qkv_idx.output[3] = s_v_raw;
    out.qsa_qkv_idx.n[0] = 8192u;
    out.qsa_qkv_idx.n[1] = 640u;
    out.qsa_qkv_idx.n[2] = 512u;
    out.qsa_qkv_idx.n[3] = 512u;
    out.qsa_qkv_idx.block_end[0] = 64u;
    out.qsa_qkv_idx.block_end[1] = 69u;
    out.qsa_qkv_idx.block_end[2] = 73u;
    out.qsa_qkv_idx.block_end[3] = 77u;
    out.qsa_qkv_idx.rate_x2[0] = 2u * w_q.payload.exl3.ka + w_q.payload.exl3.half_rate;
    out.qsa_qkv_idx.rate_x2[1] = 2u * w_idx.payload.exl3.ka + w_idx.payload.exl3.half_rate;
    out.qsa_qkv_idx.rate_x2[2] = 2u * w_k.payload.exl3.ka + w_k.payload.exl3.half_rate;
    out.qsa_qkv_idx.rate_x2[3] = 2u * w_v.payload.exl3.ka + w_v.payload.exl3.half_rate;
    out.qsa_qkv_idx.k = 2048u;

    auto& kc = out.qsa_prep_qkv.key_cache;
    kc.raw_keys = s_idx_k;
    kc.norm_weight = static_cast<const ::shelf::bf16_t*>(idx_k_norm.device_ptr);
    kc.positions = ctx.row_positions;
    kc.requests = requests;
    kc.pooled_base = qsa_view.pooled_base;
    kc.pooled_scales_base = qsa_view.pooled_scales_base;
    kc.coarse_base = qsa_view.coarse_base;
    kc.partial_base = qsa_view.partial_base;
    kc.pool_count_base = qsa_view.pool_count_base;
    kc.partial_count_base = qsa_view.partial_count_base;
    kc.num_requests = 1u;
    kc.actual_rows = 1u;
    kc.max_sequences = qsa_view.max_sequences;
    kc.state_index = qsa_sb->state_index;
    kc.max_blocks = qsa_view.max_blocks;
    kc.max_coarse_blocks = qsa_view.max_coarse_blocks;
    kc.head_dim = qsa_view.head_dim;
    kc.compress_ratio = q3.group_size;
    kc.rotary_dim = q3.rotary_dim;
    kc.raw_row_stride = 128u;
    kc.pooled_slot_stride = qsa_view.pooled_slot_stride;
    kc.pooled_layer_stride = qsa_view.pooled_layer_stride;
    kc.pooled_scale_slot_stride = qsa_view.scale_slot_stride();
    kc.pooled_scale_layer_stride = qsa_view.scale_layer_stride();
    kc.coarse_slot_stride = qsa_view.coarse_slot_stride;
    kc.coarse_layer_stride = qsa_view.coarse_layer_stride;
    kc.partial_slot_stride = qsa_view.partial_slot_stride;
    kc.partial_layer_stride = qsa_view.partial_layer_stride;
    kc.count_slot_stride = qsa_view.count_slot_stride;
    kc.count_layer_stride = qsa_view.count_layer_stride;
    kc.index_dtype = static_cast<uint32_t>(qsa_view.index_dtype);
    kc.theta = q3.scalar_a;
    kc.position_scale = q3.scalar_b;
    kc.inv_freq = ctx.rope_inv_freq;

    out.qsa_prep_qkv.prep.query = s_idx_qk;
    out.qsa_prep_qkv.prep.query_norm = reinterpret_cast<const ::shelf::bf16_t*>(idx_q_norm.weight);
    out.qsa_prep_qkv.prep.output = s_idx_q_rope;
    out.qsa_prep_qkv.prep.query_stride = 640u;
    out.qsa_prep_qkv.prep.output_stride = 512u;
    out.qsa_prep_qkv.prep.query_eps = idx_q_norm.eps;

    out.qsa_prep_qkv.q_raw = s_q_raw;
    out.qsa_prep_qkv.k_raw = s_k_raw;
    out.qsa_prep_qkv.v_raw = s_v_raw;
    out.qsa_prep_qkv.q_norm_weight = reinterpret_cast<const ::shelf::bf16_t*>(q_norm.weight);
    out.qsa_prep_qkv.k_norm_weight = reinterpret_cast<const ::shelf::bf16_t*>(k_norm.weight);
    out.qsa_prep_qkv.q_out = s_q_out;
    out.qsa_prep_qkv.gate_out = s_gate;
    out.qsa_prep_qkv.rope_inv_freq = rope_table;
    out.qsa_prep_qkv.rope_theta = q10.scalar_b;
    out.qsa_prep_qkv.rope_attention_factor = q10.scalar_a;
    out.qsa_prep_qkv.qk_eps = q_norm.eps;
    out.qsa_prep_qkv.rope_rotary_dim = q10.rotary_dim;

    const krn::KVCacheDType kv_dt =
        kv.variant == PhysicalKvAppendVariant::RotG4
            ? krn::KVCacheDType::ROTG4
            : (kv.variant == PhysicalKvAppendVariant::Fp8E4M3 ? krn::KVCacheDType::FP8_E4M3
                                                             : krn::KVCacheDType::BF16);
    out.qsa_prep_qkv.kv_dtype = static_cast<uint32_t>(kv_dt);
    out.qsa_prep_qkv.kv_layer = kv.common.layer;
    out.qsa_prep_qkv.num_pages = kv.common.num_pages;
    out.qsa_prep_qkv.page_tokens = kv.common.page_tokens;
    out.qsa_prep_qkv.kv_heads = kv.common.kv_heads;
    out.qsa_prep_qkv.block_table_stride = kv.common.block_table_stride;
    out.qsa_prep_qkv.max_sequences = kv.common.max_sequences;
    out.qsa_prep_qkv.sink_slots = kv.sink_slots;
    out.qsa_prep_qkv.sink_slot_tokens = kv.sink_slot_tokens;
    out.qsa_prep_qkv.vram_num_pages = kv.vram_num_pages;
    out.qsa_prep_qkv.host_num_pages = kv.host_num_pages;
    out.qsa_prep_qkv.row_sequence_slots = kv.common.row_sequence_slots;
    out.qsa_prep_qkv.row_positions = kv.common.row_positions;
    out.qsa_prep_qkv.block_tables = kv.common.block_tables;
    out.qsa_prep_qkv.k_pool = reinterpret_cast<void*>(kv.k_pool);
    out.qsa_prep_qkv.v_pool = reinterpret_cast<void*>(kv.v_pool);
    out.qsa_prep_qkv.k_scales = reinterpret_cast<float*>(kv.k_scale_pool);
    out.qsa_prep_qkv.v_scales = reinterpret_cast<float*>(kv.v_scale_pool);
    out.qsa_prep_qkv.k_sink_pool = reinterpret_cast<uint16_t*>(kv.k_extra_pool);
    out.qsa_prep_qkv.v_sink_pool = reinterpret_cast<uint16_t*>(kv.v_extra_pool);
    out.qsa_prep_qkv.page_sink_ids = reinterpret_cast<const uint32_t*>(kv.page_sink_ids);
    out.qsa_prep_qkv.k_host_pool = reinterpret_cast<uint8_t*>(kv.k_host_pool);
    out.qsa_prep_qkv.v_host_pool = reinterpret_cast<uint8_t*>(kv.v_host_pool);
    out.qsa_prep_qkv.rotg4_format = kv.rotg4_format;

    auto& sel = out.qsa_select.select;
    sel.q = s_idx_q_rope;
    sel.pooled_base = qsa_view.pooled_base;
    sel.pooled_scales_base = qsa_view.pooled_scales_base;
    sel.selected = rt->qsa_dense_blocks;
    sel.block_mask = static_cast<uint8_t*>(v_mask.ptr);
    sel.row_sequence_slots = ctx.row_sequence_slots;
    sel.positions = ctx.row_positions;
    sel.rows = 1u;
    sel.blocks = q4.flags;
    sel.n_heads = q4.group_size;
    sel.head_dim = q4.rotary_dim;
    sel.compress_ratio = static_cast<uint32_t>(q4.scalar_b);
    sel.state_index = qsa_sb->state_index;
    sel.max_sequences = qsa_view.max_sequences;
    sel.top_k = q4.compute_spec;
    sel.q_row_stride = 512u;
    sel.selected_row_stride = 512u;
    sel.mask_row_bytes = v_mask.row_stride;
    sel.pooled_slot_stride = qsa_view.pooled_slot_stride;
    sel.pooled_layer_stride = qsa_view.pooled_layer_stride;
    sel.pooled_scale_slot_stride = qsa_view.scale_slot_stride();
    sel.pooled_scale_layer_stride = qsa_view.scale_layer_stride();
    sel.index_dtype = static_cast<uint32_t>(qsa_view.index_dtype);
    sel.scale = q4.scalar_a;
    sel.dense_counts = rt->qsa_dense_counts;
    const uint64_t mask_cap_blocks = static_cast<uint64_t>(v_mask.feature_count) * 8u;
    out.qsa_select.mask_covers_all_blocks = mask_cap_blocks >= q4.flags ? 1u : 0u;

    out.qsa_attn_splits = choose_qsa_splits(ctx);
    auto& att = out.qsa_attn;
    att.common.q = s_q_out;
    att.common.output = nullptr;
    att.common.output_dtype = krn::PagedAttentionOutputDType::F32;
    att.common.q_row_stride = 4096u;
    att.common.output_row_stride = 4096u;
    att.common.row_sequence_slots = kv.common.row_sequence_slots;
    att.common.row_positions = kv.common.row_positions;
    att.common.block_tables = kv.common.block_tables;
    att.common.block_table_stride = kv.common.block_table_stride;
    att.common.max_sequences = kv.common.max_sequences;
    att.common.rows = 1u;
    att.common.layer = kv.common.layer;
    att.common.page_tokens = kv.common.page_tokens;
    att.common.num_pages = kv.common.num_pages;
    att.common.q_heads = 16u;
    att.common.kv_heads = 2u;
    att.common.head_dim = 256u;
    att.common.elems_per_token = kv.common.elems_per_token;
    att.common.elems_per_page = kv.common.elems_per_page;
    att.common.elems_per_layer = kv.common.elems_per_layer;
    att.common.scale = q14.scalar_a;
    att.common.block_mask =
        out.qsa_select.mask_covers_all_blocks != 0u ? static_cast<const uint8_t*>(v_mask.ptr)
                                                    : nullptr;
    att.common.mask_stride =
        out.qsa_select.mask_covers_all_blocks != 0u ? v_mask.row_stride : 0u;
    att.common.mask_blocks =
        out.qsa_select.mask_covers_all_blocks != 0u ? q4.flags : 0u;
    att.k_pool = reinterpret_cast<const uint8_t*>(kv.k_pool);
    att.v_pool = reinterpret_cast<const uint8_t*>(kv.v_pool);
    att.k_scales = reinterpret_cast<const float*>(kv.k_scale_pool);
    att.v_scales = reinterpret_cast<const float*>(kv.v_scale_pool);
    att.k_sink_pool = reinterpret_cast<const uint16_t*>(kv.k_extra_pool);
    att.v_sink_pool = reinterpret_cast<const uint16_t*>(kv.v_extra_pool);
    att.page_sink_ids = reinterpret_cast<const uint32_t*>(kv.page_sink_ids);
    att.partials = rt->qsa_partials;
    att.dense_blocks = rt->qsa_dense_blocks;
    att.dense_counts = rt->qsa_dense_counts;
    att.k_host_pool = reinterpret_cast<const uint8_t*>(kv.k_host_pool);
    att.v_host_pool = reinterpret_cast<const uint8_t*>(kv.v_host_pool);
    att.sink_slots = kv.sink_slots;
    att.sink_slot_tokens = kv.sink_slot_tokens;
    att.splits = out.qsa_attn_splits;
    att.dense_row_stride = 512u;
    att.vram_num_pages = kv.vram_num_pages;
    att.host_num_pages = kv.host_num_pages;
    att.rotg4_format = kv.rotg4_format;

    if (kv.variant == PhysicalKvAppendVariant::RotG4) {
        out.qsa_attn_variant = 30u;
        const uint32_t pages =
            att.vram_num_pages != 0u ? att.vram_num_pages : att.common.num_pages;
        const size_t stride =
            static_cast<size_t>(att.common.layer) * att.common.page_tokens * att.common.kv_heads;
        const size_t sink_offset = static_cast<size_t>(att.common.layer) * att.sink_slots *
                                   att.sink_slot_tokens * att.common.kv_heads *
                                   att.common.head_dim;
        if (att.k_pool != nullptr) {
            att.k_pool += stride * pages * krn::rotg4_k_slot_bytes(att.rotg4_format);
        }
        if (att.v_pool != nullptr) {
            att.v_pool += stride * pages * krn::rotg4_v_slot_bytes(att.rotg4_format);
        }
        if (att.k_host_pool != nullptr) {
            att.k_host_pool +=
                stride * att.host_num_pages * krn::rotg4_k_slot_bytes(att.rotg4_format);
        }
        if (att.v_host_pool != nullptr) {
            att.v_host_pool +=
                stride * att.host_num_pages * krn::rotg4_v_slot_bytes(att.rotg4_format);
        }
        if (att.k_sink_pool != nullptr) att.k_sink_pool += sink_offset;
        if (att.v_sink_pool != nullptr) att.v_sink_pool += sink_offset;
        att.common.layer = 0u;
    } else if (kv.variant == PhysicalKvAppendVariant::Bf16) {
        out.qsa_attn_variant = 31u;
    } else {
        out.qsa_attn_variant = 32u;
    }

    out.qsa_reduce_rot.partials = rt->qsa_partials;
    out.qsa_reduce_rot.gate = s_gate;
    out.qsa_reduce_rot.suh = static_cast<const uint16_t*>(w_o.payload.exl3.suh);
    out.qsa_reduce_rot.codes = rt->b1_codes0;
    out.qsa_reduce_rot.scales = rt->b1_scales0;
    out.qsa_reduce_rot.q_heads = 16u;
    out.qsa_reduce_rot.kv_heads = 2u;
    out.qsa_reduce_rot.splits = out.qsa_attn_splits;

    out.out_proj.trellis = static_cast<const uint32_t*>(w_o.payload.exl3.codes);
    out.out_proj.svh = static_cast<const uint16_t*>(w_o.payload.exl3.svh);
    out.out_proj.codes = rt->b1_codes0;
    out.out_proj.scales = rt->b1_scales0;
    out.out_proj.yprime = rt->b1_yprime;
    out.out_proj.output = static_cast<::shelf::bf16_t*>(v_aout.ptr);
    out.out_proj.n = 2048u;
    out.out_proj.k = 4096u;
    out.out_proj.splits = choose_out_proj_splits();
    out.out_proj.rate_x2 = 2u * w_o.payload.exl3.ka + w_o.payload.exl3.half_rate;

    return match_attn_apply_and_moe_r1(program, cur + 18u, end, ctx, rt,
                                       q17.output_slots[0], attn_inj_slot, v_aout,
                                       out, out_ended_with_rmsnorm, out_next_pos);
}

bool match_one_gdn_moe_layer_r1(
    const Program& program,
    size_t pos,
    size_t end,
    const HostExecutionContext& ctx,
    McuMoeDeviceRuntime* rt,
    bool starts_with_rmsnorm,
    McuGdnMoeLayerPayload& out,
    bool& out_ended_with_rmsnorm,
    size_t& out_next_pos) {
    out = McuGdnMoeLayerPayload{};
    out_ended_with_rmsnorm = false;

    uint32_t attn_mixed_slot = 0u;
    uint32_t attn_inj_slot = 0u;
    size_t cur = pos;
    if (!match_hc_read_r1(program, pos, end, ctx, starts_with_rmsnorm,
                          rt->hc_work_dev, out.attn_hc, attn_mixed_slot,
                          attn_inj_slot, cur)) {
        return false;
    }

    if (cur + 14u + 2u + 6u + 2u + 14u > end) return false;
    const auto& g0 = program.dispatches[cur + 0u];
    const auto& g1 = program.dispatches[cur + 1u];
    const auto& g2 = program.dispatches[cur + 2u];
    const auto& g3 = program.dispatches[cur + 3u];
    const auto& g4 = program.dispatches[cur + 4u];
    const auto& g5 = program.dispatches[cur + 5u];
    const auto& g6 = program.dispatches[cur + 6u];
    const auto& g7 = program.dispatches[cur + 7u];
    const auto& g8 = program.dispatches[cur + 8u];
    const auto& g9 = program.dispatches[cur + 9u];
    const auto& g10 = program.dispatches[cur + 10u];
    const auto& g11 = program.dispatches[cur + 11u];
    const auto& g12 = program.dispatches[cur + 12u];
    const auto& g13 = program.dispatches[cur + 13u];

    if (g0.kernel_id != KernelId::LINEAR_EXL3_INT8 || g0.input_count != 1u ||
        g0.output_count != 1u || g0.input_slots[0] != attn_mixed_slot ||
        g1.kernel_id != KernelId::LINEAR_EXL3_INT8 || g1.input_count != 1u ||
        g1.output_count != 1u || g1.input_slots[0] != attn_mixed_slot ||
        g2.kernel_id != KernelId::LINEAR_BF16 || g2.input_count != 1u ||
        g2.output_count != 1u || g2.input_slots[0] != attn_mixed_slot ||
        g3.kernel_id != KernelId::LINEAR_BF16 || g3.input_count != 1u ||
        g3.output_count != 1u || g3.input_slots[0] != attn_mixed_slot ||
        g4.kernel_id != KernelId::STATEFUL_CAUSAL_CONV1D || g4.input_count != 1u ||
        g4.output_count != 1u || g4.input_slots[0] != g0.output_slots[0] ||
        g5.kernel_id != KernelId::SILU || g5.input_count != 1u ||
        g5.output_count != 1u || g5.input_slots[0] != g4.output_slots[0] ||
        g6.kernel_id != KernelId::L2_NORMALIZE || g6.input_count != 1u ||
        g6.output_count != 1u || g6.group_size != 128u ||
        g7.kernel_id != KernelId::L2_NORMALIZE || g7.input_count != 1u ||
        g7.output_count != 1u || g7.group_size != 128u ||
        g8.kernel_id != KernelId::SCALE || g8.input_count != 1u ||
        g8.output_count != 1u || g8.input_slots[0] != g6.output_slots[0] ||
        g9.kernel_id != KernelId::GDN_RECURRENCE || g9.input_count != 5u ||
        g9.output_count != 1u ||
        g9.input_slots[0] != g8.output_slots[0] ||
        g9.input_slots[1] != g7.output_slots[0] ||
        g9.input_slots[3] != g3.output_slots[0] ||
        g9.input_slots[4] != g2.output_slots[0] ||
        g10.kernel_id != KernelId::RMS_NORM || g10.input_count != 1u ||
        g10.output_count != 1u || g10.input_slots[0] != g9.output_slots[0] ||
        g10.group_size != 128u ||
        g10.flags != static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::DIRECT) ||
        g11.kernel_id != KernelId::SIGMOID || g11.input_count != 1u ||
        g11.output_count != 1u || g11.input_slots[0] != g1.output_slots[0] ||
        g12.kernel_id != KernelId::MUL || g12.input_count != 2u ||
        g12.output_count != 1u ||
        g12.input_slots[0] != g10.output_slots[0] ||
        g12.input_slots[1] != g11.output_slots[0] ||
        g13.kernel_id != KernelId::LINEAR_EXL3_INT8 || g13.input_count != 1u ||
        g13.output_count != 1u || g13.input_slots[0] != g12.output_slots[0]) {
        return false;
    }

    if (g0.weight_index >= ctx.weight_count || g1.weight_index >= ctx.weight_count ||
        g13.weight_index >= ctx.weight_count) {
        return false;
    }
    const WeightSlot& w_qkv = ctx.weights[g0.weight_index];
    const WeightSlot& w_z = ctx.weights[g1.weight_index];
    const WeightSlot& w_out = ctx.weights[g13.weight_index];
    if (!exl3_4bpw_dense_weight_ok(w_qkv) || !exl3_4bpw_dense_weight_ok(w_z) ||
        !exl3_4bpw_dense_weight_ok(w_out) ||
        w_qkv.rows != 8192u || w_qkv.cols != 2048u ||
        w_z.rows != 4096u || w_z.cols != 2048u ||
        w_out.rows != 2048u || w_out.cols != 4096u) {
        return false;
    }

    PhysicalBf16Launch l_b{};
    PhysicalBf16Launch l_a{};
    auto rb = resolve_bf16_physical(program, g2, ctx, l_b);
    auto ra = resolve_bf16_physical(program, g3, ctx, l_a);
    if (!rb.ok() || rb.value() != PhysicalResolveStatus::Applicable ||
        !ra.ok() || ra.value() != PhysicalResolveStatus::Applicable ||
        l_b.variant != PhysicalBf16Variant::ExactRows ||
        l_a.variant != PhysicalBf16Variant::ExactRows ||
        l_b.rows != 1u || l_a.rows != 1u || l_b.k != 2048u || l_a.k != 2048u ||
        l_b.input != l_a.input || l_b.input_row_stride != l_a.input_row_stride) {
        return false;
    }

    PhysicalGdnConv1dLaunch conv{};
    auto rconv = resolve_gdn_conv1d_physical(program, g4, ctx, conv);
    if (!rconv.ok() || rconv.value() != PhysicalResolveStatus::Applicable ||
        conv.args.actual_rows != 1u || conv.args.num_requests != 1u ||
        conv.args.row_parent != nullptr || conv.args.conv_history_store != nullptr ||
        conv.args.conv_history != 3u || conv.args.conv_dim != 8192u) {
        return false;
    }

    PhysicalGdnRecurrenceLaunch rec{};
    auto rrec = resolve_gdn_recurrence_physical(program, g9, ctx, rec);
    if (!rrec.ok() || rrec.value() != PhysicalResolveStatus::Applicable ||
        rec.split_regions || rec.variant != PhysicalGdnRecurrenceVariant::Wmma ||
        rec.kernel.actual_rows != 1u || rec.kernel.num_requests != 1u ||
        rec.kernel.head_k != 128u || rec.kernel.head_v != 128u ||
        rec.kernel.key_heads != 16u || rec.kernel.num_v_heads != 32u ||
        rec.kernel.row_parent != nullptr || rec.kernel.recurrent_history != nullptr ||
        (reinterpret_cast<uintptr_t>(rec.kernel.recurrent_state) & 15u) != 0u ||
        (rec.kernel.recurrent_slot_stride & 3u) != 0u ||
        (rec.kernel.recurrent_layer_stride & 3u) != 0u) {
        return false;
    }

    auto get_val = [&](uint32_t slot, HostResolvedValue& v) -> bool {
        auto r = resolve_host_value(program, ValueId{slot}, ctx);
        if (!r.ok()) return false;
        v = r.value();
        return v.ptr != nullptr;
    };
    HostResolvedValue v_amix{}, v_qkv{}, v_z{}, v_silu{}, v_q{}, v_k{}, v_rec{}, v_gated{}, v_aout{};
    if (!get_val(attn_mixed_slot, v_amix) || !get_val(g0.output_slots[0], v_qkv) ||
        !get_val(g1.output_slots[0], v_z) || !get_val(g5.output_slots[0], v_silu) ||
        !get_val(g8.output_slots[0], v_q) || !get_val(g7.output_slots[0], v_k) ||
        !get_val(g9.output_slots[0], v_rec) || !get_val(g12.output_slots[0], v_gated) ||
        !get_val(g13.output_slots[0], v_aout)) {
        return false;
    }
    if (!value_is_view_of_local(program, g6.input_slots[0], g5.output_slots[0], 0u, 2048u) ||
        !value_is_view_of_local(program, g7.input_slots[0], g5.output_slots[0], 2048u, 2048u) ||
        !value_is_view_of_local(program, g9.input_slots[2], g5.output_slots[0], 4096u, 4096u)) {
        return false;
    }
    if (v_qkv.dtype != ValueDType::BF16 || v_z.dtype != ValueDType::BF16 ||
        v_silu.dtype != ValueDType::BF16 || v_q.dtype != ValueDType::F32 ||
        v_k.dtype != ValueDType::F32 || v_rec.dtype != ValueDType::F32 ||
        v_gated.dtype != ValueDType::BF16 || v_aout.dtype != ValueDType::BF16) {
        return false;
    }

    PhysicalRmsNormLaunch g10_norm{};
    auto rg10 = resolve_rmsnorm_physical(program, g10, ctx, g10_norm);
    if (!rg10.ok() || rg10.value() != PhysicalResolveStatus::Applicable ||
        g10_norm.weight == 0u || g10_norm.weight_dtype != krn::RmsNormDataType::BF16) {
        return false;
    }

    out.rot_pair.input = static_cast<const ::shelf::bf16_t*>(v_amix.ptr);
    out.rot_pair.suh0 = static_cast<const uint16_t*>(w_qkv.payload.exl3.suh);
    out.rot_pair.codes0 = rt->b1_codes0;
    out.rot_pair.scales0 = rt->b1_scales0;
    out.rot_pair.suh1 = static_cast<const uint16_t*>(w_z.payload.exl3.suh);
    out.rot_pair.codes1 = rt->b1_codes1;
    out.rot_pair.scales1 = rt->b1_scales1;
    out.rot_pair.k = 2048u;

    out.in_qkv_z.trellis0 = static_cast<const uint32_t*>(w_qkv.payload.exl3.codes);
    out.in_qkv_z.svh0 = static_cast<const uint16_t*>(w_qkv.payload.exl3.svh);
    out.in_qkv_z.codes0 = rt->b1_codes0;
    out.in_qkv_z.scales0 = rt->b1_scales0;
    out.in_qkv_z.output0 = static_cast<::shelf::bf16_t*>(v_qkv.ptr);
    out.in_qkv_z.n0 = 8192u;
    out.in_qkv_z.blocks0 = 64u;
    out.in_qkv_z.trellis1 = static_cast<const uint32_t*>(w_z.payload.exl3.codes);
    out.in_qkv_z.svh1 = static_cast<const uint16_t*>(w_z.payload.exl3.svh);
    out.in_qkv_z.codes1 = rt->b1_codes1;
    out.in_qkv_z.scales1 = rt->b1_scales1;
    out.in_qkv_z.output1 = static_cast<::shelf::bf16_t*>(v_z.ptr);
    out.in_qkv_z.n1 = 4096u;
    out.in_qkv_z.k = 2048u;
    out.qkv_z_grid_x = 96u;

    const uint32_t b_blks = krn::bf16_exact_rows_grid_x(l_b.out_features);
    const uint32_t a_blks = krn::bf16_exact_rows_grid_x(l_a.out_features);
    out.in_ba.weight0 = reinterpret_cast<const ::shelf::bf16_t*>(l_b.weight);
    out.in_ba.output0 = reinterpret_cast<void*>(l_b.output);
    out.in_ba.output_dtype0 = static_cast<uint32_t>(l_b.output_dtype);
    out.in_ba.n0 = l_b.out_features;
    out.in_ba.output_row_stride0 = l_b.output_row_stride;
    out.in_ba.blocks0 = b_blks;
    out.in_ba.weight1 = reinterpret_cast<const ::shelf::bf16_t*>(l_a.weight);
    out.in_ba.output1 = reinterpret_cast<void*>(l_a.output);
    out.in_ba.output_dtype1 = static_cast<uint32_t>(l_a.output_dtype);
    out.in_ba.n1 = l_a.out_features;
    out.in_ba.output_row_stride1 = l_a.output_row_stride;
    out.in_ba.rows = 1u;
    out.in_ba.input = reinterpret_cast<const ::shelf::bf16_t*>(l_b.input);
    out.in_ba.k = l_b.k;
    out.in_ba.input_row_stride = l_b.input_row_stride;
    out.ba_grid_x = b_blks + a_blks;

    out.conv1d.input = conv.args.input;
    out.conv1d.conv_weight = conv.args.conv_weight;
    out.conv1d.conv_state = conv.args.conv_state;
    out.conv1d.q_out = static_cast<float*>(v_q.ptr);
    out.conv1d.k_out = static_cast<float*>(v_k.ptr);
    out.conv1d.v_out = static_cast<::shelf::bf16_t*>(v_silu.ptr) + 4096u;
    out.conv1d.requests = conv.args.requests;
    out.conv1d.num_requests = 1u;
    out.conv1d.actual_rows = 1u;
    out.conv1d.max_request_rows = 1u;
    out.conv1d.input_row_stride = conv.args.input_row_stride;
    out.conv1d.q_out_stride = v_q.row_stride;
    out.conv1d.k_out_stride = v_k.row_stride;
    out.conv1d.v_out_stride = v_silu.row_stride;
    out.conv1d.conv_dim = 8192u;
    out.conv1d.qk_dim = 2048u;
    out.conv1d.group_size = 128u;
    out.conv1d.conv_history = 3u;
    out.conv1d.state_index = conv.args.state_index;
    out.conv1d.max_sequences = conv.args.max_sequences;
    out.conv1d.conv_slot_stride = conv.args.conv_slot_stride;
    out.conv1d.conv_layer_stride = conv.args.conv_layer_stride;
    out.conv1d.conv_history_stride = conv.args.conv_history_stride;
    out.conv1d.q_eps = g6.scalar_a;
    out.conv1d.k_eps = g7.scalar_a;
    out.conv1d.q_scale = g8.scalar_a;

    out.recurrence = rec.kernel;
    out.recurrence.execution_class_filter = 0u;

    out.norm_gate_rot.rec_out = static_cast<const float*>(v_rec.ptr);
    out.norm_gate_rot.norm_weight = reinterpret_cast<const ::shelf::bf16_t*>(g10_norm.weight);
    out.norm_gate_rot.z = static_cast<const ::shelf::bf16_t*>(v_z.ptr);
    out.norm_gate_rot.suh = static_cast<const uint16_t*>(w_out.payload.exl3.suh);
    out.norm_gate_rot.codes = rt->b1_codes0;
    out.norm_gate_rot.scales = rt->b1_scales0;
    out.norm_gate_rot.num_heads = 32u;
    out.norm_gate_rot.eps = g10_norm.eps;

    out.out_proj.trellis = static_cast<const uint32_t*>(w_out.payload.exl3.codes);
    out.out_proj.svh = static_cast<const uint16_t*>(w_out.payload.exl3.svh);
    out.out_proj.codes = rt->b1_codes0;
    out.out_proj.scales = rt->b1_scales0;
    out.out_proj.yprime = rt->b1_yprime;
    out.out_proj.output = static_cast<::shelf::bf16_t*>(v_aout.ptr);
    out.out_proj.n = 2048u;
    out.out_proj.k = 4096u;
    out.out_proj.splits = choose_out_proj_splits();
    out.out_proj.rate_x2 = 8u;
    out.conv_grid_x = 8u;
    out.rec_grid_x = 128u;
    out.norm_mul_grid_x = 4u;

    return match_attn_apply_and_moe_r1(program, cur + 14u, end, ctx, rt,
                                       g13.output_slots[0], attn_inj_slot, v_aout,
                                       out, out_ended_with_rmsnorm, out_next_pos);
}

}

bool mcu_moe_dynamic_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_MCU_MOE_DYNAMIC");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return enabled;
}

Status shutdown_mcu_moe_runtime(void*& runtime) noexcept {
    auto* rt = static_cast<McuMoeDeviceRuntime*>(runtime);
    if (rt == nullptr) return Status::make_ok();
    Status st = rt->shutdown();
    if (!rt->fsm.valid()) {
        delete rt;
        runtime = nullptr;
    }
    return st;
}

Result<OptimizedLaunchResult> try_launch_gdn_moe_chain_mcu(
    const Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream,
    bool starts_with_rmsnorm) {
    static const bool disabled =
        env_flag_disabled("SHELF_MCU_DISABLE_GDN_CHAIN") ||
        std::getenv("SHELF_OP_DUMP") != nullptr ||
        std::getenv("SHELF_OP_SYNC") != nullptr ||
        std::getenv("SHELF_LINEAR_INPUT_DUMP") != nullptr;
    if (!mcu_moe_dynamic_enabled() || disabled ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.tp_active || ctx.cpu_projection != 0 ||
        ctx.weights == nullptr || ctx.workspace == nullptr ||
        ctx.actual_rows != 1u || ctx.num_requests != 1u ||
        ctx.num_prefill_requests != 0u || ctx.num_verify_requests != 0u) {
        return kNone;
    }
    if (dispatch_index >= dispatch_end || dispatch_end > program.dispatches.size()) {
        return kNone;
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || ctx.moe_aux == nullptr ||
        !mcu::gpu_mcu_device_supported(device)) {
        return kNone;
    }

    auto rt_res = acquire_runtime(device, ctx.capturing_graph, *ctx.moe_aux);
    if (!rt_res.ok()) return rt_res.status();
    McuMoeDeviceRuntime* rt = rt_res.value();

    const uint32_t cur_qsa_splits = choose_qsa_splits(ctx);
    const uint32_t cur_out_splits = choose_out_proj_splits();
    const void* cur_requests =
        ctx.device_requests != nullptr ? static_cast<const void*>(ctx.device_requests)
                                       : static_cast<const void*>(ctx.staged_requests);
    if (ctx.spec.qsa_spec_history.partial == nullptr &&
        ctx.spec.qsa_spec_history.key_journal == nullptr &&
        ctx.spec.qsa_replay.rows == 0u &&
        ctx.prefix_capture_count == 0u &&
        ctx.spec.tree_anc_offsets == nullptr &&
        ctx.spec.tree_anc_positions == nullptr &&
        ctx.spec.tree_committed_end == 0u) {
        McuGdnMoeChainPayload* cached_chain = nullptr;
        uint32_t cached_consumed = 0u;
        {
            std::lock_guard<std::mutex> lock(g_mcu_moe_mutex);
            for (const auto& e : rt->fast_chain_cache) {
                if (e.program == &program && e.dispatch_index == dispatch_index &&
                    e.dispatch_end == dispatch_end &&
                    e.starts_with_rmsnorm == starts_with_rmsnorm &&
                    e.workspace == ctx.workspace && e.weights == ctx.weights &&
                    e.row_sequence_slots == ctx.row_sequence_slots &&
                    e.row_positions == ctx.row_positions &&
                    e.requests == cur_requests && e.error_word == ctx.error_word &&
                    e.qsa_splits == cur_qsa_splits && e.out_proj_splits == cur_out_splits) {
                    cached_chain = e.dev_chain;
                    cached_consumed = e.consumed;
                    break;
                }
            }
        }
        if (cached_chain != nullptr && cached_consumed != 0u) {
            gpu_mcu_gdn_moe_bridge_kernel<<<1u, 64u, 0u, stream>>>(
                rt->ptr_args,
                rt->rules,
                rt->bindings,
                rt->layer_schedule,
                rt->last_chain_dev,
                rt->epoch_counter_dev,
                rt->signals_dev,
                ctx.error_word,
                cached_chain);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) {
                return Status::hip_error("gpu_mcu_gdn_moe_bridge_kernel launch",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            record_physical_launch(1u);
            for (uint32_t i = 0u; i < cached_consumed; ++i) record_optimized_op();
            return OptimizedLaunchResult{OptimizedLaunchKind::Launched, cached_consumed};
        }
    }

    static const bool qsa_disabled = env_flag_disabled("SHELF_MCU_DISABLE_QSA_CHAIN");
    auto payload_ptr = std::make_unique<McuGdnMoeChainPayload>();
    McuGdnMoeChainPayload& payload = *payload_ptr;
    McuGdnMoeChainKey key{};
    key.starts_with_rmsnorm = starts_with_rmsnorm ? 1u : 0u;

    size_t cur = dispatch_index;
    bool cur_rmsnorm = starts_with_rmsnorm;
    for (uint32_t l = 0u; l < kMcuMaxChainLayers; ++l) {
        bool ended_norm = false;
        size_t next_pos = cur;
        bool matched = match_one_gdn_moe_layer_r1(program, cur, dispatch_end, ctx, rt,
                                                  cur_rmsnorm, payload.layers[l],
                                                  ended_norm, next_pos);
        if (!matched && !qsa_disabled) {
            matched = match_one_qsa_moe_layer_r1(program, cur, dispatch_end, ctx, rt,
                                                 cur_rmsnorm, payload.layers[l],
                                                 ended_norm, next_pos);
        }
        if (!matched) break;
        const McuGdnMoeLayerPayload& lp = payload.layers[l];
        key.qkv_codes[l] = lp.is_qsa != 0u ? lp.qsa_qkv_idx.trellis[0] : lp.in_qkv_z.trellis0;
        key.gate_codes[l] = lp.routed_gateup.gate.trellis;
        if (lp.is_qsa != 0u && key.qsa_pooled_base == nullptr) {
            key.qsa_pooled_base = lp.qsa_prep_qkv.key_cache.pooled_base;
            key.kv_k_pool = lp.qsa_prep_qkv.k_pool;
            key.block_tables = lp.qsa_prep_qkv.block_tables;
            key.row_positions = lp.qsa_prep_qkv.row_positions;
            key.qsa_splits_first = lp.qsa_attn_splits;
        }
        if (lp.is_qsa == 0u && key.conv_state == nullptr) {
            key.requests = lp.conv1d.requests;
            key.conv_state = lp.conv1d.conv_state;
            key.rec_state = lp.recurrence.recurrent_state;
        }
        payload.layer_count = l + 1u;
        cur = next_pos;
        if (!ended_norm) break;
        cur_rmsnorm = false;
    }
    if (payload.layer_count == 0u) return kNone;

    const McuGdnMoeLayerPayload& first_lp = payload.layers[0];
    const McuGdnMoeLayerPayload& last_lp = payload.layers[payload.layer_count - 1u];
    key.program_ptr = &program;
    key.layer_count = payload.layer_count;
    key.first_raw_or_normed =
        starts_with_rmsnorm ? first_lp.attn_hc.raw_input : first_lp.attn_hc.normed;
    key.last_apply_out = last_lp.combine.apply_output;
    key.last_norm_out = last_lp.combine.norm_output;

    const uint32_t consumed = static_cast<uint32_t>(cur - dispatch_index);
    McuGdnMoeChainPayload* dev_chain = nullptr;
    {
        CaptureRelaxedGuard capture_guard(ctx.capturing_graph);
        std::lock_guard<std::mutex> lock(g_mcu_moe_mutex);
        auto slot_res = rt->acquire_chain_slot(key, payload);
        if (!slot_res.ok()) return slot_res.status();
        dev_chain = slot_res.value();
        if (rt->fast_chain_cache.size() >= kMcuGdnMaxChainSlots) {
            rt->fast_chain_cache.clear();
        }
        rt->fast_chain_cache.push_back(McuMoeDeviceRuntime::FastChainCacheEntry{
            &program, dispatch_index, dispatch_end, starts_with_rmsnorm,
            ctx.workspace, ctx.weights, ctx.row_sequence_slots, ctx.row_positions,
            cur_requests, ctx.error_word, cur_qsa_splits, cur_out_splits,
            consumed, dev_chain});
    }

    gpu_mcu_gdn_moe_bridge_kernel<<<1u, 64u, 0u, stream>>>(
        rt->ptr_args,
        rt->rules,
        rt->bindings,
        rt->layer_schedule,
        rt->last_chain_dev,
        rt->epoch_counter_dev,
        rt->signals_dev,
        ctx.error_word,
        dev_chain);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("gpu_mcu_gdn_moe_bridge_kernel launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }

    record_physical_launch(1u);
    for (uint32_t i = 0u; i < consumed; ++i) record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, consumed};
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
    if (d13.cvec_layer != UINT32_MAX && ctx.cvec.covers(d13.cvec_layer, d13.flags)) {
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
        plan.experts != 256u || plan.top_k != 8u ||
        plan.group_capacity == 0u ||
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
    if (hipGetDevice(&device) != hipSuccess || ctx.moe_aux == nullptr ||
        !mcu::gpu_mcu_device_supported(device)) {
        return kNone;
    }

    auto rt_res = acquire_runtime(device, ctx.capturing_graph, *ctx.moe_aux);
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
        plan.top_k != 8u ||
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
    if (hipGetDevice(&device) != hipSuccess || ctx.moe_aux == nullptr ||
        !mcu::gpu_mcu_device_supported(device)) {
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

    auto rt_res = acquire_runtime(device, ctx.capturing_graph, *ctx.moe_aux);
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
