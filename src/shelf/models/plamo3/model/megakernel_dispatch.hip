#include <shelf/models/plamo3/model/megakernel_dispatch.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/kernels/fused/plamo3/megakernel.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace shelf::plamo3 {
using namespace execution;
namespace {

using namespace runtime;
using namespace kernel;

constexpr std::array kLayerOps{
    KernelId::RMS_NORM, KernelId::LINEAR_EXL3_INT8, KernelId::LINEAR_EXL3_INT8,
    KernelId::LINEAR_EXL3_INT8, KernelId::RMS_NORM, KernelId::RMS_NORM,
    KernelId::ROPE, KernelId::ROPE, KernelId::KV_APPEND, KernelId::PAGED_ATTENTION,
    KernelId::LINEAR_EXL3_INT8, KernelId::RMS_NORM, KernelId::RESIDUAL_ADD,
    KernelId::RMS_NORM, KernelId::LINEAR_EXL3_INT8, KernelId::LINEAR_EXL3_INT8,
    KernelId::SWIGLU, KernelId::LINEAR_EXL3_INT8, KernelId::RMS_NORM, KernelId::RESIDUAL_ADD};
constexpr uint32_t kNormOps[] = {0, 4, 5, 11, 13, 18};
constexpr uint32_t kNormWidths[] = {2560, 128, 128, 2560, 2560, 2560};
constexpr float kNormOffsets[] = {1.f, 1.f, 1.f, 0.2f, 1.f, 0.08944272249999159f};
constexpr uint32_t kLinearOps[] = {1, 2, 3, 10, 14, 15, 17};
constexpr uint32_t kLinearN[] = {3072, 512, 512, 2560, 10240, 10240, 2560};
constexpr uint32_t kLinearK[] = {2560, 2560, 2560, 3072, 2560, 2560, 10240};

bool enabled(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr || std::strcmp(value, "0") != 0;
}

bool valid_state(const Program& p, const DispatchBinding& d, uint32_t layer) {
    return std::any_of(p.states.begin(), p.states.end(), [&](const auto& s) {
        return s.slot + 1u == d.descriptor_slot && s.kind == PrimitiveStateKind::KV_CACHE &&
               s.state_index == layer;
    });
}

bool layer_args(const Program& program, const DispatchBinding* op, const HostExecutionContext& ctx,
                uint32_t layer, uint32_t input, float eps, Plamo3Layer& dst) {
    constexpr uint8_t kInputs[] = {1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2};
    for (size_t i = 0; i < kLayerOps.size(); ++i) {
        if (op[i].kernel_id != kLayerOps[i] || op[i].input_count != kInputs[i] ||
            op[i].output_count != (i == 8 ? 0u : 1u)) return false;
    }
    const auto from = [&](uint32_t i) { return op[i].output_slots[0]; };
    const uint32_t starts[] = {input, from(0), from(0), from(0), from(1), from(2), from(4), from(5),
                               from(7), from(6), from(9), from(10), input, from(12), from(13), from(13),
                               from(14), from(16), from(17), from(12)};
    for (size_t i = 0; i < kLayerOps.size(); ++i)
        if (op[i].input_slots[0] != starts[i]) return false;
    if (op[8].input_slots[1] != from(3) || op[12].input_slots[1] != from(11) ||
        op[16].input_slots[1] != from(15) || op[19].input_slots[1] != from(18) ||
        op[16].flags != 1u || op[9].group_size != 128u ||
        op[9].scalar_a != 0.0883883461356163f ||
        !valid_state(program, op[8], layer) || !valid_state(program, op[9], layer))
        return false;

    for (uint32_t j = 0; j < std::size(kNormOps); ++j) {
        const auto& n = op[kNormOps[j]];
        const auto mode = j == PlamoQNorm || j == PlamoKNorm
            ? RmsNormWeightMode::OFFSET_BF16_SMALL_GROUP : RmsNormWeightMode::OFFSET_BF16;
        if (n.flags != static_cast<uint32_t>(mode) || n.scalar_a != eps ||
            n.scalar_b != kNormOffsets[j] || n.group_size != kNormWidths[j] ||
            n.parameter_index0 >= ctx.host_parameter_count)
            return false;
        const auto& param = ctx.host_parameters[n.parameter_index0];
        if (param.dtype != ValueDType::BF16 || param.elements != kNormWidths[j] || !param.device_ptr)
            return false;
        dst.params[j] = n.parameter_index0;
    }
    for (uint32_t j = 0; j < std::size(kLinearOps); ++j) {
        const auto& p = op[kLinearOps[j]];
        if (p.weight_index >= ctx.weight_count) return false;
        const auto& w = ctx.weights[p.weight_index];
        if (w.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
            !w.has_exl3_linear_dense2b() || !w.payload.exl3.codes || !w.payload.exl3.suh ||
            !w.payload.exl3.svh || w.payload.exl3.half_rate || w.experts != 1u || w.output_col_total ||
            w.output_col_offset || w.rows != kLinearN[j] || w.cols != kLinearK[j] ||
            w.k_padded != w.cols || (w.payload.exl3.ka != 4u && w.payload.exl3.ka != 5u))
            return false;
        dst.weights[j] = p.weight_index;
        dst.bits[j] = static_cast<uint8_t>(w.payload.exl3.ka);
        const auto scratch = static_cast<uint32_t>(std::min<uint64_t>(
            ctx.exl3_accum_bytes / (uint64_t(w.rows) * sizeof(float)), UINT32_MAX));
        dst.splits[j] = static_cast<uint8_t>(exl3_mul24_gemm_splits(1, w.rows, w.cols, scratch, w.payload.exl3.ka));
    }
    if (op[6].flags != 1u || op[7].flags != 1u || op[6].group_size != 128u ||
        op[7].group_size != 128u || op[6].rotary_dim != 128u || op[7].rotary_dim != 128u ||
        op[6].rope_table_index != op[7].rope_table_index || op[6].scalar_a != op[7].scalar_a ||
        op[6].rope_table_index >= ctx.rope_table_count || op[6].scalar_a <= 0.f)
        return false;
    dst.rope = ctx.rope_inv_freq + op[6].rope_table_index * ctx.rope_table_stride;
    dst.rope_scale = op[6].scalar_a;
    return true;
}

}

bool plamo3_megakernel_eligible(const HostExecutionContext& ctx) {
    static const bool debug = std::getenv("SHELF_OP_DUMP") || std::getenv("SHELF_OP_SYNC") ||
        std::getenv("SHELF_LAYER_DUMP_DIR") || std::getenv("SHELF_KV_CALIB_DUMP") ||
        std::getenv("SHELF_LINEAR_INPUT_DUMP") ||
        std::getenv("SHELF_EXL3_INT8_DENSE") || std::getenv("SHELF_EXL3_INT8_ROTATE_F4");
    const char* kernel_mode = std::getenv("SHELF_QWEN35_KERNEL_MODE");
    return !debug && enabled("SHELF_PLAMO3_MEGAKERNEL") && enabled("SHELF_PLAMO_EXL3_LINEAR") &&
        enabled("SHELF_PLAMO_EXL3_NORM_ROTATE") && enabled("SHELF_PLAMO_EXL3_PRODUCER_ROTATE") &&
        (kernel_mode == nullptr || kernel_mode[0] == '\0' || std::strcmp(kernel_mode, "auto") == 0) &&
        ctx.role == runtime::ExecutionRole::Decode && ctx.actual_rows == 1u && ctx.num_requests == 1u &&
        ctx.num_decode_requests == 1u && ctx.num_verify_requests == 0u && ctx.num_prefill_requests == 0u &&
        ctx.splitk_tuning_rows == 0u && ctx.attention_tuning_rows == 0u &&
        ctx.spec.max_visible_tokens > 0u && ctx.spec.max_visible_tokens <= kernel::kPlamo3MaxVisible &&
        !ctx.spec.tree_anc_offsets && !ctx.spec.tree_anc_positions && !ctx.spec.tree_committed_end &&
        !ctx.spec.tree_committed_end_rows && !ctx.spec.tree_row_parent && !ctx.rope_positions &&
        !ctx.tp_active && !ctx.value_trace && ctx.layer_override_count == 0u &&
        ctx.model_state.kv_dtype == static_cast<uint32_t>(kernel::KVCacheDType::BF16);
}

Result<bool> try_plamo3_megakernel(const runtime::Program& program, HostExecutionContext& ctx,
                                 hipStream_t stream) {
    constexpr uint32_t kBegin = 1;
    const auto& ops = program.dispatches;
    const auto miss = [](const char* reason, size_t offset = 0) {
        if (std::getenv("SHELF_PLAMO3_MEGAKERNEL_DEBUG"))
            std::fprintf(stderr, "PLaMo-3 persistent decode: %s (%zu)\n", reason, offset);
        return false;
    };
    if (!plamo3_megakernel_eligible(ctx)) return miss("ineligible batch");
    if (program.external_input_count != 1u || program.external_output_count != 4u ||
        ops.size() < kBegin + kLayerOps.size() + 5u ||
        ops.front().kernel_id != KernelId::EMBEDDING_LOOKUP || ops.front().output_count != 1u ||
        !ctx.rope_inv_freq || ctx.rope_table_stride < 64u || !ctx.weights || !ctx.device_weights ||
        !ctx.host_parameters || !ctx.parameters || !ctx.exl3_accum ||
        !ctx.decode_attn_partials || ctx.decode_attn_partial_bytes < kPlamo3MegakernelWorkspaceBytes)
        return miss("missing embedding or workspace", ops.size());

    Plamo3MegakernelArgs args{};
    args.eps = ops[kBegin].scalar_a;
    args.weights = ctx.device_weights;
    args.params = ctx.parameters;
    args.positions = ctx.row_positions;
    args.slots = ctx.row_sequence_slots;
    args.table = ctx.model_state.block_table;
    args.kv = ctx.model_state.kv_bf16;
    args.workspace = ctx.decode_attn_partials;
    args.error_word = ctx.error_word;
    if (!args.positions || !args.slots || !args.table.block_tables || !args.table.max_sequences ||
        !args.table.block_table_stride || !args.kv.k_pool || !args.kv.v_pool || !args.kv.page_tokens ||
        args.kv.page_tokens % 8u != 0u || !args.kv.num_pages ||
        args.kv.kv_heads != 4u || args.kv.head_dim != 128u || args.kv.elems_per_token != 512u ||
        args.kv.elems_per_page != uint64_t(args.kv.page_tokens) * 512u ||
        args.kv.elems_per_layer != uint64_t(args.kv.elems_per_page) * args.kv.num_pages ||
        !args.error_word)
        return miss("incompatible KV geometry", args.kv.head_dim);

    size_t end = kBegin;
    uint32_t value = ops.front().output_slots[0];
    while (end + kLayerOps.size() <= ops.size() && args.layer_count < kPlamo3MaxLayers &&
           ops[end].kernel_id == KernelId::RMS_NORM) {
        if (args.layer_count >= args.kv.num_attention_layers ||
            !layer_args(program, ops.data() + end, ctx, args.layer_count, value, args.eps,
                        args.layers[args.layer_count]))
            return miss("unmatched layer", args.layer_count);
        ++args.layer_count;
        end += kLayerOps.size();
        value = ops[end - 1].output_slots[0];
    }
    if (args.layer_count == 0u || end >= ops.size() ||
        ops[end].kernel_id != KernelId::OUTPUT_GATHER || ops[end].input_count != 1u ||
        ops[end].input_slots[0] != value)
        return miss("unmatched output boundary", end);
    if (!plamo3_megakernel_supported()) return miss("cooperative launch not supported");
    const auto in = resolve_host_value(program, ValueId{ops.front().output_slots[0]}, ctx);
    const auto out = resolve_host_value(program, ValueId{value}, ctx);
    if (!in.ok()) return in.status();
    if (!out.ok()) return out.status();
    const auto supported = [](const HostResolvedValue& v) {
        return v.ptr && v.dtype == ValueDType::BF16 && v.feature_count == 2560u &&
               v.row_stride >= v.feature_count && v.row_domain == ValueRowDomain::TOKEN_ROWS;
    };
    if (!supported(in.value()) || !supported(out.value())) return miss("incompatible hidden values");
    args.input = static_cast<const bf16_t*>(in.value().ptr);
    args.output = static_cast<bf16_t*>(out.value().ptr);

    auto status = execute_program_range(program, ctx, stream, 0u, kBegin);
    if (!status.ok()) return status;
    const hipError_t err = launch_plamo3_megakernel(args, stream);
    if (err != hipSuccess)
        return Status::hip_error("PLaMo-3 persistent decode", hipGetErrorString(err), __FILE__, __LINE__);
    record_physical_launch(1);
    if (perf_stats_enabled()) {
        for (size_t i = kBegin; i < end; ++i) {
            record_logical_dispatch(ops[i].kernel_id);
            record_optimized_dispatch(ops[i].kernel_id);
            record_optimized_op();
        }
    }
    status = execute_program_range(program, ctx, stream, end, ops.size());
    if (!status.ok()) return status;
    return true;
}

}
