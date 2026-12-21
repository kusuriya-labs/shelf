#include <shelf/models/plamo3/model/megakernel_dispatch.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/models/plamo3/kernels/megakernel.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace shelf::plamo3 {
using namespace execution;
namespace {

using namespace runtime;
using namespace kernel;

constexpr float kNormOffsets[] = {1.f, 1.f, 1.f, 0.2f, 1.f, 0.08944272249999159f};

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

bool io(const DispatchBinding* op, size_t index, KernelId id, uint32_t inputs, uint32_t outputs,
        size_t available) {
    return index < available && op[index].kernel_id == id && op[index].input_count == inputs &&
           op[index].output_count == outputs;
}

bool linear_args(const DispatchBinding& op, const HostExecutionContext& ctx, uint32_t projection,
                 uint32_t rows, uint32_t cols, bool bf16, Plamo3Layer& dst) {
    if (op.weight_index >= ctx.weight_count || op.weight_index > UINT16_MAX || !ctx.weights)
        return false;
    const auto& w = ctx.weights[op.weight_index];
    if (w.rows != rows || w.cols != cols || w.k_padded != cols || w.experts != 1u ||
        w.output_col_offset != 0u || w.output_col_total != 0u)
        return false;
    dst.weights[projection] = op.weight_index;
    if (bf16) {
        if (op.kernel_id != KernelId::LINEAR_BF16 ||
            w.format != quantization::WeightFormat::Bf16 || !w.payload.bf16.data ||
            w.payload_dtype != ValueDType::BF16 ||
            (reinterpret_cast<uintptr_t>(w.payload.bf16.data) & 15u) != 0u ||
            (w.payload.bf16.bytes != 0u &&
             w.payload.bf16.bytes < uint64_t(rows) * cols * sizeof(bf16_t)))
            return false;
        dst.bits[projection] = 0u;
        dst.splits[projection] = 0u;
        return true;
    }
    if (op.kernel_id != KernelId::LINEAR_EXL3_INT8 ||
        w.format != quantization::WeightFormat::Exl3Mul24 || !w.has_exl3_linear_dense2b() ||
        !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh ||
        w.exl3_rate_blocks() || w.payload.exl3.cpu_nmajor || w.payload.exl3.exl3_mod4_packed != 0u ||
        w.payload.exl3.half_rate || (w.payload.exl3.ka != 4u && w.payload.exl3.ka != 5u) ||
        (reinterpret_cast<uintptr_t>(w.payload.exl3.codes) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(w.payload.exl3.suh) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(w.payload.exl3.svh) & 1u) != 0u)
        return false;
    if (!ctx.exl3_accum || ctx.exl3_accum_bytes == 0u) return false;
    const auto scratch = static_cast<uint32_t>(std::min<uint64_t>(
        ctx.exl3_accum_bytes / (uint64_t(w.rows) * sizeof(float)), UINT32_MAX));
    const uint32_t splits = exl3_mul24_gemm_splits(1, w.rows, w.cols, scratch, w.payload.exl3.ka);
    if (splits == 0u || splits > 16u) return false;
    dst.bits[projection] = static_cast<uint8_t>(w.payload.exl3.ka);
    dst.splits[projection] = static_cast<uint8_t>(splits);
    return true;
}

bool norm_args(const DispatchBinding& op, const HostExecutionContext& ctx, uint32_t norm,
               uint32_t width, float eps, float offset, Plamo3Layer& dst) {
    if (op.kernel_id != KernelId::RMS_NORM || op.input_count != 1u || op.output_count != 1u ||
        op.group_size != width || op.scalar_a != eps || op.scalar_b != offset ||
        op.parameter_index0 >= ctx.parameter_count || op.parameter_index0 >= ctx.host_parameter_count ||
        op.parameter_index0 > UINT16_MAX || !ctx.host_parameters)
        return false;
    const bool small_group = norm == PlamoQNorm || norm == PlamoKNorm;
    const uint32_t mode = static_cast<uint32_t>(RmsNormWeightMode::OFFSET_BF16);
    const uint32_t small_mode = static_cast<uint32_t>(RmsNormWeightMode::OFFSET_BF16_SMALL_GROUP);
    if (op.flags != mode && (!small_group || op.flags != small_mode)) return false;
    const auto& param = ctx.host_parameters[op.parameter_index0];
    if (param.dtype != ValueDType::BF16 || param.elements != width || !param.device_ptr)
        return false;
    dst.params[norm] = op.parameter_index0;
    return true;
}

bool infer_geometry(const Program& program, const HostExecutionContext& ctx,
                    Plamo3Geometry& geometry) {
    const auto& ops = program.dispatches;
    if (ops.size() < 3u || ops[1].kernel_id != KernelId::RMS_NORM ||
        ops[1].parameter_index0 >= ctx.host_parameter_count || !ctx.host_parameters ||
        !ctx.weights || ops[2].weight_index >= ctx.weight_count)
        return false;
    const auto& norm_param = ctx.host_parameters[ops[1].parameter_index0];
    const auto& weight = ctx.weights[ops[2].weight_index];
    const auto& kv = ctx.model_state.kv_bf16;
    if (kv.head_dim != 128u || kv.kv_heads == 0u || kv.elems_per_token == 0u ||
        kv.num_attention_layers == 0u || kv.num_attention_layers > kPlamo3MaxLayers)
        return false;
    const uint32_t geometries = 3u;
    const Plamo3Geometry candidates[geometries] = {
        kPlamo3Geometry08, kPlamo3Geometry2b, kPlamo3Geometry8b};
    bool found = false;
    for (uint32_t i = 0; i < geometries; ++i) {
        const auto& g = candidates[i];
        const bool shape = norm_param.dtype == ValueDType::BF16 &&
            norm_param.elements == g.hidden && weight.cols == g.hidden &&
            (weight.rows == g.query || weight.rows == g.query + 2u * g.kv) &&
            kv.elems_per_token == g.kv && kv.kv_heads == g.kv / 128u;
        if (shape) {
            if (found) return false;
            geometry = g;
            found = true;
        }
    }
    return found;
}

bool layer_args(const Program& program, const DispatchBinding* op, size_t available,
                const HostExecutionContext& ctx, uint32_t layer, uint32_t input, float eps,
                const Plamo3Geometry& geometry, Plamo3Layer& dst, size_t& consumed) {
    const uint32_t h = geometry.hidden;
    const uint32_t q = geometry.query;
    const uint32_t k = geometry.kv;
    const uint32_t f = geometry.intermediate;
    dst = Plamo3Layer{};
    consumed = 0u;
    if (available < 20u || !io(op, 0u, KernelId::RMS_NORM, 1u, 1u, available) ||
        op[0].input_slots[0] != input)
        return false;
    const bool bf16 = op[1].kernel_id == KernelId::LINEAR_BF16;
    if (!bf16 && op[1].kernel_id != KernelId::LINEAR_EXL3_INT8) return false;
    if (op[1].weight_index >= ctx.weight_count || !ctx.weights) return false;
    const auto& first_weight = ctx.weights[op[1].weight_index];
    const bool fused_qkv = first_weight.rows == q + 2u * k && first_weight.cols == h;
    if (fused_qkv && !bf16) return false;
    if (!fused_qkv && (first_weight.rows != q || first_weight.cols != h)) return false;
    dst.bf16 = static_cast<uint8_t>(bf16);
    dst.grouped_qkv = static_cast<uint8_t>(fused_qkv);
    if (!norm_args(op[0], ctx, PlamoPreMixer, h, eps, kNormOffsets[PlamoPreMixer], dst))
        return false;

    uint32_t qraw = 0u, kraw = 0u, vraw = 0u;
    if (fused_qkv) {
        if (!io(op, 1u, op[1].kernel_id, 1u, 1u, available) ||
            op[1].input_slots[0] != op[0].output_slots[0] ||
            !linear_args(op[1], ctx, PlamoQ, q + 2u * k, h, bf16, dst) ||
            !io(op, 2u, KernelId::SPLIT, 1u, 2u, available) ||
            op[2].input_slots[0] != op[1].output_slots[0] || op[2].flags != 0u ||
            !io(op, 3u, KernelId::SPLIT, 1u, 2u, available) ||
            op[3].input_slots[0] != op[2].output_slots[1] || op[3].flags != 0u)
            return false;
        qraw = op[2].output_slots[0];
        kraw = op[3].output_slots[0];
        vraw = op[3].output_slots[1];
        dst.weights[PlamoK] = dst.weights[PlamoQ];
        dst.weights[PlamoV] = dst.weights[PlamoQ];
    } else {
        if (!io(op, 1u, op[1].kernel_id, 1u, 1u, available) ||
            !io(op, 2u, op[2].kernel_id, 1u, 1u, available) ||
            !io(op, 3u, op[3].kernel_id, 1u, 1u, available) ||
            op[1].input_slots[0] != op[0].output_slots[0] ||
            op[2].input_slots[0] != op[0].output_slots[0] ||
            op[3].input_slots[0] != op[0].output_slots[0] ||
            !linear_args(op[1], ctx, PlamoQ, q, h, bf16, dst) ||
            !linear_args(op[2], ctx, PlamoK, k, h, bf16, dst) ||
            !linear_args(op[3], ctx, PlamoV, k, h, bf16, dst))
            return false;
        qraw = op[1].output_slots[0];
        kraw = op[2].output_slots[0];
        vraw = op[3].output_slots[0];
    }

    const uint32_t qn = op[4].output_slots[0];
    const uint32_t kn = op[5].output_slots[0];
    if (!io(op, 4u, KernelId::RMS_NORM, 1u, 1u, available) ||
        !io(op, 5u, KernelId::RMS_NORM, 1u, 1u, available) ||
        op[4].input_slots[0] != qraw || op[5].input_slots[0] != kraw ||
        !norm_args(op[4], ctx, PlamoQNorm, 128u, eps, kNormOffsets[PlamoQNorm], dst) ||
        !norm_args(op[5], ctx, PlamoKNorm, 128u, eps, kNormOffsets[PlamoKNorm], dst))
        return false;
    const uint32_t qr = op[6].output_slots[0];
    const uint32_t kr = op[7].output_slots[0];
    if (!io(op, 6u, KernelId::ROPE, 1u, 1u, available) ||
        !io(op, 7u, KernelId::ROPE, 1u, 1u, available) ||
        op[6].input_slots[0] != qn || op[7].input_slots[0] != kn ||
        op[6].flags != 1u || op[7].flags != 1u || op[6].group_size != 128u ||
        op[7].group_size != 128u || op[6].rotary_dim != 128u || op[7].rotary_dim != 128u ||
        op[6].rope_table_index != op[7].rope_table_index || op[6].scalar_a != op[7].scalar_a ||
        op[6].scalar_b != op[7].scalar_b || op[6].rope_table_index >= ctx.rope_table_count ||
        !std::isfinite(op[6].scalar_a) || op[6].scalar_a <= 0.f ||
        !std::isfinite(op[6].scalar_b) || op[6].scalar_b <= 0.f ||
        !ctx.rope_inv_freq || ctx.rope_table_stride < 64u)
        return false;
    dst.rope = ctx.rope_inv_freq + static_cast<size_t>(op[6].rope_table_index) * ctx.rope_table_stride;
    dst.rope_scale = op[6].scalar_a;

    if (!io(op, 8u, KernelId::KV_APPEND, 2u, 0u, available) ||
        op[8].input_slots[0] != kr || op[8].input_slots[1] != vraw ||
        op[8].group_size != 128u || !valid_state(program, op[8], layer) ||
        !io(op, 9u, KernelId::PAGED_ATTENTION, 1u, 1u, available) ||
        op[9].input_slots[0] != qr || op[9].group_size != 128u || op[9].rotary_dim != 0u ||
        op[9].scalar_a != 0.0883883461356163f || !valid_state(program, op[9], layer))
        return false;
    const uint32_t context = op[9].output_slots[0];
    if (!io(op, 10u, op[10].kernel_id, 1u, 1u, available) ||
        op[10].input_slots[0] != context ||
        !linear_args(op[10], ctx, PlamoO, h, q, bf16, dst))
        return false;
    const uint32_t post_mixer = op[11].output_slots[0];
    if (!io(op, 11u, KernelId::RMS_NORM, 1u, 1u, available) ||
        op[11].input_slots[0] != op[10].output_slots[0] ||
        !norm_args(op[11], ctx, PlamoPostMixer, h, eps, kNormOffsets[PlamoPostMixer], dst) ||
        !io(op, 12u, KernelId::RESIDUAL_ADD, 2u, 1u, available) ||
        op[12].input_slots[0] != input || op[12].input_slots[1] != post_mixer)
        return false;
    const uint32_t attention_residual = op[12].output_slots[0];
    if (!io(op, 13u, KernelId::RMS_NORM, 1u, 1u, available) ||
        op[13].input_slots[0] != attention_residual ||
        !norm_args(op[13], ctx, PlamoPreMlp, h, eps, kNormOffsets[PlamoPreMlp], dst))
        return false;
    const uint32_t pre_mlp = op[13].output_slots[0];

    if (op[14].weight_index >= ctx.weight_count || !ctx.weights) return false;
    const bool fused_mlp = ctx.weights[op[14].weight_index].rows == 2u * f &&
                           ctx.weights[op[14].weight_index].cols == h;
    if (fused_mlp && !bf16) return false;
    dst.grouped_mlp = static_cast<uint8_t>(fused_mlp);
    if (fused_mlp) {
        if (available < 21u) return false;
        if (!io(op, 14u, op[14].kernel_id, 1u, 1u, available) ||
            op[14].input_slots[0] != pre_mlp ||
            !linear_args(op[14], ctx, PlamoGate, 2u * f, h, bf16, dst) ||
            !io(op, 15u, KernelId::SPLIT, 1u, 2u, available) ||
            op[15].input_slots[0] != op[14].output_slots[0] || op[15].flags != 0u ||
            !io(op, 16u, KernelId::SILU, 1u, 1u, available) ||
            op[16].input_slots[0] != op[15].output_slots[0] || op[16].scalar_a != 1.f ||
            !io(op, 17u, KernelId::MUL, 2u, 1u, available) ||
            op[17].input_slots[0] != op[16].output_slots[0] ||
            op[17].input_slots[1] != op[15].output_slots[1] ||
            !io(op, 18u, op[18].kernel_id, 1u, 1u, available) ||
            op[18].input_slots[0] != op[17].output_slots[0] ||
            !linear_args(op[18], ctx, PlamoDown, h, f, bf16, dst))
            return false;
        dst.weights[PlamoUp] = dst.weights[PlamoGate];
        if (!io(op, 19u, KernelId::RMS_NORM, 1u, 1u, available) ||
            op[19].input_slots[0] != op[18].output_slots[0] ||
            !norm_args(op[19], ctx, PlamoPostMlp, h, eps, kNormOffsets[PlamoPostMlp], dst) ||
            !io(op, 20u, KernelId::RESIDUAL_ADD, 2u, 1u, available) ||
            op[20].input_slots[0] != attention_residual ||
            op[20].input_slots[1] != op[19].output_slots[0])
            return false;
        consumed = 21u;
    } else {
        if (!io(op, 14u, op[14].kernel_id, 1u, 1u, available) ||
            !io(op, 15u, op[15].kernel_id, 1u, 1u, available) ||
            op[14].input_slots[0] != pre_mlp || op[15].input_slots[0] != pre_mlp ||
            !linear_args(op[14], ctx, PlamoGate, f, h, bf16, dst) ||
            !linear_args(op[15], ctx, PlamoUp, f, h, bf16, dst) ||
            !io(op, 16u, KernelId::SWIGLU, 2u, 1u, available) ||
            op[16].input_slots[0] != op[14].output_slots[0] ||
            op[16].input_slots[1] != op[15].output_slots[0] || op[16].flags != 1u ||
            !io(op, 17u, op[17].kernel_id, 1u, 1u, available) ||
            op[17].input_slots[0] != op[16].output_slots[0] ||
            !linear_args(op[17], ctx, PlamoDown, h, f, bf16, dst))
            return false;
        if (!io(op, 18u, KernelId::RMS_NORM, 1u, 1u, available) ||
            op[18].input_slots[0] != op[17].output_slots[0] ||
            !norm_args(op[18], ctx, PlamoPostMlp, h, eps, kNormOffsets[PlamoPostMlp], dst) ||
            !io(op, 19u, KernelId::RESIDUAL_ADD, 2u, 1u, available) ||
            op[19].input_slots[0] != attention_residual ||
            op[19].input_slots[1] != op[18].output_slots[0])
            return false;
        consumed = 20u;
    }
    if (!bf16) {
        const uint32_t widths[7] = {q, k, k, h, f, f, h};
        const uint32_t cap = plamo3_megakernel_accum_floats(geometry);
        const uint64_t qkv = uint64_t(widths[PlamoQ]) * dst.splits[PlamoQ] +
                             uint64_t(widths[PlamoK]) * dst.splits[PlamoK] +
                             uint64_t(widths[PlamoV]) * dst.splits[PlamoV];
        const uint64_t gate_up = uint64_t(widths[PlamoGate]) * dst.splits[PlamoGate] +
                                 uint64_t(widths[PlamoUp]) * dst.splits[PlamoUp];
        if (cap == 0u || qkv > cap || gate_up > cap ||
            uint64_t(widths[PlamoO]) * dst.splits[PlamoO] > cap ||
            uint64_t(widths[PlamoDown]) * dst.splits[PlamoDown] > cap)
            return false;
    }
    return consumed != 0u;
}

}

bool plamo3_megakernel_eligible(const HostExecutionContext& ctx) {
    static const bool debug = std::getenv("SHELF_OP_DUMP") || std::getenv("SHELF_OP_SYNC") ||
        std::getenv("SHELF_LAYER_DUMP_DIR") || std::getenv("SHELF_KV_CALIB_DUMP") ||
        std::getenv("SHELF_LINEAR_INPUT_DUMP") ||
        std::getenv("SHELF_EXL3_INT8_DENSE") || std::getenv("SHELF_EXL3_INT8_ROTATE_F4");
    const char* kernel_mode = std::getenv("SHELF_QWEN35_KERNEL_MODE");
    const bool plain_decode =
        ctx.prefix_capture_count == 0u && ctx.prefix_capture_targets == nullptr &&
        ctx.mcu_mtp_tail == nullptr && ctx.cpu_moe == nullptr &&
        ctx.mm_embed_count == 0u && ctx.mm_embed_rows == nullptr && ctx.mm_embeds == nullptr &&
        ctx.mrope_pos_3d == nullptr && ctx.tp_size <= 1u &&
        ctx.spec.qsa_replay.rows == 0u && ctx.spec.qsa_replay.row_map == nullptr &&
        ctx.spec.qsa_replay.positions == nullptr &&
        ctx.spec.gdn_spec_history.conv_history == nullptr &&
        ctx.spec.gdn_spec_history.recurrent_history == nullptr &&
        ctx.spec.gdn_spec_history.recurrent_capture_mask == nullptr &&
        ctx.spec.gdn_spec_history.capture_rows == 0u &&
        ctx.spec.gdn_compact.delta == nullptr && ctx.spec.gdn_compact.k == nullptr &&
        ctx.spec.gdn_compact.a == nullptr && ctx.spec.gdn_compact.defer_state_store == 0u &&
        ctx.spec.gdn_compact.force_tree_chunk == 0u &&
        ctx.spec.qsa_spec_history.partial == nullptr && ctx.spec.qsa_spec_history.counts == nullptr &&
        ctx.spec.qsa_spec_history.key_journal == nullptr && ctx.spec.qsa_spec_history.rows == 0u &&
        ctx.spec.ple_conv_history.store == nullptr && ctx.spec.ple_conv_history.rows == 0u;
    return plain_decode && !debug && enabled("SHELF_PLAMO3_MEGAKERNEL") &&
        enabled("SHELF_PLAMO_EXL3_LINEAR") && enabled("SHELF_PLAMO_EXL3_NORM_ROTATE") &&
        enabled("SHELF_PLAMO_EXL3_PRODUCER_ROTATE") &&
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
        ops.size() < kBegin + 20u + 5u || ops.front().kernel_id != KernelId::EMBEDDING_LOOKUP ||
        ops.front().output_count != 1u || !ctx.rope_inv_freq || ctx.rope_table_stride < 64u ||
        !ctx.weights || !ctx.device_weights || !ctx.host_parameters || !ctx.parameters)
        return miss("missing embedding or workspace", ops.size());

    Plamo3MegakernelArgs args{};
    if (!infer_geometry(program, ctx, args.geometry))
        return miss("unsupported geometry", ops.size());
    args.eps = ops[kBegin].scalar_a;
    args.weights = ctx.device_weights;
    args.params = ctx.parameters;
    args.positions = ctx.row_positions;
    args.slots = ctx.row_sequence_slots;
    args.table = ctx.model_state.block_table;
    args.kv = ctx.model_state.kv_bf16;
    args.workspace = ctx.decode_attn_partials;
    args.workspace_bytes = ctx.decode_attn_partial_bytes;
    args.error_word = ctx.error_word;
    if (!args.workspace || (reinterpret_cast<uintptr_t>(args.workspace) & 255u) != 0u ||
        args.workspace_bytes < plamo3_megakernel_workspace_bytes(args.geometry) ||
        !args.positions || !args.slots || !args.table.block_tables || !args.table.max_sequences ||
        !args.table.block_table_stride || !args.kv.k_pool || !args.kv.v_pool ||
        !args.kv.page_tokens || args.kv.page_tokens % 8u != 0u || !args.kv.num_pages ||
        args.kv.head_dim != 128u || args.kv.kv_heads != args.geometry.kv / 128u ||
        args.kv.elems_per_token != args.geometry.kv ||
        args.kv.elems_per_page != uint64_t(args.kv.page_tokens) * args.geometry.kv ||
        args.kv.elems_per_layer != uint64_t(args.kv.elems_per_page) * args.kv.num_pages ||
        !args.error_word)
        return miss("incompatible KV geometry", args.kv.head_dim);

    size_t end = kBegin;
    uint32_t value = ops.front().output_slots[0];
    while (end < ops.size() && ops[end].kernel_id == KernelId::RMS_NORM) {
        if (args.layer_count >= args.kv.num_attention_layers ||
            args.layer_count >= kPlamo3MaxLayers)
            return miss("too many layers", args.layer_count);
        size_t consumed = 0u;
        auto& layer = args.layers[args.layer_count];
        if (!layer_args(program, ops.data() + end, ops.size() - end, ctx, args.layer_count,
                        value, args.eps, args.geometry, layer, consumed))
            return miss("unmatched layer", args.layer_count);
        if (args.layer_count == 0u)
            args.flags = layer.bf16 ? kPlamo3Bf16 : 0u;
        else if (static_cast<bool>(layer.bf16) != static_cast<bool>(args.flags & kPlamo3Bf16))
            return miss("mixed weight formats", args.layer_count);
        ++args.layer_count;
        end += consumed;
        value = ops[end - 1].output_slots[0];
    }
    if (args.layer_count == 0u || args.layer_count != args.kv.num_attention_layers ||
        end >= ops.size() || ops[end].kernel_id != KernelId::OUTPUT_GATHER ||
        ops[end].input_count != 1u || ops[end].input_slots[0] != value)
        return miss("unmatched output boundary", end);
    if (!plamo3_megakernel_supported(args.geometry, (args.flags & kPlamo3Bf16) != 0u))
        return miss("cooperative launch not supported");
    const auto in = resolve_host_value(program, ValueId{ops.front().output_slots[0]}, ctx);
    const auto out = resolve_host_value(program, ValueId{value}, ctx);
    if (!in.ok()) return in.status();
    if (!out.ok()) return out.status();
    const auto supported = [&](const HostResolvedValue& v) {
        return v.ptr && v.dtype == ValueDType::BF16 && v.feature_count == args.geometry.hidden &&
               v.row_stride >= v.feature_count && v.row_domain == ValueRowDomain::TOKEN_ROWS;
    };
    if (!supported(in.value()) || !supported(out.value())) return miss("incompatible hidden values");
    if ((reinterpret_cast<uintptr_t>(in.value().ptr) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out.value().ptr) & 15u) != 0u)
        return miss("unaligned hidden values");
    args.input = static_cast<const bf16_t*>(in.value().ptr);
    args.output = static_cast<bf16_t*>(out.value().ptr);

    auto status = execute_program_range(program, ctx, stream, 0u, kBegin);
    if (!status.ok()) return status;
    const hipError_t err = launch_plamo3_megakernel(args, stream);
    if (err == hipErrorInvalidValue || err == hipErrorNotSupported ||
        err == hipErrorCooperativeLaunchTooLarge || err == hipErrorLaunchOutOfResources)
        return miss("cooperative launch unavailable", static_cast<size_t>(err));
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

}  // namespace shelf::plamo3
