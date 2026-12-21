#include <shelf/models/hunyuan_dense/model/decode_dispatch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/models/hunyuan_dense/kernels/decode.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace shelf::hunyuan_dense {
namespace {

using K = runtime::KernelId;

constexpr std::array kLayerOrder{
    K::RMS_NORM,
    K::LINEAR_EXL3_INT8,
    K::LINEAR_EXL3_INT8,
    K::LINEAR_EXL3_INT8,
    K::ROPE,
    K::ROPE,
    K::RMS_NORM,
    K::RMS_NORM,
    K::KV_APPEND,
    K::PAGED_ATTENTION,
    K::LINEAR_EXL3_INT8,
    K::RESIDUAL_ADD,
    K::RMS_NORM,
    K::LINEAR_EXL3_INT8,
    K::LINEAR_EXL3_INT8,
    K::SWIGLU,
    K::LINEAR_EXL3_INT8,
    K::RESIDUAL_ADD};

bool env_enabled(const char* name) {
    const char* e = std::getenv(name);
    return e == nullptr || std::strcmp(e, "0") != 0;
}

bool debug_env_active() {
    static const bool active = std::getenv("SHELF_OP_DUMP") || std::getenv("SHELF_OP_SYNC") ||
                               std::getenv("SHELF_LAYER_DUMP_DIR") ||
                               std::getenv("SHELF_LINEAR_INPUT_DUMP") ||
                               std::getenv("SHELF_KV_CALIB_DUMP") ||
                               std::getenv("SHELF_EXL3_INT8_DENSE") ||
                               std::getenv("SHELF_EXL3_INT8_ROTATE_F4");
    return active;
}

bool valid_kv_state(const runtime::Program& p, const runtime::DispatchBinding& d, uint32_t& out_layer) {
    for (const auto& s : p.states) {
        if (s.slot + 1u == d.descriptor_slot && s.kind == runtime::PrimitiveStateKind::KV_CACHE) {
            out_layer = s.state_index;
            return true;
        }
    }
    return false;
}

Result<execution::OptimizedLaunchResult> try_hunyuan_qk_rope_norm_kv_append(
    const runtime::Program& p, size_t i, size_t end,
    execution::HostExecutionContext& c, hipStream_t stream) {
    const execution::OptimizedLaunchResult miss{};
    static const bool enabled = [] {
        return env_enabled("SHELF_HUNYUAN_DENSE_QK_FUSION") &&
               !std::getenv("SHELF_OP_DUMP") && !std::getenv("SHELF_OP_SYNC") &&
               !std::getenv("SHELF_LAYER_DUMP_DIR") && !std::getenv("SHELF_KV_CALIB_DUMP");
    }();
    if (!enabled || end - i < 5u || c.actual_rows < 2u || c.actual_rows > 65535u || c.tp_active || c.value_trace ||
        c.layer_override_count || c.rope_positions || !c.row_positions || !c.row_sequence_slots ||
        !c.host_parameters || !c.rope_inv_freq || c.rope_table_stride < 64u)
        return miss;
    const bool is_bf16 = c.model_state.kv_dtype == static_cast<uint32_t>(kernel::KVCacheDType::BF16);
    const bool is_fp8 = c.model_state.kv_dtype == static_cast<uint32_t>(kernel::KVCacheDType::FP8_E4M3);
    if (!is_bf16 && !is_fp8) return miss;

    const auto* d = p.dispatches.data() + i;
    if (d[0].kernel_id != K::ROPE || d[1].kernel_id != K::ROPE ||
        d[2].kernel_id != K::RMS_NORM || d[3].kernel_id != K::RMS_NORM ||
        d[4].kernel_id != K::KV_APPEND)
        return miss;
    if (d[0].input_count < 1u || d[0].output_count != 1u ||
        d[1].input_count < 1u || d[1].output_count != 1u ||
        d[2].input_count < 1u || d[2].output_count != 1u ||
        d[3].input_count < 1u || d[3].output_count != 1u ||
        d[4].input_count < 2u || d[4].output_count != 0u)
        return miss;
    if (d[0].output_slots[0] != d[2].input_slots[0] ||
        d[1].output_slots[0] != d[3].input_slots[0] ||
        d[3].output_slots[0] != d[4].input_slots[0])
        return miss;
    if (d[0].flags != 1u || d[1].flags != 1u ||
        d[0].rotary_dim != 128u || d[1].rotary_dim != 128u ||
        d[0].scalar_a != 1.0f || d[1].scalar_a != 1.0f ||
        d[0].rope_table_index != d[1].rope_table_index ||
        d[0].rope_table_index >= c.rope_table_count)
        return miss;
    const auto small_mode = static_cast<uint32_t>(runtime::RmsNormWeightMode::OFFSET_BF16_SMALL_GROUP);
    if (d[2].flags != small_mode || d[3].flags != small_mode ||
        d[2].group_size != 128u || d[3].group_size != 128u ||
        d[2].scalar_b != 0.0f || d[3].scalar_b != 0.0f ||
        d[2].scalar_a != d[3].scalar_a ||
        d[2].parameter_index0 >= c.host_parameter_count ||
        d[3].parameter_index0 >= c.host_parameter_count)
        return miss;
    const auto& qp = c.host_parameters[d[2].parameter_index0];
    const auto& kp = c.host_parameters[d[3].parameter_index0];
    if (qp.dtype != runtime::ValueDType::BF16 || qp.elements != 128u || !qp.device_ptr ||
        kp.dtype != runtime::ValueDType::BF16 || kp.elements != 128u || !kp.device_ptr)
        return miss;

    uint32_t layer = 0u;
    if (!valid_kv_state(p, d[4], layer)) return miss;

    auto q_in = execution::resolve_host_value(p, runtime::ValueId{d[0].input_slots[0]}, c);
    auto k_in = execution::resolve_host_value(p, runtime::ValueId{d[1].input_slots[0]}, c);
    auto v_in = execution::resolve_host_value(p, runtime::ValueId{d[4].input_slots[1]}, c);
    auto q_out = execution::resolve_host_value(p, runtime::ValueId{d[2].output_slots[0]}, c);
    if (!q_in.ok()) return q_in.status();
    if (!k_in.ok()) return k_in.status();
    if (!v_in.ok()) return v_in.status();
    if (!q_out.ok()) return q_out.status();
    if (q_in.value().dtype != runtime::ValueDType::BF16 ||
        k_in.value().dtype != runtime::ValueDType::BF16 ||
        v_in.value().dtype != runtime::ValueDType::BF16 ||
        q_out.value().dtype != runtime::ValueDType::BF16 ||
        !q_in.value().ptr || !k_in.value().ptr || !v_in.value().ptr || !q_out.value().ptr)
        return miss;
    if (!q_in.value().feature_count || !k_in.value().feature_count ||
        q_in.value().row_stride < q_in.value().feature_count ||
        q_out.value().row_stride < q_out.value().feature_count ||
        k_in.value().row_stride < k_in.value().feature_count ||
        v_in.value().row_stride < v_in.value().feature_count ||
        q_in.value().feature_count != q_out.value().feature_count ||
        k_in.value().feature_count != v_in.value().feature_count ||
        (q_in.value().feature_count % 128u) != 0u ||
        (k_in.value().feature_count % 128u) != 0u)
        return miss;

    const uint32_t q_heads = q_in.value().feature_count / 128u;
    const uint32_t kv_heads = k_in.value().feature_count / 128u;
    const auto& table = c.model_state.block_table;
    if (!table.block_tables || !table.max_sequences || !table.block_table_stride) return miss;
    if (is_bf16) {
        const auto& kv = c.model_state.kv_bf16;
        if (layer >= kv.num_attention_layers || kv.head_dim != 128u || kv.kv_heads != kv_heads ||
            !kv.k_pool || !kv.v_pool || !kv.page_tokens || !kv.num_pages)
            return miss;
    } else {
        const auto& kv = c.model_state.kv_fp8;
        if (layer >= kv.num_attention_layers || kv.head_dim != 128u || kv.kv_heads != kv_heads ||
            !kv.k_pool || !kv.v_pool || !kv.k_scale_pool || !kv.v_scale_pool ||
            !kv.page_tokens || !kv.num_pages)
            return miss;
    }

    kernel::HunyuanQkRopeNormKvArgs args{};
    args.q_in = static_cast<const bf16_t*>(q_in.value().ptr);
    args.k_in = static_cast<const bf16_t*>(k_in.value().ptr);
    args.v_in = static_cast<const bf16_t*>(v_in.value().ptr);
    args.q_out = static_cast<bf16_t*>(q_out.value().ptr);
    args.q_norm = static_cast<const bf16_t*>(qp.device_ptr);
    args.k_norm = static_cast<const bf16_t*>(kp.device_ptr);
    args.inv_freq = c.rope_inv_freq + d[0].rope_table_index * c.rope_table_stride;
    args.positions = c.row_positions;
    args.slots = c.row_sequence_slots;
    args.table = table;
    args.kv_bf16 = c.model_state.kv_bf16;
    args.kv_fp8 = c.model_state.kv_fp8;
    args.rows = c.actual_rows;
    args.q_heads = q_heads;
    args.kv_heads = kv_heads;
    args.q_in_stride = q_in.value().row_stride;
    args.k_in_stride = k_in.value().row_stride;
    args.v_in_stride = v_in.value().row_stride;
    args.q_out_stride = q_out.value().row_stride;
    args.layer = layer;
    args.kv_is_fp8 = is_fp8 ? 1u : 0u;
    args.eps = d[2].scalar_a;

    auto ptr_overlaps = [](const void* a_ptr, size_t a_bytes, const void* b_ptr, size_t b_bytes) {
        const auto a0 = reinterpret_cast<uintptr_t>(a_ptr);
        const auto b0 = reinterpret_cast<uintptr_t>(b_ptr);
        return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
    };
    const size_t q_in_bytes = static_cast<size_t>(args.rows) * args.q_in_stride * sizeof(bf16_t);
    const size_t q_out_bytes = static_cast<size_t>(args.rows) * args.q_out_stride * sizeof(bf16_t);
    const size_t k_in_bytes = static_cast<size_t>(args.rows) * args.k_in_stride * sizeof(bf16_t);
    const size_t v_in_bytes = static_cast<size_t>(args.rows) * args.v_in_stride * sizeof(bf16_t);
    const bool q_out_partial_aliases_q_in =
        (args.q_out != args.q_in || args.q_out_stride != args.q_in_stride) &&
        ptr_overlaps(args.q_out, q_out_bytes, args.q_in, q_in_bytes);
    if (q_out_partial_aliases_q_in) return miss;
    const bool q_out_aliases_kv =
        ptr_overlaps(args.q_out, q_out_bytes, args.k_in, k_in_bytes) ||
        ptr_overlaps(args.q_out, q_out_bytes, args.v_in, v_in_bytes);

    if (!q_out_aliases_kv) {
        args.mode = 0u;
        const hipError_t err = kernel::launch_hunyuan_qk_rope_norm_kv_append(args, stream);
        if (err != hipSuccess)
            return Status::hip_error("hunyuan qk_rope_norm_kv_append", hipGetErrorString(err), __FILE__, __LINE__);
        execution::record_physical_launch(1);
    } else {
        args.mode = 1u;
        hipError_t err = kernel::launch_hunyuan_qk_rope_norm_kv_append(args, stream);
        if (err != hipSuccess)
            return Status::hip_error("hunyuan kv_rope_norm_append", hipGetErrorString(err), __FILE__, __LINE__);
        args.mode = 2u;
        err = kernel::launch_hunyuan_qk_rope_norm_kv_append(args, stream);
        if (err != hipSuccess)
            return Status::hip_error("hunyuan q_rope_norm", hipGetErrorString(err), __FILE__, __LINE__);
        execution::record_physical_launch(2);
    }
    for (size_t j = 0; j < 5u; ++j) execution::record_optimized_op();
    return execution::OptimizedLaunchResult{execution::OptimizedLaunchKind::Launched, 5u};
}

}  // namespace

bool hunyuan_decode_graph_eligible(const execution::HostExecutionContext& ctx) {
    static const bool graph_ext = env_enabled("SHELF_HUNYUAN_DENSE_HIP_GRAPH");
    if (!graph_ext) return false;
    return ctx.role == runtime::ExecutionRole::Decode &&
           ctx.actual_rows >= 1u && ctx.actual_rows <= 2048u &&
           ctx.num_requests == ctx.actual_rows &&
           ctx.num_decode_requests == ctx.actual_rows &&
           ctx.num_prefill_requests == 0u && ctx.num_verify_requests == 0u &&
           !ctx.tp_active && !ctx.value_trace && ctx.layer_override_count == 0u &&
           !ctx.rope_positions && !ctx.spec.tree_anc_offsets &&
           !ctx.spec.tree_anc_positions && !ctx.spec.tree_committed_end &&
           !ctx.spec.tree_committed_end_rows && !ctx.spec.tree_row_parent;
}

Result<bool> try_hunyuan_megakernel(
    const runtime::Program& program,
    execution::HostExecutionContext& ctx,
    hipStream_t stream) {
    static const bool enabled = [] {
        return !debug_env_active() &&
               env_enabled("SHELF_HUNYUAN_DENSE_MEGAKERNEL") &&
               env_enabled("SHELF_HUNYUAN_DENSE_PERSISTENT");
    }();
    const auto miss = [](const char* reason, size_t offset = 0) {
        if (std::getenv("SHELF_HUNYUAN_DENSE_MEGAKERNEL_DEBUG"))
            std::fprintf(stderr, "Hy-MT3 persistent decode: %s (%zu)\n", reason, offset);
        return false;
    };
    if (!enabled) return false;
    if (program.execution_class != runtime::ExecutionClass::DECODE ||
        ctx.role != runtime::ExecutionRole::Decode || ctx.actual_rows != 1u ||
        ctx.num_requests != 1u || ctx.num_decode_requests != 1u ||
        ctx.num_prefill_requests != 0u || ctx.num_verify_requests != 0u ||
        ctx.value_trace || ctx.layer_override_count || ctx.tp_active ||
        ctx.rope_positions || ctx.spec.tree_anc_offsets || ctx.splitk_tuning_rows ||
        ctx.attention_tuning_rows)
        return false;

    const bool is_bf16 = ctx.model_state.kv_dtype == static_cast<uint32_t>(kernel::KVCacheDType::BF16);
    const bool is_fp8 = ctx.model_state.kv_dtype == static_cast<uint32_t>(kernel::KVCacheDType::FP8_E4M3);
    if (!is_bf16 && !is_fp8) return miss("unsupported kv dtype");

    constexpr size_t kBegin = 1u;
    const auto& ops = program.dispatches;
    if (ops.size() < kBegin + kLayerOrder.size() + 4u ||
        ops.front().kernel_id != K::EMBEDDING_LOOKUP || ops.front().output_count != 1u ||
        !ctx.rope_inv_freq || ctx.rope_table_stride < 64u ||
        !ctx.weights || !ctx.device_weights || !ctx.host_parameters || !ctx.parameters ||
        !ctx.exl3_accum || reinterpret_cast<uintptr_t>(ctx.exl3_accum) % 256u ||
        ctx.exl3_accum_bytes < kernel::kHunyuanMegakernelWorkspaceBytes ||
        !ctx.row_positions || !ctx.row_sequence_slots || !ctx.error_word)
        return miss("missing buffers or ops", ops.size());

    const uint32_t h = ops[kBegin].group_size;
    if (h != 2048u && h != 4096u) return miss("unsupported hidden size", h);
    const uint32_t kv = h / 4u;
    const uint32_t f = (h == 2048u) ? 6144u : 14336u;

    const uint32_t grid = kernel::hunyuan_megakernel_grid_size(h, is_fp8);
    if (grid == 0u) return miss("cooperative grid unsupported");

    kernel::HunyuanMegakernelArgs args{};
    args.hidden_size = h;
    args.grid_size = grid;
    args.kv_is_fp8 = is_fp8 ? 1u : 0u;
    args.eps = ops[kBegin].scalar_a;
    args.scale = ops[kBegin + 9u].scalar_a;
    args.weights = ctx.device_weights;
    args.params = ctx.parameters;
    args.positions = ctx.row_positions;
    args.slots = ctx.row_sequence_slots;
    args.table = ctx.model_state.block_table;
    args.kv_bf16 = ctx.model_state.kv_bf16;
    args.kv_fp8 = ctx.model_state.kv_fp8;
    args.workspace = ctx.exl3_accum;
    args.error_word = ctx.error_word;

    if (!args.table.block_tables || !args.table.max_sequences || !args.table.block_table_stride)
        return miss("missing block table");
    uint32_t num_attn_layers = 0u;
    if (!is_fp8) {
        const auto& k = args.kv_bf16;
        if (k.head_dim != 128u || k.kv_heads * 128u != kv || !k.k_pool || !k.v_pool ||
            !k.page_tokens || !k.num_pages || k.elems_per_token != kv ||
            uint64_t(kv) * k.page_tokens != k.elems_per_page ||
            uint64_t(k.elems_per_page) * k.num_pages != k.elems_per_layer)
            return miss("incompatible bf16 kv geometry");
        num_attn_layers = k.num_attention_layers;
    } else {
        const auto& k = args.kv_fp8;
        if (k.head_dim != 128u || k.kv_heads * 128u != kv || !k.k_pool || !k.v_pool ||
            (reinterpret_cast<uintptr_t>(k.k_pool) & 3u) != 0u ||
            (reinterpret_cast<uintptr_t>(k.v_pool) & 3u) != 0u ||
            !k.k_scale_pool || !k.v_scale_pool || !k.page_tokens || !k.num_pages ||
            k.elems_per_token != kv || uint64_t(kv) * k.page_tokens != k.elems_per_page ||
            uint64_t(k.elems_per_page) * k.num_pages != k.elems_per_layer)
            return miss("incompatible fp8 kv geometry");
        num_attn_layers = k.num_attention_layers;
    }

    const uint32_t rope_idx = ops[kBegin + 4u].rope_table_index;
    if (rope_idx >= ctx.rope_table_count) return miss("bad rope index");
    args.inv_freq = ctx.rope_inv_freq + rope_idx * ctx.rope_table_stride;

    size_t end = kBegin;
    uint32_t cur_val = ops.front().output_slots[0];
    while (end + kLayerOrder.size() <= ops.size() && args.layer_count < kernel::kHunyuanMaxLayers &&
           ops[end].kernel_id == K::RMS_NORM) {
        const auto* d = ops.data() + end;
        for (size_t j = 0; j < kLayerOrder.size(); ++j)
            if (d[j].kernel_id != kLayerOrder[j]) return miss("op mismatch", args.layer_count);
        auto edge = [&](size_t from, size_t to, uint32_t inp = 0u) {
            return d[from].output_count == 1u && d[to].input_count > inp &&
                   d[from].output_slots[0] == d[to].input_slots[inp];
        };
        if (d[0].input_slots[0] != cur_val || d[11].input_slots[0] != cur_val ||
            !edge(0, 1) || !edge(0, 2) || !edge(0, 3) || !edge(1, 4) || !edge(2, 5) ||
            !edge(4, 6) || !edge(5, 7) || !edge(7, 8) || !edge(3, 8, 1) || !edge(6, 9) ||
            !edge(9, 10) || !edge(10, 11, 1) || !edge(11, 12) || !edge(12, 13) ||
            !edge(12, 14) || !edge(13, 15) || !edge(14, 15, 1) || !edge(15, 16) ||
            !edge(11, 17) || !edge(16, 17, 1))
            return miss("edge mismatch", args.layer_count);

        uint32_t st_layer = 0u;
        if (!valid_kv_state(program, d[8], st_layer) || st_layer != args.layer_count ||
            d[8].descriptor_slot != d[9].descriptor_slot || st_layer >= num_attn_layers ||
            d[9].input_count != 1u || d[9].scalar_a != args.scale || d[15].flags != 1u)
            return miss("kv state mismatch", args.layer_count);
        if (d[4].rope_table_index != rope_idx || d[5].rope_table_index != rope_idx ||
            d[4].flags != 1u || d[5].flags != 1u || d[4].rotary_dim != 128u ||
            d[5].rotary_dim != 128u || d[4].scalar_a != 1.0f || d[5].scalar_a != 1.0f)
            return miss("rope mismatch", args.layer_count);

        auto& desc = args.layers[args.layer_count];
        constexpr uint32_t kNormOps[4] = {0u, 6u, 7u, 12u};
        const uint32_t norm_widths[4] = {h, 128u, 128u, h};
        for (uint32_t j = 0u; j < 4u; ++j) {
            const auto& n = d[kNormOps[j]];
            const auto mode = (norm_widths[j] == 128u)
                ? runtime::RmsNormWeightMode::OFFSET_BF16_SMALL_GROUP
                : runtime::RmsNormWeightMode::OFFSET_BF16;
            if (n.parameter_index0 >= ctx.host_parameter_count || n.parameter_index0 > UINT16_MAX ||
                n.group_size != norm_widths[j] || n.flags != static_cast<uint32_t>(mode) ||
                n.scalar_a != args.eps || n.scalar_b != 0.0f)
                return miss("norm mismatch", args.layer_count);
            const auto& slot = ctx.host_parameters[n.parameter_index0];
            if (!slot.device_ptr || slot.elements != norm_widths[j] ||
                slot.dtype != runtime::ValueDType::BF16)
                return miss("norm slot mismatch", args.layer_count);
            desc.params[j] = static_cast<uint16_t>(n.parameter_index0);
        }

        constexpr uint32_t kLinOps[7] = {1u, 2u, 3u, 10u, 13u, 14u, 16u};
        const uint32_t lin_n[7] = {h, kv, kv, h, f, f, h};
        const uint32_t lin_k[7] = {h, h, h, h, h, h, f};
        for (uint32_t j = 0u; j < 7u; ++j) {
            const uint32_t wi = d[kLinOps[j]].weight_index;
            if (wi >= ctx.weight_count || wi > UINT16_MAX) return miss("weight idx", args.layer_count);
            const auto& w = ctx.weights[wi];
            if (w.cols != lin_k[j] || w.rows != lin_n[j] || w.k_padded != lin_k[j] ||
                w.format != quantization::WeightFormat::Exl3Mul24 ||
                w.payload.exl3.ka != 4u || w.experts != 1u || w.payload.exl3.half_rate ||
                w.output_col_total || w.output_col_offset ||
                !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh)
                return miss("weight format mismatch", args.layer_count);
            desc.weights[j] = static_cast<uint16_t>(wi);
        }

        cur_val = d[17].output_slots[0];
        end += kLayerOrder.size();
        ++args.layer_count;
    }

    if (args.layer_count == 0u || end >= ops.size() ||
        ops[end].kernel_id != K::OUTPUT_GATHER || ops[end].input_count != 1u ||
        ops[end].input_slots[0] != cur_val)
        return miss("output gather boundary mismatch", end);

    const auto in = execution::resolve_host_value(program, runtime::ValueId{ops.front().output_slots[0]}, ctx);
    const auto out = execution::resolve_host_value(program, runtime::ValueId{cur_val}, ctx);
    if (!in.ok()) return in.status();
    if (!out.ok()) return out.status();
    if (!in.value().ptr || !out.value().ptr ||
        in.value().dtype != runtime::ValueDType::BF16 || out.value().dtype != runtime::ValueDType::BF16 ||
        in.value().feature_count != h || out.value().feature_count != h ||
        reinterpret_cast<uintptr_t>(in.value().ptr) % alignof(uint2) != 0u ||
        reinterpret_cast<uintptr_t>(out.value().ptr) % alignof(uint2) != 0u)
        return miss("incompatible hidden buffers");

    args.input = static_cast<const bf16_t*>(in.value().ptr);
    args.output = static_cast<bf16_t*>(out.value().ptr);

    auto status = execution::execute_program_range(program, ctx, stream, 0u, kBegin);
    if (!status.ok()) return status;
    const hipError_t err = kernel::launch_hunyuan_megakernel(args, stream);
    if (err != hipSuccess)
        return Status::hip_error("hunyuan persistent megakernel", hipGetErrorString(err), __FILE__, __LINE__);
    execution::record_physical_launch(1);
    if (execution::perf_stats_enabled()) {
        for (size_t j = kBegin; j < end; ++j) {
            execution::record_logical_dispatch(ops[j].kernel_id);
            execution::record_optimized_dispatch(ops[j].kernel_id);
            execution::record_optimized_op();
        }
    }
    status = execution::execute_program_range(program, ctx, stream, end, ops.size());
    if (!status.ok()) return status;
    return true;
}

Result<execution::OptimizedLaunchResult> try_hunyuan_decode(
    const runtime::Program& p, size_t i, size_t end,
    execution::HostExecutionContext& c, hipStream_t stream) {
    const execution::OptimizedLaunchResult miss{};
    if (i < end && p.dispatches[i].kernel_id == K::ROPE) {
        return try_hunyuan_qk_rope_norm_kv_append(p, i, end, c, stream);
    }

    static const bool enabled = [] {
        return env_enabled("SHELF_HUNYUAN_DENSE_MEGAKERNEL") && !debug_env_active();
    }();
    if (!enabled || p.execution_class != runtime::ExecutionClass::DECODE ||
        c.role != runtime::ExecutionRole::Decode || c.actual_rows != 1 || c.num_decode_requests != 1 ||
        c.num_requests != 1 || c.num_prefill_requests || c.num_verify_requests || c.value_trace ||
        c.layer_override_count || c.tp_active || c.rope_positions || c.spec.tree_anc_offsets ||
        c.model_state.kv_dtype != static_cast<uint32_t>(kernel::KVCacheDType::BF16) ||
        c.splitk_tuning_rows || end - i < kLayerOrder.size() || !c.exl3_xrot || !c.exl3_accum ||
        !c.scratch || !c.weights || !c.host_parameters || !c.rope_inv_freq || c.rope_table_stride < 64)
        return miss;
    const auto* d = p.dispatches.data() + i;
    for (size_t j = 0; j < kLayerOrder.size(); ++j)
        if (d[j].kernel_id != kLayerOrder[j])
            return miss;
    auto edge = [&](size_t from, size_t to, uint32_t input = 0u) {
        return d[from].output_count == 1 && d[to].input_count > input &&
               d[from].output_slots[0] == d[to].input_slots[input];
    };
    if (!edge(0, 1) || !edge(0, 2) || !edge(0, 3) || !edge(1, 4) || !edge(2, 5) || !edge(4, 6) ||
        !edge(5, 7) || !edge(7, 8) || !edge(3, 8, 1) || !edge(6, 9) || !edge(9, 10) ||
        d[0].input_slots[0] != d[11].input_slots[0] || !edge(10, 11, 1) || !edge(11, 12) ||
        !edge(12, 13) || !edge(12, 14) || !edge(13, 15) || !edge(14, 15, 1) || !edge(15, 16) ||
        !edge(11, 17) || !edge(16, 17, 1))
        return miss;
    kernel::HunyuanDecodeLayer a{};
    a.kv = c.model_state.kv_bf16;
    a.table = c.model_state.block_table;
    const uint32_t h = d[0].group_size, kv = h / 4;
    if ((h != 2048 && h != 4096) || a.kv.head_dim != 128 || a.kv.kv_heads * 128 != kv || !a.kv.k_pool ||
        !a.kv.v_pool || !a.table.block_tables || !a.kv.page_tokens || !a.table.block_table_stride ||
        !c.row_positions || !c.row_sequence_slots || a.kv.elems_per_token != kv ||
        uint64_t(kv) * a.kv.page_tokens != a.kv.elems_per_page ||
        uint64_t(a.kv.elems_per_page) * a.kv.num_pages != a.kv.elems_per_layer)
        return miss;
    const uint32_t f = h == 2048 ? 6144 : 14336;
    const auto layer = (i - 1) / kLayerOrder.size();
    if (i != 1 + layer * kLayerOrder.size() || layer >= p.states.size() ||
        p.states[layer].kind != runtime::PrimitiveStateKind::KV_CACHE ||
        p.states[layer].state_index != layer || p.states[layer].slot + 1 != d[8].descriptor_slot ||
        d[8].descriptor_slot != d[9].descriptor_slot || layer >= a.kv.num_attention_layers ||
        d[9].input_count != 1 || d[15].flags != 1 || c.scratch_floats < h)
        return miss;
    a.layer = layer;
    a.position = c.row_positions;
    a.slot = c.row_sequence_slots;
    if (d[4].rope_table_index >= c.rope_table_count || d[4].rope_table_index != d[5].rope_table_index ||
        d[4].flags != 1 || d[5].flags != 1 || d[4].rotary_dim != 128 || d[5].rotary_dim != 128 ||
        d[4].scalar_a != 1 || d[5].scalar_a != 1)
        return miss;
    a.inv_freq = c.rope_inv_freq + d[4].rope_table_index * c.rope_table_stride;
    a.eps = d[0].scalar_a;
    a.scale = d[9].scalar_a;
    auto norm = [&](int j, uint32_t width, const bf16_t*& w) {
        auto mode = width == 128 ? runtime::RmsNormWeightMode::OFFSET_BF16_SMALL_GROUP
                                 : runtime::RmsNormWeightMode::OFFSET_BF16;
        if (d[j].parameter_index0 >= c.host_parameter_count || d[j].group_size != width ||
            d[j].flags != static_cast<uint32_t>(mode) || d[j].scalar_a != a.eps || d[j].scalar_b != 0)
            return false;
        const auto& slot = c.host_parameters[d[j].parameter_index0];
        w = static_cast<const bf16_t*>(slot.device_ptr);
        return w && slot.elements == width && slot.dtype == runtime::ValueDType::BF16;
    };
    if (!norm(0, h, a.input_norm) || !norm(6, 128, a.q_norm) || !norm(7, 128, a.k_norm) ||
        !norm(12, h, a.post_norm))
        return miss;
    auto src = execution::resolve_host_value(p, runtime::ValueId{d[0].input_slots[0]}, c);
    auto dst = execution::resolve_host_value(p, runtime::ValueId{d[17].output_slots[0]}, c);
    if (!src.ok())
        return src.status();
    if (!dst.ok())
        return dst.status();
    a.input = static_cast<const bf16_t*>(src.value().ptr);
    a.output = static_cast<bf16_t*>(dst.value().ptr);
    a.residual = reinterpret_cast<bf16_t*>(c.scratch);
    if (!a.input || !a.output || reinterpret_cast<uintptr_t>(a.output) % alignof(ushort4) ||
        src.value().dtype != runtime::ValueDType::BF16 ||
        dst.value().dtype != runtime::ValueDType::BF16 || src.value().feature_count != h ||
        dst.value().feature_count != h)
        return miss;
    auto group = [&](kernel::PlamoExl3ProjectionGroup& g, uint32_t start, uint32_t count, uint32_t k,
                     uint32_t n) {
        g.k = k;
        g.count = count;
        size_t xoff = 0, yoff = 0;
        for (uint32_t j = 0; j < count; ++j) {
            if (d[start + j].weight_index >= c.weight_count)
                return false;
            const auto& w = c.weights[d[start + j].weight_index];
            auto& proj = g.p[j];
            proj.n = count == 3 && j ? kv : n;
            if (w.cols != k || w.rows != proj.n || w.k_padded != k ||
                w.format != quantization::WeightFormat::Exl3Mul24 ||
                w.payload.exl3.ka != 4 || w.experts != 1 || w.payload.exl3.half_rate ||
                w.output_col_total || w.output_col_offset || !w.payload.exl3.codes ||
                !w.payload.exl3.suh || !w.payload.exl3.svh)
                return false;
            proj.trellis = static_cast<const uint16_t*>(w.payload.exl3.codes);
            proj.suh = static_cast<const uint16_t*>(w.payload.exl3.suh);
            proj.svh = static_cast<const uint16_t*>(w.payload.exl3.svh);
            proj.splits =
                kernel::exl3_mul24_gemm_splits(1, proj.n, k, c.exl3_accum_bytes / (4 * proj.n), 4);
            const size_t xbytes = (k + k / 32 + 255) & ~255u;
            const size_t ywords = proj.n * proj.splits;
            if (xoff + xbytes > c.exl3_xrot_bytes || (yoff + ywords) * 4 > c.exl3_accum_bytes)
                return false;
            proj.codes = static_cast<int8_t*>(c.exl3_xrot) + xoff;
            proj.scales = reinterpret_cast<float*>(proj.codes + k);
            proj.yprime = static_cast<float*>(c.exl3_accum) + yoff;
            xoff += xbytes;
            yoff += ywords;
        }
        return true;
    };
    if (!group(a.qkv, 1, 3, h, h) || !group(a.o, 10, 1, h, h) || !group(a.gate_up, 13, 2, h, f) ||
        !group(a.down, 16, 1, f, h))
        return miss;
    const auto err = kernel::launch_hunyuan_decode_layer(a, stream);
    if (err != hipSuccess)
        return Status::hip_error("hunyuan decode", hipGetErrorString(err), __FILE__, __LINE__);
    execution::record_physical_launch(10);
    for (size_t j = 0; j < kLayerOrder.size(); ++j)
        execution::record_optimized_op();
    return execution::OptimizedLaunchResult{execution::OptimizedLaunchKind::Launched, kLayerOrder.size()};
}

}
