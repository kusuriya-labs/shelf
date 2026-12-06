#include <shelf/models/hunyuan_dense/model/decode_dispatch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/kernels/fused/hunyuan_dense/decode.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>

#include <cstdlib>
#include <cstring>

namespace shelf::hunyuan_dense {

Result<execution::OptimizedLaunchResult> try_hunyuan_decode(
    const runtime::Program& p, size_t i, size_t end,
    execution::HostExecutionContext& c, hipStream_t stream) {
    const execution::OptimizedLaunchResult miss{};
    using K = runtime::KernelId;
    static const bool enabled = [] {
        const char* e = std::getenv("SHELF_HUNYUAN_DENSE_MEGAKERNEL");
        return (!e || std::strcmp(e, "0")) && !std::getenv("SHELF_OP_DUMP") &&
               !std::getenv("SHELF_OP_SYNC") && !std::getenv("SHELF_LINEAR_INPUT_DUMP") &&
               !std::getenv("SHELF_KV_CALIB_DUMP") &&
               !std::getenv("SHELF_EXL3_INT8_DENSE") && !std::getenv("SHELF_EXL3_INT8_ROTATE_F4");
    }();
    constexpr K order[]{K::RMS_NORM,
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
    if (!enabled || p.execution_class != runtime::ExecutionClass::DECODE ||
        c.role != runtime::ExecutionRole::Decode || c.actual_rows != 1 || c.num_decode_requests != 1 ||
        c.num_requests != 1 || c.num_prefill_requests || c.num_verify_requests || c.value_trace ||
        c.layer_override_count || c.tp_active || c.rope_positions || c.spec.tree_anc_offsets ||
        c.model_state.kv_dtype != static_cast<uint32_t>(kernel::KVCacheDType::BF16) ||
        c.splitk_tuning_rows || end - i < std::size(order) || !c.exl3_xrot || !c.exl3_accum ||
        !c.scratch || !c.weights || !c.host_parameters || !c.rope_inv_freq || c.rope_table_stride < 64)
        return miss;
    const auto* d = p.dispatches.data() + i;
    for (size_t j = 0; j < std::size(order); ++j)
        if (d[j].kernel_id != order[j])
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
    const auto layer = (i - 1) / std::size(order);
    if (i != 1 + layer * std::size(order) || layer >= p.states.size() ||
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
    for (size_t j = 0; j < std::size(order); ++j)
        execution::record_optimized_op();
    return execution::OptimizedLaunchResult{execution::OptimizedLaunchKind::Launched, std::size(order)};
}

}
