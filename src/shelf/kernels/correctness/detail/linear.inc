#pragma once

namespace shelf::kernel::detail {

__device__ __forceinline__ ProgramStatus exec_linear_weight(
    ModelDispatchEnv& env, const DispatchBinding& b) {
    ResolvedValue in{};
    ResolvedValue out{};
    if (!resolve_value(env, b.input_slots[0], in))
        return ProgramStatus::INVALID_BINDING;
    if (!resolve_value(env, b.output_slots[0], out))
        return ProgramStatus::INVALID_BINDING;
    if (b.weight_index >= env.program->weight_slot_count ||
        env.program->weight_table == nullptr)
        return ProgramStatus::INVALID_BINDING;
    const auto* wtable = static_cast<const WeightSlot*>(env.program->weight_table);
    const WeightSlot e = wtable[b.weight_index];
    const uint32_t out_features = e.rows;
    const uint32_t col_offset = e.output_col_offset;
    const uint32_t expected_out =
        e.output_col_total != 0u ? e.output_col_total : e.rows;
    const uint32_t kdim = e.cols;
    if (out.features != expected_out || kdim != in.features)
        return ProgramStatus::INVALID_BINDING;
    if (e.output_col_total != 0u && col_offset + out_features > e.output_col_total)
        return ProgramStatus::INVALID_BINDING;
    if (out.dtype != ValueDType::BF16 && out.dtype != ValueDType::F32)
        return ProgramStatus::INVALID_BINDING;
    if (e.format == ::shelf::quantization::WeightFormat::Bf16) {
        if (e.payload.bf16.data == nullptr)
            return ProgramStatus::INVALID_PROGRAM;
        const bf16* w = static_cast<const bf16*>(e.payload.bf16.data);
        const uint32_t rows = value_rows(env, out);
        const size_t total = static_cast<size_t>(rows) * out_features;
        const uint32_t stride = global_stride(env);
        for (size_t idx = global_tid(env); idx < total; idx += stride) {
            const uint32_t m = static_cast<uint32_t>(idx / out_features);
            const uint32_t o = static_cast<uint32_t>(idx % out_features);
            float acc = 0.f;
            const bf16* wrow = w + static_cast<size_t>(o) * kdim;
            const size_t xin_base = static_cast<size_t>(m) * in.row_stride;
            for (uint32_t kk = 0; kk < kdim; ++kk)
                acc += __bfloat162float(wrow[kk]) * load_elem(in, xin_base + kk);
            store_elem(out, static_cast<size_t>(m) * out.row_stride + col_offset + o,
                       acc);
        }
        return ProgramStatus::COMPLETE;
    }
    return ProgramStatus::INVALID_PROGRAM;
}

__device__ __forceinline__ ProgramStatus exec_linear_int8_w32(
    ModelDispatchEnv& env, const DispatchBinding& b) {
    ResolvedValue in{};
    ResolvedValue out{};
    if (!resolve_value(env, b.input_slots[0], in))
        return ProgramStatus::INVALID_BINDING;
    if (!resolve_value(env, b.output_slots[0], out))
        return ProgramStatus::INVALID_BINDING;
    if (b.weight_index >= env.program->weight_slot_count ||
        env.program->weight_table == nullptr)
        return ProgramStatus::INVALID_BINDING;
    const auto* wtable = static_cast<const WeightSlot*>(env.program->weight_table);
    const WeightSlot e = wtable[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Int8W32 ||
        e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
        (e.cols & 31u) != 0u || e.k_padded != e.cols)
        return ProgramStatus::INVALID_PROGRAM;
    const uint32_t out_features = e.rows;
    const uint32_t col_offset = e.output_col_offset;
    const uint32_t expected_out =
        e.output_col_total != 0u ? e.output_col_total : e.rows;
    const uint32_t kdim = e.cols;
    if (out.features != expected_out || kdim != in.features)
        return ProgramStatus::INVALID_BINDING;
    if (e.output_col_total != 0u && col_offset + out_features > e.output_col_total)
        return ProgramStatus::INVALID_BINDING;
    if (out.dtype != ValueDType::BF16 && out.dtype != ValueDType::F32)
        return ProgramStatus::INVALID_BINDING;
    const int8_t* codes = static_cast<const int8_t*>(e.payload.block.codes);
    const fp16_t* scales = static_cast<const fp16_t*>(e.payload.block.scales);
    const uint32_t blocks = kdim >> 5;
    const uint32_t rows = value_rows(env, out);
    const size_t total = static_cast<size_t>(rows) * out_features;
    const uint32_t stride = global_stride(env);
    for (size_t idx = global_tid(env); idx < total; idx += stride) {
        const uint32_t m = static_cast<uint32_t>(idx / out_features);
        const uint32_t o = static_cast<uint32_t>(idx % out_features);
        const int8_t* wrow = codes + static_cast<size_t>(o) * kdim;
        const fp16_t* srow = scales + static_cast<size_t>(o) * blocks;
        const size_t xin_base = static_cast<size_t>(m) * in.row_stride;
        float acc = 0.f;
        for (uint32_t bidx = 0; bidx < blocks; ++bidx) {
            const float scale = static_cast<float>(srow[bidx].value);
            const uint32_t kk0 = bidx << 5;
            float block_acc = 0.f;
            for (uint32_t i = 0; i < 32u; ++i) {
                block_acc += static_cast<float>(wrow[kk0 + i]) *
                             load_elem(in, xin_base + kk0 + i);
            }
            acc += block_acc * scale;
        }
        store_elem(out, static_cast<size_t>(m) * out.row_stride + col_offset + o, acc);
    }
    return ProgramStatus::COMPLETE;
}

__device__ __forceinline__ ProgramStatus exec_linear_block_scaled(
    ModelDispatchEnv& env, const DispatchBinding& b) {
    ResolvedValue out{};
    if (!resolve_value(env, b.output_slots[0], out))
        return ProgramStatus::INVALID_BINDING;
    if (b.weight_index >= env.program->weight_slot_count ||
        env.program->weight_table == nullptr)
        return ProgramStatus::INVALID_BINDING;
    if (b.workspace_slot >= env.program->workspace_range_count)
        return ProgramStatus::INVALID_PROGRAM;
    if (b.activation_kp < 32u || (b.activation_kp & 31u) != 0u ||
        b.activation_max_rows == 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const auto* wtable = static_cast<const WeightSlot*>(env.program->weight_table);
    const WeightSlot e = wtable[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Fp8Block128)
        return ProgramStatus::INVALID_PROGRAM;
    if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr)
        return ProgramStatus::INVALID_PROGRAM;
    if (e.payload.block.weight_scale_group != 128u)
        return ProgramStatus::INVALID_PROGRAM;
    if (e.rows != out.features)
        return ProgramStatus::INVALID_BINDING;
    if (out.dtype != ValueDType::BF16 && out.dtype != ValueDType::F32)
        return ProgramStatus::INVALID_BINDING;
    const uint32_t kdim = e.cols;
    const uint32_t wkp = e.k_padded;
    if (wkp < kdim || (wkp & 127u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const uint32_t sstride = e.payload.block.storage_scale_stride_bytes;
    if (sstride != (wkp >> 7) * 4u)
        return ProgramStatus::INVALID_PROGRAM;
    const uint32_t akp = b.activation_kp;
    if (akp != wkp)
        return ProgramStatus::INVALID_PROGRAM;
    const uint32_t nb = wkp >> 5;
    const uint32_t code_stride = b.activation_code_stride;
    const uint32_t scale_stride = b.activation_scale_stride;
    if (code_stride < akp || (code_stride & 63u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    if (scale_stride < 4u || (scale_stride & 15u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const uint64_t ws_off = env.program->workspace_ranges[b.workspace_slot].offset;
    const uint8_t* acodes = reinterpret_cast<const uint8_t*>(env.workspace_base + ws_off);
    const uint8_t* asbase = reinterpret_cast<const uint8_t*>(env.workspace_base + ws_off +
        a8_ws_scales_offset(code_stride, b.activation_max_rows));
    const uint32_t rows = value_rows(env, out);
    if (rows > b.activation_max_rows)
        return ProgramStatus::INVALID_PROGRAM;
    if (rows == 0u)
        return ProgramStatus::COMPLETE;
    const uint8_t* wcodes = static_cast<const uint8_t*>(e.payload.block.codes);
    const uint8_t* wscales = static_cast<const uint8_t*>(e.payload.block.scales);
    const uint32_t out_features = e.rows;
    const size_t total = static_cast<size_t>(rows) * out_features;
    const uint32_t stride = global_stride(env);
    for (size_t idx = global_tid(env); idx < total; idx += stride) {
        const uint32_t m = static_cast<uint32_t>(idx / out_features);
        const uint32_t o = static_cast<uint32_t>(idx % out_features);
        const uint8_t* wtile = wcodes +
            static_cast<size_t>(o >> 4) * (static_cast<size_t>(wkp) * 16u);
        const float* wsrow_fp8 = reinterpret_cast<const float*>(wscales) +
            static_cast<size_t>(o >> 7) * (wkp >> 7);
        const uint8_t* atile = acodes +
            static_cast<size_t>(m >> 4) * (static_cast<size_t>(code_stride) * 16u);
        const float* asrow = reinterpret_cast<const float*>(
            asbase + static_cast<size_t>(m) * scale_stride);
        const uint32_t o_slot = o & 15u;
        const uint32_t m_slot = m & 15u;
        float acc = 0.f;
        for (uint32_t ib = 0; ib < nb; ++ib) {
            const float ws = wsrow_fp8[ib >> 2];
            const float as = asrow[ib >> 2];
            float p = 0.f;
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t kc = ib * 32u + j;
                const size_t off = static_cast<size_t>(kc >> 6) *
                                       ::shelf::quantization::fp8::kFragBlockBytes +
                                   ::shelf::quantization::fp8::fp8_frag_offset(o_slot, kc & 63u);
                const size_t aoff = static_cast<size_t>(kc >> 6) *
                                        ::shelf::quantization::fp8::kFragBlockBytes +
                                    ::shelf::quantization::fp8::fp8_frag_offset(m_slot, kc & 63u);
                p += ::shelf::quantization::codec::device::e4m3_decode_f32(wtile[off]) *
                     ::shelf::quantization::codec::device::e4m3_decode_f32(atile[aoff]);
            }
            acc += p * ws * as;
        }
        store_elem(out, idx, acc);
    }
    return ProgramStatus::COMPLETE;
}

__device__ __forceinline__ ProgramStatus exec_linear_mxfp4(
    ModelDispatchEnv& env, const DispatchBinding& b) {
    ResolvedValue out{};
    if (!resolve_value(env, b.output_slots[0], out))
        return ProgramStatus::INVALID_BINDING;
    if (b.weight_index >= env.program->weight_slot_count ||
        env.program->weight_table == nullptr)
        return ProgramStatus::INVALID_BINDING;
    if (b.workspace_slot >= env.program->workspace_range_count)
        return ProgramStatus::INVALID_PROGRAM;
    if (b.activation_kp < 64u || (b.activation_kp & 63u) != 0u ||
        b.activation_max_rows == 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const auto* wtable = static_cast<const WeightSlot*>(env.program->weight_table);
    const WeightSlot e = wtable[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Mxfp4G32)
        return ProgramStatus::INVALID_PROGRAM;
    if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr)
        return ProgramStatus::INVALID_PROGRAM;
    if (e.payload.block.weight_scale_group != 32u)
        return ProgramStatus::INVALID_PROGRAM;
    if (e.rows != out.features)
        return ProgramStatus::INVALID_BINDING;
    if (out.dtype != ValueDType::BF16 && out.dtype != ValueDType::F32)
        return ProgramStatus::INVALID_BINDING;
    const uint32_t kdim = e.cols;
    const uint32_t wkp = e.k_padded;
    if (wkp < kdim || (wkp & 63u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const uint32_t akp = b.activation_kp;
    if (akp != wkp)
        return ProgramStatus::INVALID_PROGRAM;
    const uint32_t nb = wkp >> 5;
    const uint32_t wtile_stride = nb * 256u;
    const uint32_t wscale_stride = nb;
    if (e.payload.block.codes_row_stride_bytes != wtile_stride ||
        e.payload.block.scale_row_stride_bytes != wscale_stride)
        return ProgramStatus::INVALID_PROGRAM;
    const uint32_t code_stride = b.activation_code_stride;
    const uint32_t scale_stride = b.activation_scale_stride;
    if (code_stride < akp || (code_stride & 63u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    if (scale_stride < 4u || (scale_stride & 15u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const uint64_t ws_off = env.program->workspace_ranges[b.workspace_slot].offset;
    const uint8_t* acodes = reinterpret_cast<const uint8_t*>(env.workspace_base + ws_off);
    const uint8_t* asbase = reinterpret_cast<const uint8_t*>(env.workspace_base + ws_off +
        a8_ws_scales_offset(code_stride, b.activation_max_rows));
    const uint32_t rows = value_rows(env, out);
    if (rows > b.activation_max_rows)
        return ProgramStatus::INVALID_PROGRAM;
    if (rows == 0u)
        return ProgramStatus::COMPLETE;
    const uint8_t* wcodes = static_cast<const uint8_t*>(e.payload.block.codes);
    const uint8_t* wscales = static_cast<const uint8_t*>(e.payload.block.scales);
    const uint32_t out_features = e.rows;
    const size_t total = static_cast<size_t>(rows) * out_features;
    const uint32_t stride = global_stride(env);
    for (size_t idx = global_tid(env); idx < total; idx += stride) {
        const uint32_t m = static_cast<uint32_t>(idx / out_features);
        const uint32_t o = static_cast<uint32_t>(idx % out_features);
        const uint8_t* wrow = wcodes + static_cast<size_t>(o >> 4) * wtile_stride +
            static_cast<size_t>(o & 15u) * 16u;
        const uint8_t* wsrow = wscales + static_cast<size_t>(o) * wscale_stride;
        const uint8_t* atile = acodes +
            static_cast<size_t>(m >> 4) * (static_cast<size_t>(code_stride) * 16u);
        const float* asrow = reinterpret_cast<const float*>(
            asbase + static_cast<size_t>(m) * scale_stride);
        const uint32_t m_slot = m & 15u;
        float acc = 0.f;
        for (uint32_t ib = 0; ib < nb; ++ib) {
            const float ws = ::shelf::quantization::codec::device::e8m0_decode_f32(wsrow[ib]);
            const float as = asrow[0];
            float p = 0.f;
            const uint8_t* brow = wrow + static_cast<size_t>(ib) * 256u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t packed = brow[j];
                const uint32_t k_lo = ib * 32u + j;
                const uint32_t k_hi = k_lo + 16u;
                const size_t off_lo = static_cast<size_t>(k_lo >> 6) *
                                          ::shelf::quantization::fp8::kFragBlockBytes +
                                      ::shelf::quantization::fp8::fp8_frag_offset(
                                          m_slot, k_lo & 63u);
                const size_t off_hi = static_cast<size_t>(k_hi >> 6) *
                                          ::shelf::quantization::fp8::kFragBlockBytes +
                                      ::shelf::quantization::fp8::fp8_frag_offset(
                                          m_slot, k_hi & 63u);
                p += ::shelf::quantization::codec::device::e2m1_decode_f32(packed & 0x0Fu) *
                     ::shelf::quantization::codec::device::e4m3_decode_f32(atile[off_lo]);
                p += ::shelf::quantization::codec::device::e2m1_decode_f32(packed >> 4u) *
                     ::shelf::quantization::codec::device::e4m3_decode_f32(atile[off_hi]);
            }
            acc += p * ws * as;
        }
        store_elem(out, idx, acc);
    }
    return ProgramStatus::COMPLETE;
}

__device__ __forceinline__ float act_load_f32(const void* row, uint32_t i, bool f32_in) {
    const uint8_t* base = static_cast<const uint8_t*>(row);
    if (f32_in) {
        float v;
        __builtin_memcpy(&v, base + i * sizeof(float), sizeof(float));
        return v;
    }
    bf16 h;
    __builtin_memcpy(&h, base + i * sizeof(uint16_t), sizeof(uint16_t));
    return __bfloat162float(h);
}


__device__ __forceinline__ ProgramStatus exec_activation_quantize_fp8(
    ModelDispatchEnv& env, const DispatchBinding& b) {
    ResolvedValue in{};
    if (!resolve_value(env, b.input_slots[0], in))
        return ProgramStatus::INVALID_BINDING;
    if (in.dtype != ValueDType::BF16 && in.dtype != ValueDType::F32)
        return ProgramStatus::INVALID_PROGRAM;
    if (b.workspace_slot >= env.program->workspace_range_count)
        return ProgramStatus::INVALID_PROGRAM;
    if (in.features == 0u)
        return ProgramStatus::INVALID_PROGRAM;
    if (b.activation_kp < in.features || (b.activation_kp & 31u) != 0u ||
        b.activation_max_rows == 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const uint32_t rows = value_rows(env, in);
    if (rows > b.activation_max_rows)
        return ProgramStatus::INVALID_PROGRAM;
    if (rows == 0u)
        return ProgramStatus::COMPLETE;
    const uint32_t k = in.features;
    const uint32_t kp = b.activation_kp;
    const uint32_t code_stride = b.activation_code_stride;
    const uint32_t scale_stride = b.activation_scale_stride;
    if (code_stride < kp || (code_stride & 63u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    if (scale_stride < 4u || (scale_stride & 15u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const bool f32_in = in.dtype == ValueDType::F32;
    const uint64_t ws_off = env.program->workspace_ranges[b.workspace_slot].offset;
    uint8_t* acodes = reinterpret_cast<uint8_t*>(env.workspace_base + ws_off);
    uint8_t* ascales = reinterpret_cast<uint8_t*>(env.workspace_base + ws_off +
        a8_ws_scales_offset(code_stride, b.activation_max_rows));
    const uint32_t stride = global_stride(env);
    const void* xin = in.ptr;
    const uint32_t groups = (kp + 127u) / 128u;
    const size_t row_bytes =
        static_cast<size_t>(in.row_stride) *
        ::shelf::runtime::value_dtype_bytes(in.dtype);
    for (uint32_t m = global_tid(env); m < rows; m += stride) {
        const void* xrow = static_cast<const uint8_t*>(xin) +
            static_cast<size_t>(m) * row_bytes;
        uint8_t* codes = acodes +
            static_cast<size_t>(m >> 4) * (code_stride * 16u);
        const uint32_t m_slot = m & 15u;
        float* row_scales =
            reinterpret_cast<float*>(ascales + static_cast<size_t>(m) * scale_stride);
        for (uint32_t g = 0u; g < groups; ++g) {
            const uint32_t i0 = g * 128u;
            const uint32_t k_end = i0 + 128u < k ? i0 + 128u : k;
            float peak = 0.f;
            for (uint32_t i = i0; i < k_end; ++i) {
                const float v = act_load_f32(xrow, i, f32_in);
                if (std::isfinite(v) && std::fabs(v) > peak) peak = std::fabs(v);
            }
            const float scale = peak > 0.f ? peak / 448.0f : 0.f;
            const float inv = scale > 0.f ? 1.0f / scale : 0.f;
            row_scales[g] = scale;
            const uint32_t kp_end = i0 + 128u < kp ? i0 + 128u : kp;
            for (uint32_t i = i0; i < kp_end; ++i) {
                float v = 0.f;
                if (i < k) {
                    const float x = act_load_f32(xrow, i, f32_in);
                    v = std::isfinite(x) ? x : 0.f;
                }
                codes[static_cast<size_t>(i >> 6) *
                          ::shelf::quantization::fp8::kFragBlockBytes +
                      ::shelf::quantization::fp8::fp8_frag_offset(m_slot, i & 63u)] =
                    scale > 0.f
                        ? ::shelf::quantization::codec::device::e4m3_encode_u8(v * inv)
                        : 0u;
            }
        }
    }
    return ProgramStatus::COMPLETE;
}

// MXFP4 W4A8 activation plane: E8M0 group scales folded into the E4M3 codes against
// the row's maximum group exponent, plus the row reference in scales column 0. The
// group peak is scanned twice (the reference path keeps the rule readable); the
// fold is the same two-step rounding as the optimized kernel, using the shared
// exponent rule in quantization/codec/e2m1_detail.h.
__device__ __forceinline__ ProgramStatus exec_activation_quantize_mxfp4_rowref(
    ModelDispatchEnv& env, const DispatchBinding& b) {
    namespace codec = ::shelf::quantization::codec;
    ResolvedValue in{};
    if (!resolve_value(env, b.input_slots[0], in))
        return ProgramStatus::INVALID_BINDING;
    if (in.dtype != ValueDType::BF16 && in.dtype != ValueDType::F32)
        return ProgramStatus::INVALID_PROGRAM;
    if (b.workspace_slot >= env.program->workspace_range_count)
        return ProgramStatus::INVALID_PROGRAM;
    if (in.features == 0u)
        return ProgramStatus::INVALID_PROGRAM;
    if (b.activation_kp < in.features || (b.activation_kp & 31u) != 0u ||
        b.activation_max_rows == 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const uint32_t rows = value_rows(env, in);
    if (rows > b.activation_max_rows)
        return ProgramStatus::INVALID_PROGRAM;
    if (rows == 0u)
        return ProgramStatus::COMPLETE;
    const uint32_t k = in.features;
    const uint32_t kp = b.activation_kp;
    const uint32_t code_stride = b.activation_code_stride;
    const uint32_t scale_stride = b.activation_scale_stride;
    if (code_stride < kp || (code_stride & 63u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    if (scale_stride < 4u || (scale_stride & 15u) != 0u)
        return ProgramStatus::INVALID_PROGRAM;
    const bool f32_in = in.dtype == ValueDType::F32;
    const uint64_t ws_off = env.program->workspace_ranges[b.workspace_slot].offset;
    uint8_t* acodes = reinterpret_cast<uint8_t*>(env.workspace_base + ws_off);
    uint8_t* ascales = reinterpret_cast<uint8_t*>(env.workspace_base + ws_off +
        a8_ws_scales_offset(code_stride, b.activation_max_rows));
    const uint32_t stride = global_stride(env);
    const void* xin = in.ptr;
    const uint32_t groups = (kp + 127u) / 128u;
    const size_t row_bytes =
        static_cast<size_t>(in.row_stride) *
        ::shelf::runtime::value_dtype_bytes(in.dtype);
    auto group_peak = [&](const void* xrow, uint32_t g) {
        const uint32_t i0 = g * 128u;
        const uint32_t k_end = i0 + 128u < k ? i0 + 128u : k;
        float peak = 0.f;
        for (uint32_t i = i0; i < k_end; ++i) {
            const float v = act_load_f32(xrow, i, f32_in);
            if (std::isfinite(v) && std::fabs(v) > peak) peak = std::fabs(v);
        }
        return codec::device::e8m0_exponent_for_peak(peak);
    };
    for (uint32_t m = global_tid(env); m < rows; m += stride) {
        const void* xrow = static_cast<const uint8_t*>(xin) +
            static_cast<size_t>(m) * row_bytes;
        uint8_t* codes = acodes +
            static_cast<size_t>(m >> 4) * (code_stride * 16u);
        const uint32_t m_slot = m & 15u;
        float* row_scales =
            reinterpret_cast<float*>(ascales + static_cast<size_t>(m) * scale_stride);
        int32_t ref = -127;
        for (uint32_t g = 0u; g < groups; ++g) {
            const int32_t e = group_peak(xrow, g);
            if (e > ref) ref = e;
        }
        row_scales[0] = codec::device::pow2_f32(ref);
        for (uint32_t g = 1u; g < groups; ++g) row_scales[g] = 0.f;
        for (uint32_t g = 0u; g < groups; ++g) {
            const uint32_t i0 = g * 128u;
            const int32_t e = group_peak(xrow, g);
            const int32_t d = ref - e;
            const float inv = codec::device::pow2_f32(-e);
            const float fold = d > 120 ? 0.f : codec::device::pow2_f32(-d);
            const uint32_t kp_end = i0 + 128u < kp ? i0 + 128u : kp;
            for (uint32_t i = i0; i < kp_end; ++i) {
                float v = 0.f;
                if (i < k) {
                    const float x = act_load_f32(xrow, i, f32_in);
                    v = std::isfinite(x) ? x : 0.f;
                }
                const uint8_t c = codec::device::e4m3_encode_u8(v * inv);
                const float folded = codec::device::e4m3_decode_f32(c) * fold;
                codes[static_cast<size_t>(i >> 6) *
                          ::shelf::quantization::fp8::kFragBlockBytes +
                      ::shelf::quantization::fp8::fp8_frag_offset(m_slot, i & 63u)] =
                    codec::device::e4m3_encode_u8(folded);
            }
        }
    }
    return ProgramStatus::COMPLETE;
}

}  // namespace shelf::kernel::detail
