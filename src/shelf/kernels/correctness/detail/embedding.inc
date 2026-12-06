#pragma once

namespace shelf::kernel::detail {

__device__ __forceinline__ ProgramStatus exec_embedding(
    ModelDispatchEnv& env, const DispatchBinding& b) {
    if (env.context == nullptr)
        return ProgramStatus::INVALID_BINDING;
    ResolvedValue out{};
    if (!resolve_value(env, b.output_slots[0], out))
        return ProgramStatus::INVALID_BINDING;
    if (b.weight_index >= env.program->weight_slot_count || env.program->weight_table == nullptr)
        return ProgramStatus::INVALID_BINDING;
    const auto* wtable = static_cast<const WeightSlot*>(env.program->weight_table);
    const WeightSlot we = wtable[b.weight_index];
    const uint32_t hidden = out.features;
    const uint32_t rows = value_rows(env, out);
    if (we.format == ::shelf::quantization::WeightFormat::Bf16) {
        if (we.payload.bf16.data == nullptr)
            return ProgramStatus::INVALID_BINDING;
        const bf16* table = static_cast<const bf16*>(we.payload.bf16.data);
        for (size_t idx = global_tid(env); idx < static_cast<size_t>(rows) * hidden;
             idx += global_stride(env)) {
            const uint32_t m = static_cast<uint32_t>(idx / hidden);
            const uint32_t h = static_cast<uint32_t>(idx % hidden);
            const uint32_t tok =
                env.context->token_ids ? static_cast<uint32_t>(env.context->token_ids[m]) : 0u;
            static_cast<bf16*>(out.ptr)[static_cast<size_t>(m) * out.row_stride + h] =
                table[static_cast<size_t>(tok) * hidden + h];
        }
        return ProgramStatus::COMPLETE;
    }
    if (we.format == ::shelf::quantization::WeightFormat::Int8W32) {
        if (we.payload.block.codes == nullptr || we.payload.block.scales == nullptr ||
            (hidden & 31u) != 0u || we.cols != hidden || we.rows == 0u)
            return ProgramStatus::INVALID_BINDING;
        const int8_t* codes = static_cast<const int8_t*>(we.payload.block.codes);
        const fp16_t* scales = static_cast<const fp16_t*>(we.payload.block.scales);
        const uint32_t blocks = hidden >> 5;
        const uint32_t first = we.vocab_offset;
        const uint32_t last = first + we.rows;
        for (size_t idx = global_tid(env); idx < static_cast<size_t>(rows) * hidden;
             idx += global_stride(env)) {
            const uint32_t m = static_cast<uint32_t>(idx / hidden);
            const uint32_t h = static_cast<uint32_t>(idx % hidden);
            const int32_t raw_tok =
                env.context->token_ids ? env.context->token_ids[m] : 0;
            bf16& dst = static_cast<bf16*>(out.ptr)[static_cast<size_t>(m) * out.row_stride + h];
            if (raw_tok < 0 || static_cast<uint32_t>(raw_tok) < first ||
                static_cast<uint32_t>(raw_tok) >= last) {
                if (we.vocab_sharded) {
                    dst = __float2bfloat16(0.f);
                    continue;
                }
                return ProgramStatus::INVALID_BINDING;
            }
            const size_t local_tok = static_cast<size_t>(static_cast<uint32_t>(raw_tok) - first);
            const float scale = static_cast<float>(scales[local_tok * blocks + (h >> 5)].value);
            const int8_t q = codes[local_tok * hidden + h];
            dst = __float2bfloat16(static_cast<float>(q) * scale);
        }
        return ProgramStatus::COMPLETE;
    }
    return ProgramStatus::INVALID_PROGRAM;
}

}  // namespace shelf::kernel::detail
