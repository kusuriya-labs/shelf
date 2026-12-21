#include <shelf/models/qwen4/model/megakernel_dispatch.h>
#include <shelf/models/qwen4/model/direct_forward.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/models/qwen4/kernels/qwen4_flashnext/megakernel.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace shelf::qwen4 {
using namespace execution;
namespace {

using namespace runtime;
using namespace kernel;
using runtime::RmsNormWeightMode;

bool env_default_on(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

bool is_dense_linear_kernel(KernelId k) noexcept {
    return k == KernelId::LINEAR_BF16 || k == KernelId::LINEAR_EXL3_INT8;
}

bool is_hc_linear_kernel(KernelId k) noexcept {
    return k == KernelId::LINEAR_BF16 || k == KernelId::LINEAR_EXL3_INT8 ||
           k == KernelId::LINEAR_INT8_W32;
}

bool is_grouped_linear_kernel(KernelId k) noexcept {
    return k == KernelId::LINEAR_BF16_GROUPED || k == KernelId::LINEAR_EXL3_INT8_GROUPED;
}

bool weight_encoding_supported(const WeightSlot& w, uint32_t expected_rows,
                               uint32_t expected_cols) noexcept {
    if (w.format == quantization::WeightFormat::Bf16) {
        return w.payload.bf16.data != nullptr && w.payload_dtype == ValueDType::BF16;
    }
    if (w.format == quantization::WeightFormat::Exl3Mul24) {
        if ((expected_rows & 127u) != 0u || (expected_cols & 127u) != 0u) return false;
        if (w.payload.exl3.codes == nullptr || w.payload.exl3.suh == nullptr ||
            w.payload.exl3.svh == nullptr) {
            return false;
        }
        if (w.payload.exl3.ka == 0u) {
            return !w.payload.exl3.half_rate && w.payload.exl3.rate_blocks != nullptr;
        }
        const uint32_t rate_x2 =
            2u * w.payload.exl3.ka + static_cast<uint32_t>(w.payload.exl3.half_rate);
        return rate_x2 >= 2u && rate_x2 <= 16u;
    }
    return false;
}

bool weight_supported_dense(const WeightSlot& w, uint32_t expected_rows,
                            uint32_t expected_cols) noexcept {
    if (w.rows != expected_rows || w.cols != expected_cols) return false;
    if (w.output_col_offset != 0u || w.output_col_total != 0u) return false;
    return weight_encoding_supported(w, expected_rows, expected_cols);
}

bool weight_supported_hc(const WeightSlot& w, uint32_t expected_rows,
                         uint32_t expected_cols) noexcept {
    if (w.rows != expected_rows || w.cols != expected_cols) return false;
    if (w.output_col_offset != 0u || w.output_col_total != 0u) return false;
    if (w.format == quantization::WeightFormat::Int8W32) {
        const uint32_t expected_scale_stride = (expected_cols >> 5u) * 2u;
        return !w.payload.block.preshuffled && w.payload.block.codes != nullptr &&
               w.payload.block.scales != nullptr &&
               w.k_padded == expected_cols && (expected_cols & 31u) == 0u &&
               (w.payload.block.weight_scale_group == 0u ||
                w.payload.block.weight_scale_group == 32u) &&
               (w.payload.block.codes_row_stride_bytes == 0u ||
                w.payload.block.codes_row_stride_bytes == expected_cols) &&
               (w.payload.block.scale_row_stride_bytes == 0u ||
                w.payload.block.scale_row_stride_bytes == expected_scale_stride);
    }
    return weight_encoding_supported(w, expected_rows, expected_cols);
}

bool weight_supported_bf16_only(const WeightSlot& w, uint32_t expected_rows,
                                uint32_t expected_cols) noexcept {
    return w.format == quantization::WeightFormat::Bf16 &&
           w.payload_dtype == ValueDType::BF16 && w.payload.bf16.data != nullptr &&
           w.rows == expected_rows && w.cols == expected_cols &&
           w.output_col_offset == 0u && w.output_col_total == 0u;
}

bool device_buffer_has_bytes(const void* ptr, uint64_t required_bytes) noexcept {
    if (ptr == nullptr || required_bytes == 0u) return false;
    hipDeviceptr_t base = nullptr;
    size_t alloc_size = 0u;
    if (hipMemGetAddressRange(&base, &alloc_size, const_cast<void*>(ptr)) != hipSuccess ||
        base == nullptr || alloc_size == 0u) {
        (void)hipGetLastError();
        return false;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    if (p < b) return false;
    const uint64_t offset = static_cast<uint64_t>(p - b);
    return offset <= alloc_size && (alloc_size - offset) >= required_bytes;
}

bool weight_supported_embed(const WeightSlot& w, uint32_t expected_cols) noexcept {
    if (w.rows == 0u || w.cols != expected_cols || w.experts != 1u ||
        w.vocab_sharded || w.vocab_offset != 0u ||
        w.output_col_offset != 0u || w.output_col_total != 0u) {
        return false;
    }
    if (w.format == quantization::WeightFormat::Bf16) {
        const uint64_t required_bytes =
            static_cast<uint64_t>(w.rows) * expected_cols * sizeof(uint16_t);
        return w.payload_dtype == ValueDType::BF16 && w.payload.bf16.data != nullptr &&
               (w.payload.bf16.bytes == 0u || w.payload.bf16.bytes >= required_bytes) &&
               device_buffer_has_bytes(w.payload.bf16.data, required_bytes);
    }
    if (w.format == quantization::WeightFormat::Int8W32) {
        const uint64_t expected_scale_stride = static_cast<uint64_t>(expected_cols >> 5u) * 2u;
        if (w.payload.block.preshuffled || w.payload.block.codes == nullptr ||
            w.payload.block.scales == nullptr || w.k_padded != expected_cols ||
            (w.payload.block.weight_scale_group != 0u &&
             w.payload.block.weight_scale_group != 32u) ||
            (w.payload.block.codes_row_stride_bytes != 0u &&
             w.payload.block.codes_row_stride_bytes != expected_cols) ||
            (w.payload.block.scale_row_stride_bytes != 0u &&
             w.payload.block.scale_row_stride_bytes != expected_scale_stride)) {
            return false;
        }
        const uint64_t codes_bytes = static_cast<uint64_t>(w.rows) * expected_cols;
        const uint64_t scales_bytes = static_cast<uint64_t>(w.rows) * expected_scale_stride;
        return device_buffer_has_bytes(w.payload.block.codes, codes_bytes) &&
               device_buffer_has_bytes(w.payload.block.scales, scales_bytes);
    }
    return false;
}

bool weight_supported_grouped_flashnext(const WeightSlot& w, uint32_t expected_experts,
                                        uint32_t expected_rows, uint32_t expected_cols,
                                        uint32_t tp_size, uint32_t tp_rank,
                                        bool is_down) noexcept {
    if (w.experts != expected_experts || w.rows != expected_rows || w.cols != expected_cols) {
        return false;
    }
    if (!weight_encoding_supported(w, expected_rows, expected_cols)) return false;
    if (w.format == quantization::WeightFormat::Exl3Mul24) {
        const uint32_t packed = w.payload.exl3.exl3_mod4_packed;
        if (tp_size == 2u || tp_size == 4u) {
            if (packed == 0u) return false;
            const uint32_t axis = quantization::exl3::exl3_mod4_axis(packed);
            const uint32_t rank = quantization::exl3::exl3_mod4_rank(packed);
            const uint32_t ranks = quantization::exl3::exl3_mod4_ranks(packed);
            const uint32_t base = quantization::exl3::exl3_mod4_base_blocks(packed);
            const uint32_t rem = quantization::exl3::exl3_mod4_rem_blocks(packed);
            const uint32_t expected_base = (tp_size == 2u) ? 2u : 1u;
            if (ranks != tp_size || rank != tp_rank || base != expected_base || rem != 1u) {
                return false;
            }
            if (is_down && axis != quantization::exl3::kExl3Mod4AxisRowK) return false;
            if (!is_down && axis != quantization::exl3::kExl3Mod4AxisColN) return false;
        } else if (packed != 0u) {
            return false;
        }
    }
    return true;
}

bool param_bf16_ok(const HostExecutionContext& ctx, uint32_t idx,
                   uint32_t expected_elems) noexcept {
    if (idx >= ctx.host_parameter_count || !ctx.host_parameters) return false;
    const auto& p = ctx.host_parameters[idx];
    return p.dtype == ValueDType::BF16 && p.elements == expected_elems && p.device_ptr != nullptr;
}

bool state_matches(const Program& p, uint32_t descriptor_slot, PrimitiveStateKind kind,
                   uint32_t index) noexcept {
    return std::any_of(p.states.begin(), p.states.end(), [&](const auto& s) {
        return s.slot + 1u == descriptor_slot && s.kind == kind && s.state_index == index;
    });
}

bool default_op_flags_scalars(const DispatchBinding& d, uint32_t expected_flags = 0u) noexcept {
    return d.flags == expected_flags && d.scalar_a == 1.0f && d.scalar_b == 0.0f;
}

bool expected_tail_io_counts(const DispatchBinding& op, uint32_t& exp_in,
                             uint32_t& exp_out) noexcept {
    switch (op.kernel_id) {
        case KernelId::OUTPUT_GATHER:
        case KernelId::RMS_NORM:
        case KernelId::SAMPLING:
        case KernelId::SILU:
        case KernelId::SIGMOID:
        case KernelId::SCALE:
        case KernelId::MEAN_STREAMS:
        case KernelId::LINEAR_BF16:
        case KernelId::LINEAR_EXL3_INT8:
        case KernelId::LINEAR_INT8_W32:
            exp_in = 1u;
            exp_out = 1u;
            return true;
        case KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED:
        case KernelId::ACTIVATION_QUANTIZE_FP8_PERTOKEN:
        case KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF:
            exp_in = 1u;
            exp_out = 0u;
            return true;
        case KernelId::LINEAR_FP8_FINEGRAINED:
        case KernelId::LINEAR_FP8_PTPC:
        case KernelId::LINEAR_MXFP4_W4A8:
            exp_in = 0u;
            exp_out = 1u;
            return true;
        case KernelId::RESIDUAL_ADD:
        case KernelId::MUL:
        case KernelId::SWIGLU:
        case KernelId::CONCAT:
            exp_in = 2u;
            exp_out = 1u;
            return true;
        case KernelId::SPLIT:
            exp_in = 1u;
            exp_out = 2u;
            return true;
        default:
            return false;
    }
}

bool is_view_of(const Program& p, uint32_t view_slot, uint32_t base_slot,
                uint32_t expected_feature_offset, uint32_t expected_features) noexcept {
    const ValueBinding* view_vb = p.find_value(ValueId{view_slot});
    const ValueBinding* base_vb = p.find_value(ValueId{base_slot});
    if (view_vb == nullptr || base_vb == nullptr) return false;
    if (view_vb->storage != ValueStorage::WORKSPACE_VIEW ||
        base_vb->storage != ValueStorage::WORKSPACE) {
        return false;
    }
    if (view_vb->slot != base_vb->slot || view_vb->dtype != base_vb->dtype ||
        view_vb->row_domain != base_vb->row_domain) {
        return false;
    }
    if (view_vb->dtype != ValueDType::BF16 ||
        view_vb->row_domain != ValueRowDomain::TOKEN_ROWS) {
        return false;
    }
    if (view_vb->feature_count != expected_features) return false;
    const uint64_t byte_offset =
        static_cast<uint64_t>(expected_feature_offset) * value_dtype_bytes(base_vb->dtype);
    return view_vb->offset == base_vb->offset + byte_offset;
}

}

struct ParsedQwen4FlashNextProgram {
    std::array<Qwen4FlashNextLayerDesc, kQwen4FlashNextLayers> layers{};
    uint32_t layer_count = 0;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    uint32_t rope_table_index = 0;
    bool has_rope_meta = false;

    uint32_t w_embed = kNoWeight;
    uint32_t w_mixer_down = kNoWeight;
    uint32_t w_mixer_up = kNoWeight;
    uint32_t p_mixer_norm = kNoParameter;

    bool has_ple = false;
    uint32_t ple_input_slot = 0;
    uint32_t qsa_compress_ratio = kQwen4FlashNextIdxCompress;
    uint32_t qsa_max_blocks = 0;
    uint32_t qsa_top_k = kQwen4FlashNextIdxTopK;
    uint32_t mask_bytes = 0;
    float qsa_scale = 0.0f;

    uint32_t final_hidden_slot = 0;
    uint32_t wide_hidden_slot = 0;
    bool emit_wide_hidden = false;
    std::array<uint32_t, kQwen4FlashNextMaxTaps> tap_slots{};
    std::array<uint32_t, kQwen4FlashNextMaxTaps> tap_ext_slots{};
    uint32_t tap_count = 0;
    uint32_t moe_inter = kQwen4FlashNextMoeInter;
    size_t tail_begin = 0;
    bool direct_mode = false;
};

struct Qwen4FlashNextMegakernelCache {
    struct Entry {
        int device_id = -1;
        const Program* program = nullptr;
        const DispatchBinding* dispatches_data = nullptr;
        uint64_t dispatch_count = 0;
        uint64_t fingerprint = 0;
        ParsedQwen4FlashNextProgram parsed{};
        Qwen4FlashNextLayerDesc* dev_layers = nullptr;
        Qwen4FlashNextCtrl* dev_ctrl = nullptr;
        uint8_t* dev_scratch = nullptr;
        Qwen4FlashNextVerifyCtrl* dev_verify_ctrl = nullptr;
        uint8_t* dev_verify_scratch = nullptr;
        uint8_t* dev_block_mask = nullptr;
        float* dev_qsa_scores = nullptr;

        Status release_allocs() noexcept {
            Status first_err = Status::make_ok();
            auto free_one = [&](auto*& p, const char* what) {
                if (p != nullptr) {
                    const hipError_t err = hipFree(p);
                    p = nullptr;
                    if (err != hipSuccess && first_err.ok()) {
                        first_err = Status::hip_error(what, hipGetErrorString(err),
                                                      __FILE__, __LINE__);
                    }
                }
            };
            free_one(dev_layers, "flashnext free dev_layers");
            free_one(dev_ctrl, "flashnext free dev_ctrl");
            free_one(dev_scratch, "flashnext free dev_scratch");
            free_one(dev_verify_ctrl, "flashnext free dev_verify_ctrl");
            free_one(dev_verify_scratch, "flashnext free dev_verify_scratch");
            free_one(dev_block_mask, "flashnext free dev_block_mask");
            free_one(dev_qsa_scores, "flashnext free dev_qsa_scores");
            return first_err;
        }

        ~Entry() {
            (void)release_allocs();
        }
    };

    std::mutex mu;
    std::vector<std::unique_ptr<Entry>> entries;
    Entry* last_entry = nullptr;
};

namespace {

bool parse_hc_mix_flashnext(const DispatchBinding* ops, size_t pos, size_t total,
                            const HostExecutionContext& ctx, uint32_t expected_in_slot,
                            bool with_inject, uint32_t& w_down, uint32_t& w_up,
                            uint32_t& w_inject, uint32_t& p_norm,
                            uint32_t& mixed_slot, uint32_t& inj_slot,
                            float& eps_out, size_t& next_pos) noexcept {
    const size_t need = with_inject ? 7u : 5u;
    if (pos + need > total) return false;
    const auto& d0 = ops[pos + 0u];
    const auto& d1 = ops[pos + 1u];
    const auto& d2 = with_inject ? ops[pos + 2u] : DispatchBinding{};
    const auto& d3 = ops[pos + (with_inject ? 3u : 2u)];
    const auto& d4 = ops[pos + (with_inject ? 4u : 3u)];
    const auto& d5 = ops[pos + (with_inject ? 5u : 4u)];

    if (d0.kernel_id != KernelId::RMS_NORM || d0.input_count != 1u || d0.output_count != 1u ||
        d0.input_slots[0] != expected_in_slot ||
        d0.flags != static_cast<uint32_t>(RmsNormWeightMode::ONE_PLUS) ||
        d0.group_size != kQwen4FlashNextHidden ||
        !std::isfinite(d0.scalar_a) || d0.scalar_a <= 0.0f || d0.scalar_b != 0.0f ||
        !param_bf16_ok(ctx, d0.parameter_index0, kQwen4FlashNextWidth)) {
        return false;
    }
    eps_out = d0.scalar_a;
    p_norm = d0.parameter_index0;
    const uint32_t normed_slot = d0.output_slots[0];

    if (!is_hc_linear_kernel(d1.kernel_id) || d1.input_count != 1u || d1.output_count != 1u ||
        !default_op_flags_scalars(d1) ||
        d1.input_slots[0] != normed_slot || d1.weight_index >= ctx.weight_count ||
        !weight_supported_hc(ctx.weights[d1.weight_index],
                             kQwen4FlashNextLowrank, kQwen4FlashNextWidth)) {
        return false;
    }
    w_down = d1.weight_index;

    uint32_t raw_inj_slot = 0u;
    if (with_inject) {
        if (!is_dense_linear_kernel(d2.kernel_id) || d2.input_count != 1u ||
            d2.output_count != 1u || !default_op_flags_scalars(d2) ||
            d2.input_slots[0] != normed_slot || d2.weight_index >= ctx.weight_count ||
            !weight_supported_bf16_only(ctx.weights[d2.weight_index],
                                        kQwen4FlashNextHc, kQwen4FlashNextWidth)) {
            return false;
        }
        w_inject = d2.weight_index;
        raw_inj_slot = d2.output_slots[0];
    }

    if (d3.kernel_id != KernelId::SILU || d3.input_count != 1u || d3.output_count != 1u ||
        d3.input_slots[0] != d1.output_slots[0] ||
        d3.scalar_a != 0.25f || d3.scalar_b != 0.0f || d3.flags != 0u) {
        return false;
    }

    if (!is_hc_linear_kernel(d4.kernel_id) || d4.input_count != 1u || d4.output_count != 1u ||
        !default_op_flags_scalars(d4) ||
        d4.input_slots[0] != d3.output_slots[0] || d4.weight_index >= ctx.weight_count ||
        !weight_supported_hc(ctx.weights[d4.weight_index],
                             kQwen4FlashNextWidth, kQwen4FlashNextLowrank)) {
        return false;
    }
    w_up = d4.weight_index;

    if (d5.kernel_id != KernelId::HYPER_MIX || d5.input_count != 2u || d5.output_count != 1u ||
        d5.input_slots[0] != d4.output_slots[0] || d5.input_slots[1] != normed_slot ||
        !default_op_flags_scalars(d5, kQwen4FlashNextHidden) ||
        d5.group_size != kQwen4FlashNextHc || d5.compute_spec != 1u) {
        return false;
    }
    mixed_slot = d5.output_slots[0];

    if (with_inject) {
        const auto& d6 = ops[pos + 6u];
        if (d6.kernel_id != KernelId::HYPER_INJECT || d6.input_count != 1u ||
            d6.output_count != 1u || d6.input_slots[0] != raw_inj_slot ||
            d6.group_size != kQwen4FlashNextHc ||
            d6.flags != 0u || d6.scalar_a != 2.0f || d6.scalar_b != 0.0f) {
            return false;
        }
        inj_slot = d6.output_slots[0];
    }
    next_pos = pos + need;
    return true;
}

bool parse_qwen4_flashnext_program(const Program& program, const HostExecutionContext& ctx,
                                   ParsedQwen4FlashNextProgram& out,
                                   const char*& fail_reason, size_t& fail_offset) {
    const auto& ops = program.dispatches;
    const size_t total = ops.size();
    const auto fail = [&](const char* r, size_t off) {
        fail_reason = r;
        fail_offset = off;
        return false;
    };

    if (ctx.tp_size != 1u && ctx.tp_size != 2u && ctx.tp_size != 4u) {
        return fail("unsupported tp_size for flashnext megakernel", total);
    }
    if ((program.external_input_count != 1u && program.external_input_count != 2u) ||
        program.external_output_count < 4u ||
        program.external_output_count > 4u + kQwen4FlashNextMaxTaps + 1u) {
        return fail("external io count mismatch", total);
    }
    if (program.weight_slot_count > ctx.weight_count ||
        program.parameter_slot_count > ctx.host_parameter_count) {
        return fail("slot count exceeds context", total);
    }
    if (!validate_program_plan_scratch(program, ctx).ok()) {
        return fail("invalid plan_scratch_slot/workspace", total);
    }
    if (total < 40u) return fail("program too small", total);

    if (ops[0].kernel_id != KernelId::EMBEDDING_LOOKUP || ops[0].input_count != 1u ||
        ops[0].output_count != 1u || !default_op_flags_scalars(ops[0]) ||
        ops[0].weight_index >= ctx.weight_count ||
        !weight_supported_embed(ctx.weights[ops[0].weight_index], kQwen4FlashNextHidden)) {
        return fail("bad embed op", 0);
    }
    {
        const ValueBinding* tok_vb = program.find_value(ValueId{ops[0].input_slots[0]});
        if (tok_vb == nullptr || tok_vb->storage != ValueStorage::EXTERNAL_INPUT ||
            tok_vb->slot != 0u || tok_vb->dtype != ValueDType::I32 ||
            tok_vb->row_domain != ValueRowDomain::TOKEN_ROWS) {
            return fail("bad embed input binding", 0);
        }
    }
    if (ops[1].kernel_id != KernelId::REPEAT_STREAMS || ops[1].input_count != 1u ||
        ops[1].output_count != 1u || ops[1].input_slots[0] != ops[0].output_slots[0] ||
        ops[1].group_size != kQwen4FlashNextHc ||
        !default_op_flags_scalars(ops[1], kQwen4FlashNextHidden)) {
        return fail("bad repeat_streams op", 1);
    }

    out.w_embed = ops[0].weight_index;
    uint32_t hyper_slot = ops[1].output_slots[0];
    size_t pos = 2u;
    uint32_t next_gdn = 0u;
    uint32_t next_qsa = 0u;
    uint32_t next_ple = 0u;
    out.has_ple = (program.external_input_count == 2u);
    const uint32_t tp_size = ctx.tp_size;
    const uint32_t gdn_key_feat = kQwen4FlashNextGdnKeyFeat / tp_size;
    const uint32_t gdn_val_feat = kQwen4FlashNextGdnValFeat / tp_size;
    const uint32_t gdn_val_heads = kQwen4FlashNextGdnValHeads / tp_size;
    const uint32_t gdn_qkv_feat = 2u * gdn_key_feat + gdn_val_feat;
    const uint32_t qsa_q_feat = (2u * kQwen4FlashNextQFeat) / tp_size;
    const uint32_t qsa_kv_feat = (tp_size == 1u) ? 512u : 256u;
    const uint32_t qsa_o_cols = kQwen4FlashNextQFeat / tp_size;

    uint32_t moe_inter = 0u;
    const auto resolve_moe_shape = [&](const DispatchBinding& router, uint32_t gate_weight_idx) {
        if (router.scratch_top_k != kQwen4FlashNextTopK ||
            router.scratch_experts != kQwen4FlashNextExperts) {
            return false;
        }
        if (gate_weight_idx >= ctx.weight_count) return false;
        const auto& gw = ctx.weights[gate_weight_idx];
        const uint32_t expected_inter =
            tp_size > 1u
                ? (gw.format == quantization::WeightFormat::Exl3Mul24
                       ? quantization::exl3::exl3_mod4_max_local_width(
                             kQwen4FlashNextMoeInter, tp_size)
                       : (kQwen4FlashNextMoeInter / tp_size))
                : kQwen4FlashNextMoeInter;
        if (moe_inter != 0u && moe_inter != expected_inter) return false;
        moe_inter = expected_inter;
        out.moe_inter = moe_inter;
        return true;
    };

    for (uint32_t li = 0u; li < kQwen4FlashNextLayers; ++li) {
        if (pos + 25u > total) return fail("truncated layer", pos);
        Qwen4FlashNextLayerDesc& ld = out.layers[li];

        bool layer_has_ple = false;
        float ple_eps_seen = 0.0f;
        if (is_dense_linear_kernel(ops[pos].kernel_id)) {
            if (!out.has_ple || pos + 12u > total) return fail("unexpected or truncated ple", pos);
            const auto& p0 = ops[pos + 0u];
            const auto& p1 = ops[pos + 1u];
            const auto& p2 = ops[pos + 2u];
            const auto& p3 = ops[pos + 3u];
            const auto& p4 = ops[pos + 4u];
            const auto& p5 = ops[pos + 5u];
            const auto& p6 = ops[pos + 6u];
            const auto& p7 = ops[pos + 7u];
            const auto& p8 = ops[pos + 8u];
            const auto& p9 = ops[pos + 9u];
            const auto& p10 = ops[pos + 10u];
            const auto& p11 = ops[pos + 11u];

            if (p0.input_count != 1u || p0.output_count != 1u || !default_op_flags_scalars(p0) ||
                p0.weight_index >= ctx.weight_count ||
                !weight_supported_dense(ctx.weights[p0.weight_index],
                                        kQwen4FlashNextWidth, kQwen4FlashNextHidden)) {
                return fail("bad ple key_proj", pos);
            }
            {
                const ValueBinding* ple_vb = program.find_value(ValueId{p0.input_slots[0]});
                if (ple_vb == nullptr || ple_vb->storage != ValueStorage::EXTERNAL_INPUT ||
                    ple_vb->slot != 1u || ple_vb->dtype != ValueDType::BF16 ||
                    ple_vb->feature_count != kQwen4FlashNextHidden ||
                    ple_vb->row_domain != ValueRowDomain::TOKEN_ROWS) {
                    return fail("bad ple input binding", pos);
                }
            }
            if (p1.kernel_id != KernelId::RMS_NORM || p1.input_count != 1u ||
                p1.output_count != 1u || p1.input_slots[0] != p0.output_slots[0] ||
                p1.flags != static_cast<uint32_t>(RmsNormWeightMode::ONE_PLUS) ||
                p1.group_size != kQwen4FlashNextHidden || !std::isfinite(p1.scalar_a) ||
                p1.scalar_a <= 0.0f || p1.scalar_b != 0.0f ||
                !param_bf16_ok(ctx, p1.parameter_index0, kQwen4FlashNextWidth)) {
                return fail("bad ple key norm", pos + 1);
            }
            if (p2.kernel_id != KernelId::RMS_NORM || p2.input_count != 1u ||
                p2.output_count != 1u || p2.input_slots[0] != hyper_slot ||
                p2.flags != static_cast<uint32_t>(RmsNormWeightMode::ONE_PLUS) ||
                p2.group_size != kQwen4FlashNextHidden || p2.scalar_a != p1.scalar_a ||
                p2.scalar_b != 0.0f ||
                !param_bf16_ok(ctx, p2.parameter_index0, kQwen4FlashNextWidth)) {
                return fail("bad ple query norm", pos + 2);
            }
            const float expected_ple_scale =
                1.0f / std::sqrt(static_cast<float>(kQwen4FlashNextHidden));
            if (p3.kernel_id != KernelId::PLE_STREAM_DOT || p3.input_count != 2u ||
                p3.output_count != 1u || p3.input_slots[0] != p1.output_slots[0] ||
                p3.input_slots[1] != p2.output_slots[0] || p3.group_size != kQwen4FlashNextHc ||
                !default_op_flags_scalars(p3, kQwen4FlashNextHidden) ||
                p4.kernel_id != KernelId::SCALE || p4.input_count != 1u ||
                p4.output_count != 1u || p4.input_slots[0] != p3.output_slots[0] ||
                !std::isfinite(p4.scalar_a) ||
                std::fabs(p4.scalar_a - expected_ple_scale) > 1e-6f ||
                p4.scalar_b != 0.0f || p4.flags != 0u ||
                p5.kernel_id != KernelId::PLE_GATE || p5.input_count != 1u ||
                p5.output_count != 1u || p5.input_slots[0] != p4.output_slots[0] ||
                !default_op_flags_scalars(p5)) {
                return fail("bad ple gate path", pos + 3);
            }
            if (!is_dense_linear_kernel(p6.kernel_id) || p6.input_count != 1u ||
                p6.output_count != 1u || !default_op_flags_scalars(p6) ||
                p6.input_slots[0] != p0.input_slots[0] ||
                p6.weight_index >= ctx.weight_count ||
                !weight_supported_dense(ctx.weights[p6.weight_index],
                                        kQwen4FlashNextHidden, kQwen4FlashNextHidden)) {
                return fail("bad ple value_proj", pos + 6);
            }
            if (p7.kernel_id != KernelId::PLE_BROADCAST_MUL || p7.input_count != 2u ||
                p7.output_count != 1u || p7.input_slots[0] != p5.output_slots[0] ||
                p7.input_slots[1] != p6.output_slots[0] || p7.group_size != kQwen4FlashNextHc ||
                !default_op_flags_scalars(p7, kQwen4FlashNextHidden)) {
                return fail("bad ple bcast", pos + 7);
            }
            if (p8.kernel_id != KernelId::RMS_NORM || p8.input_count != 1u ||
                p8.output_count != 1u || p8.input_slots[0] != p7.output_slots[0] ||
                p8.flags != static_cast<uint32_t>(RmsNormWeightMode::ONE_PLUS) ||
                p8.group_size != kQwen4FlashNextHidden || p8.scalar_a != p1.scalar_a ||
                p8.scalar_b != 0.0f ||
                !param_bf16_ok(ctx, p8.parameter_index0, kQwen4FlashNextWidth)) {
                return fail("bad ple conv norm", pos + 8);
            }
            if (p9.kernel_id != KernelId::PLE_CONV || p9.input_count != 1u ||
                p9.output_count != 1u || p9.input_slots[0] != p8.output_slots[0] ||
                !default_op_flags_scalars(p9, kQwen4FlashNextWidth) ||
                !param_bf16_ok(ctx, p9.parameter_index0, kQwen4FlashNextWidth * 4u) ||
                !state_matches(program, p9.descriptor_slot, PrimitiveStateKind::PLE_CONV_STATE,
                               next_ple)) {
                return fail("bad ple conv", pos + 9);
            }
            if (p10.kernel_id != KernelId::RESIDUAL_ADD || p10.input_count != 2u ||
                p10.output_count != 1u || p10.input_slots[0] != p7.output_slots[0] ||
                p10.input_slots[1] != p9.output_slots[0] || !default_op_flags_scalars(p10) ||
                p11.kernel_id != KernelId::RESIDUAL_ADD || p11.input_count != 2u ||
                p11.output_count != 1u || p11.input_slots[0] != hyper_slot ||
                p11.input_slots[1] != p10.output_slots[0] || !default_op_flags_scalars(p11)) {
                return fail("bad ple residual", pos + 10);
            }

            layer_has_ple = true;
            ple_eps_seen = p1.scalar_a;
            ld.has_ple = 1u;
            ld.ple_state_index = next_ple++;
            ld.w_ple_key = p0.weight_index;
            ld.w_ple_val = p6.weight_index;
            ld.p_ple_norm_key = p1.parameter_index0;
            ld.p_ple_norm_query = p2.parameter_index0;
            ld.p_ple_norm_conv = p8.parameter_index0;
            ld.p_ple_conv = p9.parameter_index0;
            out.ple_input_slot = p0.input_slots[0];
            hyper_slot = p11.output_slots[0];
            pos += 12u;
        }

        uint32_t attn_mixed = 0u, attn_inj = 0u;
        float eps_seen = 0.0f;
        if (!parse_hc_mix_flashnext(ops.data(), pos, total, ctx, hyper_slot, true,
                                    ld.w_attn_hc_down, ld.w_attn_hc_up, ld.w_attn_hc_inject,
                                    ld.p_attn_hc_norm, attn_mixed, attn_inj, eps_seen, pos)) {
            return fail("bad attn hc mix", pos);
        }
        if (li == 0u) out.eps = eps_seen;
        else if (eps_seen != out.eps) return fail("eps mismatch", pos);
        if (layer_has_ple && ple_eps_seen != out.eps) return fail("ple eps mismatch", pos);

        if (pos + 14u > total) return fail("truncated attn sublayer", pos);
        if (!is_dense_linear_kernel(ops[pos].kernel_id) ||
            ops[pos].input_count != 1u || ops[pos].output_count != 1u ||
            ops[pos].input_slots[0] != attn_mixed || ops[pos].weight_index >= ctx.weight_count) {
            return fail("bad attn first linear", pos);
        }

        const uint32_t first_rows = ctx.weights[ops[pos].weight_index].rows;
        uint32_t sublayer_out_slot = 0u;

        if (first_rows == gdn_qkv_feat) {

            if (pos + 14u > total) return fail("truncated gdn", pos);
            const auto& g0 = ops[pos + 0u];
            const auto& g1 = ops[pos + 1u];
            const auto& g2 = ops[pos + 2u];
            const auto& g3 = ops[pos + 3u];
            const auto& g4 = ops[pos + 4u];
            const auto& g5 = ops[pos + 5u];
            const auto& g6 = ops[pos + 6u];
            const auto& g7 = ops[pos + 7u];
            const auto& g8 = ops[pos + 8u];
            const auto& g9 = ops[pos + 9u];
            const auto& g10 = ops[pos + 10u];
            const auto& g11 = ops[pos + 11u];
            const auto& g12 = ops[pos + 12u];
            const auto& g13 = ops[pos + 13u];

            if (!is_dense_linear_kernel(g0.kernel_id) || !is_dense_linear_kernel(g1.kernel_id) ||
                !is_dense_linear_kernel(g2.kernel_id) || !is_dense_linear_kernel(g3.kernel_id) ||
                !is_dense_linear_kernel(g13.kernel_id) ||
                g0.input_count != 1u || g0.output_count != 1u || !default_op_flags_scalars(g0) ||
                g1.input_count != 1u || g1.output_count != 1u || !default_op_flags_scalars(g1) ||
                g2.input_count != 1u || g2.output_count != 1u || !default_op_flags_scalars(g2) ||
                g3.input_count != 1u || g3.output_count != 1u || !default_op_flags_scalars(g3) ||
                g13.input_count != 1u || g13.output_count != 1u || !default_op_flags_scalars(g13) ||
                g0.input_slots[0] != attn_mixed || g1.input_slots[0] != attn_mixed ||
                g2.input_slots[0] != attn_mixed || g3.input_slots[0] != attn_mixed ||
                g0.weight_index >= ctx.weight_count || g1.weight_index >= ctx.weight_count ||
                g2.weight_index >= ctx.weight_count || g3.weight_index >= ctx.weight_count ||
                g13.weight_index >= ctx.weight_count ||
                !weight_supported_dense(ctx.weights[g0.weight_index],
                                        gdn_qkv_feat, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[g1.weight_index],
                                        gdn_val_feat, kQwen4FlashNextHidden) ||
                !weight_supported_bf16_only(ctx.weights[g2.weight_index],
                                            gdn_val_heads, kQwen4FlashNextHidden) ||
                !weight_supported_bf16_only(ctx.weights[g3.weight_index],
                                            gdn_val_heads, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[g13.weight_index],
                                        kQwen4FlashNextHidden, gdn_val_feat)) {
                return fail("bad gdn weights", pos);
            }
            const float expected_gdn_scale =
                1.0f / std::sqrt(static_cast<float>(kQwen4FlashNextGdnHeadDim));
            if (g4.kernel_id != KernelId::STATEFUL_CAUSAL_CONV1D ||
                g4.input_count != 1u || g4.output_count != 1u ||
                g4.input_slots[0] != g0.output_slots[0] || !default_op_flags_scalars(g4) ||
                !param_bf16_ok(ctx, g4.parameter_index0, gdn_qkv_feat * 4u) ||
                !state_matches(program, g4.descriptor_slot,
                               PrimitiveStateKind::GDN_CONV_STATE, next_gdn) ||
                g5.kernel_id != KernelId::SILU || g5.input_count != 1u || g5.output_count != 1u ||
                g5.input_slots[0] != g4.output_slots[0] || !default_op_flags_scalars(g5) ||
                g6.kernel_id != KernelId::L2_NORMALIZE || g6.input_count != 1u ||
                g6.output_count != 1u ||
                !is_view_of(program, g6.input_slots[0], g5.output_slots[0], 0u, gdn_key_feat) ||
                g6.group_size != kQwen4FlashNextGdnHeadDim || g6.flags != 0u ||
                g6.scalar_b != 0.0f || !std::isfinite(g6.scalar_a) ||
                std::fabs(g6.scalar_a - 1.0e-6f) > 1.0e-9f ||
                g7.kernel_id != KernelId::L2_NORMALIZE || g7.input_count != 1u ||
                g7.output_count != 1u ||
                !is_view_of(program, g7.input_slots[0], g5.output_slots[0],
                            gdn_key_feat, gdn_key_feat) ||
                g7.group_size != kQwen4FlashNextGdnHeadDim || g7.flags != 0u ||
                g7.scalar_b != 0.0f || !std::isfinite(g7.scalar_a) ||
                std::fabs(g7.scalar_a - 1.0e-6f) > 1.0e-9f ||
                g8.kernel_id != KernelId::SCALE || g8.input_count != 1u || g8.output_count != 1u ||
                g8.input_slots[0] != g6.output_slots[0] || g8.flags != 0u || g8.scalar_b != 0.0f ||
                !std::isfinite(g8.scalar_a) ||
                std::fabs(g8.scalar_a - expected_gdn_scale) > 1.0e-6f ||
                g9.kernel_id != KernelId::GDN_RECURRENCE || g9.input_count != 5u ||
                g9.output_count != 1u || !default_op_flags_scalars(g9) ||
                g9.input_slots[0] != g8.output_slots[0] ||
                g9.input_slots[1] != g7.output_slots[0] ||
                !is_view_of(program, g9.input_slots[2], g5.output_slots[0],
                            2u * gdn_key_feat, gdn_val_feat) ||
                g9.input_slots[3] != g3.output_slots[0] ||
                g9.input_slots[4] != g2.output_slots[0] ||
                !param_bf16_ok(ctx, g9.parameter_index0, gdn_val_heads) ||
                !param_bf16_ok(ctx, g9.parameter_index1, gdn_val_heads) ||
                !state_matches(program, g9.descriptor_slot,
                               PrimitiveStateKind::GDN_RECURRENCE_STATE, next_gdn) ||
                g10.kernel_id != KernelId::RMS_NORM || g10.input_count != 1u ||
                g10.output_count != 1u || g10.input_slots[0] != g9.output_slots[0] ||
                g10.group_size != 128u ||
                g10.flags != static_cast<uint32_t>(RmsNormWeightMode::DIRECT) ||
                g10.scalar_a != out.eps || g10.scalar_b != 0.0f ||
                !param_bf16_ok(ctx, g10.parameter_index0, 128u) ||
                g11.kernel_id != KernelId::SIGMOID || g11.input_count != 1u ||
                g11.output_count != 1u || g11.input_slots[0] != g1.output_slots[0] ||
                !default_op_flags_scalars(g11) ||
                g12.kernel_id != KernelId::MUL || g12.input_count != 2u ||
                g12.output_count != 1u || g12.input_slots[0] != g10.output_slots[0] ||
                g12.input_slots[1] != g11.output_slots[0] || !default_op_flags_scalars(g12) ||
                g13.input_slots[0] != g12.output_slots[0]) {
                return fail("bad gdn ops", pos);
            }

            ld.is_gdn = 1u;
            ld.state_index = next_gdn++;
            ld.w_attn0 = g0.weight_index;
            ld.w_attn1 = g1.weight_index;
            ld.w_attn2 = g2.weight_index;
            ld.w_attn3 = g3.weight_index;
            ld.w_attn4 = g13.weight_index;
            ld.p_attn0 = g4.parameter_index0;
            ld.p_attn1 = g9.parameter_index0;
            ld.p_attn2 = g9.parameter_index1;
            ld.p_attn3 = g10.parameter_index0;
            sublayer_out_slot = g13.output_slots[0];
            pos += 14u;
        } else if (first_rows ==
                   kQwen4FlashNextIdxHeads * kQwen4FlashNextIdxHeadDim +
                       kQwen4FlashNextIdxHeadDim) {

            if (pos + 18u > total) return fail("truncated qsa", pos);
            const auto& q0 = ops[pos + 0u];
            const auto& q1 = ops[pos + 1u];
            const auto& q2 = ops[pos + 2u];
            const auto& q3 = ops[pos + 3u];
            const auto& q4 = ops[pos + 4u];
            const auto& q5 = ops[pos + 5u];
            const auto& q6 = ops[pos + 6u];
            const auto& q7 = ops[pos + 7u];
            const auto& q8 = ops[pos + 8u];
            const auto& q9 = ops[pos + 9u];
            const auto& q10 = ops[pos + 10u];
            const auto& q11 = ops[pos + 11u];
            const auto& q12 = ops[pos + 12u];
            const auto& q13 = ops[pos + 13u];
            const auto& q14 = ops[pos + 14u];
            const auto& q15 = ops[pos + 15u];
            const auto& q16 = ops[pos + 16u];
            const auto& q17 = ops[pos + 17u];

            if (q0.weight_index >= ctx.weight_count || !default_op_flags_scalars(q0) ||
                !weight_supported_dense(ctx.weights[q0.weight_index],
                                        640u, kQwen4FlashNextHidden) ||
                q1.kernel_id != KernelId::RMS_NORM || q1.input_count != 1u ||
                q1.output_count != 1u ||
                !is_view_of(program, q1.input_slots[0], q0.output_slots[0], 0u, 512u) ||
                q1.group_size != 128u ||
                q1.flags != static_cast<uint32_t>(RmsNormWeightMode::ONE_PLUS) ||
                q1.scalar_a != out.eps || q1.scalar_b != 0.0f ||
                !param_bf16_ok(ctx, q1.parameter_index0, 128u) ||
                q2.kernel_id != KernelId::QSA_ROPE || q2.input_count != 1u ||
                q2.output_count != 1u || q2.input_slots[0] != q1.output_slots[0] ||
                q2.group_size != kQwen4FlashNextIdxHeads ||
                q2.flags != kQwen4FlashNextIdxHeadDim ||
                q2.rotary_dim != kQwen4FlashNextRotaryDim || !std::isfinite(q2.scalar_a) || q2.scalar_a <= 0.0f ||
                q2.scalar_b != 1.0f ||
                q3.kernel_id != KernelId::QSA_KEY_CACHE || q3.input_count != 1u ||
                q3.output_count != 0u ||
                !is_view_of(program, q3.input_slots[0], q0.output_slots[0], 512u, 128u) ||
                q3.group_size != kQwen4FlashNextIdxCompress ||
                q3.rotary_dim != kQwen4FlashNextRotaryDim ||
                q3.flags == 0u || q3.scalar_a != q2.scalar_a || q3.scalar_b != 1.0f ||
                !param_bf16_ok(ctx, q3.parameter_index0, 128u) ||
                !state_matches(program, q3.descriptor_slot,
                               PrimitiveStateKind::QSA_KEY_STATE, next_qsa) ||
                q4.kernel_id != KernelId::QSA_SELECT || q4.input_count != 1u ||
                q4.output_count != 1u || q4.input_slots[0] != q2.output_slots[0] ||
                q4.group_size != kQwen4FlashNextIdxHeads ||
                q4.rotary_dim != kQwen4FlashNextIdxHeadDim ||
                q4.flags != q3.flags ||
                q4.scalar_b != static_cast<float>(kQwen4FlashNextIdxCompress) ||
                !std::isfinite(q4.scalar_a) || q4.scalar_a <= 0.0f ||
                q4.compute_spec != std::min(kQwen4FlashNextIdxTopK, q3.flags) ||
                !state_matches(program, q4.descriptor_slot,
                               PrimitiveStateKind::QSA_KEY_STATE, next_qsa)) {
                return fail("bad qsa indexer ops", pos);
            }

            if (!is_dense_linear_kernel(q5.kernel_id) || !is_dense_linear_kernel(q6.kernel_id) ||
                !is_dense_linear_kernel(q7.kernel_id) || !is_dense_linear_kernel(q17.kernel_id) ||
                q5.input_count != 1u || q5.output_count != 1u || !default_op_flags_scalars(q5) ||
                q6.input_count != 1u || q6.output_count != 1u || !default_op_flags_scalars(q6) ||
                q7.input_count != 1u || q7.output_count != 1u || !default_op_flags_scalars(q7) ||
                q17.input_count != 1u || q17.output_count != 1u || !default_op_flags_scalars(q17) ||
                q5.input_slots[0] != attn_mixed || q6.input_slots[0] != attn_mixed ||
                q7.input_slots[0] != attn_mixed ||
                q5.weight_index >= ctx.weight_count || q6.weight_index >= ctx.weight_count ||
                q7.weight_index >= ctx.weight_count || q17.weight_index >= ctx.weight_count ||
                !weight_supported_dense(ctx.weights[q5.weight_index],
                                        qsa_q_feat, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[q6.weight_index],
                                        qsa_kv_feat, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[q7.weight_index],
                                        qsa_kv_feat, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[q17.weight_index],
                                        kQwen4FlashNextHidden, qsa_o_cols)) {
                return fail("bad qsa attn weights", pos + 5);
            }

            const float expected_attn_scale = 1.0f / std::sqrt(256.0f);
            if (q8.kernel_id != KernelId::SPLIT || q8.input_count != 1u ||
                q8.output_count != 2u || q8.input_slots[0] != q5.output_slots[0] ||
                !default_op_flags_scalars(q8, static_cast<uint32_t>(SplitLayout::INTERLEAVED_HEADS)) ||
                q8.group_size != 256u ||
                q9.kernel_id != KernelId::RMS_NORM || q9.input_count != 1u ||
                q9.output_count != 1u || q9.input_slots[0] != q8.output_slots[0] ||
                q9.group_size != 256u ||
                q9.flags != static_cast<uint32_t>(RmsNormWeightMode::ONE_PLUS) ||
                q9.scalar_a != out.eps || q9.scalar_b != 0.0f ||
                !param_bf16_ok(ctx, q9.parameter_index0, 256u) ||
                q10.kernel_id != KernelId::ROPE || q10.input_count != 1u ||
                q10.output_count != 1u || q10.input_slots[0] != q9.output_slots[0] ||
                q10.flags != 0u || q10.group_size != 256u || q10.rotary_dim != 64u ||
                q10.scalar_b != q2.scalar_a ||
                q11.kernel_id != KernelId::RMS_NORM || q11.input_count != 1u ||
                q11.output_count != 1u || q11.input_slots[0] != q6.output_slots[0] ||
                q11.group_size != 256u ||
                q11.flags != static_cast<uint32_t>(RmsNormWeightMode::ONE_PLUS) ||
                q11.scalar_a != out.eps || q11.scalar_b != 0.0f ||
                !param_bf16_ok(ctx, q11.parameter_index0, 256u) ||
                q12.kernel_id != KernelId::ROPE || q12.input_count != 1u ||
                q12.output_count != 1u || q12.input_slots[0] != q11.output_slots[0] ||
                q12.flags != 0u || q12.group_size != 256u || q12.rotary_dim != 64u ||
                q12.scalar_b != q2.scalar_a ||
                q13.kernel_id != KernelId::KV_APPEND || q13.input_count != 2u ||
                q13.output_count != 0u || q13.input_slots[0] != q12.output_slots[0] ||
                q13.input_slots[1] != q7.output_slots[0] || !default_op_flags_scalars(q13) ||
                q13.group_size != 256u ||
                !state_matches(program, q13.descriptor_slot,
                               PrimitiveStateKind::KV_CACHE, next_qsa) ||
                q14.kernel_id != KernelId::PAGED_ATTENTION || q14.input_count != 2u ||
                q14.output_count != 1u || q14.input_slots[0] != q10.output_slots[0] ||
                q14.input_slots[1] != q4.output_slots[0] || q14.group_size != 256u ||
                q14.flags != 0u || q14.scalar_b != 0.0f ||
                q14.rotary_dim != kQwen4FlashNextIdxCompress ||
                !std::isfinite(q14.scalar_a) ||
                std::fabs(q14.scalar_a - expected_attn_scale) > 1.0e-6f ||
                !state_matches(program, q14.descriptor_slot,
                               PrimitiveStateKind::KV_CACHE, next_qsa) ||
                q15.kernel_id != KernelId::SIGMOID || q15.input_count != 1u ||
                q15.output_count != 1u || q15.input_slots[0] != q8.output_slots[1] ||
                !default_op_flags_scalars(q15) ||
                q16.kernel_id != KernelId::MUL || q16.input_count != 2u ||
                q16.output_count != 1u || q16.input_slots[0] != q14.output_slots[0] ||
                q16.input_slots[1] != q15.output_slots[0] || !default_op_flags_scalars(q16) ||
                q17.input_slots[0] != q16.output_slots[0]) {
                return fail("bad qsa attn ops", pos + 8);
            }

            if (q10.scalar_a <= 0.0f || q12.scalar_a != q10.scalar_a ||
                q12.rope_table_index != q10.rope_table_index) {
                return fail("bad qsa rope metadata", pos + 10);
            }
            if (!out.has_rope_meta) {
                out.has_rope_meta = true;
                out.rope_theta = q2.scalar_a;
                out.rope_attention_factor = q10.scalar_a;
                out.rope_table_index = q10.rope_table_index;
                out.qsa_compress_ratio = kQwen4FlashNextIdxCompress;
                out.qsa_max_blocks = q4.flags;
                out.qsa_top_k = q4.compute_spec;
                out.qsa_scale = q4.scalar_a;
                out.mask_bytes = (1u + (out.qsa_max_blocks - 1u) / 32u) * 4u;
            } else if (q2.scalar_a != out.rope_theta ||
                       q10.scalar_a != out.rope_attention_factor ||
                       q10.rope_table_index != out.rope_table_index ||
                       q4.flags != out.qsa_max_blocks ||
                       q4.compute_spec != out.qsa_top_k ||
                       q4.scalar_a != out.qsa_scale) {
                return fail("qsa metadata mismatch across layers", pos);
            }

            ld.is_gdn = 0u;
            ld.state_index = next_qsa++;
            ld.w_attn0 = q5.weight_index;
            ld.w_attn1 = q6.weight_index;
            ld.w_attn2 = q7.weight_index;
            ld.w_attn3 = q17.weight_index;
            ld.w_attn4 = q0.weight_index;
            ld.p_attn0 = q9.parameter_index0;
            ld.p_attn1 = q11.parameter_index0;
            ld.p_attn2 = q1.parameter_index0;
            ld.p_attn3 = q3.parameter_index0;
            sublayer_out_slot = q17.output_slots[0];
            pos += 18u;
        } else {
            return fail("unexpected attn first linear rows", pos);
        }

        if (pos >= total || ops[pos].kernel_id != KernelId::HYPER_APPLY ||
            ops[pos].input_count != 3u || ops[pos].output_count != 1u ||
            ops[pos].group_size != kQwen4FlashNextHc ||
            !default_op_flags_scalars(ops[pos], kQwen4FlashNextHidden) ||
            ops[pos].input_slots[0] != hyper_slot ||
            ops[pos].input_slots[1] != sublayer_out_slot ||
            ops[pos].input_slots[2] != attn_inj) {
            return fail("bad attn hyper_apply", pos);
        }
        const uint32_t hyper_after_attn = ops[pos].output_slots[0];
        pos += 1u;

        uint32_t mlp_mixed = 0u, mlp_inj = 0u;
        if (!parse_hc_mix_flashnext(ops.data(), pos, total, ctx, hyper_after_attn, true,
                                    ld.w_mlp_hc_down, ld.w_mlp_hc_up, ld.w_mlp_hc_inject,
                                    ld.p_mlp_hc_norm, mlp_mixed, mlp_inj, eps_seen, pos) ||
            eps_seen != out.eps) {
            return fail("bad mlp hc mix", pos);
        }

        if (pos + 9u > total) return fail("truncated moe", pos);
        const bool has_shared = (ops[pos + 1u].kernel_id != KernelId::MOE_ROUTER);
        uint32_t moe_out_slot = 0u;
        if (has_shared) {
            if (pos + 15u > total) return fail("truncated moe", pos);
            const auto& m0 = ops[pos + 0u];
            const auto& m1 = ops[pos + 1u];
            const auto& m2 = ops[pos + 2u];
            const auto& m3 = ops[pos + 3u];
            const auto& m4 = ops[pos + 4u];
            const auto& m5 = ops[pos + 5u];
            const auto& m6 = ops[pos + 6u];
            const auto& m7 = ops[pos + 7u];
            const auto& m8 = ops[pos + 8u];
            const auto& m9 = ops[pos + 9u];
            const auto& m10 = ops[pos + 10u];
            const auto& m11 = ops[pos + 11u];
            const auto& m12 = ops[pos + 12u];
            const auto& m13 = ops[pos + 13u];
            const auto& m14 = ops[pos + 14u];

            if (!is_dense_linear_kernel(m0.kernel_id) || !is_dense_linear_kernel(m1.kernel_id) ||
                m0.input_count != 1u || m0.output_count != 1u ||
                !default_op_flags_scalars(m0, 1u) ||
                m1.input_count != 1u || m1.output_count != 1u ||
                !default_op_flags_scalars(m1, 1u) ||
                m0.input_slots[0] != mlp_mixed || m1.input_slots[0] != mlp_mixed ||
                m0.weight_index >= ctx.weight_count || m1.weight_index >= ctx.weight_count ||
                !weight_supported_bf16_only(ctx.weights[m0.weight_index],
                                            kQwen4FlashNextExperts, kQwen4FlashNextHidden) ||
                !weight_supported_bf16_only(ctx.weights[m1.weight_index],
                                            1u, kQwen4FlashNextHidden)) {
                return fail("bad moe router/shared_gate", pos);
            }
            auto same_moe_scratch = [&](const DispatchBinding& d) {
                return d.scratch_slot == m2.scratch_slot &&
                       d.scratch_tokens == m2.scratch_tokens &&
                       d.scratch_experts == m2.scratch_experts &&
                       d.scratch_top_k == m2.scratch_top_k;
            };
            if (m2.kernel_id != KernelId::MOE_ROUTER || m2.input_count != 1u ||
                m2.output_count != 0u || !default_op_flags_scalars(m2) ||
                m2.input_slots[0] != m0.output_slots[0] ||
                m2.scratch_slot == kNoWorkspace ||
                m2.scratch_slot != program.plan_scratch_slot ||
                !resolve_moe_shape(m2, m5.weight_index) ||
                m3.kernel_id != KernelId::MOE_PLAN_SCAN || m3.input_count != 0u ||
                m3.output_count != 0u || !default_op_flags_scalars(m3) ||
                !same_moe_scratch(m3) ||
                m4.kernel_id != KernelId::MOE_PLAN_SCATTER || m4.input_count != 0u ||
                m4.output_count != 0u || !default_op_flags_scalars(m4) ||
                !same_moe_scratch(m4)) {
                return fail("bad moe_router op", pos + 2);
            }
            if (!is_grouped_linear_kernel(m5.kernel_id) ||
                !is_grouped_linear_kernel(m6.kernel_id) ||
                !is_grouped_linear_kernel(m8.kernel_id) || m7.kernel_id != KernelId::SWIGLU ||
                m5.input_count != 1u || m5.output_count != 1u || !default_op_flags_scalars(m5) ||
                m6.input_count != 1u || m6.output_count != 1u || !default_op_flags_scalars(m6) ||
                m7.input_count != 2u || m7.output_count != 1u || !default_op_flags_scalars(m7) ||
                m8.input_count != 1u || m8.output_count != 1u || !default_op_flags_scalars(m8) ||
                m5.input_slots[0] != mlp_mixed || m6.input_slots[0] != mlp_mixed ||
                m7.input_slots[0] != m5.output_slots[0] ||
                m7.input_slots[1] != m6.output_slots[0] ||
                m8.input_slots[0] != m7.output_slots[0] ||
                !same_moe_scratch(m5) || !same_moe_scratch(m6) || !same_moe_scratch(m8) ||
                m5.weight_index >= ctx.weight_count || m6.weight_index >= ctx.weight_count ||
                m8.weight_index >= ctx.weight_count ||
                !weight_supported_grouped_flashnext(
                    ctx.weights[m5.weight_index], kQwen4FlashNextExperts,
                    moe_inter, kQwen4FlashNextHidden, tp_size, ctx.tp_rank, false) ||
                !weight_supported_grouped_flashnext(
                    ctx.weights[m6.weight_index], kQwen4FlashNextExperts,
                    moe_inter, kQwen4FlashNextHidden, tp_size, ctx.tp_rank, false) ||
                !weight_supported_grouped_flashnext(
                    ctx.weights[m8.weight_index], kQwen4FlashNextExperts,
                    kQwen4FlashNextHidden, moe_inter, tp_size, ctx.tp_rank, true)) {
                return fail("bad moe grouped experts", pos + 5);
            }
            const uint32_t shared_inter =
                (m9.weight_index < ctx.weight_count) ? ctx.weights[m9.weight_index].rows : 0u;
            const bool shared_inter_ok =
                (tp_size == 1u && shared_inter == kQwen4FlashNextSharedInter) ||
                (tp_size == 2u &&
                 (shared_inter == 256u || shared_inter == 384u || shared_inter == 320u)) ||
                (tp_size == 4u &&
                 (shared_inter == 128u || shared_inter == 256u || shared_inter == 160u));
            if (!is_dense_linear_kernel(m9.kernel_id) || !is_dense_linear_kernel(m10.kernel_id) ||
                !is_dense_linear_kernel(m12.kernel_id) || m11.kernel_id != KernelId::SWIGLU ||
                m9.input_count != 1u || m9.output_count != 1u || !default_op_flags_scalars(m9) ||
                m10.input_count != 1u || m10.output_count != 1u ||
                !default_op_flags_scalars(m10) ||
                m11.input_count != 2u || m11.output_count != 1u ||
                !default_op_flags_scalars(m11) ||
                m12.input_count != 1u || m12.output_count != 1u ||
                !default_op_flags_scalars(m12) ||
                m9.input_slots[0] != mlp_mixed || m10.input_slots[0] != mlp_mixed ||
                m11.input_slots[0] != m9.output_slots[0] ||
                m11.input_slots[1] != m10.output_slots[0] ||
                m12.input_slots[0] != m11.output_slots[0] ||
                m9.weight_index >= ctx.weight_count || m10.weight_index >= ctx.weight_count ||
                m12.weight_index >= ctx.weight_count || !shared_inter_ok ||
                !weight_supported_dense(ctx.weights[m9.weight_index],
                                        shared_inter, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[m10.weight_index],
                                        shared_inter, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[m12.weight_index],
                                        kQwen4FlashNextHidden, shared_inter)) {
                return fail("bad moe shared experts", pos + 9);
            }
            if (m13.kernel_id != KernelId::SIGMOID || m13.input_count != 1u ||
                m13.output_count != 1u || m13.input_slots[0] != m1.output_slots[0] ||
                !default_op_flags_scalars(m13) ||
                m14.kernel_id != KernelId::MOE_COMBINE || m14.input_count != 3u ||
                m14.output_count != 1u || !same_moe_scratch(m14) ||
                m14.input_slots[0] != m8.output_slots[0] ||
                m14.input_slots[1] != m12.output_slots[0] ||
                m14.input_slots[2] != m13.output_slots[0] ||
                !default_op_flags_scalars(m14, 3u)) {
                return fail("bad moe combine", pos + 13);
            }

            ld.w_router = m0.weight_index;
            ld.w_shared_gate = m1.weight_index;
            ld.w_gate_experts = m5.weight_index;
            ld.w_up_experts = m6.weight_index;
            ld.w_down_experts = m8.weight_index;
            ld.w_shared_gate_proj = m9.weight_index;
            ld.w_shared_up_proj = m10.weight_index;
            ld.w_shared_down_proj = m12.weight_index;
            moe_out_slot = m14.output_slots[0];
            pos += 15u;
        } else {
            const auto& m0 = ops[pos + 0u];
            const auto& m1 = ops[pos + 1u];
            const auto& m2 = ops[pos + 2u];
            const auto& m3 = ops[pos + 3u];
            const auto& m4 = ops[pos + 4u];
            const auto& m5 = ops[pos + 5u];
            const auto& m6 = ops[pos + 6u];
            const auto& m7 = ops[pos + 7u];
            const auto& m8 = ops[pos + 8u];
            if (!is_dense_linear_kernel(m0.kernel_id) ||
                m0.input_count != 1u || m0.output_count != 1u ||
                !default_op_flags_scalars(m0, 1u) ||
                m0.input_slots[0] != mlp_mixed || m0.weight_index >= ctx.weight_count ||
                !weight_supported_bf16_only(ctx.weights[m0.weight_index],
                                            kQwen4FlashNextExperts, kQwen4FlashNextHidden)) {
                return fail("bad moe router", pos);
            }
            auto same_moe_scratch = [&](const DispatchBinding& d) {
                return d.scratch_slot == m1.scratch_slot &&
                       d.scratch_tokens == m1.scratch_tokens &&
                       d.scratch_experts == m1.scratch_experts &&
                       d.scratch_top_k == m1.scratch_top_k;
            };
            if (m1.kernel_id != KernelId::MOE_ROUTER || m1.input_count != 1u ||
                m1.output_count != 0u || !default_op_flags_scalars(m1) ||
                m1.input_slots[0] != m0.output_slots[0] ||
                m1.scratch_slot == kNoWorkspace ||
                m1.scratch_slot != program.plan_scratch_slot ||
                !resolve_moe_shape(m1, m4.weight_index) ||
                m2.kernel_id != KernelId::MOE_PLAN_SCAN || m2.input_count != 0u ||
                m2.output_count != 0u || !default_op_flags_scalars(m2) ||
                !same_moe_scratch(m2) ||
                m3.kernel_id != KernelId::MOE_PLAN_SCATTER || m3.input_count != 0u ||
                m3.output_count != 0u || !default_op_flags_scalars(m3) ||
                !same_moe_scratch(m3)) {
                return fail("bad moe_router op", pos + 1);
            }
            if (!is_grouped_linear_kernel(m4.kernel_id) ||
                !is_grouped_linear_kernel(m5.kernel_id) ||
                !is_grouped_linear_kernel(m7.kernel_id) || m6.kernel_id != KernelId::SWIGLU ||
                m4.input_count != 1u || m4.output_count != 1u || !default_op_flags_scalars(m4) ||
                m5.input_count != 1u || m5.output_count != 1u || !default_op_flags_scalars(m5) ||
                m6.input_count != 2u || m6.output_count != 1u || !default_op_flags_scalars(m6) ||
                m7.input_count != 1u || m7.output_count != 1u || !default_op_flags_scalars(m7) ||
                m4.input_slots[0] != mlp_mixed || m5.input_slots[0] != mlp_mixed ||
                m6.input_slots[0] != m4.output_slots[0] ||
                m6.input_slots[1] != m5.output_slots[0] ||
                m7.input_slots[0] != m6.output_slots[0] ||
                !same_moe_scratch(m4) || !same_moe_scratch(m5) || !same_moe_scratch(m7) ||
                m4.weight_index >= ctx.weight_count || m5.weight_index >= ctx.weight_count ||
                m7.weight_index >= ctx.weight_count ||
                !weight_supported_grouped_flashnext(
                    ctx.weights[m4.weight_index], kQwen4FlashNextExperts,
                    moe_inter, kQwen4FlashNextHidden, tp_size, ctx.tp_rank, false) ||
                !weight_supported_grouped_flashnext(
                    ctx.weights[m5.weight_index], kQwen4FlashNextExperts,
                    moe_inter, kQwen4FlashNextHidden, tp_size, ctx.tp_rank, false) ||
                !weight_supported_grouped_flashnext(
                    ctx.weights[m7.weight_index], kQwen4FlashNextExperts,
                    kQwen4FlashNextHidden, moe_inter, tp_size, ctx.tp_rank, true)) {
                return fail("bad moe grouped experts", pos + 4);
            }
            if (m8.kernel_id != KernelId::MOE_COMBINE || m8.input_count != 3u ||
                m8.output_count != 1u || !same_moe_scratch(m8) ||
                m8.input_slots[0] != m7.output_slots[0] || m8.input_slots[1] != mlp_mixed ||
                m8.input_slots[2] != m0.output_slots[0] || !default_op_flags_scalars(m8, 1u)) {
                return fail("bad moe combine", pos + 8);
            }

            ld.w_router = m0.weight_index;
            ld.w_shared_gate = runtime::kNoWeight;
            ld.w_gate_experts = m4.weight_index;
            ld.w_up_experts = m5.weight_index;
            ld.w_down_experts = m7.weight_index;
            ld.w_shared_gate_proj = runtime::kNoWeight;
            ld.w_shared_up_proj = runtime::kNoWeight;
            ld.w_shared_down_proj = runtime::kNoWeight;
            moe_out_slot = m8.output_slots[0];
            pos += 9u;
        }

        if (pos >= total || ops[pos].kernel_id != KernelId::HYPER_APPLY ||
            ops[pos].input_count != 3u || ops[pos].output_count != 1u ||
            ops[pos].group_size != kQwen4FlashNextHc ||
            !default_op_flags_scalars(ops[pos], kQwen4FlashNextHidden) ||
            ops[pos].input_slots[0] != hyper_after_attn ||
            ops[pos].input_slots[1] != moe_out_slot ||
            ops[pos].input_slots[2] != mlp_inj) {
            return fail("bad mlp hyper_apply", pos);
        }
        hyper_slot = ops[pos].output_slots[0];
        pos += 1u;
        if (pos < total && ops[pos].kernel_id == KernelId::MEAN_STREAMS) {
            if (ops[pos].input_count != 1u || ops[pos].output_count != 1u ||
                ops[pos].input_slots[0] != hyper_slot ||
                ops[pos].group_size != kQwen4FlashNextHc ||
                !default_op_flags_scalars(ops[pos], kQwen4FlashNextHidden) ||
                ops[pos].weight_index != kNoWeight ||
                ops[pos].parameter_index0 != kNoParameter ||
                ops[pos].parameter_index1 != kNoParameter ||
                out.tap_count >= kQwen4FlashNextMaxTaps) {
                return fail("bad layer hidden tap", pos);
            }
            const ValueBinding* tb = program.find_value(ValueId{ops[pos].output_slots[0]});
            if (tb == nullptr || tb->storage != ValueStorage::EXTERNAL_OUTPUT ||
                tb->slot != 4u + out.tap_count || tb->dtype != ValueDType::BF16 ||
                tb->feature_count != kQwen4FlashNextHidden ||
                tb->row_domain != ValueRowDomain::TOKEN_ROWS) {
                return fail("bad hidden tap external output", pos);
            }
            ld.tap_index = static_cast<uint8_t>(out.tap_count);
            out.tap_slots[out.tap_count] = ops[pos].output_slots[0];
            out.tap_ext_slots[out.tap_count] = tb->slot;
            out.tap_count += 1u;
            pos += 1u;
        }
    }

    out.layer_count = kQwen4FlashNextLayers;

    out.wide_hidden_slot = hyper_slot;
    const uint32_t wide_ext_slot = 4u + out.tap_count;
    if (program.external_output_count == wide_ext_slot + 1u) {
        const auto* wb = program.find_value(ValueId{out.wide_hidden_slot});
        if (wb == nullptr || wb->storage != ValueStorage::EXTERNAL_OUTPUT ||
            wb->slot != wide_ext_slot || wb->dtype != ValueDType::BF16 ||
            wb->feature_count != kQwen4FlashNextWidth ||
            wb->row_domain != ValueRowDomain::TOKEN_ROWS) {
            return fail("unsupported external output wide slot", pos);
        }
        out.emit_wide_hidden = true;
    } else if (program.external_output_count == wide_ext_slot) {
        out.emit_wide_hidden = false;
        for (const auto& vb : program.values) {
            if (vb.storage == ValueStorage::EXTERNAL_OUTPUT && vb.slot >= wide_ext_slot) {
                return fail("unexpected extra external output", pos);
            }
        }
    } else {
        return fail("external output tap count mismatch", pos);
    }

    uint32_t unused_inj = kNoWeight, unused_inj_slot = 0u;
    float mixer_eps = 0.0f;
    if (!parse_hc_mix_flashnext(ops.data(), pos, total, ctx, hyper_slot, false,
                                out.w_mixer_down, out.w_mixer_up, unused_inj, out.p_mixer_norm,
                                out.final_hidden_slot, unused_inj_slot, mixer_eps, pos) ||
        mixer_eps != out.eps) {
        return fail("bad final mixer", pos);
    }

    if (ctx.model_state.gdn.num_gdn_states < next_gdn ||
        ctx.model_state.qsa.num_qsa_states < next_qsa ||
        (next_ple != 0u && (ctx.model_state.ple_conv.layer_stride == 0u ||
         ctx.model_state.ple_conv.slot_stride / ctx.model_state.ple_conv.layer_stride < next_ple))) {
        return fail("insufficient layer state", pos);
    }
    if (out.has_ple && next_ple == 0u) return fail("missing ple layer", pos);
    if (pos >= total) return fail("missing head", pos);

    {
        auto ws_b1_range = [&](const ValueBinding* vb, uint64_t& begin_out,
                               uint64_t& end_out) noexcept -> bool {
            if (vb == nullptr ||
                (vb->storage != ValueStorage::WORKSPACE &&
                 vb->storage != ValueStorage::WORKSPACE_VIEW)) {
                return false;
            }
            if (vb->slot >= program.workspace.ranges.size()) return false;
            const auto& r = program.workspace.ranges[vb->slot];
            const uint64_t elem_bytes = value_dtype_bytes(vb->dtype);
            const uint64_t row_bytes = static_cast<uint64_t>(vb->feature_count) * elem_bytes;
            if (elem_bytes == 0u || row_bytes == 0u || vb->bytes < row_bytes) return false;
            if (vb->offset < r.offset || vb->offset + row_bytes > r.offset + r.bytes) {
                return false;
            }
            begin_out = vb->offset;
            end_out = vb->offset + row_bytes;
            return true;
        };

        std::vector<uint32_t> body_value_ids;
        std::vector<uint32_t> body_ws_slots;
        body_value_ids.reserve(pos * 2u);
        body_ws_slots.reserve(pos * 2u);
        for (size_t i = 0u; i < pos; ++i) {
            for (uint32_t ok = 0u; ok < ops[i].output_count; ++ok) {
                const uint32_t out_slot = ops[i].output_slots[ok];
                bool is_tap_out = false;
                for (uint32_t t = 0u; t < out.tap_count; ++t) {
                    if (out_slot == out.tap_slots[t]) {
                        is_tap_out = true;
                        break;
                    }
                }
                if (out_slot == out.final_hidden_slot || is_tap_out ||
                    (out.emit_wide_hidden && out_slot == out.wide_hidden_slot)) {
                    continue;
                }
                body_value_ids.push_back(out_slot);
                const ValueBinding* b_vb = program.find_value(ValueId{out_slot});
                if (b_vb != nullptr &&
                    (b_vb->storage == ValueStorage::WORKSPACE ||
                     b_vb->storage == ValueStorage::WORKSPACE_VIEW)) {
                    body_ws_slots.push_back(b_vb->slot);
                }
            }
        }
        std::sort(body_value_ids.begin(), body_value_ids.end());
        std::sort(body_ws_slots.begin(), body_ws_slots.end());

        std::vector<uint32_t> tail_written_value_ids;
        std::vector<std::pair<uint64_t, uint64_t>> tail_written_ranges;
        auto add_written_range = [&](uint64_t b, uint64_t e) {
            tail_written_ranges.emplace_back(b, e);
            std::sort(tail_written_ranges.begin(), tail_written_ranges.end());
            size_t out_idx = 0u;
            for (const auto& seg : tail_written_ranges) {
                if (out_idx == 0u || seg.first > tail_written_ranges[out_idx - 1u].second) {
                    tail_written_ranges[out_idx++] = seg;
                } else {
                    tail_written_ranges[out_idx - 1u].second =
                        std::max(tail_written_ranges[out_idx - 1u].second, seg.second);
                }
            }
            tail_written_ranges.resize(out_idx);
        };
        auto is_range_covered = [&](uint64_t rb, uint64_t re) noexcept -> bool {
            for (const auto& seg : tail_written_ranges) {
                if (seg.first <= rb && re <= seg.second) return true;
            }
            return false;
        };

        {
            const ValueBinding* final_vb = program.find_value(ValueId{out.final_hidden_slot});
            if (final_vb == nullptr) return fail("invalid final hidden binding", pos);
            tail_written_value_ids.push_back(out.final_hidden_slot);
            if (final_vb->storage == ValueStorage::WORKSPACE ||
                final_vb->storage == ValueStorage::WORKSPACE_VIEW) {
                uint64_t fb = 0u, fe = 0u;
                if (!ws_b1_range(final_vb, fb, fe)) return fail("invalid final hidden binding", pos);
                add_written_range(fb, fe);
            } else if (final_vb->storage != ValueStorage::EXTERNAL_OUTPUT) {
                return fail("invalid final hidden binding", pos);
            }
            if (out.emit_wide_hidden) {
                tail_written_value_ids.push_back(out.wide_hidden_slot);
            }
        }

        bool tail_reads_final_hidden = false;
        for (size_t ti = pos; ti < total; ++ti) {
            uint32_t exp_in = 0u, exp_out = 0u;
            if (!expected_tail_io_counts(ops[ti], exp_in, exp_out) ||
                ops[ti].input_count != exp_in || ops[ti].output_count != exp_out) {
                return fail("bad tail op kind or io count", ti);
            }
            for (uint32_t ik = 0u; ik < ops[ti].input_count; ++ik) {
                const uint32_t in_slot = ops[ti].input_slots[ik];
                if (in_slot == out.final_hidden_slot) {
                    tail_reads_final_hidden = true;
                    continue;
                }
                if (out.emit_wide_hidden && in_slot == out.wide_hidden_slot) continue;
                if (std::binary_search(body_value_ids.begin(), body_value_ids.end(), in_slot)) {
                    return fail("tail reads unmaterialized body slot", ti);
                }
                const ValueBinding* in_vb = program.find_value(ValueId{in_slot});
                if (in_vb == nullptr) return fail("tail missing input binding", ti);
                const bool id_written =
                    std::find(tail_written_value_ids.begin(), tail_written_value_ids.end(),
                              in_slot) != tail_written_value_ids.end();
                if (in_vb->storage == ValueStorage::EXTERNAL_OUTPUT) {
                    if (!id_written) return fail("tail reads unmaterialized external output", ti);
                    continue;
                }
                if (in_vb->storage == ValueStorage::WORKSPACE ||
                    in_vb->storage == ValueStorage::WORKSPACE_VIEW) {
                    uint64_t rb = 0u, re = 0u;
                    if (!ws_b1_range(in_vb, rb, re)) {
                        return fail("tail invalid workspace binding", ti);
                    }
                    if (!id_written &&
                        std::binary_search(body_ws_slots.begin(), body_ws_slots.end(),
                                           in_vb->slot)) {
                        return fail("tail reads unmaterialized body base slot", ti);
                    }
                    if (!is_range_covered(rb, re)) {
                        return fail("tail reads unwritten workspace byte range", ti);
                    }
                }
            }
            for (uint32_t ok = 0u; ok < ops[ti].output_count; ++ok) {
                const uint32_t out_id = ops[ti].output_slots[ok];
                tail_written_value_ids.push_back(out_id);
                const ValueBinding* t_vb = program.find_value(ValueId{out_id});
                if (t_vb == nullptr) return fail("tail missing output binding", ti);
                if (t_vb->storage == ValueStorage::WORKSPACE ||
                    t_vb->storage == ValueStorage::WORKSPACE_VIEW) {
                    uint64_t wb = 0u, we = 0u;
                    if (!ws_b1_range(t_vb, wb, we)) {
                        return fail("tail invalid output workspace binding", ti);
                    }
                    add_written_range(wb, we);
                }
            }
        }
        if (!tail_reads_final_hidden) return fail("tail does not consume final hidden", pos);
    }
    out.tail_begin = pos;
    return true;
}

bool parse_qwen4_flashnext_direct(const HostExecutionContext& ctx,
                                  ParsedQwen4FlashNextProgram& out,
                                  const char*& fail_reason) {
    const auto fail = [&](const char* r) {
        fail_reason = r;
        return false;
    };
    if (ctx.direct_model_state == nullptr) return fail("missing direct model state");
    Qwen4DirectMegakernelInfo info{};
    if (!inspect_qwen4_direct_megakernel_info(ctx.direct_model_state, info)) {
        return fail("invalid direct model state");
    }
    if (!info.valid || info.use_loop || info.has_host_experts) {
        return fail("looped, host experts, or mtp not supported by flashnext megakernel");
    }
    if (ctx.tp_size != 1u && ctx.tp_size != 2u && ctx.tp_size != 4u) {
        return fail("unsupported tp_size for flashnext megakernel");
    }
    if (info.hc != kQwen4FlashNextHc || info.hidden != kQwen4FlashNextHidden ||
        info.lowrank != kQwen4FlashNextLowrank || info.layer_count != kQwen4FlashNextLayers ||
        info.experts != kQwen4FlashNextExperts || info.top_k != kQwen4FlashNextTopK) {
        return fail("flashnext direct geometry mismatch");
    }
    if (info.tap_ext_slots.size() > kQwen4FlashNextMaxTaps) {
        return fail("flashnext direct too many taps");
    }
    if (info.w_embed >= ctx.weight_count ||
        !weight_supported_embed(ctx.weights[info.w_embed], kQwen4FlashNextHidden)) {
        return fail("flashnext direct bad embed");
    }
    if (info.w_mixer_down >= ctx.weight_count || info.w_mixer_up >= ctx.weight_count ||
        !weight_supported_hc(ctx.weights[info.w_mixer_down], kQwen4FlashNextLowrank, kQwen4FlashNextWidth) ||
        !weight_supported_hc(ctx.weights[info.w_mixer_up], kQwen4FlashNextWidth, kQwen4FlashNextLowrank) ||
        !param_bf16_ok(ctx, info.p_mixer_norm, kQwen4FlashNextWidth)) {
        return fail("flashnext direct bad mixer");
    }

    const uint32_t tp_size = ctx.tp_size;
    const uint32_t gdn_key_feat = kQwen4FlashNextGdnKeyFeat / tp_size;
    const uint32_t gdn_val_feat = kQwen4FlashNextGdnValFeat / tp_size;
    const uint32_t gdn_val_heads = kQwen4FlashNextGdnValHeads / tp_size;
    const uint32_t gdn_qkv_feat = 2u * gdn_key_feat + gdn_val_feat;
    const uint32_t qsa_q_feat = (2u * kQwen4FlashNextQFeat) / tp_size;
    const uint32_t qsa_kv_feat = (tp_size == 1u) ? 512u : 256u;
    const uint32_t qsa_o_cols = kQwen4FlashNextQFeat / tp_size;

    out = ParsedQwen4FlashNextProgram{};
    out.direct_mode = true;
    out.layer_count = kQwen4FlashNextLayers;
    out.eps = info.eps;
    out.rope_theta = info.rope_theta;
    out.rope_attention_factor = info.rope_attention_factor;
    out.rope_table_index = 0u;
    out.has_rope_meta = true;
    out.w_embed = info.w_embed;
    out.w_mixer_down = info.w_mixer_down;
    out.w_mixer_up = info.w_mixer_up;
    out.p_mixer_norm = info.p_mixer_norm;
    out.has_ple = info.has_ple;
    out.qsa_compress_ratio = info.qsa_compress_ratio;
    out.qsa_max_blocks = info.qsa_max_blocks;
    out.qsa_top_k = std::min(info.qsa_top_k, info.qsa_max_blocks);
    out.qsa_scale = info.qsa_scale;
    out.mask_bytes = info.qsa_max_blocks != 0u ? (1u + (info.qsa_max_blocks - 1u) / 32u) * 4u : 0u;
    out.emit_wide_hidden = info.emit_wide_hidden;
    out.tap_count = static_cast<uint32_t>(info.tap_ext_slots.size());
    for (uint32_t t = 0u; t < out.tap_count; ++t) {
        out.tap_ext_slots[t] = info.tap_ext_slots[t];
    }

    uint32_t moe_inter = 0u;
    for (uint32_t li = 0u; li < kQwen4FlashNextLayers; ++li) {
        const auto& sl = info.layers[li];
        auto& ld = out.layers[li];
        if (sl.w_attn_hc_down >= ctx.weight_count || sl.w_attn_hc_up >= ctx.weight_count ||
            sl.w_attn_hc_inject >= ctx.weight_count ||
            !weight_supported_hc(ctx.weights[sl.w_attn_hc_down], kQwen4FlashNextLowrank, kQwen4FlashNextWidth) ||
            !weight_supported_hc(ctx.weights[sl.w_attn_hc_up], kQwen4FlashNextWidth, kQwen4FlashNextLowrank) ||
            !weight_supported_bf16_only(ctx.weights[sl.w_attn_hc_inject], kQwen4FlashNextHc, kQwen4FlashNextWidth) ||
            !param_bf16_ok(ctx, sl.p_attn_hc_norm, kQwen4FlashNextWidth)) {
            return fail("flashnext direct bad attn hc");
        }
        if (sl.w_mlp_hc_down >= ctx.weight_count || sl.w_mlp_hc_up >= ctx.weight_count ||
            sl.w_mlp_hc_inject >= ctx.weight_count ||
            !weight_supported_hc(ctx.weights[sl.w_mlp_hc_down], kQwen4FlashNextLowrank, kQwen4FlashNextWidth) ||
            !weight_supported_hc(ctx.weights[sl.w_mlp_hc_up], kQwen4FlashNextWidth, kQwen4FlashNextLowrank) ||
            !weight_supported_bf16_only(ctx.weights[sl.w_mlp_hc_inject], kQwen4FlashNextHc, kQwen4FlashNextWidth) ||
            !param_bf16_ok(ctx, sl.p_mlp_hc_norm, kQwen4FlashNextWidth)) {
            return fail("flashnext direct bad mlp hc");
        }
        ld.w_attn_hc_down = sl.w_attn_hc_down;
        ld.w_attn_hc_up = sl.w_attn_hc_up;
        ld.w_attn_hc_inject = sl.w_attn_hc_inject;
        ld.p_attn_hc_norm = sl.p_attn_hc_norm;
        ld.w_mlp_hc_down = sl.w_mlp_hc_down;
        ld.w_mlp_hc_up = sl.w_mlp_hc_up;
        ld.w_mlp_hc_inject = sl.w_mlp_hc_inject;
        ld.p_mlp_hc_norm = sl.p_mlp_hc_norm;
        ld.has_ple = sl.has_ple ? 1u : 0u;
        ld.ple_state_index = sl.ple_state_index;
        if (sl.has_ple) {
            if (!out.has_ple || sl.w_ple_key >= ctx.weight_count || sl.w_ple_val >= ctx.weight_count ||
                !weight_supported_dense(ctx.weights[sl.w_ple_key], kQwen4FlashNextWidth, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[sl.w_ple_val], kQwen4FlashNextHidden, kQwen4FlashNextHidden) ||
                !param_bf16_ok(ctx, sl.p_ple_norm_key, kQwen4FlashNextWidth) ||
                !param_bf16_ok(ctx, sl.p_ple_norm_query, kQwen4FlashNextWidth) ||
                !param_bf16_ok(ctx, sl.p_ple_norm_conv, kQwen4FlashNextWidth) ||
                !param_bf16_ok(ctx, sl.p_ple_conv, kQwen4FlashNextWidth * 4u)) {
                return fail("flashnext direct bad ple");
            }
            ld.w_ple_key = sl.w_ple_key;
            ld.w_ple_val = sl.w_ple_val;
            ld.p_ple_norm_key = sl.p_ple_norm_key;
            ld.p_ple_norm_query = sl.p_ple_norm_query;
            ld.p_ple_norm_conv = sl.p_ple_norm_conv;
            ld.p_ple_conv = sl.p_ple_conv;
        }
        ld.is_gdn = sl.is_gdn ? 1u : 0u;
        ld.state_index = sl.state_index;
        if (sl.is_gdn) {
            if (sl.w_attn0 >= ctx.weight_count || sl.w_attn1 >= ctx.weight_count ||
                sl.w_attn2 >= ctx.weight_count || sl.w_attn3 >= ctx.weight_count ||
                sl.w_attn4 >= ctx.weight_count ||
                !weight_supported_dense(ctx.weights[sl.w_attn0], gdn_qkv_feat, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[sl.w_attn1], gdn_val_feat, kQwen4FlashNextHidden) ||
                !weight_supported_bf16_only(ctx.weights[sl.w_attn2], gdn_val_heads, kQwen4FlashNextHidden) ||
                !weight_supported_bf16_only(ctx.weights[sl.w_attn3], gdn_val_heads, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[sl.w_attn4], kQwen4FlashNextHidden, gdn_val_feat) ||
                !param_bf16_ok(ctx, sl.p_attn0, gdn_qkv_feat * 4u) ||
                !param_bf16_ok(ctx, sl.p_attn1, gdn_val_heads) ||
                !param_bf16_ok(ctx, sl.p_attn2, gdn_val_heads) ||
                !param_bf16_ok(ctx, sl.p_attn3, 128u)) {
                return fail("flashnext direct bad gdn");
            }
        } else {
            if (sl.w_attn0 >= ctx.weight_count || sl.w_attn1 >= ctx.weight_count ||
                sl.w_attn2 >= ctx.weight_count || sl.w_attn3 >= ctx.weight_count ||
                sl.w_attn4 >= ctx.weight_count ||
                !weight_supported_dense(ctx.weights[sl.w_attn0], qsa_q_feat, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[sl.w_attn1], qsa_kv_feat, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[sl.w_attn2], qsa_kv_feat, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[sl.w_attn3], kQwen4FlashNextHidden, qsa_o_cols) ||
                !weight_supported_dense(ctx.weights[sl.w_attn4], 640u, kQwen4FlashNextHidden) ||
                !param_bf16_ok(ctx, sl.p_attn0, 256u) ||
                !param_bf16_ok(ctx, sl.p_attn1, 256u) ||
                !param_bf16_ok(ctx, sl.p_attn2, 128u) ||
                !param_bf16_ok(ctx, sl.p_attn3, 128u)) {
                return fail("flashnext direct bad qsa");
            }
        }
        ld.w_attn0 = sl.w_attn0;
        ld.w_attn1 = sl.w_attn1;
        ld.w_attn2 = sl.w_attn2;
        ld.w_attn3 = sl.w_attn3;
        ld.w_attn4 = sl.w_attn4;
        ld.p_attn0 = sl.p_attn0;
        ld.p_attn1 = sl.p_attn1;
        ld.p_attn2 = sl.p_attn2;
        ld.p_attn3 = sl.p_attn3;

        if (sl.w_router >= ctx.weight_count ||
            !weight_supported_bf16_only(ctx.weights[sl.w_router],
                                        kQwen4FlashNextExperts, kQwen4FlashNextHidden)) {
            return fail("flashnext direct bad router");
        }
        if (sl.w_gate_experts >= ctx.weight_count || sl.w_up_experts >= ctx.weight_count ||
            sl.w_down_experts >= ctx.weight_count) {
            return fail("flashnext direct bad expert indices");
        }
        const auto& gw = ctx.weights[sl.w_gate_experts];
        const uint32_t expected_inter = tp_size > 1u
            ? (gw.format == quantization::WeightFormat::Exl3Mul24
                   ? quantization::exl3::exl3_mod4_max_local_width(kQwen4FlashNextMoeInter, tp_size)
                   : (kQwen4FlashNextMoeInter / tp_size))
            : kQwen4FlashNextMoeInter;
        if (moe_inter != 0u && moe_inter != expected_inter) {
            return fail("flashnext direct moe_inter mismatch");
        }
        moe_inter = expected_inter;
        out.moe_inter = moe_inter;
        if (!weight_supported_grouped_flashnext(
                ctx.weights[sl.w_gate_experts], kQwen4FlashNextExperts,
                moe_inter, kQwen4FlashNextHidden, tp_size, ctx.tp_rank, false) ||
            !weight_supported_grouped_flashnext(
                ctx.weights[sl.w_up_experts], kQwen4FlashNextExperts,
                moe_inter, kQwen4FlashNextHidden, tp_size, ctx.tp_rank, false) ||
            !weight_supported_grouped_flashnext(
                ctx.weights[sl.w_down_experts], kQwen4FlashNextExperts,
                kQwen4FlashNextHidden, moe_inter, tp_size, ctx.tp_rank, true)) {
            return fail("flashnext direct bad moe experts");
        }
        ld.w_router = sl.w_router;
        ld.w_gate_experts = sl.w_gate_experts;
        ld.w_up_experts = sl.w_up_experts;
        ld.w_down_experts = sl.w_down_experts;
        if (sl.w_shared_gate != kNoWeight) {
            if (sl.w_shared_gate >= ctx.weight_count ||
                sl.w_shared_gate_proj >= ctx.weight_count ||
                sl.w_shared_up_proj >= ctx.weight_count ||
                sl.w_shared_down_proj >= ctx.weight_count) {
                return fail("flashnext direct bad shared indices");
            }
            const uint32_t shared_inter = ctx.weights[sl.w_shared_gate_proj].rows;
            const bool shared_inter_ok =
                (tp_size == 1u && shared_inter == kQwen4FlashNextSharedInter) ||
                (tp_size == 2u &&
                 (shared_inter == 256u || shared_inter == 384u || shared_inter == 320u)) ||
                (tp_size == 4u &&
                 (shared_inter == 128u || shared_inter == 256u || shared_inter == 160u));
            if (!shared_inter_ok ||
                !weight_supported_bf16_only(ctx.weights[sl.w_shared_gate], 1u, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[sl.w_shared_gate_proj], shared_inter, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[sl.w_shared_up_proj], shared_inter, kQwen4FlashNextHidden) ||
                !weight_supported_dense(ctx.weights[sl.w_shared_down_proj], kQwen4FlashNextHidden, shared_inter)) {
                return fail("flashnext direct bad shared weights");
            }
            ld.w_shared_gate = sl.w_shared_gate;
            ld.w_shared_gate_proj = sl.w_shared_gate_proj;
            ld.w_shared_up_proj = sl.w_shared_up_proj;
            ld.w_shared_down_proj = sl.w_shared_down_proj;
        }
        ld.tap_index = sl.tap_index;
    }
    return true;
}

uint8_t* reusable_scratch_workspace(const HostExecutionContext& ctx,
                                    uint64_t required_bytes) noexcept {
    const auto base = reinterpret_cast<uintptr_t>(ctx.workspace);
    const auto addr = reinterpret_cast<uintptr_t>(ctx.decode_attn_partials);
    if (ctx.tp_active || base == 0u || addr < base) return nullptr;
    const auto offset = addr - base;
    if (offset > ctx.workspace_bytes) return nullptr;
    const auto padding = (uintptr_t{0} - addr) & 255u;
    const uint64_t available = std::min<uint64_t>(ctx.decode_attn_partial_bytes,
                                                  ctx.workspace_bytes - offset);
    if (available < padding + required_bytes) return nullptr;
    return ctx.decode_attn_partials + padding;
}

uint64_t compute_program_fingerprint_flashnext(const Program& program,
                                               const HostExecutionContext& ctx) noexcept {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    auto mix_f32 = [&](float f) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        mix(bits);
    };
    mix(0xF1A54E38ull);
    mix(reinterpret_cast<uintptr_t>(ctx.direct_model_state));
    mix(static_cast<uint64_t>(program.row_bucket));
    mix(static_cast<uint64_t>(program.execution_class));
    mix(ctx.tp_size);
    mix(ctx.tp_rank);
    mix(program.dispatches.size());
    mix(reinterpret_cast<uintptr_t>(program.dispatches.data()));
    mix(program.external_input_count);
    mix(program.external_output_count);
    mix(program.weight_slot_count);
    mix(program.parameter_slot_count);
    mix(program.plan_scratch_slot);
    mix(program.workspace.total_bytes);
    mix(program.workspace.ranges.size());
    for (const auto& r : program.workspace.ranges) {
        mix(r.offset);
        mix(r.bytes);
        mix(r.first_command);
        mix(r.last_command);
    }
    mix(ctx.workspace_bytes);
    mix(reinterpret_cast<uintptr_t>(
        reusable_scratch_workspace(ctx, kQwen4FlashNextVerifyTotalFixedScratchBytes)));
    mix(reinterpret_cast<uintptr_t>(ctx.workspace));
    mix(program.values.size());
    for (const auto& v : program.values) {
        mix(v.logical_value.id);
        mix(static_cast<uint64_t>(v.storage));
        mix(static_cast<uint64_t>(v.dtype));
        mix(static_cast<uint64_t>(v.row_domain));
        mix(v.slot);
        mix(v.feature_count);
        mix(v.row_stride);
        mix(v.offset);
        mix(v.bytes);
    }
    mix(program.states.size());
    for (const auto& s : program.states) {
        mix(s.state.id);
        mix(static_cast<uint64_t>(s.kind));
        mix(s.state_index);
        mix(s.slot);
    }
    mix(ctx.weight_count);
    mix(reinterpret_cast<uintptr_t>(ctx.weights));
    mix(ctx.host_parameter_count);
    mix(reinterpret_cast<uintptr_t>(ctx.host_parameters));
    for (const auto& op : program.dispatches) {
        mix(static_cast<uint64_t>(op.kernel_id));
        mix(op.workspace_slot);
        mix(op.descriptor_slot);
        mix(op.weight_index);
        mix(op.host_weight_index);
        mix_f32(op.scalar_a);
        mix_f32(op.scalar_b);
        mix(op.rotary_dim);
        mix(op.rope_table_index);
        mix(op.input_count);
        const uint32_t nin = std::min<uint32_t>(op.input_count, kMaxIoSlots);
        for (uint32_t i = 0u; i < nin; ++i) mix(op.input_slots[i]);
        mix(op.output_count);
        const uint32_t nout = std::min<uint32_t>(op.output_count, kMaxIoSlots);
        for (uint32_t i = 0u; i < nout; ++i) mix(op.output_slots[i]);
        mix(op.parameter_index0);
        mix(op.parameter_index1);
        mix(op.group_size);
        mix(op.flags);
        mix(op.compute_spec);
        mix(op.scratch_slot);
        mix(op.scratch_tokens);
        mix(op.scratch_experts);
        mix(op.scratch_top_k);
    }
    if (ctx.weights != nullptr) {
        for (uint32_t i = 0u; i < ctx.weight_count; ++i) {
            const auto& w = ctx.weights[i];
            mix(w.rows);
            mix(w.cols);
            mix(w.k_padded);
            mix(static_cast<uint64_t>(w.format));
            mix(static_cast<uint64_t>(w.compute));
            mix(static_cast<uint64_t>(w.residency));
            mix(w.experts);
            mix(w.output_col_offset);
            mix(w.output_col_total);
            mix(w.vocab_offset);
            mix(w.vocab_sharded ? 1u : 0u);
            mix(static_cast<uint64_t>(w.exl3_layout_flags));
            mix(static_cast<uint64_t>(w.payload_dtype));
            if (w.format == quantization::WeightFormat::Bf16) {
                mix(reinterpret_cast<uintptr_t>(w.payload.bf16.data));
                mix(w.payload.bf16.bytes);
            } else if (w.format == quantization::WeightFormat::Exl3Mul24) {
                mix(reinterpret_cast<uintptr_t>(w.payload.exl3.codes));
                mix(reinterpret_cast<uintptr_t>(w.payload.exl3.suh));
                mix(reinterpret_cast<uintptr_t>(w.payload.exl3.svh));
                mix(reinterpret_cast<uintptr_t>(w.payload.exl3.marker));
                mix(reinterpret_cast<uintptr_t>(w.payload.exl3.rate_blocks));
                mix(w.payload.exl3.ka);
                mix(static_cast<uint64_t>(w.payload.exl3.half_rate));
                mix(w.payload.exl3.cpu_nmajor ? 1u : 0u);
                mix(w.payload.exl3.codes_batch_stride_bytes);
                mix(w.payload.exl3.suh_batch_stride_bytes);
                mix(w.payload.exl3.svh_batch_stride_bytes);
                mix(w.payload.exl3.marker_batch_stride_bytes);
                mix(w.payload.exl3.exl3_mod4_packed);
            } else {
                mix(reinterpret_cast<uintptr_t>(w.payload.block.codes));
                mix(reinterpret_cast<uintptr_t>(w.payload.block.scales));
                mix(w.payload.block.weight_scale_group);
                mix(w.payload.block.codes_row_stride_bytes);
                mix(w.payload.block.scale_row_stride_bytes);
            }
        }
    }
    if (ctx.host_parameters != nullptr) {
        for (uint32_t i = 0u; i < ctx.host_parameter_count; ++i) {
            const auto& p = ctx.host_parameters[i];
            mix(reinterpret_cast<uintptr_t>(p.device_ptr));
            mix(p.elements);
            mix(static_cast<uint64_t>(p.dtype));
        }
    }
    return h;
}

struct CaptureRelaxedGuard {
    hipStreamCaptureMode prev = hipStreamCaptureModeThreadLocal;
    bool active = false;
    hipStream_t aux_stream = nullptr;
    explicit CaptureRelaxedGuard(bool capturing) {
        if (capturing) {
            hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
            if (hipThreadExchangeStreamCaptureMode(&mode) == hipSuccess) {
                prev = mode;
                active = true;
            }
        }
        (void)hipStreamCreateWithFlags(&aux_stream, hipStreamNonBlocking);
    }
    ~CaptureRelaxedGuard() {
        if (aux_stream != nullptr) {
            (void)hipStreamSynchronize(aux_stream);
            (void)hipStreamDestroy(aux_stream);
        }
        if (active) {
            hipStreamCaptureMode mode = prev;
            (void)hipThreadExchangeStreamCaptureMode(&mode);
        }
    }
};

Result<Qwen4FlashNextMegakernelCache::Entry*> get_or_create_entry(
    const Program& program,
    HostExecutionContext& ctx,
    const char*& fail_reason,
    size_t& fail_offset) {
    if (ctx.custom_decode_cache == nullptr) {
        return Status::invalid_state("flashnext cache handle missing", __FILE__, __LINE__);
    }
    int dev = 0;
    const hipError_t dev_err = hipGetDevice(&dev);
    if (dev_err != hipSuccess) {
        return Status::hip_error("hipGetDevice", hipGetErrorString(dev_err), __FILE__, __LINE__);
    }

    if (*ctx.custom_decode_cache == nullptr) {
        *ctx.custom_decode_cache = new Qwen4FlashNextMegakernelCache{};
    }
    auto* cache = static_cast<Qwen4FlashNextMegakernelCache*>(*ctx.custom_decode_cache);
    const uint64_t fp = compute_program_fingerprint_flashnext(program, ctx);
    std::lock_guard<std::mutex> lock(cache->mu);
    for (const auto& cur_ptr : cache->entries) {
        const auto& cur = *cur_ptr;
        if (cur.device_id == dev && cur.program == &program &&
            cur.dispatches_data == program.dispatches.data() &&
            cur.dispatch_count == program.dispatches.size() &&
            cur.fingerprint == fp) {
            cache->last_entry = cur_ptr.get();
            return cur_ptr.get();
        }
    }

    ParsedQwen4FlashNextProgram parsed{};
    const bool parsed_ok = ctx.direct_model_state != nullptr
        ? parse_qwen4_flashnext_direct(ctx, parsed, fail_reason)
        : parse_qwen4_flashnext_program(program, ctx, parsed, fail_reason, fail_offset);
    if (!parsed_ok) {
        return nullptr;
    }

    if (cache->entries.size() >= 8u) {
        fail_reason = "flashnext graph cache capacity";
        return nullptr;
    }
    CaptureRelaxedGuard capture_guard(ctx.capturing_graph);
    auto entry = std::make_unique<Qwen4FlashNextMegakernelCache::Entry>();
    entry->device_id = dev;
    entry->program = &program;
    entry->dispatches_data = program.dispatches.data();
    entry->dispatch_count = program.dispatches.size();
    entry->fingerprint = fp;
    entry->parsed = parsed;

    const size_t mask_alloc = std::max<size_t>(4096u, parsed.mask_bytes);
    const size_t scores_alloc =
        std::max<size_t>(4096u, static_cast<size_t>(parsed.qsa_max_blocks)) * sizeof(float);

    auto alloc_zero = [&](void** ptr, size_t bytes, const char* what) -> Status {
        hipError_t e = hipMalloc(ptr, bytes);
        if (e != hipSuccess) return Status::hip_error(what, hipGetErrorString(e), __FILE__, __LINE__);
        e = capture_guard.aux_stream != nullptr
            ? hipMemsetAsync(*ptr, 0, bytes, capture_guard.aux_stream)
            : hipMemset(*ptr, 0, bytes);
        if (e != hipSuccess) return Status::hip_error(what, hipGetErrorString(e), __FILE__, __LINE__);
        return Status::make_ok();
    };

    Status st = alloc_zero(reinterpret_cast<void**>(&entry->dev_layers),
                           sizeof(Qwen4FlashNextLayerDesc) * kQwen4FlashNextLayers,
                           "flashnext dev_layers");
    if (!st.ok()) return st;
    const hipError_t cp = capture_guard.aux_stream != nullptr
        ? hipMemcpyAsync(entry->dev_layers, parsed.layers.data(),
                         sizeof(Qwen4FlashNextLayerDesc) * parsed.layer_count,
                         hipMemcpyHostToDevice, capture_guard.aux_stream)
        : hipMemcpy(entry->dev_layers, parsed.layers.data(),
                    sizeof(Qwen4FlashNextLayerDesc) * parsed.layer_count,
                    hipMemcpyHostToDevice);
    if (cp != hipSuccess) {
        return Status::hip_error("flashnext upload layers", hipGetErrorString(cp),
                                 __FILE__, __LINE__);
    }
    st = alloc_zero(reinterpret_cast<void**>(&entry->dev_ctrl),
                    sizeof(Qwen4FlashNextCtrl), "flashnext dev_ctrl");
    if (!st.ok()) return st;
    st = alloc_zero(reinterpret_cast<void**>(&entry->dev_block_mask),
                    mask_alloc, "flashnext block_mask");
    if (!st.ok()) return st;
    st = alloc_zero(reinterpret_cast<void**>(&entry->dev_qsa_scores),
                    scores_alloc, "flashnext qsa_scores");
    if (!st.ok()) return st;
    if (capture_guard.aux_stream != nullptr) {
        const hipError_t se = hipStreamSynchronize(capture_guard.aux_stream);
        if (se != hipSuccess) {
            return Status::hip_error("flashnext aux sync", hipGetErrorString(se),
                                     __FILE__, __LINE__);
        }
    }

    Qwen4FlashNextMegakernelCache::Entry* ptr = entry.get();
    cache->entries.push_back(std::move(entry));
    cache->last_entry = ptr;
    return ptr;
}

Status ensure_flashnext_scratch_allocs(
    Qwen4FlashNextMegakernelCache* cache,
    Qwen4FlashNextMegakernelCache::Entry& entry,
    bool use_multi, bool need_scratch, bool capturing_graph) noexcept {
    std::lock_guard<std::mutex> lock(cache->mu);
    const bool ctrl_ok = !use_multi || entry.dev_verify_ctrl != nullptr;
    const bool scratch_ok = !need_scratch ||
                            (use_multi ? entry.dev_verify_scratch != nullptr
                                       : entry.dev_scratch != nullptr);
    if (ctrl_ok && scratch_ok) return Status::make_ok();

    CaptureRelaxedGuard capture_guard(capturing_graph);
    auto alloc_zero = [&](void** ptr, size_t bytes, const char* what) -> Status {
        hipError_t e = hipMalloc(ptr, bytes);
        if (e != hipSuccess) return Status::hip_error(what, hipGetErrorString(e), __FILE__, __LINE__);
        e = capture_guard.aux_stream != nullptr
            ? hipMemsetAsync(*ptr, 0, bytes, capture_guard.aux_stream)
            : hipMemset(*ptr, 0, bytes);
        if (e != hipSuccess) return Status::hip_error(what, hipGetErrorString(e), __FILE__, __LINE__);
        return Status::make_ok();
    };
    if (use_multi && entry.dev_verify_ctrl == nullptr) {
        Status st = alloc_zero(reinterpret_cast<void**>(&entry.dev_verify_ctrl),
                               sizeof(Qwen4FlashNextVerifyCtrl), "flashnext dev_verify_ctrl");
        if (!st.ok()) return st;
    }
    if (need_scratch) {
        if (use_multi && entry.dev_verify_scratch == nullptr) {
            Status st = alloc_zero(reinterpret_cast<void**>(&entry.dev_verify_scratch),
                                   kQwen4FlashNextVerifyTotalFixedScratchBytes,
                                   "flashnext dev_verify_scratch");
            if (!st.ok()) return st;
        } else if (!use_multi && entry.dev_scratch == nullptr) {
            Status st = alloc_zero(reinterpret_cast<void**>(&entry.dev_scratch),
                                   kQwen4FlashNextTotalFixedScratchBytes,
                                   "flashnext dev_scratch");
            if (!st.ok()) return st;
        }
    }
    if (capture_guard.aux_stream != nullptr) {
        const hipError_t se = hipStreamSynchronize(capture_guard.aux_stream);
        if (se != hipSuccess) {
            return Status::hip_error("flashnext scratch aux sync", hipGetErrorString(se),
                                     __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

bool qwen4_flashnext_megakernel_enabled() {
    const char* kernel_mode = std::getenv("SHELF_QWEN35_KERNEL_MODE");
    const bool kernel_mode_auto =
        kernel_mode == nullptr || kernel_mode[0] == '\0' || std::strcmp(kernel_mode, "auto") == 0;
    return kernel_mode_auto && env_default_on("SHELF_FLASHNEXT_MEGAKERNEL");
}

}

Status destroy_qwen4_flashnext_megakernel_cache(Qwen4FlashNextMegakernelCache* cache) noexcept {
    if (cache == nullptr) return Status::make_ok();
    Status st = Status::make_ok();
    for (auto& e : cache->entries) {
        if (e != nullptr) {
            const Status est = e->release_allocs();
            if (st.ok() && !est.ok()) st = est;
        }
    }
    cache->entries.clear();
    cache->last_entry = nullptr;
    delete cache;
    return st;
}

Status destroy_qwen4_flashnext_megakernel_cache_opaque(void* cache) noexcept {
    return destroy_qwen4_flashnext_megakernel_cache(
        static_cast<Qwen4FlashNextMegakernelCache*>(cache));
}

uint64_t qwen4_flashnext_megakernel_program_fingerprint(
    const Program& program,
    const HostExecutionContext& ctx) noexcept {
    return compute_program_fingerprint_flashnext(program, ctx);
}

bool qwen4_flashnext_megakernel_graph_compatible(
    const Program& program,
    const HostExecutionContext& ctx,
    uint64_t program_fingerprint) {
    if (!qwen4_flashnext_megakernel_eligible(ctx)) return false;
    if (ctx.direct_model_state == nullptr &&
        (program.weight_slot_count > ctx.weight_count ||
         program.parameter_slot_count > ctx.host_parameter_count ||
         !validate_program_plan_scratch(program, ctx).ok())) {
        return false;
    }
    if (ctx.custom_decode_cache != nullptr && *ctx.custom_decode_cache != nullptr) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) {
            auto* cache = static_cast<Qwen4FlashNextMegakernelCache*>(*ctx.custom_decode_cache);
            std::lock_guard<std::mutex> lock(cache->mu);
            for (const auto& cur_ptr : cache->entries) {
                const auto& cur = *cur_ptr;
                if (cur.device_id == dev && cur.program == &program &&
                    cur.dispatches_data == program.dispatches.data() &&
                    cur.dispatch_count == program.dispatches.size() &&
                    cur.fingerprint == program_fingerprint) {
                    return true;
                }
            }
        }
    }
    ParsedQwen4FlashNextProgram parsed{};
    const char* fail_reason = nullptr;
    size_t fail_offset = 0u;
    return ctx.direct_model_state != nullptr
        ? parse_qwen4_flashnext_direct(ctx, parsed, fail_reason)
        : parse_qwen4_flashnext_program(program, ctx, parsed, fail_reason, fail_offset);
}

bool qwen4_flashnext_megakernel_eligible(const HostExecutionContext& ctx) {
    if (ctx.cvec.valid()) return false;
    const bool is_rotg4 =
        ctx.model_state.kv_dtype == static_cast<uint32_t>(KVCacheDType::ROTG4);
    const bool kv_ok =
        ctx.model_state.kv_dtype == static_cast<uint32_t>(KVCacheDType::BF16) || is_rotg4;
    const bool fg4_ok =
        (ctx.tp_size == 2u || ctx.tp_size == 4u) && ctx.tp_rank < ctx.tp_size &&
        !ctx.tp_active && ctx.tp_fg4_aborted != nullptr && ctx.tp_fg4_seq != nullptr &&
        ctx.tp_fg4_inbox[0] != nullptr && ctx.tp_fg4_inbox[1] != nullptr &&
        ctx.tp_fg4_flags[0] != nullptr && ctx.tp_fg4_flags[1] != nullptr &&
        (ctx.tp_size == 2u ||
         (ctx.tp_fg4_inbox[2] != nullptr && ctx.tp_fg4_inbox[3] != nullptr &&
          ctx.tp_fg4_flags[2] != nullptr && ctx.tp_fg4_flags[3] != nullptr));
    const bool tp_ok = (ctx.tp_size == 1u && ctx.tp_rank == 0u && !ctx.tp_active) || fg4_ok;
    const bool common_ok =
        qwen4_flashnext_megakernel_enabled() &&
        ctx.num_requests >= 1u &&
        ctx.num_requests <= kQwen4FlashNextVerifyMaxM &&
        ctx.num_prefill_requests == 0u &&
        ctx.splitk_tuning_rows == 0u &&
        !ctx.spec.tree_anc_offsets &&
        !ctx.spec.tree_anc_positions &&
        !ctx.spec.tree_committed_end &&
        !ctx.spec.tree_committed_end_rows &&
        !ctx.spec.tree_row_parent &&
        tp_ok &&
        !ctx.value_trace &&
        ctx.layer_override_count == 0u &&
        ctx.cpu_moe == nullptr &&
        (ctx.external_output_count == 0u ||
         (ctx.external_output_count >= 4u &&
          ctx.external_output_count <= 4u + kQwen4FlashNextMaxTaps + 1u)) &&
        ctx.prefix_capture_count == 0u &&
        kv_ok &&
        ctx.spec.qsa_replay.rows == 0u &&
        ctx.spec.qsa_replay.row_map == nullptr &&
        ctx.spec.qsa_replay.positions == nullptr &&
        ctx.spec.gdn_spec_history.recurrent_history == nullptr &&
        ctx.spec.gdn_spec_history.recurrent_capture_mask == nullptr &&
        ctx.spec.gdn_compact.force_tree_chunk == 0u &&
        ctx.spec.qsa_spec_history.key_journal == nullptr;
    if (!common_ok) return false;

    if (ctx.role == ExecutionRole::Decode) {
        const bool has_spec_history =
            ctx.spec.gdn_spec_history.conv_history != nullptr ||
            ctx.spec.gdn_spec_history.capture_rows != 0u ||
            ctx.spec.gdn_compact.delta != nullptr ||
            ctx.spec.gdn_compact.k != nullptr ||
            ctx.spec.gdn_compact.a != nullptr ||
            ctx.spec.gdn_compact.defer_state_store != 0u ||
            ctx.spec.qsa_spec_history.partial != nullptr ||
            ctx.spec.qsa_spec_history.counts != nullptr ||
            ctx.spec.qsa_spec_history.rows != 0u ||
            ctx.spec.ple_conv_history.store != nullptr ||
            ctx.spec.ple_conv_history.rows != 0u;
        const uint32_t max_batch_rows = (ctx.tp_size == 2u) ? 3u : kQwen4FlashNextVerifyMaxM;
        return !has_spec_history &&
               ctx.actual_rows >= 1u &&
               ctx.num_decode_requests == ctx.actual_rows &&
               ctx.num_requests == ctx.actual_rows &&
               ctx.num_verify_requests == 0u &&
               ctx.attention_tuning_rows == 0u &&
               (ctx.actual_rows == 1u
                    ? qwen4_flashnext_megakernel_supported()
                    : (ctx.actual_rows <= max_batch_rows &&
                       qwen4_flashnext_verify_megakernel_supported()));
    }
    if (ctx.role == ExecutionRole::Verify) {
        const uint32_t max_verify_rows = (ctx.tp_size == 2u) ? 6u : kQwen4FlashNextVerifyMaxM;
        return
               ctx.actual_rows >= 2u &&
               ctx.actual_rows <= max_verify_rows &&
               ctx.num_decode_requests == 0u &&
               ctx.num_verify_requests >= 1u &&
               ctx.num_verify_requests <= ctx.actual_rows &&
               ctx.num_requests == ctx.num_verify_requests &&
               (ctx.attention_tuning_rows == 0u || ctx.attention_tuning_rows == 1u) &&
               (ctx.spec.gdn_compact.defer_state_store == 1u ||
                ctx.spec.gdn_compact.defer_state_store == 2u) &&
               ctx.spec.gdn_compact.delta != nullptr &&
               ctx.spec.gdn_compact.k != nullptr &&
               ctx.spec.gdn_compact.a != nullptr &&
               ctx.spec.gdn_spec_history.conv_history != nullptr &&
               ctx.spec.gdn_spec_history.capture_rows >= ctx.actual_rows - 1u &&
               ctx.spec.ple_conv_history.store != nullptr &&
               ctx.spec.ple_conv_history.rows >= ctx.actual_rows &&
               ctx.spec.qsa_spec_history.partial != nullptr &&
               ctx.spec.qsa_spec_history.counts != nullptr &&
               ctx.spec.qsa_spec_history.rows >= ctx.actual_rows &&
               qwen4_flashnext_verify_megakernel_supported();
    }
    return false;
}

Result<bool> try_qwen4_flashnext_megakernel(const Program& program, HostExecutionContext& ctx,
                                            hipStream_t stream, size_t* out_tail_begin,
                                            runtime::TpBarrierHook* group) {
    const auto miss = [group](const char*, size_t = 0u) -> Result<bool> {
        if (group != nullptr) return group->agree_on_megakernel(false);
        return false;
    };

    if (!qwen4_flashnext_megakernel_eligible(ctx)) {
        return miss("ineligible batch/env/kv/tp");
    }
    if (ctx.custom_decode_cache == nullptr) {
        return miss("missing flashnext cache handle");
    }
    if (!ctx.weights || !ctx.device_weights || !ctx.host_parameters || !ctx.parameters ||
        !ctx.external_inputs || !ctx.external_inputs[0] || !ctx.row_positions ||
        !ctx.row_sequence_slots || !ctx.model_state.block_table.block_tables ||
        !ctx.error_word) {
        return miss("missing runtime execution pointers");
    }

    const char* fail_reason = nullptr;
    size_t fail_offset = 0u;
    auto entry_res = get_or_create_entry(program, ctx, fail_reason, fail_offset);
    if (!entry_res.ok()) return entry_res.status();
    Qwen4FlashNextMegakernelCache::Entry* entry = entry_res.value();
    if (entry == nullptr) {
        return miss(fail_reason ? fail_reason : "program pattern mismatch", fail_offset);
    }

    const ParsedQwen4FlashNextProgram& p = entry->parsed;
    if (p.has_ple && (ctx.external_input_count < 2u || !ctx.external_inputs[1])) {
        return miss("missing ple external input");
    }
    if (!ctx.model_state.qsa.pooled_base || !ctx.model_state.qsa.partial_base ||
        !ctx.model_state.qsa.pool_count_base || !ctx.model_state.qsa.partial_count_base ||
        ctx.model_state.qsa.max_sequences == 0u ||
        ctx.model_state.qsa.head_dim != kQwen4FlashNextIdxHeadDim ||
        ctx.model_state.qsa.compress_ratio != p.qsa_compress_ratio ||
        ctx.model_state.qsa.max_blocks != p.qsa_max_blocks) {
        return miss("incompatible qsa state pool geometry");
    }

    uint64_t visible_bound = ctx.spec.max_visible_tokens;
    if (visible_bound == 0u) {
        const auto& state = ctx.model_state;
        const uint32_t page_tokens = state.kv_dtype == static_cast<uint32_t>(KVCacheDType::ROTG4)
            ? state.kv_rotg4.page_tokens : state.kv_bf16.page_tokens;
        visible_bound = static_cast<uint64_t>(state.block_table.block_table_stride) * page_tokens;
    }
    if (visible_bound == 0u || visible_bound > ctx.model_state.qsa.token_capacity()) {
        return Status::invalid_state("QSA key pool does not cover max visible tokens",
                                     __FILE__, __LINE__);
    }

    bf16_t* final_hidden_ptr = nullptr;
    bf16_t* wide_hidden_ptr = nullptr;
    std::array<bf16_t*, kQwen4FlashNextMaxTaps> tap_ptrs{};
    if (p.direct_mode) {
        if (ctx.external_output_count < 4u || !ctx.external_outputs || !ctx.external_outputs[3]) {
            return miss("missing direct final hidden external output");
        }
        final_hidden_ptr = static_cast<bf16_t*>(ctx.external_outputs[3]);
        if (p.emit_wide_hidden) {
            const uint32_t wide_ext_slot = 4u + p.tap_count;
            if (ctx.external_output_count <= wide_ext_slot || !ctx.external_outputs[wide_ext_slot]) {
                return miss("missing wide hidden external output");
            }
            wide_hidden_ptr = static_cast<bf16_t*>(ctx.external_outputs[wide_ext_slot]);
        }
        for (uint32_t t = 0u; t < p.tap_count; ++t) {
            const uint32_t ext_slot = 4u + t;
            if (ctx.external_output_count <= ext_slot || !ctx.external_outputs[ext_slot]) {
                return miss("missing hidden tap external output");
            }
            tap_ptrs[t] = static_cast<bf16_t*>(ctx.external_outputs[ext_slot]);
        }
    } else {
        auto hidden_res = resolve_host_value(program, ValueId{p.final_hidden_slot}, ctx);
        if (!hidden_res.ok()) return hidden_res.status();
        const auto& hv = hidden_res.value();
        if (!hv.ptr || hv.dtype != ValueDType::BF16 || hv.feature_count != kQwen4FlashNextHidden ||
            hv.row_stride != kQwen4FlashNextHidden || hv.row_domain != ValueRowDomain::TOKEN_ROWS) {
            return miss("incompatible final hidden output");
        }
        final_hidden_ptr = static_cast<bf16_t*>(hv.ptr);

        if (p.emit_wide_hidden) {
            const uint32_t wide_ext_slot = 4u + p.tap_count;
            if (ctx.external_output_count <= wide_ext_slot || !ctx.external_outputs ||
                !ctx.external_outputs[wide_ext_slot]) {
                return miss("missing wide hidden external output");
            }
            auto wide_res = resolve_host_value(program, ValueId{p.wide_hidden_slot}, ctx);
            if (!wide_res.ok()) return wide_res.status();
            const auto& wv = wide_res.value();
            if (!wv.ptr || wv.dtype != ValueDType::BF16 || wv.feature_count != kQwen4FlashNextWidth ||
                wv.row_stride != kQwen4FlashNextWidth || wv.row_domain != ValueRowDomain::TOKEN_ROWS) {
                return miss("incompatible wide hidden output");
            }
            wide_hidden_ptr = static_cast<bf16_t*>(wv.ptr);
        }

        for (uint32_t t = 0u; t < p.tap_count; ++t) {
            const uint32_t ext_slot = p.tap_ext_slots[t];
            if (ctx.external_output_count <= ext_slot || !ctx.external_outputs ||
                !ctx.external_outputs[ext_slot]) {
                return miss("missing hidden tap external output");
            }
            auto tap_res = resolve_host_value(program, ValueId{p.tap_slots[t]}, ctx);
            if (!tap_res.ok()) return tap_res.status();
            const auto& tv = tap_res.value();
            if (!tv.ptr || tv.dtype != ValueDType::BF16 || tv.feature_count != kQwen4FlashNextHidden ||
                tv.row_stride != kQwen4FlashNextHidden || tv.row_domain != ValueRowDomain::TOKEN_ROWS) {
                return miss("incompatible hidden tap output");
            }
            tap_ptrs[t] = static_cast<bf16_t*>(tv.ptr);
        }
    }

    const bool is_verify = (ctx.role == ExecutionRole::Verify);
    const bool use_multi = is_verify || (ctx.actual_rows >= 2u);
    const uint64_t req_scratch = use_multi
        ? kQwen4FlashNextVerifyTotalFixedScratchBytes
        : kQwen4FlashNextTotalFixedScratchBytes;
    uint8_t* scratch = reusable_scratch_workspace(ctx, req_scratch);
    Status sc_st = ensure_flashnext_scratch_allocs(
        static_cast<Qwen4FlashNextMegakernelCache*>(*ctx.custom_decode_cache), *entry,
        use_multi, scratch == nullptr, ctx.capturing_graph);
    if (!sc_st.ok()) return sc_st;
    if (scratch == nullptr) {
        scratch = use_multi ? entry->dev_verify_scratch : entry->dev_scratch;
    }

    Qwen4FlashNextMegakernelArgs args{};
    args.layers = entry->dev_layers;
    args.layer_count = p.layer_count;
    args.eps = p.eps;
    args.rope_theta = p.rope_theta;
    args.rope_attention_factor = p.rope_attention_factor;
    if (ctx.rope_inv_freq != nullptr && p.rope_table_index < ctx.rope_table_count &&
        ctx.rope_table_stride >= 32u) {
        args.rope_has_inv_freq = 1u;
        args.rope_inv_freq = ctx.rope_inv_freq +
            static_cast<size_t>(p.rope_table_index) * ctx.rope_table_stride;
    }

    args.w_embed = p.w_embed;
    args.w_mixer_down = p.w_mixer_down;
    args.w_mixer_up = p.w_mixer_up;
    args.p_mixer_norm = p.p_mixer_norm;

    args.weights = ctx.device_weights;
    args.params = ctx.parameters;
    args.token_ids = static_cast<const int32_t*>(ctx.external_inputs[0]);
    args.ple_external = p.has_ple ? static_cast<const bf16_t*>(ctx.external_inputs[1]) : nullptr;
    args.final_hidden_out = final_hidden_ptr;
    args.wide_hidden_out = wide_hidden_ptr;
    for (uint32_t t = 0u; t < p.tap_count; ++t) {
        args.tap_outputs[t] = tap_ptrs[t];
    }

    args.positions = ctx.row_positions;
    args.rope_positions = ctx.rope_positions;
    args.slots = ctx.row_sequence_slots;
    args.table = ctx.model_state.block_table;

    args.tp_size = ctx.tp_size;
    args.tp_rank = ctx.tp_rank;
    const uint32_t expected_kv_heads = (args.tp_size == 1u) ? kQwen4FlashNextKvHeads : 1u;
    args.gdn_val_heads = kQwen4FlashNextGdnValHeads / args.tp_size;
    args.gdn_key_heads = kQwen4FlashNextGdnKeyHeads / args.tp_size;
    args.qsa_num_heads = kQwen4FlashNextQHeads / args.tp_size;
    args.qsa_kv_heads = expected_kv_heads;
    args.moe_inter = p.moe_inter;
    for (uint32_t r = 0u; r < 4u; ++r) {
        args.fg4_inbox[r] = ctx.tp_fg4_inbox[r];
        args.fg4_flags[r] = ctx.tp_fg4_flags[r];
    }
    args.fg4_seq = ctx.tp_fg4_seq;
    args.fg4_aborted = ctx.tp_fg4_aborted;
    args.prefetch_enabled = 0u;

    args.kv_dtype = static_cast<KVCacheDType>(ctx.model_state.kv_dtype);
    args.kv_bf16 = ctx.model_state.kv_bf16;
    if (args.kv_dtype == KVCacheDType::ROTG4) {
        const auto& rg = ctx.model_state.kv_rotg4;
        if (!rg.k_pool || !rg.v_pool || rg.page_tokens == 0u || rg.num_pages == 0u ||
            rg.kv_heads != expected_kv_heads || rg.head_dim != 256u ||
            !rotg4_format_valid(rg.format) ||
            (rg.host_num_pages != 0u && (!rg.k_host_pool || !rg.v_host_pool)) ||
            (rg.vram_num_pages != 0u &&
             static_cast<uint64_t>(rg.vram_num_pages) + rg.host_num_pages != rg.num_pages)) {
            return miss("incompatible rotg4 kv geometry");
        }
        args.k_rotg4_pool = rg.k_pool;
        args.v_rotg4_pool = rg.v_pool;
        args.k_rotg4_pool_mut = rg.k_pool;
        args.v_rotg4_pool_mut = rg.v_pool;
        args.k_rotg4_host_pool = rg.k_host_pool;
        args.v_rotg4_host_pool = rg.v_host_pool;
        args.k_rotg4_host_pool_mut = rg.k_host_pool;
        args.v_rotg4_host_pool_mut = rg.v_host_pool;
        args.rotg4_host_page_epoch = rg.host_page_epoch;
        args.k_rotg4_sink_pool = rg.k_sink_pool;
        args.v_rotg4_sink_pool = rg.v_sink_pool;
        args.k_rotg4_sink_pool_mut = rg.k_sink_pool;
        args.v_rotg4_sink_pool_mut = rg.v_sink_pool;
        args.rotg4_page_sink_ids = rg.page_sink_ids;
        args.rotg4_sink_slots = rg.sink_slots;
        args.rotg4_sink_slot_tokens = rg.sink_slot_tokens;
        args.rotg4_num_pages = rg.num_pages;
        args.rotg4_vram_num_pages = rg.vram_num_pages != 0u ? rg.vram_num_pages : rg.num_pages;
        args.rotg4_host_num_pages = rg.host_num_pages;
        args.rotg4_page_tokens = rg.page_tokens;
        args.rotg4_kv_heads = rg.kv_heads;
        args.rotg4_format = rg.format;
        args.far_lru = rg.far_lru;
    } else {
        if (!args.kv_bf16.k_pool || !args.kv_bf16.v_pool ||
            args.kv_bf16.page_tokens == 0u || args.kv_bf16.num_pages == 0u ||
            args.kv_bf16.kv_heads != expected_kv_heads || args.kv_bf16.head_dim != 256u) {
            return miss("incompatible bf16 kv geometry");
        }
    }

    args.gdn_state = ctx.model_state.gdn;
    args.qsa_state = ctx.model_state.qsa;
    if (state::qsa_index_has_scale(args.qsa_state.index_dtype) &&
        args.qsa_state.pooled_scales_base == nullptr) {
        return miss("missing qsa pooled scales");
    }
    args.ple_conv_state_base = ctx.model_state.ple_conv.base;
    args.ple_conv_max_sequences = ctx.model_state.ple_conv.max_sequences;
    args.ple_conv_slot_stride = ctx.model_state.ple_conv.slot_stride;
    args.ple_conv_layer_stride = ctx.model_state.ple_conv.layer_stride;
    args.ple_conv_history_stride = ctx.model_state.ple_conv.history_stride;

    if (!args.gdn_state.conv_base || !args.gdn_state.recurrent_base ||
        args.gdn_state.conv_history_stride < (2u * args.gdn_key_heads + args.gdn_val_heads) * 128u ||
        args.gdn_state.conv_layer_stride < 3ull * args.gdn_state.conv_history_stride ||
        args.gdn_state.recurrent_layer_stride < args.gdn_val_heads * 128ull * 128ull ||
        (p.has_ple && (!args.ple_conv_state_base || args.ple_conv_history_stride < kQwen4FlashNextWidth ||
         args.ple_conv_layer_stride < args.ple_conv_history_stride * kQwen4FlashNextPleConvHist))) {
        return miss("incompatible recurrent state");
    }
    if (is_verify) {
        const uint64_t rows = ctx.actual_rows;
        const uint64_t heads = rows * args.gdn_val_heads;
        if (ctx.spec.gdn_compact.a_layer_stride < heads ||
            ctx.spec.gdn_compact.delta_layer_stride < heads * 128u ||
            ctx.spec.gdn_compact.k_layer_stride < heads * 128u ||
            ctx.spec.gdn_spec_history.conv_row_stride < args.gdn_state.conv_slot_stride ||
            ctx.spec.qsa_spec_history.partial_state_stride < rows * p.qsa_compress_ratio * 128u ||
            ctx.spec.qsa_spec_history.count_state_stride < rows * 2u ||
            (p.has_ple && ctx.spec.ple_conv_history.state_stride <
             rows * args.ple_conv_history_stride * kQwen4FlashNextPleConvHist)) {
            return miss("insufficient verify history");
        }
    }

    args.qsa_compress_ratio = p.qsa_compress_ratio;
    args.qsa_max_blocks = p.qsa_max_blocks;
    args.qsa_top_k = p.qsa_top_k;
    args.qsa_scale = p.qsa_scale;
    {
        const auto ts = ::shelf::kernel::qsa_two_stage_config();
        args.qsa_two_stage = ts.enabled ? 1u : 0u;
        args.qsa_coarse_top_m = ts.coarse_top_m;
        args.qsa_two_stage_min_blocks = ts.min_blocks;
        args.qsa_coarse_lambda_rope = ts.lambda_rope;
        args.qsa_coarse_lambda_nope = ts.lambda_nope;
    }
    args.qsa_scores = entry->dev_qsa_scores;
    args.block_mask = entry->dev_block_mask;
    args.mask_bytes = p.mask_bytes;

    args.ctrl = entry->dev_ctrl;
    args.scratch = scratch;
    args.error_word = ctx.error_word;
    if (use_multi) {
        args.rows = ctx.actual_rows;
        args.verify_ctrl = entry->dev_verify_ctrl;
    }
    if (is_verify) {
        args.ple_conv_history_store = ctx.spec.ple_conv_history.store;
        args.ple_conv_history_state_stride = ctx.spec.ple_conv_history.state_stride;
        args.ple_conv_history_rows = ctx.spec.ple_conv_history.rows;
        args.gdn_conv_history_store = ctx.spec.gdn_spec_history.conv_history;
        args.gdn_conv_history_row_stride = ctx.spec.gdn_spec_history.conv_row_stride;
        args.gdn_conv_history_capture_rows = ctx.spec.gdn_spec_history.capture_rows;
        args.gdn_compact_delta = ctx.spec.gdn_compact.delta;
        args.gdn_compact_k = ctx.spec.gdn_compact.k;
        args.gdn_compact_a = ctx.spec.gdn_compact.a;
        args.gdn_compact_delta_layer_stride = ctx.spec.gdn_compact.delta_layer_stride;
        args.gdn_compact_k_layer_stride = ctx.spec.gdn_compact.k_layer_stride;
        args.gdn_compact_a_layer_stride = ctx.spec.gdn_compact.a_layer_stride;
        args.gdn_defer_state_store = ctx.spec.gdn_compact.defer_state_store;
        args.qsa_partial_history = ctx.spec.qsa_spec_history.partial;
        args.qsa_count_history = ctx.spec.qsa_spec_history.counts;
        args.qsa_history_partial_state_stride = ctx.spec.qsa_spec_history.partial_state_stride;
        args.qsa_history_count_state_stride = ctx.spec.qsa_spec_history.count_state_stride;
        args.qsa_history_rows = ctx.spec.qsa_spec_history.rows;
    }

    if (group != nullptr) {
        auto ready = group->agree_on_megakernel(true);
        if (!ready.ok() || !ready.value()) return ready;
    }
    const hipError_t err = use_multi
        ? launch_qwen4_flashnext_verify_megakernel(args, stream)
        : launch_qwen4_flashnext_megakernel(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error(
            use_multi ? "Qwen3.8-Flash-Next verify megakernel"
                      : "Qwen3.8-Flash-Next decode megakernel",
            hipGetErrorString(err), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    if (perf_stats_enabled()) {
        for (size_t i = 0u; i < p.tail_begin; ++i) {
            record_logical_dispatch(program.dispatches[i].kernel_id);
            record_optimized_dispatch(program.dispatches[i].kernel_id);
            record_optimized_op();
        }
    }
    if (p.direct_mode) {
        Status tail_st = run_qwen4_head_tail_direct(
            ctx.direct_model_state, final_hidden_ptr, kQwen4FlashNextHidden, ctx, stream, group,
            static_cast<int>(ctx.tp_rank));
        if (!tail_st.ok()) return tail_st;
        if (out_tail_begin != nullptr) {
            *out_tail_begin = SIZE_MAX;
        }
        return true;
    }
    if (out_tail_begin != nullptr) {
        *out_tail_begin = p.tail_begin;
        return true;
    }
    Status tail_st = execute_program_range(
        program, ctx, stream, p.tail_begin, program.dispatches.size());
    if (!tail_st.ok()) return tail_st;
    return true;
}

uint32_t qwen4_flashnext_verify_batch_row_budget(uint32_t kv_dtype) noexcept {
    return kv_dtype == static_cast<uint32_t>(KVCacheDType::ROTG4) ? 64u : 0u;
}

Result<bool> try_qwen4_flashnext_megakernel_single(const Program& program,
                                                   HostExecutionContext& ctx,
                                                   hipStream_t stream) {
    return try_qwen4_flashnext_megakernel(program, ctx, stream, nullptr, nullptr);
}

Result<bool> try_qwen4_flashnext_megakernel_tp(const Program& program,
                                               HostExecutionContext& ctx,
                                               hipStream_t stream,
                                               size_t* out_tail_begin,
                                               runtime::TpBarrierHook* group) {
    return try_qwen4_flashnext_megakernel(program, ctx, stream, out_tail_begin, group);
}

}
