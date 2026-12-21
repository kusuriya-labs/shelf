#include <shelf/models/qwen4/model/megakernel_dispatch.h>
#include <shelf/models/qwen4/model/direct_forward.h>
#include "mcu_batch_decode.h"
#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include "mcu_mtp_verify.h"
#include "mcu_tp_p2p.h"

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/kernels/arch/qsa/qsa.h>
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
#include <string_view>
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

bool weight_encoding_supported(const WeightSlot& w, uint32_t expected_rows, uint32_t expected_cols) noexcept {
    if (w.format == quantization::WeightFormat::Bf16) {
        return w.payload.bf16.data != nullptr && w.payload_dtype == ValueDType::BF16;
    }
    if (w.format == quantization::WeightFormat::Exl3Mul24) {
        if ((expected_rows & 127u) != 0u || (expected_cols & 127u) != 0u) return false;
        if (w.payload.exl3.codes == nullptr || w.payload.exl3.suh == nullptr ||
            w.payload.exl3.svh == nullptr) return false;
        if (w.payload.exl3.ka == 0u)
            return !w.payload.exl3.half_rate && w.payload.exl3.rate_blocks != nullptr;
        const uint32_t rate_x2 = 2u * w.payload.exl3.ka + static_cast<uint32_t>(w.payload.exl3.half_rate);
        return rate_x2 >= 2u && rate_x2 <= 16u;
    }
    return false;
}

bool weight_supported_dense(const WeightSlot& w, uint32_t expected_rows, uint32_t expected_cols) noexcept {
    if (w.rows != expected_rows || w.cols != expected_cols) return false;
    if (w.output_col_offset != 0u || w.output_col_total != 0u) return false;
    return weight_encoding_supported(w, expected_rows, expected_cols);
}

bool weight_supported_hc(const WeightSlot& w, uint32_t expected_rows, uint32_t expected_cols) noexcept {
    if (w.rows != expected_rows || w.cols != expected_cols) return false;
    if (w.output_col_offset != 0u || w.output_col_total != 0u) return false;
    if (w.format == quantization::WeightFormat::Int8W32) {
        const uint32_t expected_scale_stride = (expected_cols >> 5u) * 2u;
        return w.payload.block.codes != nullptr && w.payload.block.scales != nullptr &&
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

bool weight_supported_bf16_only(const WeightSlot& w, uint32_t expected_rows, uint32_t expected_cols) noexcept {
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

bool weight_supported_grouped(const WeightSlot& w, uint32_t expected_experts,
                              uint32_t expected_rows, uint32_t expected_cols) noexcept {
    if (w.experts != expected_experts || w.rows != expected_rows || w.cols != expected_cols) return false;
    return weight_encoding_supported(w, expected_rows, expected_cols);
}

bool param_bf16_ok(const HostExecutionContext& ctx, uint32_t idx, uint32_t expected_elems) noexcept {
    if (idx >= ctx.host_parameter_count || !ctx.host_parameters) return false;
    const auto& p = ctx.host_parameters[idx];
    return p.dtype == ValueDType::BF16 && p.elements == expected_elems && p.device_ptr != nullptr;
}

struct ParsedQwen4_35bProgram {
    std::array<Qwen4_35bLayerDesc, kQwen4_35bLayers> layers{};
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
    uint32_t qsa_compress_ratio = kQwen4_35bIdxCompress;
    uint32_t qsa_max_blocks = 0;
    uint32_t qsa_top_k = kQwen4_35bIdxTopK;
    uint32_t mask_bytes = 0;
    float qsa_scale = 0.0f;

    uint32_t final_hidden_slot = 0;
    uint32_t wide_hidden_slot = 0;
    bool emit_wide_hidden = false;
    std::array<uint32_t, kQwen4_35bMaxTaps> tap_slots{};
    std::array<uint32_t, kQwen4_35bMaxTaps> tap_ext_slots{};
    uint32_t tap_count = 0;
    uint32_t moe_inter = kQwen4_35bMoeInter;
    size_t tail_begin = 0;
    bool from_direct = false;
    uint32_t w_lm_head = kNoWeight;
};

static bool batch_weights_supported(const ParsedQwen4_35bProgram& p,
                                    const HostExecutionContext& ctx) noexcept {
    using Format = quantization::WeightFormat;
    auto projection = [&](uint32_t idx, bool allow_bf16 = false, bool allow_i8 = false) {
        if (idx >= ctx.weight_count) return false;
        const auto& w = ctx.weights[idx];
        if (w.format == Format::Bf16) return allow_bf16;
        if (w.format == Format::Int8W32) return allow_i8;
        if (w.format != Format::Exl3Mul24) return false;
        const auto& ex = w.payload.exl3;
        return ex.half_rate == 0u && ex.rate_blocks == nullptr &&
               (ex.ka == 4u || ex.ka == 5u || ex.ka == 6u);
    };
    if (!projection(p.w_mixer_down, true, true) || !projection(p.w_mixer_up, true, true)) return false;
    for (uint32_t i = 0; i < p.layer_count; ++i) {
        const auto& l = p.layers[i];
        if (!projection(l.w_attn_hc_down, true, true) || !projection(l.w_attn_hc_up, true, true) ||
            !projection(l.w_mlp_hc_down, true, true) || !projection(l.w_mlp_hc_up, true, true) ||
            !projection(l.w_attn0) || !projection(l.w_attn1) || !projection(l.w_attn4) ||
            (!l.is_gdn && (!projection(l.w_attn2) || !projection(l.w_attn3))) ||
            (l.has_ple && (!projection(l.w_ple_key, true) || !projection(l.w_ple_val, true))) ||
            !projection(l.w_gate_experts) || !projection(l.w_up_experts) || !projection(l.w_down_experts) ||
            l.w_shared_gate == kNoWeight || !projection(l.w_shared_gate_proj) ||
            !projection(l.w_shared_up_proj) || !projection(l.w_shared_down_proj)) return false;
    }
    return true;
}

}

struct Qwen4_35bMegakernelCache {
    struct Entry {
        int device_id = -1;
        const Program* program = nullptr;
        const DispatchBinding* dispatches_data = nullptr;
        uint64_t dispatch_count = 0;
        uint64_t fingerprint = 0;
        ParsedQwen4_35bProgram parsed{};
        Qwen4_35bLayerDesc* dev_layers = nullptr;
        Qwen4_35bCtrl* dev_ctrl = nullptr;
        uint8_t* dev_scratch = nullptr;
        Qwen4_35bVerifyCtrl* dev_verify_ctrl = nullptr;
        uint8_t* dev_verify_scratch = nullptr;
        uint8_t* dev_block_mask = nullptr;
        float* dev_qsa_scores = nullptr;
        Qwen4_35bTp4P2p tp4_cached{};
        bool tp4_bound = false;

        Status release_allocs() noexcept {
            Status first_err = Status::make_ok();
            auto free_one = [&](auto*& p, const char* what) {
                if (p != nullptr) {
                    const hipError_t err = hipFree(p);
                    p = nullptr;
                    if (err != hipSuccess && first_err.ok()) {
                        first_err = Status::hip_error(what, hipGetErrorString(err), __FILE__, __LINE__);
                    }
                }
            };
            free_one(dev_layers, "qwen4_35b free dev_layers");
            free_one(dev_ctrl, "qwen4_35b free dev_ctrl");
            free_one(dev_scratch, "qwen4_35b free dev_scratch");
            free_one(dev_verify_ctrl, "qwen4_35b free dev_verify_ctrl");
            free_one(dev_verify_scratch, "qwen4_35b free dev_verify_scratch");
            free_one(dev_block_mask, "qwen4_35b free dev_block_mask");
            free_one(dev_qsa_scores, "qwen4_35b free dev_qsa_scores");
            return first_err;
        }

        ~Entry() {
            (void)release_allocs();
        }
    };

    std::mutex mu;
    std::vector<std::unique_ptr<Entry>> entries;
    Entry* last_entry = nullptr;
    void* mcu_batch_runtime = nullptr;
    uint64_t mcu_batch_steps = 0u;
};

namespace {



uint8_t* verify_workspace(const HostExecutionContext& ctx) noexcept {
    static_assert(kQwen4_35bVerifyTotalFixedScratchBytes + 255u <= execution::kDecodeAttnPartialBytes);
    const auto base = reinterpret_cast<uintptr_t>(ctx.workspace);
    const auto addr = reinterpret_cast<uintptr_t>(ctx.decode_attn_partials);
    if (ctx.tp_size > 1u || ctx.tp_active || base == 0u || addr < base) return nullptr;
    const auto offset = addr - base;
    if (offset > ctx.workspace_bytes) return nullptr;
    const auto padding = (uintptr_t{0} - addr) & 255u;
    const uint64_t available = std::min<uint64_t>(ctx.decode_attn_partial_bytes,
                                                  ctx.workspace_bytes - offset);
    if (available < padding + kQwen4_35bVerifyTotalFixedScratchBytes) return nullptr;
    return ctx.decode_attn_partials + padding;
}

uint64_t compute_program_fingerprint(const Program& program, const HostExecutionContext& ctx) noexcept {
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
    mix(static_cast<uint64_t>(program.row_bucket));
    mix(static_cast<uint64_t>(program.execution_class));
    mix(reinterpret_cast<uintptr_t>(ctx.direct_model_state));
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
    mix(reinterpret_cast<uintptr_t>(verify_workspace(ctx)));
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
        mix(op.activation_kp);
        mix(op.activation_max_rows);
        mix(op.activation_code_stride);
        mix(op.activation_scale_stride);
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
            } else {
                mix(reinterpret_cast<uintptr_t>(w.payload.block.codes));
                mix(reinterpret_cast<uintptr_t>(w.payload.block.scales));
                mix(reinterpret_cast<uintptr_t>(w.payload.block.row_ref));
                mix(w.payload.block.row_ref_exact ? 1u : 0u);
                mix(w.payload.block.preshuffled ? 1u : 0u);
                mix(w.payload.block.weight_scale_group);
                mix(w.payload.block.codes_row_stride_bytes);
                mix(w.payload.block.scale_row_stride_bytes);
                mix(w.payload.block.storage_scale_stride_bytes);
                mix(w.payload.block.codes_batch_stride_bytes);
                mix(w.payload.block.scales_batch_stride_bytes);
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

bool parse_qwen4_35b_direct(
    const HostExecutionContext& ctx,
    ParsedQwen4_35bProgram& out,
    const char*& fail_reason) {
    auto fail = [&](const char* reason) -> bool {
        fail_reason = reason;
        return false;
    };
    Qwen4DirectMegakernelInfo info{};
    if (!inspect_qwen4_direct_megakernel_info(ctx.direct_model_state, info) || !info.valid) {
        return fail("not a qwen4 direct model");
    }
    if (info.use_loop || info.has_host_experts ||
        info.hc != kQwen4_35bHc || info.hidden != kQwen4_35bHidden ||
        info.lowrank != kQwen4_35bLowrank || info.experts != kQwen4_35bExperts ||
        info.top_k != kQwen4_35bTopK || info.layer_count == 0u ||
        info.layer_count > kQwen4_35bLayers ||
        info.head_dim != kQwen4_35bHeadDim || info.rotary_dim != kQwen4_35bRotaryDim ||
        info.qsa_heads != kQwen4_35bIdxHeads || info.qsa_head_dim != kQwen4_35bIdxHeadDim ||
        info.qsa_compress_ratio != kQwen4_35bIdxCompress ||
        info.gdn_key_head_dim != kQwen4_35bGdnHeadDim ||
        info.gdn_val_head_dim != kQwen4_35bGdnHeadDim ||
        info.gdn_conv_kernel != 4u || info.tap_ext_slots.size() > kQwen4_35bMaxTaps) {
        return fail("qwen4_35b direct geometry mismatch");
    }
    const uint32_t tp_size = (ctx.tp_size == 4u) ? 4u : ((ctx.tp_size == 2u) ? 2u : 1u);
    const uint32_t expected_gdn_val_heads = kQwen4_35bGdnValHeads / tp_size;
    const uint32_t expected_gdn_key_heads = kQwen4_35bGdnKeyHeads / tp_size;
    const uint32_t expected_q_heads = kQwen4_35bQHeads / tp_size;
    const uint32_t expected_kv_heads = (tp_size == 1u) ? 2u : 1u;
    const uint32_t expected_gdn_key_feat = expected_gdn_key_heads * kQwen4_35bGdnHeadDim;
    const uint32_t expected_gdn_val_feat = expected_gdn_val_heads * kQwen4_35bGdnHeadDim;
    const uint32_t expected_gdn_conv_dim = 2u * expected_gdn_key_feat + expected_gdn_val_feat;
    const uint32_t expected_q_feat = expected_q_heads * kQwen4_35bHeadDim;
    const uint32_t expected_kv_feat = expected_kv_heads * kQwen4_35bHeadDim;
    const uint32_t expected_moe_inter = kQwen4_35bMoeInter / tp_size;
    const uint32_t expected_shared_inter = kQwen4_35bSharedInter / tp_size;
    if (info.gdn_key_heads != expected_gdn_key_heads ||
        info.gdn_val_heads != expected_gdn_val_heads ||
        info.q_heads != expected_q_heads || info.kv_heads != expected_kv_heads ||
        info.local_intermediate != expected_moe_inter) {
        return fail("qwen4_35b direct tp head/moe mismatch");
    }
    if (!ctx.weights || !ctx.host_parameters ||
        info.w_embed >= ctx.weight_count || info.w_lm_head >= ctx.weight_count ||
        info.w_mixer_down >= ctx.weight_count || info.w_mixer_up >= ctx.weight_count ||
        info.p_mixer_norm >= ctx.host_parameter_count) {
        return fail("qwen4_35b direct weight/param index out of range");
    }
    if (!weight_supported_embed(ctx.weights[info.w_embed], kQwen4_35bHidden) ||
        !weight_supported_hc(ctx.weights[info.w_mixer_down], kQwen4_35bLowrank, kQwen4_35bWidth) ||
        !weight_supported_hc(ctx.weights[info.w_mixer_up], kQwen4_35bWidth, kQwen4_35bLowrank) ||
        !param_bf16_ok(ctx, info.p_mixer_norm, kQwen4_35bWidth)) {
        return fail("qwen4_35b direct embed/mixer unsupported");
    }

    out = ParsedQwen4_35bProgram{};
    out.from_direct = true;
    out.layer_count = info.layer_count;
    out.eps = info.eps;
    out.rope_theta = info.rope_theta;
    out.rope_attention_factor = info.rope_attention_factor;
    out.rope_table_index = 0u;
    out.has_rope_meta = true;
    out.w_embed = info.w_embed;
    out.w_lm_head = info.w_lm_head;
    out.w_mixer_down = info.w_mixer_down;
    out.w_mixer_up = info.w_mixer_up;
    out.p_mixer_norm = info.p_mixer_norm;
    out.has_ple = info.has_ple;
    out.qsa_compress_ratio = info.qsa_compress_ratio;
    out.qsa_max_blocks = info.qsa_max_blocks;
    out.qsa_top_k = info.qsa_top_k;
    out.mask_bytes = info.mask_bytes;
    out.qsa_scale = info.qsa_scale;
    out.emit_wide_hidden = info.emit_wide_hidden;
    out.tap_count = static_cast<uint32_t>(info.tap_ext_slots.size());
    for (uint32_t t = 0u; t < out.tap_count; ++t) {
        out.tap_ext_slots[t] = info.tap_ext_slots[t];
    }
    out.moe_inter = expected_moe_inter;

    for (uint32_t i = 0u; i < info.layer_count; ++i) {
        const auto& sl = info.layers[i];
        auto& dl = out.layers[i];
        dl.is_gdn = sl.is_gdn ? 1u : 0u;
        dl.has_ple = sl.has_ple ? 1u : 0u;
        dl.tap_index = sl.tap_index;
        dl.state_index = sl.state_index;
        dl.ple_state_index = sl.ple_state_index;
        dl.w_attn_hc_down = sl.w_attn_hc_down;
        dl.w_attn_hc_up = sl.w_attn_hc_up;
        dl.w_attn_hc_inject = sl.w_attn_hc_inject;
        dl.p_attn_hc_norm = sl.p_attn_hc_norm;
        dl.w_mlp_hc_down = sl.w_mlp_hc_down;
        dl.w_mlp_hc_up = sl.w_mlp_hc_up;
        dl.w_mlp_hc_inject = sl.w_mlp_hc_inject;
        dl.p_mlp_hc_norm = sl.p_mlp_hc_norm;
        if (dl.w_attn_hc_down >= ctx.weight_count || dl.w_attn_hc_up >= ctx.weight_count ||
            dl.w_attn_hc_inject >= ctx.weight_count || dl.w_mlp_hc_down >= ctx.weight_count ||
            dl.w_mlp_hc_up >= ctx.weight_count || dl.w_mlp_hc_inject >= ctx.weight_count ||
            !weight_supported_hc(ctx.weights[dl.w_attn_hc_down], kQwen4_35bLowrank, kQwen4_35bWidth) ||
            !weight_supported_hc(ctx.weights[dl.w_attn_hc_up], kQwen4_35bWidth, kQwen4_35bLowrank) ||
            !weight_supported_bf16_only(ctx.weights[dl.w_attn_hc_inject], kQwen4_35bHc, kQwen4_35bWidth) ||
            !param_bf16_ok(ctx, dl.p_attn_hc_norm, kQwen4_35bWidth) ||
            !weight_supported_hc(ctx.weights[dl.w_mlp_hc_down], kQwen4_35bLowrank, kQwen4_35bWidth) ||
            !weight_supported_hc(ctx.weights[dl.w_mlp_hc_up], kQwen4_35bWidth, kQwen4_35bLowrank) ||
            !weight_supported_bf16_only(ctx.weights[dl.w_mlp_hc_inject], kQwen4_35bHc, kQwen4_35bWidth) ||
            !param_bf16_ok(ctx, dl.p_mlp_hc_norm, kQwen4_35bWidth)) {
            return fail("qwen4_35b direct hc unsupported");
        }
        if (sl.has_ple) {
            dl.w_ple_key = sl.w_ple_key;
            dl.w_ple_val = sl.w_ple_val;
            dl.p_ple_norm_key = sl.p_ple_norm_key;
            dl.p_ple_norm_query = sl.p_ple_norm_query;
            dl.p_ple_norm_conv = sl.p_ple_norm_conv;
            dl.p_ple_conv = sl.p_ple_conv;
            if (dl.w_ple_key >= ctx.weight_count || dl.w_ple_val >= ctx.weight_count ||
                !weight_supported_dense(ctx.weights[dl.w_ple_key], kQwen4_35bWidth, kQwen4_35bPleEmbedDim) ||
                !weight_supported_dense(ctx.weights[dl.w_ple_val], kQwen4_35bHidden, kQwen4_35bPleEmbedDim) ||
                !param_bf16_ok(ctx, dl.p_ple_norm_key, kQwen4_35bWidth) ||
                !param_bf16_ok(ctx, dl.p_ple_norm_query, kQwen4_35bWidth) ||
                !param_bf16_ok(ctx, dl.p_ple_norm_conv, kQwen4_35bWidth) ||
                !param_bf16_ok(ctx, dl.p_ple_conv, kQwen4_35bWidth * 4u)) {
                return fail("qwen4_35b direct ple unsupported");
            }
        }
        dl.w_attn0 = sl.w_attn0;
        dl.w_attn1 = sl.w_attn1;
        dl.w_attn2 = sl.w_attn2;
        dl.w_attn3 = sl.w_attn3;
        dl.w_attn4 = sl.w_attn4;
        dl.p_attn0 = sl.p_attn0;
        dl.p_attn1 = sl.p_attn1;
        dl.p_attn2 = sl.p_attn2;
        dl.p_attn3 = sl.p_attn3;
        if (dl.w_attn0 >= ctx.weight_count || dl.w_attn1 >= ctx.weight_count ||
            dl.w_attn2 >= ctx.weight_count || dl.w_attn3 >= ctx.weight_count ||
            dl.w_attn4 >= ctx.weight_count) {
            return fail("qwen4_35b direct attn weight out of range");
        }
        if (sl.is_gdn) {
            if (!weight_supported_dense(ctx.weights[dl.w_attn0], expected_gdn_conv_dim, kQwen4_35bHidden) ||
                !weight_supported_dense(ctx.weights[dl.w_attn1], expected_gdn_val_feat, kQwen4_35bHidden) ||
                !weight_supported_bf16_only(ctx.weights[dl.w_attn2], expected_gdn_val_heads, kQwen4_35bHidden) ||
                !weight_supported_bf16_only(ctx.weights[dl.w_attn3], expected_gdn_val_heads, kQwen4_35bHidden) ||
                !weight_supported_dense(ctx.weights[dl.w_attn4], kQwen4_35bHidden, expected_gdn_val_feat) ||
                !param_bf16_ok(ctx, dl.p_attn0, expected_gdn_conv_dim * 4u) ||
                !param_bf16_ok(ctx, dl.p_attn3, kQwen4_35bGdnHeadDim) ||
                dl.p_attn1 >= ctx.host_parameter_count || dl.p_attn2 >= ctx.host_parameter_count) {
                return fail("qwen4_35b direct gdn unsupported");
            }
        } else {
            const uint32_t idx_qk_rows = kQwen4_35bIdxHeads * kQwen4_35bIdxHeadDim + kQwen4_35bIdxHeadDim;
            if (!weight_supported_dense(ctx.weights[dl.w_attn0], 2u * expected_q_feat, kQwen4_35bHidden) ||
                !weight_supported_dense(ctx.weights[dl.w_attn1], expected_kv_feat, kQwen4_35bHidden) ||
                !weight_supported_dense(ctx.weights[dl.w_attn2], expected_kv_feat, kQwen4_35bHidden) ||
                !weight_supported_dense(ctx.weights[dl.w_attn3], kQwen4_35bHidden, expected_q_feat) ||
                !weight_supported_dense(ctx.weights[dl.w_attn4], idx_qk_rows, kQwen4_35bHidden) ||
                !param_bf16_ok(ctx, dl.p_attn0, kQwen4_35bHeadDim) ||
                !param_bf16_ok(ctx, dl.p_attn1, kQwen4_35bHeadDim) ||
                !param_bf16_ok(ctx, dl.p_attn2, kQwen4_35bIdxHeadDim) ||
                !param_bf16_ok(ctx, dl.p_attn3, kQwen4_35bIdxHeadDim)) {
                return fail("qwen4_35b direct qsa unsupported");
            }
        }
        dl.w_router = sl.w_router;
        dl.w_shared_gate = sl.w_shared_gate;
        dl.w_shared_gate_proj = sl.w_shared_gate_proj;
        dl.w_shared_up_proj = sl.w_shared_up_proj;
        dl.w_shared_down_proj = sl.w_shared_down_proj;
        dl.w_gate_experts = sl.w_gate_experts;
        dl.w_up_experts = sl.w_up_experts;
        dl.w_down_experts = sl.w_down_experts;
        if (dl.w_router >= ctx.weight_count || dl.w_gate_experts >= ctx.weight_count ||
            dl.w_up_experts >= ctx.weight_count || dl.w_down_experts >= ctx.weight_count ||
            !weight_supported_bf16_only(ctx.weights[dl.w_router], kQwen4_35bExperts, kQwen4_35bHidden) ||
            !weight_supported_grouped(ctx.weights[dl.w_gate_experts], kQwen4_35bExperts, expected_moe_inter, kQwen4_35bHidden) ||
            !weight_supported_grouped(ctx.weights[dl.w_up_experts], kQwen4_35bExperts, expected_moe_inter, kQwen4_35bHidden) ||
            !weight_supported_grouped(ctx.weights[dl.w_down_experts], kQwen4_35bExperts, kQwen4_35bHidden, expected_moe_inter)) {
            return fail("qwen4_35b direct moe unsupported");
        }
        if (dl.w_shared_gate != kNoWeight) {
            if (dl.w_shared_gate >= ctx.weight_count ||
                dl.w_shared_gate_proj >= ctx.weight_count ||
                dl.w_shared_up_proj >= ctx.weight_count ||
                dl.w_shared_down_proj >= ctx.weight_count ||
                !weight_supported_bf16_only(ctx.weights[dl.w_shared_gate], 1u, kQwen4_35bHidden) ||
                !weight_supported_dense(ctx.weights[dl.w_shared_gate_proj], expected_shared_inter, kQwen4_35bHidden) ||
                !weight_supported_dense(ctx.weights[dl.w_shared_up_proj], expected_shared_inter, kQwen4_35bHidden) ||
                !weight_supported_dense(ctx.weights[dl.w_shared_down_proj], kQwen4_35bHidden, expected_shared_inter)) {
                return fail("qwen4_35b direct shared moe unsupported");
            }
        }
    }
    return true;
}

Result<Qwen4_35bMegakernelCache::Entry*> get_or_create_entry(
    const Program& program,
    HostExecutionContext& ctx,
    const char*& fail_reason,
    size_t& fail_offset) {
    if (ctx.custom_decode_cache == nullptr) {
        return Status::invalid_state("qwen4_35b cache handle missing", __FILE__, __LINE__);
    }
    int dev = 0;
    const hipError_t dev_err = hipGetDevice(&dev);
    if (dev_err != hipSuccess) {
        return Status::hip_error("hipGetDevice", hipGetErrorString(dev_err), __FILE__, __LINE__);
    }

    if (*ctx.custom_decode_cache == nullptr) {
        *ctx.custom_decode_cache = new Qwen4_35bMegakernelCache{};
    }
    Qwen4_35bMegakernelCache* cache = static_cast<Qwen4_35bMegakernelCache*>(*ctx.custom_decode_cache);
    const uint64_t fp = compute_program_fingerprint(program, ctx);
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

    if (ctx.direct_model_state == nullptr) return nullptr;
    ParsedQwen4_35bProgram parsed{};
    if (!parse_qwen4_35b_direct(ctx, parsed, fail_reason)) {
        return nullptr;
    }
    (void)fail_offset;

    std::vector<std::unique_ptr<Qwen4_35bMegakernelCache::Entry>> stale;
    if (cache->entries.size() >= 8u ||
        (!cache->entries.empty() && cache->entries.front()->device_id != dev)) {
        stale = std::move(cache->entries);
        cache->last_entry = nullptr;
    }
    CaptureRelaxedGuard capture_guard(ctx.capturing_graph);
    if (!stale.empty()) {
        for (auto& s : stale) {
            if (s != nullptr) {
                const Status free_st = s->release_allocs();
                if (!free_st.ok()) return free_st;
            }
        }
        stale.clear();
    }

    auto entry = std::make_unique<Qwen4_35bMegakernelCache::Entry>();
    entry->device_id = dev;
    entry->program = &program;
    entry->dispatches_data = program.dispatches.data();
    entry->dispatch_count = program.dispatches.size();
    entry->fingerprint = fp;
    entry->parsed = parsed;

    const size_t mask_alloc = std::max<size_t>(4096u, parsed.mask_bytes);
    const size_t scores_alloc = std::max<size_t>(4096u, static_cast<size_t>(parsed.qsa_max_blocks)) * sizeof(float);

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
                           sizeof(Qwen4_35bLayerDesc) * kQwen4_35bLayers, "qwen4_35b dev_layers");
    if (!st.ok()) return st;
    const hipError_t cp = capture_guard.aux_stream != nullptr
        ? hipMemcpyAsync(entry->dev_layers, parsed.layers.data(),
                         sizeof(Qwen4_35bLayerDesc) * parsed.layer_count,
                         hipMemcpyHostToDevice, capture_guard.aux_stream)
        : hipMemcpy(entry->dev_layers, parsed.layers.data(),
                    sizeof(Qwen4_35bLayerDesc) * parsed.layer_count,
                    hipMemcpyHostToDevice);
    if (cp != hipSuccess) {
        return Status::hip_error("qwen4_35b upload layers", hipGetErrorString(cp), __FILE__, __LINE__);
    }
    st = alloc_zero(reinterpret_cast<void**>(&entry->dev_ctrl), sizeof(Qwen4_35bCtrl), "qwen4_35b dev_ctrl");
    if (!st.ok()) return st;
    st = alloc_zero(reinterpret_cast<void**>(&entry->dev_scratch), kQwen4_35bTotalFixedScratchBytes,
                    "qwen4_35b dev_scratch");
    if (!st.ok()) return st;
    st = alloc_zero(reinterpret_cast<void**>(&entry->dev_block_mask), mask_alloc, "qwen4_35b block_mask");
    if (!st.ok()) return st;
    st = alloc_zero(reinterpret_cast<void**>(&entry->dev_qsa_scores), scores_alloc, "qwen4_35b qsa_scores");
    if (!st.ok()) return st;
    if (capture_guard.aux_stream != nullptr) {
        const hipError_t se = hipStreamSynchronize(capture_guard.aux_stream);
        if (se != hipSuccess) {
            return Status::hip_error("qwen4_35b aux sync", hipGetErrorString(se), __FILE__, __LINE__);
        }
    }

    Qwen4_35bMegakernelCache::Entry* ptr = entry.get();
    cache->entries.push_back(std::move(entry));
    cache->last_entry = ptr;
    return ptr;
}

Status ensure_qwen4_35b_verify_allocs(
    Qwen4_35bMegakernelCache* cache,
    Qwen4_35bMegakernelCache::Entry& entry,
    bool need_scratch, bool capturing_graph) noexcept {
    if (entry.dev_verify_ctrl != nullptr && (!need_scratch || entry.dev_verify_scratch != nullptr)) {
        return Status::make_ok();
    }
    std::lock_guard<std::mutex> lock(cache->mu);
    if (entry.dev_verify_ctrl != nullptr && (!need_scratch || entry.dev_verify_scratch != nullptr)) {
        return Status::make_ok();
    }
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
    if (entry.dev_verify_ctrl == nullptr) {
        Status st = alloc_zero(reinterpret_cast<void**>(&entry.dev_verify_ctrl),
                               sizeof(Qwen4_35bVerifyCtrl), "qwen4_35b dev_verify_ctrl");
        if (!st.ok()) return st;
    }
    if (need_scratch && entry.dev_verify_scratch == nullptr) {
        Status st = alloc_zero(reinterpret_cast<void**>(&entry.dev_verify_scratch),
                               kQwen4_35bVerifyTotalFixedScratchBytes, "qwen4_35b dev_verify_scratch");
        if (!st.ok()) return st;
    }
    if (capture_guard.aux_stream != nullptr) {
        const hipError_t se = hipStreamSynchronize(capture_guard.aux_stream);
        if (se != hipSuccess) {
            return Status::hip_error("qwen4_35b verify aux sync", hipGetErrorString(se), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

}  // namespace

Status release_qwen4_35b_mcu_batch(void* opaque) noexcept {
    auto* cache = static_cast<Qwen4_35bMegakernelCache*>(opaque);
    return cache ? pause_qwen4_35b_mcu_batch_decode(cache->mcu_batch_runtime)
                 : Status::make_ok();
}

Status copy_qwen4_35b_megakernel_last_block_mask(
    const Qwen4_35bMegakernelCache* cache,
    void* dst,
    size_t bytes,
    hipStream_t stream) noexcept {
    if (cache == nullptr || cache->last_entry == nullptr || cache->last_entry->dev_block_mask == nullptr) {
        return Status::invalid_state("qwen4_35b megakernel block mask unavailable", __FILE__, __LINE__);
    }
    if (dst == nullptr && bytes > 0u) {
        return Status::invalid_argument("destination pointer is null", __FILE__, __LINE__);
    }
    if (bytes > cache->last_entry->parsed.mask_bytes) {
        return Status::invalid_argument("requested mask bytes exceed parsed mask size", __FILE__, __LINE__);
    }
    if (bytes == 0u) return Status::make_ok();
    const hipError_t err = hipMemcpyAsync(
        dst, cache->last_entry->dev_block_mask, bytes, hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("copy qwen4_35b block_mask", hipGetErrorString(err), __FILE__, __LINE__);
    }
    const hipError_t sy = hipStreamSynchronize(stream);
    if (sy != hipSuccess) {
        return Status::hip_error("sync qwen4_35b block_mask", hipGetErrorString(sy), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status destroy_qwen4_35b_megakernel_cache(Qwen4_35bMegakernelCache* cache) noexcept {
    if (cache == nullptr) return Status::make_ok();
    Status st = shutdown_qwen4_35b_mcu_batch_decode(cache->mcu_batch_runtime);
    if (cache->mcu_batch_runtime) return st;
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

uint64_t qwen4_35b_mcu_batch_steps(const Qwen4_35bMegakernelCache* cache) noexcept {
    return cache ? cache->mcu_batch_steps : 0u;
}

Status destroy_qwen4_35b_megakernel_cache_opaque(void* cache) noexcept {
    return destroy_qwen4_35b_megakernel_cache(static_cast<Qwen4_35bMegakernelCache*>(cache));
}

uint64_t qwen4_35b_megakernel_program_fingerprint(
    const Program& program,
    const HostExecutionContext& ctx) noexcept {
    return compute_program_fingerprint(program, ctx);
}

bool qwen4_35b_megakernel_graph_compatible(
    const Program& program,
    const HostExecutionContext& ctx,
    uint64_t program_fingerprint) {
    if (mcu_batch_decode_eligible(ctx)) {
        return false;
    }
    if (!qwen4_35b_megakernel_eligible(ctx)) {
        return false;
    }
    if (ctx.direct_model_state == nullptr) return false;
    if (ctx.custom_decode_cache != nullptr && *ctx.custom_decode_cache != nullptr) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) {
            Qwen4_35bMegakernelCache* cache = static_cast<Qwen4_35bMegakernelCache*>(*ctx.custom_decode_cache);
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
    ParsedQwen4_35bProgram parsed{};
    const char* fail_reason = nullptr;
    return parse_qwen4_35b_direct(ctx, parsed, fail_reason);
}

static bool qwen4_35b_megakernel_enabled() {
    const char* kernel_mode = std::getenv("SHELF_QWEN35_KERNEL_MODE");
    const bool kernel_mode_auto =
        kernel_mode == nullptr || kernel_mode[0] == '\0' || std::strcmp(kernel_mode, "auto") == 0;
    return kernel_mode_auto && env_default_on("SHELF_QWEN4_35B_MEGAKERNEL");
}

uint32_t qwen4_35b_verify_batch_row_budget(uint32_t kv_dtype) noexcept {
    return kv_dtype == static_cast<uint32_t>(KVCacheDType::ROTG4) &&
           qwen4_35b_megakernel_enabled()
        ? kQwen4_35bVerifyMaxM : 0u;
}

bool qwen4_35b_megakernel_eligible(const HostExecutionContext& ctx) {
    if (ctx.tp_size == 2u && ctx.actual_rows >= 1u &&
        ctx.actual_rows <= runtime::gpu_mcu::kMcuP2pMaxRows &&
        ctx.tp_fg4_seq != nullptr && ctx.tp_fg4_aborted != nullptr && mcu_tp_p2p_enabled()) {
        return false;
    }
    if (ctx.actual_rows > 1u && ctx.tp_size <= 1u && ctx.mcu_mtp_tail == nullptr &&
        mcu_mtp_verify_resident_active()) {
        return false;
    }
    const bool is_rotg4 =
        ctx.model_state.kv_dtype == static_cast<uint32_t>(KVCacheDType::ROTG4);
    const bool is_mcu_fp8 =
        (mcu_mtp_verify_enabled() && ctx.mcu_mtp_tail != nullptr &&
         ctx.model_state.kv_dtype == static_cast<uint32_t>(KVCacheDType::FP8_E4M3)) ||
        (mcu_batch_decode_eligible(ctx) &&
         ctx.model_state.kv_dtype == static_cast<uint32_t>(KVCacheDType::FP8_E4M3));
    const bool kv_ok =
        ctx.model_state.kv_dtype == static_cast<uint32_t>(KVCacheDType::BF16) || is_rotg4 || is_mcu_fp8;
    const uint32_t max_multi_rows = is_rotg4 ? kQwen4_35bVerifyMaxM : 16u;
    const bool tp4_ok =
        ctx.tp_size == 4u && ctx.tp_rank < 4u && !ctx.tp_active &&
        ctx.tp_fg4_seq != nullptr && ctx.tp_fg4_aborted != nullptr &&
        ctx.tp_fg4_inbox[0] != nullptr && ctx.tp_fg4_inbox[1] != nullptr &&
        ctx.tp_fg4_inbox[2] != nullptr && ctx.tp_fg4_inbox[3] != nullptr &&
        ctx.tp_fg4_flags[0] != nullptr && ctx.tp_fg4_flags[1] != nullptr &&
        ctx.tp_fg4_flags[2] != nullptr && ctx.tp_fg4_flags[3] != nullptr;
    const bool tp_ok =
        (ctx.tp_size <= 1u && !ctx.tp_active) ||
        (ctx.tp_size == 2u && !ctx.tp_active &&
         ctx.tp_fg_my_inbox != nullptr && ctx.tp_fg_peer_inbox != nullptr &&
         ctx.tp_fg_my_flags != nullptr && ctx.tp_fg_peer_flags != nullptr &&
         ctx.tp_fg4_aborted != nullptr) ||
        tp4_ok;
    const bool common_ok =
        qwen4_35b_megakernel_enabled() &&
        ctx.num_requests >= 1u &&
        ctx.num_requests <= max_multi_rows &&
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
          ctx.external_output_count <= 4u + kQwen4_35bMaxTaps + 1u)) &&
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
        return !has_spec_history &&
               ctx.actual_rows >= 1u &&
               ctx.num_decode_requests == ctx.actual_rows &&
               ctx.num_requests == ctx.actual_rows &&
               ctx.num_verify_requests == 0u &&
               ctx.attention_tuning_rows == 0u &&
               (ctx.actual_rows == 1u
                    ? qwen4_35b_megakernel_supported(ctx.cvec.valid())
                    : (!ctx.cvec.valid() &&
                       ctx.actual_rows <= max_multi_rows &&
                       qwen4_35b_verify_megakernel_supported()));
    }
    if (ctx.role == ExecutionRole::Verify) {
        if (ctx.cvec.valid()) return false;
        const uint32_t max_verify_rows = is_rotg4 ? kQwen4_35bVerifyMaxM : 8u;
        return
               ctx.actual_rows >= 2u &&
               ctx.actual_rows <= max_verify_rows &&
               ctx.num_decode_requests == 0u &&
               ctx.num_verify_requests >= 1u &&
               ctx.num_verify_requests <= max_verify_rows &&
               ctx.num_requests == ctx.num_verify_requests &&
               (ctx.attention_tuning_rows == 0u || ctx.attention_tuning_rows == 1u) &&
               ctx.spec.gdn_compact.defer_state_store != 0u &&
               ctx.spec.gdn_compact.delta != nullptr &&
               ctx.spec.gdn_compact.k != nullptr &&
               ctx.spec.gdn_compact.a != nullptr &&
               ctx.spec.gdn_spec_history.conv_history != nullptr &&
               ctx.spec.gdn_spec_history.capture_rows != 0u &&
               ctx.spec.ple_conv_history.store != nullptr &&
               ctx.spec.ple_conv_history.rows != 0u &&
               ctx.spec.qsa_spec_history.partial != nullptr &&
               ctx.spec.qsa_spec_history.counts != nullptr &&
               ctx.spec.qsa_spec_history.rows != 0u &&
               qwen4_35b_verify_megakernel_supported();
    }
    return false;
}

Result<bool> try_qwen4_35b_megakernel(const Program& program, HostExecutionContext& ctx,
                                      hipStream_t stream, size_t* out_tail_begin,
                                      runtime::TpBarrierHook* group) {
    auto release_batch = [&]() -> Status {
        auto* cache = ctx.custom_decode_cache
            ? static_cast<Qwen4_35bMegakernelCache*>(*ctx.custom_decode_cache) : nullptr;
        if (!cache || !cache->mcu_batch_runtime) return Status::make_ok();
        if (ctx.capturing_graph) {
            return Status::invalid_state("resident MCU during graph capture", __FILE__, __LINE__);
        }
        return release_qwen4_35b_mcu_batch(cache);
    };
    const auto miss = [group, &release_batch](const char*, size_t = 0u) -> Result<bool> {
        if (const auto st = release_batch(); !st.ok()) return st;
        if (group != nullptr) return group->agree_on_megakernel(false);
        return false;
    };

    if (!qwen4_35b_megakernel_eligible(ctx)) {
        return miss("ineligible batch/env/kv");
    }
    if (ctx.custom_decode_cache == nullptr) {
        return miss("missing qwen4_35b cache handle");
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
    Qwen4_35bMegakernelCache::Entry* entry = entry_res.value();
    if (entry == nullptr) {
        return miss(fail_reason ? fail_reason : "program pattern mismatch", fail_offset);
    }

    const ParsedQwen4_35bProgram& p = entry->parsed;
    if (p.has_ple && (ctx.external_input_count < 2u || !ctx.external_inputs[1])) {
        return miss("missing ple external input");
    }
    if (!ctx.model_state.qsa.pooled_base || !ctx.model_state.qsa.partial_base ||
        !ctx.model_state.qsa.pool_count_base || !ctx.model_state.qsa.partial_count_base ||
        ctx.model_state.qsa.max_sequences == 0u ||
        ctx.model_state.qsa.head_dim != kQwen4_35bIdxHeadDim ||
        ctx.model_state.qsa.compress_ratio != p.qsa_compress_ratio ||
        ctx.model_state.qsa.max_blocks != p.qsa_max_blocks) {
        return miss("incompatible qsa state pool geometry");
    }

    uint64_t visible_bound = ctx.spec.max_visible_tokens;
    if (visible_bound == 0u) {
        const auto& state = ctx.model_state;
        const uint32_t page_tokens = state.kv_dtype == static_cast<uint32_t>(KVCacheDType::ROTG4)
            ? state.kv_rotg4.page_tokens
            : (state.kv_dtype == static_cast<uint32_t>(KVCacheDType::FP8_E4M3)
                   ? state.kv_fp8.page_tokens : state.kv_bf16.page_tokens);
        visible_bound = static_cast<uint64_t>(state.block_table.block_table_stride) * page_tokens;
    }
    if (visible_bound == 0u || visible_bound > ctx.model_state.qsa.token_capacity()) {
        return Status::invalid_state("QSA key pool does not cover max visible tokens", __FILE__, __LINE__);
    }

    bf16_t* final_hidden_ptr = nullptr;
    bf16_t* wide_hidden_ptr = nullptr;
    std::array<bf16_t*, kQwen4_35bMaxTaps> tap_ptrs{};
    if (p.from_direct) {
        if (ctx.external_output_count < 4u || !ctx.external_outputs || !ctx.external_outputs[3]) {
            return miss("missing direct final hidden output");
        }
        final_hidden_ptr = static_cast<bf16_t*>(ctx.external_outputs[3]);
        if (p.emit_wide_hidden) {
            const uint32_t wide_ext_slot = 4u + p.tap_count;
            if (ctx.external_output_count <= wide_ext_slot || !ctx.external_outputs[wide_ext_slot]) {
                return miss("missing direct wide hidden external output");
            }
            wide_hidden_ptr = static_cast<bf16_t*>(ctx.external_outputs[wide_ext_slot]);
        }
        for (uint32_t t = 0u; t < p.tap_count; ++t) {
            const uint32_t ext_slot = p.tap_ext_slots[t];
            if (ctx.external_output_count <= ext_slot || !ctx.external_outputs[ext_slot]) {
                return miss("missing direct hidden tap external output");
            }
            tap_ptrs[t] = static_cast<bf16_t*>(ctx.external_outputs[ext_slot]);
        }
    } else {
        auto hidden_res = resolve_host_value(program, ValueId{p.final_hidden_slot}, ctx);
        if (!hidden_res.ok()) return hidden_res.status();
        const auto& hv = hidden_res.value();
        if (!hv.ptr || hv.dtype != ValueDType::BF16 || hv.feature_count != kQwen4_35bHidden ||
            hv.row_stride != kQwen4_35bHidden || hv.row_domain != ValueRowDomain::TOKEN_ROWS) {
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
            if (!wv.ptr || wv.dtype != ValueDType::BF16 || wv.feature_count != kQwen4_35bWidth ||
                wv.row_stride != kQwen4_35bWidth || wv.row_domain != ValueRowDomain::TOKEN_ROWS) {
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
            if (!tv.ptr || tv.dtype != ValueDType::BF16 || tv.feature_count != kQwen4_35bHidden ||
                tv.row_stride != kQwen4_35bHidden || tv.row_domain != ValueRowDomain::TOKEN_ROWS) {
                return miss("incompatible hidden tap output");
            }
            tap_ptrs[t] = static_cast<bf16_t*>(tv.ptr);
        }
    }

    const bool is_verify = (ctx.role == ExecutionRole::Verify);
    const bool mcu_batch_try = !is_verify &&
                               (group == nullptr || ctx.tp_size == 2u) &&
                               mcu_batch_decode_eligible(ctx) && batch_weights_supported(p, ctx);
    const bool use_multi = is_verify || (ctx.actual_rows >= 2u);
    const bool need_verify_ws = use_multi || mcu_batch_try;
    uint8_t* scratch = entry->dev_scratch;
    if (need_verify_ws) {
        scratch = verify_workspace(ctx);
        Status v_st = ensure_qwen4_35b_verify_allocs(
            static_cast<Qwen4_35bMegakernelCache*>(*ctx.custom_decode_cache), *entry,
            scratch == nullptr, ctx.capturing_graph);
        if (!v_st.ok()) return v_st;
        if (scratch == nullptr) scratch = entry->dev_verify_scratch;
    }

    Qwen4_35bMegakernelArgs args{};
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

    args.tp_size = (ctx.tp_size == 4u) ? 4u : ((ctx.tp_size == 2u) ? 2u : 1u);
    args.tp_rank = ctx.tp_rank;
    const uint32_t expected_kv_heads = (args.tp_size == 1u) ? 2u : 1u;
    args.gdn_val_heads = kQwen4_35bGdnValHeads / args.tp_size;
    args.gdn_key_heads = kQwen4_35bGdnKeyHeads / args.tp_size;
    args.qsa_num_heads = kQwen4_35bQHeads / args.tp_size;
    args.qsa_kv_heads = expected_kv_heads;
    args.moe_inter = p.moe_inter;
    args.fg_my_inbox = ctx.tp_fg_my_inbox;
    args.fg_peer_inbox = ctx.tp_fg_peer_inbox;
    args.fg_my_flags = ctx.tp_fg_my_flags;
    args.fg_peer_flags = ctx.tp_fg_peer_flags;
    args.fg_aborted = ctx.tp_fg4_aborted;
    if (args.tp_size == 4u) {
        if (ctx.tp_fg4_seq == nullptr) return miss("missing tp4 fg4_seq");
        Qwen4_35bTp4P2p tp4{};
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (ctx.tp_fg4_inbox[r] == nullptr || ctx.tp_fg4_flags[r] == nullptr ||
                (reinterpret_cast<uintptr_t>(ctx.tp_fg4_inbox[r]) & 15u) != 0u) {
                return miss("invalid tp4 fg4 p2p pointer");
            }
            tp4.inbox[r] = ctx.tp_fg4_inbox[r];
            tp4.flags[r] = ctx.tp_fg4_flags[r];
        }
        tp4.seq = ctx.tp_fg4_seq;
        const bool same = entry->tp4_bound &&
            std::memcmp(&entry->tp4_cached, &tp4, sizeof(tp4)) == 0;
        if (!same) {
            hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
            hipError_t err = hipStreamIsCapturing(stream, &cap);
            hipStream_t aux = nullptr;
            if (err == hipSuccess && cap != hipStreamCaptureStatusNone) {
                err = hipStreamCreateWithFlags(&aux, hipStreamNonBlocking);
            }
            if (err == hipSuccess) {
                const hipStream_t upload = aux != nullptr ? aux : stream;
                err = hipMemcpyAsync(&entry->dev_ctrl->tp4, &tp4, sizeof(tp4), hipMemcpyHostToDevice, upload);
                if (err == hipSuccess) err = hipStreamSynchronize(upload);
            }
            if (aux != nullptr) {
                const hipError_t cleanup = hipStreamDestroy(aux);
                if (err == hipSuccess) err = cleanup;
            }
            if (err != hipSuccess) {
                return Status::hip_error("qwen4_35b upload tp4 p2p",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            entry->tp4_cached = tp4;
            entry->tp4_bound = true;
        }
    }

    args.kv_dtype = static_cast<KVCacheDType>(ctx.model_state.kv_dtype);
    args.kv_bf16 = ctx.model_state.kv_bf16;
    if (args.kv_dtype == KVCacheDType::ROTG4) {
        const auto& rg = ctx.model_state.kv_rotg4;
        if (!rg.k_pool || !rg.v_pool || rg.kv_heads != expected_kv_heads || rg.head_dim != 256u) {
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
    } else if (args.kv_dtype == KVCacheDType::FP8_E4M3) {
        const auto& fp8 = ctx.model_state.kv_fp8;
        const bool fp8_mcu_ok =
            (mcu_mtp_verify_enabled() && ctx.mcu_mtp_tail != nullptr) || mcu_batch_try;
        if (!fp8_mcu_ok ||
            !fp8.k_pool || !fp8.v_pool || !fp8.k_scale_pool || !fp8.v_scale_pool ||
            fp8.kv_heads != expected_kv_heads || fp8.head_dim != 256u) {
            return miss("incompatible fp8 kv geometry");
        }
        args.k_rotg4_pool_mut = reinterpret_cast<uint8_t*>(fp8.k_pool);
        args.v_rotg4_pool_mut = reinterpret_cast<uint8_t*>(fp8.v_pool);
        args.k_rotg4_host_pool_mut = reinterpret_cast<uint8_t*>(fp8.k_scale_pool);
        args.v_rotg4_host_pool_mut = reinterpret_cast<uint8_t*>(fp8.v_scale_pool);
        args.rotg4_num_pages = fp8.num_pages;
        args.rotg4_page_tokens = fp8.page_tokens;
        args.rotg4_kv_heads = fp8.kv_heads;
    } else {
        if (!args.kv_bf16.k_pool || !args.kv_bf16.v_pool ||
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
    if (need_verify_ws) {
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

    if (!mcu_batch_try) {
        if (const auto st = release_batch(); !st.ok()) return st;
    }
    const WeightSlot* direct_lm_w =
        (p.from_direct && p.w_lm_head < ctx.weight_count) ? &ctx.weights[p.w_lm_head] : nullptr;
    if (ctx.mcu_mtp_tail != nullptr) {
        if (!is_verify || group != nullptr || out_tail_begin != nullptr) return false;
        const bf16_t* direct_qsa_k_norms[16]{};
        uint32_t direct_qsa_k_norm_count = 0u;
        if (p.from_direct && ctx.host_parameters != nullptr) {
            for (uint32_t i = 0u; i < p.layer_count && direct_qsa_k_norm_count < 16u; ++i) {
                if (!p.layers[i].is_gdn && p.layers[i].p_attn3 < ctx.host_parameter_count) {
                    direct_qsa_k_norms[direct_qsa_k_norm_count++] =
                        static_cast<const bf16_t*>(ctx.host_parameters[p.layers[i].p_attn3].device_ptr);
                }
            }
        }
        return try_launch_qwen4_35b_mcu_mtp_verify(
            program, p.tail_begin, args, ctx, stream,
            direct_lm_w,
            p.from_direct ? direct_qsa_k_norms : nullptr,
            direct_qsa_k_norm_count);
    }
    if (mcu_batch_try) {
        auto* cache = static_cast<Qwen4_35bMegakernelCache*>(*ctx.custom_decode_cache);
        bool tail_executed = false;
        auto mcu_res = try_launch_qwen4_35b_mcu_batch_decode(
            program, p.tail_begin, args, ctx, stream, cache->mcu_batch_runtime, tail_executed,
            group, direct_lm_w);
        if (!mcu_res.ok() || !mcu_res.value()) {
            if (const auto st = release_batch(); !st.ok()) return st;
            if (!mcu_res.ok()) return mcu_res.status();
            if (group != nullptr) return false;
        }
        if (mcu_res.value()) {
            const uint32_t burst_steps =
                (ctx.mcu_batch_burst != nullptr && ctx.mcu_batch_burst->executed &&
                 ctx.mcu_batch_burst->steps_executed > 0u)
                    ? ctx.mcu_batch_burst->steps_executed
                    : 1u;
            cache->mcu_batch_steps += burst_steps;
            if (!tail_executed) {
                Status tail_st = run_qwen4_head_tail_direct(
                    ctx.direct_model_state, args.final_hidden_out, kQwen4_35bHidden,
                    ctx, stream, group, static_cast<int>(ctx.tp_rank));
                if (!tail_st.ok()) return tail_st;
            }
            if (out_tail_begin != nullptr) *out_tail_begin = SIZE_MAX;
            return true;
        }
        if (!use_multi) {
            args.scratch = entry->dev_scratch;
            args.verify_ctrl = nullptr;
        }
    }
    if (args.kv_dtype == KVCacheDType::FP8_E4M3) return false;

    if (group != nullptr) {
        auto ready = group->agree_on_megakernel(true);
        if (!ready.ok() || !ready.value()) return ready;
    }
    Qwen4_35bCvecArgs cvec{};
    if (ctx.cvec.valid() && ctx.cvec.hidden == kQwen4_35bHidden) {
        cvec = {ctx.cvec.dirs, ctx.cvec.scales, ctx.cvec.num_layers};
    }
    const hipError_t err = use_multi
        ? launch_qwen4_35b_verify_megakernel(args, stream)
        : launch_qwen4_35b_megakernel(args, stream, cvec);
    if (err != hipSuccess) {
        return Status::hip_error(
            use_multi ? "Qwen4-35B verify megakernel" : "Qwen4-35B decode megakernel",
            hipGetErrorString(err), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    Status tail_st = run_qwen4_head_tail_direct(
        ctx.direct_model_state, args.final_hidden_out, kQwen4_35bHidden,
        ctx, stream, group, static_cast<int>(ctx.tp_rank));
    if (!tail_st.ok()) return tail_st;
    if (out_tail_begin != nullptr) *out_tail_begin = SIZE_MAX;
    return true;
}

Result<bool> try_qwen4_35b_megakernel_single(const Program& program,
                                             HostExecutionContext& ctx,
                                             hipStream_t stream) {
    return try_qwen4_35b_megakernel(program, ctx, stream, nullptr, nullptr);
}

Result<bool> try_qwen4_35b_megakernel_tp(const Program& program,
                                         HostExecutionContext& ctx,
                                         hipStream_t stream,
                                         size_t* out_tail_begin,
                                         runtime::TpBarrierHook* group) {
    return try_qwen4_35b_megakernel(program, ctx, stream, out_tail_begin, group);
}

}
