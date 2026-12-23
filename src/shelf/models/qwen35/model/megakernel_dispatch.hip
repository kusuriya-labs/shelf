#include <shelf/models/qwen35/model/megakernel_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/models/qwen35/kernels/megakernel.h>
#include <shelf/models/qwen35/model/direct_forward.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace shelf::qwen35 {
using namespace execution;
namespace {

using namespace runtime;
using namespace kernel;

inline constexpr uint32_t kGdnDenseSupportedMaxQHeads = 24u;
inline constexpr uint32_t kQwen35DenseAutoVerifyRowBudget = 45u;
inline constexpr uint32_t kQwen35VerifyMkMaxVisible = 2048u;

bool env_default_on(const char* name) noexcept {
    const char* value = std::getenv(name);
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

bool qwen35_dense_megakernel_enabled() noexcept {
    return execution::current_kernel_mode() == execution::KernelMode::Auto &&
           env_default_on("SHELF_QWEN35_MEGAKERNEL");
}

bool megakernel_linear_supported(const shelf::weights::MatrixWeight& w) noexcept {
    if (w.encoding == shelf::weights::MatrixEncoding::Bf16 ||
        w.encoding == shelf::weights::MatrixEncoding::Exl3) {
        return true;
    }
    if (w.encoding == shelf::weights::MatrixEncoding::Fp8Finegrained) {
        return w.preshuffled &&
               w.k_padded == w.cols &&
               (w.rows & 127u) == 0u &&
               (w.cols & 127u) == 0u &&
               (w.weight_scale_group == 128u || w.weight_scale_group == 64u);
    }
    return false;
}

bool embed_bf16_or_int8w32(const shelf::weights::MatrixWeight& w) noexcept {
    return w.encoding == shelf::weights::MatrixEncoding::Bf16 ||
           w.encoding == shelf::weights::MatrixEncoding::Int8W32;
}

bool lm_head_supported(const shelf::weights::MatrixWeight& w) noexcept {
    return megakernel_linear_supported(w) || w.encoding == shelf::weights::MatrixEncoding::Int8W32;
}

bool weight_encoding_supported(const WeightSlot& w, uint32_t expected_rows,
                               uint32_t expected_cols) noexcept {
    if (w.format == quantization::WeightFormat::Bf16) {
        return w.payload.bf16.data != nullptr && w.payload_dtype == ValueDType::BF16;
    }
    if (w.format == quantization::WeightFormat::Fp8Block128) {
        if ((expected_rows & 127u) != 0u || (expected_cols & 127u) != 0u) return false;
        if (!w.payload.block.preshuffled ||
            w.payload.block.codes == nullptr ||
            w.payload.block.scales == nullptr ||
            (reinterpret_cast<uintptr_t>(w.payload.block.codes) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(w.payload.block.scales) & 3u) != 0u ||
            w.k_padded != expected_cols) {
            return false;
        }
        const uint32_t wsg = w.payload.block.weight_scale_group;
        if (wsg != 128u && wsg != 64u) return false;
        const uint32_t expected_sstride =
            (expected_cols / wsg) * static_cast<uint32_t>(sizeof(float));
        return w.payload.block.storage_scale_stride_bytes == expected_sstride;
    }
    if (w.format == quantization::WeightFormat::Exl3Mul24) {
        if ((expected_rows & 127u) != 0u || (expected_cols & 127u) != 0u) return false;
        if (w.payload.exl3.codes == nullptr || w.payload.exl3.suh == nullptr ||
            w.payload.exl3.svh == nullptr) {
            return false;
        }
        if (w.payload.exl3.exl3_mod4_packed != 0u) return false;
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
    if (w.rows != expected_rows || w.cols != expected_cols || w.experts != 1u) return false;
    if (w.output_col_offset != 0u || w.output_col_total != 0u) return false;
    return weight_encoding_supported(w, expected_rows, expected_cols);
}

bool weight_supported_bf16_only(const WeightSlot& w, uint32_t expected_rows,
                                uint32_t expected_cols) noexcept {
    return w.format == quantization::WeightFormat::Bf16 &&
           w.payload_dtype == ValueDType::BF16 && w.payload.bf16.data != nullptr &&
           w.rows == expected_rows && w.cols == expected_cols && w.experts == 1u &&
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
    if (w.cols != expected_cols || w.rows == 0u || w.experts != 1u) return false;
    if (w.output_col_offset != 0u || w.output_col_total != 0u) return false;
    if (w.format == quantization::WeightFormat::Bf16) {
        if (w.payload_dtype != ValueDType::BF16 || w.payload.bf16.data == nullptr) return false;
        const uint64_t bytes =
            static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(expected_cols) * sizeof(bf16_t);
        return device_buffer_has_bytes(w.payload.bf16.data, bytes);
    }
    if (w.format == quantization::WeightFormat::Int8W32) {
        if (w.payload.block.codes == nullptr || w.payload.block.scales == nullptr ||
            w.k_padded != expected_cols || (expected_cols & 31u) != 0u) {
            return false;
        }
        const uint32_t expected_scale_stride = (expected_cols >> 5u) * 2u;
        const uint32_t code_stride = w.payload.block.codes_row_stride_bytes != 0u
            ? w.payload.block.codes_row_stride_bytes : expected_cols;
        const uint32_t scale_stride = w.payload.block.scale_row_stride_bytes != 0u
            ? w.payload.block.scale_row_stride_bytes : expected_scale_stride;
        if ((w.payload.block.weight_scale_group != 0u && w.payload.block.weight_scale_group != 32u) ||
            code_stride != expected_cols || scale_stride != expected_scale_stride) {
            return false;
        }
        const uint64_t code_bytes = static_cast<uint64_t>(w.rows) * code_stride;
        const uint64_t scale_bytes = static_cast<uint64_t>(w.rows) * scale_stride;
        return device_buffer_has_bytes(w.payload.block.codes, code_bytes) &&
               device_buffer_has_bytes(w.payload.block.scales, scale_bytes);
    }
    return false;
}

bool param_bf16_ok(const HostExecutionContext& ctx, uint32_t idx,
                   uint32_t expected_elems) noexcept {
    if (idx == kNoParameter || idx >= ctx.host_parameter_count) return false;
    const auto& p = ctx.host_parameters[idx];
    return p.device_ptr != nullptr && p.dtype == ValueDType::BF16 && p.elements == expected_elems;
}

bool kv_dtype_supported(uint32_t kv_dtype) noexcept {
    return kv_dtype == static_cast<uint32_t>(KVCacheDType::ROTG4) ||
           kv_dtype == static_cast<uint32_t>(KVCacheDType::FP8_E4M3) ||
           kv_dtype == static_cast<uint32_t>(KVCacheDType::BF16);
}

struct ParsedQwen35Direct {
    uint32_t layer_count = 0u;
    uint32_t gdn_layers = 0u;
    uint32_t attn_layers = 0u;
    uint32_t hidden_size = 0u;
    uint32_t intermediate_size = 0u;
    uint32_t gdn_key_heads = 0u;
    uint32_t gdn_val_heads = 0u;
    uint32_t q_heads = 0u;
    uint32_t kv_heads = 0u;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    uint32_t w_embed = kNoWeight;
    uint32_t tap_count = 0u;
    std::array<GdnDenseLayerDesc, kGdnDenseMaxLayers> layers{};
};

struct Qwen35DenseMegakernelCache {
    struct Entry {
        int device_id = -1;
        const void* direct_model_state = nullptr;
        uint64_t fingerprint = 0u;
        ParsedQwen35Direct parsed{};
        GdnDenseLayerDesc* dev_layers = nullptr;
        GdnDenseCtrl* dev_ctrl = nullptr;
        GdnDenseVerifyCtrl* dev_verify_ctrl = nullptr;
        uint8_t* dev_scratch = nullptr;
        uint8_t* dev_verify_scratch = nullptr;
        ~Entry() {
            if (device_id >= 0) {
                int prev = -1;
                const bool ok = hipGetDevice(&prev) == hipSuccess;
                if (!ok || prev != device_id) (void)hipSetDevice(device_id);
                if (dev_layers != nullptr) (void)hipFree(dev_layers);
                if (dev_ctrl != nullptr) (void)hipFree(dev_ctrl);
                if (dev_verify_ctrl != nullptr) (void)hipFree(dev_verify_ctrl);
                if (dev_scratch != nullptr) (void)hipFree(dev_scratch);
                if (dev_verify_scratch != nullptr) (void)hipFree(dev_verify_scratch);
                if (ok && prev != device_id) (void)hipSetDevice(prev);
            }
        }
    };
    std::mutex mu;
    std::vector<std::unique_ptr<Entry>> entries;
    Entry* last_entry = nullptr;
};

bool parse_qwen35_direct(const HostExecutionContext& ctx,
                         ParsedQwen35Direct& out,
                         const char*& fail_reason) {
    out = ParsedQwen35Direct{};
    fail_reason = nullptr;
    if (ctx.direct_model_state == nullptr || ctx.weights == nullptr ||
        ctx.host_parameters == nullptr) {
        fail_reason = "missing direct model state or tables";
        return false;
    }

    Qwen35DirectMegakernelInfo info{};
    if (!inspect_qwen35_direct_megakernel_info(ctx.direct_model_state, info) || !info.valid) {
        fail_reason = "not a qwen35 direct model state";
        return false;
    }
    if (info.embed_tp_combine || info.vocab_parallel_lm_head) {
        fail_reason = "tp sharded weights unsupported in single-gpu megakernel";
        return false;
    }
    if (info.layer_count == 0u || info.layer_count > kGdnDenseMaxLayers ||
        info.layers.size() != info.layer_count) {
        fail_reason = "layer count out of bounds";
        return false;
    }
    if (info.hidden_size < 128u || info.hidden_size > kGdnDenseMaxHidden ||
        (info.hidden_size & 127u) != 0u ||
        info.intermediate_size < 128u || info.intermediate_size > kGdnDenseMaxInter ||
        (info.intermediate_size & 127u) != 0u) {
        fail_reason = "unsupported hidden/intermediate geometry";
        return false;
    }
    if (info.tap_count > kGdnDenseMaxTaps) {
        fail_reason = "too many hidden taps";
        return false;
    }
    if (info.w_embed >= ctx.weight_count ||
        !weight_supported_embed(ctx.weights[info.w_embed], info.hidden_size)) {
        fail_reason = "unsupported embedding weight";
        return false;
    }
    if (!param_bf16_ok(ctx, info.p_final_norm, info.hidden_size)) {
        fail_reason = "unsupported final norm param";
        return false;
    }
    if (info.gdn_layers > 0u) {
        if (info.gdn_key_heads == 0u || info.gdn_key_heads > kGdnDenseMaxGdnKeyHeads ||
            info.gdn_val_heads < info.gdn_key_heads ||
            info.gdn_val_heads > kGdnDenseMaxGdnValHeads ||
            (info.gdn_val_heads % info.gdn_key_heads) != 0u ||
            info.gdn_key_head_dim != kGdnDenseGdnHeadDim ||
            info.gdn_val_head_dim != kGdnDenseGdnHeadDim ||
            info.gdn_conv_kernel != 4u) {
            fail_reason = "unsupported gdn head geometry";
            return false;
        }
    }
    if (info.attn_layers > 0u) {
        if (info.q_heads == 0u || info.q_heads > kGdnDenseSupportedMaxQHeads ||
            info.kv_heads == 0u || info.kv_heads > kGdnDenseMaxKvHeads ||
            (info.q_heads % info.kv_heads) != 0u ||
            info.head_dim != kGdnDenseHeadDim ||
            info.rotary_dim != kGdnDenseRotaryDim) {
            fail_reason = "unsupported attention head geometry";
            return false;
        }
    }

    const uint32_t H = info.hidden_size;
    const uint32_t Inter = info.intermediate_size;
    const uint32_t gdn_qk = info.gdn_key_heads * kGdnDenseGdnHeadDim;
    const uint32_t gdn_val = info.gdn_val_heads * kGdnDenseGdnHeadDim;
    const uint32_t gdn_qkv = 2u * gdn_qk + gdn_val;
    const uint32_t q_dim = info.q_heads * kGdnDenseHeadDim;
    const uint32_t kv_dim = info.kv_heads * kGdnDenseHeadDim;

    for (uint32_t li = 0u; li < info.layer_count; ++li) {
        const auto& src = info.layers[li];
        auto& ld = out.layers[li];
        ld.is_gdn = src.is_gdn ? 1u : 0u;
        ld.tap_index = src.tap_index < kGdnDenseMaxTaps ? src.tap_index : kGdnDenseNoTap;
        ld.state_index = src.state_index;
        ld.p_input_norm = src.p_input_norm;
        ld.p_post_norm = src.p_post_norm;

        if (!param_bf16_ok(ctx, src.p_input_norm, H) ||
            !param_bf16_ok(ctx, src.p_post_norm, H)) {
            fail_reason = "invalid layer norm param";
            return false;
        }

        if (src.is_gdn) {
            if (src.w_attn0 >= ctx.weight_count || src.w_attn1 >= ctx.weight_count ||
                src.w_attn2 >= ctx.weight_count || src.w_attn3 >= ctx.weight_count ||
                src.w_attn4 >= ctx.weight_count) {
                fail_reason = "gdn weight index out of range";
                return false;
            }
            if (!weight_supported_dense(ctx.weights[src.w_attn0], gdn_qkv, H) ||
                !weight_supported_dense(ctx.weights[src.w_attn1], gdn_val, H) ||
                !weight_supported_bf16_only(ctx.weights[src.w_attn2], info.gdn_val_heads, H) ||
                !weight_supported_bf16_only(ctx.weights[src.w_attn3], info.gdn_val_heads, H) ||
                !weight_supported_dense(ctx.weights[src.w_attn4], H, gdn_val)) {
                fail_reason = "unsupported gdn weight";
                return false;
            }
            if (!param_bf16_ok(ctx, src.p_attn0, gdn_qkv * 4u) ||
                !param_bf16_ok(ctx, src.p_attn1, info.gdn_val_heads) ||
                !param_bf16_ok(ctx, src.p_attn2, info.gdn_val_heads) ||
                !param_bf16_ok(ctx, src.p_attn3, kGdnDenseGdnHeadDim)) {
                fail_reason = "unsupported gdn param";
                return false;
            }
            ld.w_attn0 = src.w_attn0;
            ld.w_attn1 = src.w_attn1;
            ld.w_attn2 = src.w_attn2;
            ld.w_attn3 = src.w_attn3;
            ld.w_attn4 = src.w_attn4;
            ld.p_attn0 = src.p_attn0;
            ld.p_attn1 = src.p_attn1;
            ld.p_attn2 = src.p_attn2;
            ld.p_attn3 = src.p_attn3;
        } else {
            if (src.w_attn0 >= ctx.weight_count || src.w_attn1 >= ctx.weight_count ||
                src.w_attn2 >= ctx.weight_count || src.w_attn3 >= ctx.weight_count) {
                fail_reason = "attn weight index out of range";
                return false;
            }
            if (!weight_supported_dense(ctx.weights[src.w_attn0], 2u * q_dim, H) ||
                !weight_supported_dense(ctx.weights[src.w_attn1], kv_dim, H) ||
                !weight_supported_dense(ctx.weights[src.w_attn2], kv_dim, H) ||
                !weight_supported_dense(ctx.weights[src.w_attn3], H, q_dim)) {
                fail_reason = "unsupported attn weight";
                return false;
            }
            if (!param_bf16_ok(ctx, src.p_attn0, kGdnDenseHeadDim) ||
                !param_bf16_ok(ctx, src.p_attn1, kGdnDenseHeadDim)) {
                fail_reason = "unsupported attn norm param";
                return false;
            }
            ld.w_attn0 = src.w_attn0;
            ld.w_attn1 = src.w_attn1;
            ld.w_attn2 = src.w_attn2;
            ld.w_attn3 = src.w_attn3;
            ld.p_attn0 = src.p_attn0;
            ld.p_attn1 = src.p_attn1;
        }

        if (src.w_mlp_gate >= ctx.weight_count || src.w_mlp_up >= ctx.weight_count ||
            src.w_mlp_down >= ctx.weight_count) {
            fail_reason = "mlp weight index out of range";
            return false;
        }
        if (!weight_supported_dense(ctx.weights[src.w_mlp_gate], Inter, H) ||
            !weight_supported_dense(ctx.weights[src.w_mlp_up], Inter, H) ||
            !weight_supported_dense(ctx.weights[src.w_mlp_down], H, Inter)) {
            fail_reason = "unsupported mlp weight";
            return false;
        }
        ld.w_mlp_gate = src.w_mlp_gate;
        ld.w_mlp_up = src.w_mlp_up;
        ld.w_mlp_down = src.w_mlp_down;
    }

    out.layer_count = info.layer_count;
    out.gdn_layers = info.gdn_layers;
    out.attn_layers = info.attn_layers;
    out.hidden_size = H;
    out.intermediate_size = Inter;
    out.gdn_key_heads = info.gdn_key_heads;
    out.gdn_val_heads = info.gdn_val_heads;
    out.q_heads = info.q_heads;
    out.kv_heads = info.kv_heads;
    out.eps = info.eps;
    out.rope_theta = info.rope_theta;
    out.rope_attention_factor = info.rope_attention_factor;
    out.w_embed = info.w_embed;
    out.tap_count = info.tap_count;
    return true;
}

uint8_t* reusable_scratch_workspace(const HostExecutionContext& ctx,
                                    uint64_t required_bytes) noexcept {
    if (ctx.exl3_accum != nullptr && ctx.exl3_accum_bytes >= required_bytes + 256u) {
        const uintptr_t p = (reinterpret_cast<uintptr_t>(ctx.exl3_accum) + 255u) & ~uintptr_t(255u);
        return reinterpret_cast<uint8_t*>(p);
    }
    if (ctx.exl3_dense != nullptr && ctx.exl3_dense_bytes >= required_bytes + 256u) {
        const uintptr_t p = (reinterpret_cast<uintptr_t>(ctx.exl3_dense) + 255u) & ~uintptr_t(255u);
        return reinterpret_cast<uint8_t*>(p);
    }
    return nullptr;
}

uint64_t compute_program_fingerprint_qwen35(const HostExecutionContext& ctx) noexcept {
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
    auto mix_weight = [&](uint32_t wi) {
        mix(wi);
        if (ctx.weights == nullptr || wi >= ctx.weight_count) return;
        const auto& w = ctx.weights[wi];
        mix(static_cast<uint64_t>(w.format));
        mix(static_cast<uint64_t>(w.rows));
        mix(static_cast<uint64_t>(w.cols));
        mix(static_cast<uint64_t>(w.payload_dtype));
        if (w.format == quantization::WeightFormat::Bf16) {
            mix(reinterpret_cast<uintptr_t>(w.payload.bf16.data));
        } else if (w.format == quantization::WeightFormat::Exl3Mul24) {
            mix(reinterpret_cast<uintptr_t>(w.payload.exl3.codes));
            mix(reinterpret_cast<uintptr_t>(w.payload.exl3.suh));
            mix(reinterpret_cast<uintptr_t>(w.payload.exl3.svh));
            mix(reinterpret_cast<uintptr_t>(w.payload.exl3.rate_blocks));
            mix((static_cast<uint64_t>(w.payload.exl3.ka) << 8u) |
                static_cast<uint64_t>(w.payload.exl3.half_rate));
        } else if (w.format == quantization::WeightFormat::Fp8Block128) {
            mix(reinterpret_cast<uintptr_t>(w.payload.block.codes));
            mix(reinterpret_cast<uintptr_t>(w.payload.block.scales));
            mix((static_cast<uint64_t>(w.payload.block.weight_scale_group) << 32u) |
                static_cast<uint64_t>(w.payload.block.storage_scale_stride_bytes));
            mix(w.payload.block.preshuffled ? 1ull : 0ull);
        } else if (w.format == quantization::WeightFormat::Int8W32) {
            mix(reinterpret_cast<uintptr_t>(w.payload.block.codes));
            mix(reinterpret_cast<uintptr_t>(w.payload.block.scales));
        }
    };
    auto mix_param = [&](uint32_t pi) {
        mix(pi);
        if (ctx.host_parameters == nullptr || pi == kNoParameter ||
            pi >= ctx.host_parameter_count) {
            return;
        }
        const auto& p = ctx.host_parameters[pi];
        mix(reinterpret_cast<uintptr_t>(p.device_ptr));
        mix(p.elements);
        mix(static_cast<uint64_t>(p.dtype));
    };

    mix(reinterpret_cast<uintptr_t>(ctx.direct_model_state));
    mix(ctx.weight_count);
    mix(ctx.host_parameter_count);
    mix(ctx.model_state.kv_dtype);

    Qwen35DirectMegakernelInfo info{};
    if (!inspect_qwen35_direct_megakernel_info(ctx.direct_model_state, info) || !info.valid) {
        return h;
    }
    mix(info.layer_count);
    mix(info.hidden_size);
    mix(info.intermediate_size);
    mix(info.gdn_key_heads);
    mix(info.gdn_val_heads);
    mix(info.q_heads);
    mix(info.kv_heads);
    mix(info.tap_count);
    mix_f32(info.eps);
    mix_f32(info.rope_theta);
    mix_f32(info.rope_attention_factor);
    mix_weight(info.w_embed);
    mix_param(info.p_final_norm);
    for (const auto& l : info.layers) {
        mix(static_cast<uint64_t>(l.is_gdn ? 1u : 0u) |
            (static_cast<uint64_t>(l.tap_index) << 8u) |
            (static_cast<uint64_t>(l.state_index) << 16u));
        mix_param(l.p_input_norm);
        mix_param(l.p_post_norm);
        mix_weight(l.w_attn0);
        mix_weight(l.w_attn1);
        mix_weight(l.w_attn2);
        mix_weight(l.w_attn3);
        if (l.is_gdn) {
            mix_weight(l.w_attn4);
            mix_param(l.p_attn0);
            mix_param(l.p_attn1);
            mix_param(l.p_attn2);
            mix_param(l.p_attn3);
        } else {
            mix_param(l.p_attn0);
            mix_param(l.p_attn1);
        }
        mix_weight(l.w_mlp_gate);
        mix_weight(l.w_mlp_up);
        mix_weight(l.w_mlp_down);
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

Result<Qwen35DenseMegakernelCache::Entry*> get_or_create_entry(
    HostExecutionContext& ctx,
    const char*& fail_reason) {
    if (ctx.custom_decode_cache == nullptr) {
        return Status::invalid_state("qwen35 cache handle missing", __FILE__, __LINE__);
    }
    int dev = 0;
    const hipError_t dev_err = hipGetDevice(&dev);
    if (dev_err != hipSuccess) {
        return Status::hip_error("hipGetDevice", hipGetErrorString(dev_err), __FILE__, __LINE__);
    }

    if (*ctx.custom_decode_cache == nullptr) {
        *ctx.custom_decode_cache = new Qwen35DenseMegakernelCache{};
    }
    auto* cache = static_cast<Qwen35DenseMegakernelCache*>(*ctx.custom_decode_cache);
    const uint64_t fp = compute_program_fingerprint_qwen35(ctx);
    std::lock_guard<std::mutex> lock(cache->mu);
    for (const auto& cur_ptr : cache->entries) {
        const auto& cur = *cur_ptr;
        if (cur.device_id == dev && cur.direct_model_state == ctx.direct_model_state &&
            cur.fingerprint == fp) {
            cache->last_entry = cur_ptr.get();
            return cur_ptr.get();
        }
    }

    ParsedQwen35Direct parsed{};
    if (!parse_qwen35_direct(ctx, parsed, fail_reason)) {
        return nullptr;
    }

    if (cache->entries.size() >= 8u) {
        fail_reason = "qwen35 graph cache capacity";
        return nullptr;
    }
    CaptureRelaxedGuard capture_guard(ctx.capturing_graph);
    auto entry = std::make_unique<Qwen35DenseMegakernelCache::Entry>();
    entry->device_id = dev;
    entry->direct_model_state = ctx.direct_model_state;
    entry->fingerprint = fp;
    entry->parsed = parsed;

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
                           sizeof(GdnDenseLayerDesc) * kGdnDenseMaxLayers,
                           "qwen35 dev_layers");
    if (!st.ok()) return st;
    const hipError_t cp = capture_guard.aux_stream != nullptr
        ? hipMemcpyAsync(entry->dev_layers, parsed.layers.data(),
                         sizeof(GdnDenseLayerDesc) * parsed.layer_count,
                         hipMemcpyHostToDevice, capture_guard.aux_stream)
        : hipMemcpy(entry->dev_layers, parsed.layers.data(),
                    sizeof(GdnDenseLayerDesc) * parsed.layer_count,
                    hipMemcpyHostToDevice);
    if (cp != hipSuccess) {
        return Status::hip_error("qwen35 upload layers", hipGetErrorString(cp),
                                 __FILE__, __LINE__);
    }
    st = alloc_zero(reinterpret_cast<void**>(&entry->dev_ctrl),
                    sizeof(GdnDenseCtrl), "qwen35 dev_ctrl");
    if (!st.ok()) return st;
    if (capture_guard.aux_stream != nullptr) {
        const hipError_t se = hipStreamSynchronize(capture_guard.aux_stream);
        if (se != hipSuccess) {
            return Status::hip_error("qwen35 aux sync", hipGetErrorString(se),
                                     __FILE__, __LINE__);
        }
    }

    Qwen35DenseMegakernelCache::Entry* ptr = entry.get();
    cache->entries.push_back(std::move(entry));
    cache->last_entry = ptr;
    return ptr;
}

Status ensure_qwen35_scratch_allocs(
    Qwen35DenseMegakernelCache* cache,
    Qwen35DenseMegakernelCache::Entry& entry,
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
                               sizeof(GdnDenseVerifyCtrl), "qwen35 dev_verify_ctrl");
        if (!st.ok()) return st;
    }
    if (need_scratch) {
        if (use_multi && entry.dev_verify_scratch == nullptr) {
            Status st = alloc_zero(reinterpret_cast<void**>(&entry.dev_verify_scratch),
                                   kGdnDenseVerifyScratchBytes, "qwen35 dev_verify_scratch");
            if (!st.ok()) return st;
        } else if (!use_multi && entry.dev_scratch == nullptr) {
            Status st = alloc_zero(reinterpret_cast<void**>(&entry.dev_scratch),
                                   kGdnDenseDecodeScratchBytes, "qwen35 dev_scratch");
            if (!st.ok()) return st;
        }
    }
    if (capture_guard.aux_stream != nullptr) {
        const hipError_t se = hipStreamSynchronize(capture_guard.aux_stream);
        if (se != hipSuccess) {
            return Status::hip_error("qwen35 scratch aux sync", hipGetErrorString(se),
                                     __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

}

bool qwen35_dense_megakernel_capable(const Qwen35TextConfig& config,
                                     const Qwen35ModelWeights& weights) noexcept {
    if (config.hidden_size < 128u || config.hidden_size > kGdnDenseMaxHidden ||
        (config.hidden_size & 127u) != 0u) {
        return false;
    }
    if (config.ffn.intermediate_size < 128u || config.ffn.intermediate_size > kGdnDenseMaxInter ||
        (config.ffn.intermediate_size & 127u) != 0u) {
        return false;
    }
    if (config.num_hidden_layers == 0u || config.num_hidden_layers > kGdnDenseMaxLayers ||
        weights.layers.size() != config.num_hidden_layers) {
        return false;
    }
    if (!embed_bf16_or_int8w32(weights.embed_tokens)) return false;
    if (!weights.lm_head_tied && !lm_head_supported(weights.lm_head)) return false;

    bool has_gdn = false;
    bool has_attn = false;
    for (const auto& lw : weights.layers) {
        if (!megakernel_linear_supported(lw.ffn.gate) ||
            !megakernel_linear_supported(lw.ffn.up) ||
            !megakernel_linear_supported(lw.ffn.down)) {
            return false;
        }
        if (lw.is_gdn) {
            has_gdn = true;
            if (!megakernel_linear_supported(lw.attn_in_proj_qkv) ||
                !megakernel_linear_supported(lw.attn_in_proj_z) ||
                lw.attn_in_proj_b.encoding != shelf::weights::MatrixEncoding::Bf16 ||
                lw.attn_in_proj_a.encoding != shelf::weights::MatrixEncoding::Bf16 ||
                !megakernel_linear_supported(lw.attn_out_proj)) {
                return false;
            }
        } else {
            has_attn = true;
            if (!megakernel_linear_supported(lw.attn_q_proj) ||
                !megakernel_linear_supported(lw.attn_k_proj) ||
                !megakernel_linear_supported(lw.attn_v_proj) ||
                !megakernel_linear_supported(lw.attn_o_proj)) {
                return false;
            }
        }
    }

    if (has_gdn) {
        if (config.linear_num_key_heads == 0u ||
            config.linear_num_key_heads > kGdnDenseMaxGdnKeyHeads ||
            config.linear_num_value_heads < config.linear_num_key_heads ||
            config.linear_num_value_heads > kGdnDenseMaxGdnValHeads ||
            (config.linear_num_value_heads % config.linear_num_key_heads) != 0u ||
            config.linear_key_head_dim != kGdnDenseGdnHeadDim ||
            config.linear_value_head_dim != kGdnDenseGdnHeadDim ||
            config.linear_conv_kernel_dim != 4u) {
            return false;
        }
    }
    if (has_attn) {
        const double partial = config.partial_rotary_factor > 0.0f
            ? static_cast<double>(config.partial_rotary_factor) : 0.25;
        const uint32_t rotary_dim = static_cast<uint32_t>(
            static_cast<double>(config.attention_head_dim) * partial);
        if (config.num_attention_heads == 0u ||
            config.num_attention_heads > kGdnDenseSupportedMaxQHeads ||
            config.num_key_value_heads == 0u ||
            config.num_key_value_heads > kGdnDenseMaxKvHeads ||
            (config.num_attention_heads % config.num_key_value_heads) != 0u ||
            config.attention_head_dim != kGdnDenseHeadDim ||
            rotary_dim != kGdnDenseRotaryDim) {
            return false;
        }
    }
    return true;
}

bool qwen35_dense_megakernel_eligible(const HostExecutionContext& ctx) {
    if (ctx.cvec.valid()) return false;
    const bool common_ok =
        qwen35_dense_megakernel_enabled() &&
        ctx.tp_size <= 1u &&
        ctx.tp_rank == 0u &&
        !ctx.tp_active &&
        ctx.num_requests >= 1u &&
        ctx.num_requests <= kGdnDenseVerifyMaxM &&
        ctx.num_prefill_requests == 0u &&
        ctx.splitk_tuning_rows == 0u &&
        ctx.mm_embed_count == 0u &&
        ctx.mm_embed_rows == nullptr &&
        ctx.mm_embeds == nullptr &&
        ctx.mrope_pos_3d == nullptr &&
        ctx.mcu_mtp_tail == nullptr &&
        !ctx.spec.tree_anc_offsets &&
        !ctx.spec.tree_anc_positions &&
        !ctx.spec.tree_committed_end &&
        !ctx.spec.tree_committed_end_rows &&
        !ctx.spec.tree_row_parent &&
        !ctx.value_trace &&
        ctx.layer_override_count == 0u &&
        ctx.cpu_moe == nullptr &&
        (ctx.external_output_count == 0u ||
         (ctx.external_output_count >= 4u &&
          ctx.external_output_count <= 4u + kGdnDenseMaxTaps + 1u)) &&
        ctx.prefix_capture_count == 0u &&
        kv_dtype_supported(ctx.model_state.kv_dtype) &&
        ctx.spec.gdn_spec_history.recurrent_history == nullptr &&
        ctx.spec.gdn_spec_history.recurrent_capture_mask == nullptr &&
        ctx.spec.gdn_compact.force_tree_chunk == 0u;
    if (!common_ok) return false;

    if (ctx.role == ExecutionRole::Decode) {
        const bool has_spec_history =
            ctx.spec.gdn_spec_history.conv_history != nullptr ||
            ctx.spec.gdn_spec_history.capture_rows != 0u ||
            ctx.spec.gdn_compact.delta != nullptr ||
            ctx.spec.gdn_compact.k != nullptr ||
            ctx.spec.gdn_compact.a != nullptr ||
            ctx.spec.gdn_compact.defer_state_store != 0u;
        const bool multi_row_ctx_ok =
            ctx.actual_rows == 1u || ctx.spec.max_visible_tokens < kQwen35VerifyMkMaxVisible;
        return !has_spec_history &&
               multi_row_ctx_ok &&
               ctx.actual_rows >= 1u &&
               ctx.actual_rows <= kGdnDenseVerifyMaxM &&
               ctx.num_decode_requests == ctx.actual_rows &&
               ctx.num_requests == ctx.actual_rows &&
               ctx.num_verify_requests == 0u &&
               ctx.attention_tuning_rows == 0u &&
               (ctx.actual_rows == 1u
                    ? gdn_dense_megakernel_supported()
                    : gdn_dense_verify_megakernel_supported());
    }
    if (ctx.role == ExecutionRole::Verify) {
        const bool verify_ctx_ok = ctx.spec.max_visible_tokens < kQwen35VerifyMkMaxVisible;
        return verify_ctx_ok &&
               ctx.actual_rows >= 2u &&
               ctx.actual_rows <= kGdnDenseVerifyMaxM &&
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
               gdn_dense_verify_megakernel_supported();
    }
    return false;
}

uint64_t qwen35_dense_megakernel_program_fingerprint(
    const HostExecutionContext& ctx) noexcept {
    return compute_program_fingerprint_qwen35(ctx);
}

bool qwen35_dense_megakernel_graph_compatible(
    const HostExecutionContext& ctx,
    uint64_t program_fingerprint) {
    if (!qwen35_dense_megakernel_eligible(ctx)) return false;
    if (ctx.direct_model_state == nullptr || ctx.weights == nullptr ||
        ctx.host_parameters == nullptr) {
        return false;
    }
    if (ctx.custom_decode_cache != nullptr && *ctx.custom_decode_cache != nullptr) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) {
            auto* cache = static_cast<Qwen35DenseMegakernelCache*>(*ctx.custom_decode_cache);
            std::lock_guard<std::mutex> lock(cache->mu);
            for (const auto& cur_ptr : cache->entries) {
                const auto& cur = *cur_ptr;
                if (cur.device_id == dev && cur.direct_model_state == ctx.direct_model_state &&
                    cur.fingerprint == program_fingerprint) {
                    return true;
                }
            }
        }
    }
    ParsedQwen35Direct parsed{};
    const char* fail_reason = nullptr;
    return parse_qwen35_direct(ctx, parsed, fail_reason);
}

Status destroy_qwen35_dense_megakernel_cache_opaque(void* opaque) noexcept {
    if (opaque == nullptr) return Status::make_ok();
    auto* cache = static_cast<Qwen35DenseMegakernelCache*>(opaque);
    delete cache;
    return Status::make_ok();
}

Result<bool> try_qwen35_dense_megakernel_single(
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (!qwen35_dense_megakernel_eligible(ctx)) return false;
    if (ctx.external_input_count < 1u || !ctx.external_inputs || !ctx.external_inputs[0] ||
        ctx.external_output_count < 4u || !ctx.external_outputs || !ctx.external_outputs[3] ||
        !ctx.weights || !ctx.device_weights || !ctx.host_parameters || !ctx.parameters ||
        !ctx.row_positions || !ctx.row_sequence_slots || !ctx.error_word) {
        return false;
    }

    const char* fail_reason = nullptr;
    auto entry_res = get_or_create_entry(ctx, fail_reason);
    if (!entry_res.ok()) return entry_res.status();
    Qwen35DenseMegakernelCache::Entry* entry = entry_res.value();
    if (entry == nullptr) return false;

    const ParsedQwen35Direct& p = entry->parsed;
    auto* token_hidden_out = static_cast<bf16_t*>(ctx.external_outputs[3]);

    std::array<bf16_t*, kGdnDenseMaxTaps> tap_ptrs{};
    if (!ctx.skip_target_taps && p.tap_count > 0u) {
        if (ctx.external_output_count < 4u + p.tap_count) {
            return false;
        }
        for (uint32_t t = 0u; t < p.tap_count; ++t) {
            void* tap_ptr = ctx.external_outputs[4u + t];
            if (tap_ptr == nullptr) return false;
            tap_ptrs[t] = static_cast<bf16_t*>(tap_ptr);
        }
    }

    const bool is_verify = (ctx.role == ExecutionRole::Verify);
    const bool use_multi = is_verify || (ctx.actual_rows >= 2u);
    const uint64_t req_scratch = use_multi ? kGdnDenseVerifyScratchBytes : kGdnDenseDecodeScratchBytes;
    uint8_t* scratch = reusable_scratch_workspace(ctx, req_scratch);
    Status sc_st = ensure_qwen35_scratch_allocs(
        static_cast<Qwen35DenseMegakernelCache*>(*ctx.custom_decode_cache), *entry,
        use_multi, scratch == nullptr, ctx.capturing_graph);
    if (!sc_st.ok()) return sc_st;
    if (scratch == nullptr) {
        scratch = use_multi ? entry->dev_verify_scratch : entry->dev_scratch;
    }

    GdnDenseMegakernelArgs args{};
    args.layers = entry->dev_layers;
    args.layer_count = p.layer_count;
    args.hidden_size = p.hidden_size;
    args.intermediate_size = p.intermediate_size;
    args.gdn_key_heads = p.gdn_key_heads;
    args.gdn_val_heads = p.gdn_val_heads;
    args.q_heads = p.q_heads;
    args.kv_heads = p.kv_heads;
    args.eps = p.eps;
    args.rope_theta = p.rope_theta;
    args.rope_attention_factor = p.rope_attention_factor;
    if (ctx.rope_inv_freq != nullptr && ctx.rope_table_count > 0u && ctx.rope_table_stride >= 32u) {
        args.rope_has_inv_freq = 1u;
        args.rope_inv_freq = ctx.rope_inv_freq;
    }

    args.w_embed = p.w_embed;
    args.weights = ctx.device_weights;
    args.params = ctx.parameters;
    args.token_ids = static_cast<const int32_t*>(ctx.external_inputs[0]);
    args.final_hidden_out = token_hidden_out;
    for (uint32_t t = 0u; t < p.tap_count; ++t) {
        args.tap_outputs[t] = tap_ptrs[t];
    }

    args.positions = ctx.row_positions;
    args.rope_positions = ctx.rope_positions;
    args.slots = ctx.row_sequence_slots;
    args.table = ctx.model_state.block_table;

    args.kv_dtype = static_cast<KVCacheDType>(ctx.model_state.kv_dtype);
    args.kv_bf16 = ctx.model_state.kv_bf16;
    args.kv_fp8 = ctx.model_state.kv_fp8;
    if (p.attn_layers > 0u) {
        if (args.kv_dtype == KVCacheDType::ROTG4) {
            const auto& rg = ctx.model_state.kv_rotg4;
            if (!rg.k_pool || !rg.v_pool || rg.page_tokens == 0u || rg.num_pages == 0u ||
                rg.kv_heads != p.kv_heads || rg.head_dim != kGdnDenseHeadDim ||
                rg.num_attention_layers < p.attn_layers ||
                !rotg4_format_valid(rg.format) ||
                (rg.host_num_pages != 0u && (!rg.k_host_pool || !rg.v_host_pool)) ||
                (rg.vram_num_pages != 0u &&
                 static_cast<uint64_t>(rg.vram_num_pages) + rg.host_num_pages != rg.num_pages)) {
                return false;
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
            const auto& k = args.kv_fp8;
            if (!k.k_pool || !k.v_pool || !k.k_scale_pool || !k.v_scale_pool ||
                k.page_tokens == 0u || k.num_pages == 0u ||
                k.kv_heads != p.kv_heads || k.head_dim != kGdnDenseHeadDim ||
                k.num_attention_layers < p.attn_layers) {
                return false;
            }
        } else {
            const auto& k = args.kv_bf16;
            if (!k.k_pool || !k.v_pool || k.page_tokens == 0u || k.num_pages == 0u ||
                k.kv_heads != p.kv_heads || k.head_dim != kGdnDenseHeadDim ||
                k.num_attention_layers < p.attn_layers) {
                return false;
            }
        }
    }

    args.gdn_state = ctx.model_state.gdn;
    if (p.gdn_layers > 0u) {
        if (!args.gdn_state.conv_base || !args.gdn_state.recurrent_base ||
            args.gdn_state.conv_history_stride <
                (2u * p.gdn_key_heads + p.gdn_val_heads) * kGdnDenseGdnHeadDim ||
            args.gdn_state.conv_layer_stride < 3ull * args.gdn_state.conv_history_stride ||
            args.gdn_state.recurrent_layer_stride <
                static_cast<uint64_t>(p.gdn_val_heads) * kGdnDenseGdnHeadDim * kGdnDenseGdnHeadDim) {
            return false;
        }
        if (is_verify) {
            const uint64_t rows = ctx.actual_rows;
            const uint64_t heads = rows * p.gdn_val_heads;
            if (ctx.spec.gdn_compact.a_layer_stride < heads ||
                ctx.spec.gdn_compact.delta_layer_stride < heads * kGdnDenseGdnHeadDim ||
                ctx.spec.gdn_compact.k_layer_stride < heads * kGdnDenseGdnHeadDim ||
                ctx.spec.gdn_spec_history.conv_row_stride < args.gdn_state.conv_slot_stride) {
                return false;
            }
        }
    }

    args.ctrl = entry->dev_ctrl;
    args.scratch = scratch;
    args.error_word = ctx.error_word;
    args.rows = ctx.actual_rows;
    if (use_multi) {
        args.verify_ctrl = entry->dev_verify_ctrl;
    }
    if (is_verify) {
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
    }

    const hipError_t err = use_multi
        ? launch_gdn_dense_verify_megakernel(args, stream)
        : launch_gdn_dense_megakernel(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error(
            use_multi ? "Qwen3.5 Dense verify megakernel"
                      : "Qwen3.5 Dense decode megakernel",
            hipGetErrorString(err), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    if (perf_stats_enabled()) {
        record_optimized_op();
    }
    Status tail_st = run_qwen35_direct_tail(
        ctx.direct_model_state, token_hidden_out, ctx, stream);
    if (!tail_st.ok()) return tail_st;
    return true;
}

uint32_t qwen35_dense_verify_batch_row_budget(uint32_t kv_dtype) noexcept {
    return kv_dtype_supported(kv_dtype) && qwen35_dense_megakernel_enabled()
        ? kQwen35DenseAutoVerifyRowBudget : 0u;
}

}
