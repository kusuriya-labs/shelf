#include <shelf/models/qwen35/model/direct_forward.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/kernels/fused/exl3/producer_rotate.h>
#include <shelf/kernels/fused/exl3/producer_rotate_rows.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/workspace.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/models/common/geometry_check.h>
#include <shelf/models/common/weight_slot.h>
#include <shelf/models/qwen35/model/gated_attention_geometry.h>
#include <shelf/models/qwen35/model/gdn_geometry.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace shelf::qwen35 {
namespace {

namespace RT = ::shelf::runtime;
using namespace ::shelf::execution;
using ::shelf::models::checked_double;
using ::shelf::models::checked_product;
using ::shelf::models::checked_u32;
using ::shelf::models::make_weight_slot;
using ::shelf::models::validate_matrix;
using MW = ::shelf::weights::MatrixWeight;

struct LoraPairSlot {
    uint32_t w_a = RT::kNoWeight;
    uint32_t w_b = RT::kNoWeight;
    std::vector<uint32_t> gates;
    float coda_scale = 2.0f;
    uint32_t rank = 0u;
};

struct LoraExecSpec {
    uint32_t w_a = RT::kNoWeight;
    uint32_t w_b = RT::kNoWeight;
    uint32_t gate_param = RT::kNoParameter;
    float uniform_scale = 1.0f;
    uint32_t rank = 0u;

    bool active() const noexcept {
        return w_a != RT::kNoWeight && w_b != RT::kNoWeight && rank != 0u;
    }
};

struct LayerLoraSlots {
    bool is_gdn = false;
    LoraPairSlot attn_q;
    LoraPairSlot attn_k;
    LoraPairSlot attn_v;
    LoraPairSlot attn_o;
    LoraPairSlot gdn_qkv;
    LoraPairSlot gdn_b;
    LoraPairSlot gdn_a;
    LoraPairSlot gdn_out;
    LoraPairSlot mlp_up;
    LoraPairSlot mlp_down;
};

struct CoreStepSlots {
    uint32_t mix_a = RT::kNoWeight;
    uint32_t mix_b = RT::kNoWeight;
    uint32_t mix_norm = RT::kNoParameter;
    std::vector<uint32_t> mix_gates;
    LayerLoraSlots lora;
};

struct LayerSlots {
    bool is_gdn = false;
    uint32_t input_norm = RT::kNoParameter;
    uint32_t post_norm = RT::kNoParameter;
    uint32_t attn_q = RT::kNoWeight;
    uint32_t attn_k = RT::kNoWeight;
    uint32_t attn_v = RT::kNoWeight;
    uint32_t attn_o = RT::kNoWeight;
    uint32_t q_norm = RT::kNoParameter;
    uint32_t k_norm = RT::kNoParameter;
    uint32_t gdn_qkv = RT::kNoWeight;
    uint32_t gdn_z = RT::kNoWeight;
    uint32_t gdn_b = RT::kNoWeight;
    uint32_t gdn_a = RT::kNoWeight;
    uint32_t gdn_out = RT::kNoWeight;
    uint32_t conv_weight = RT::kNoParameter;
    uint32_t gdn_norm = RT::kNoParameter;
    uint32_t dt_bias = RT::kNoParameter;
    uint32_t a_log = RT::kNoParameter;
    uint32_t mlp_gate = RT::kNoWeight;
    uint32_t mlp_up = RT::kNoWeight;
    uint32_t mlp_down = RT::kNoWeight;
};

struct Qwen35DirectState {
    uint32_t hidden_size = 0u;
    uint32_t intermediate_size = 0u;
    uint32_t vocab_size = 0u;
    uint32_t out_vocab = 0u;
    uint32_t q_heads = 0u;
    uint32_t kv_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t rotary_dim = 0u;
    uint32_t key_heads = 0u;
    uint32_t value_heads = 0u;
    uint32_t key_head_dim = 0u;
    uint32_t value_head_dim = 0u;
    uint32_t conv_kernel = 0u;
    uint32_t q_features = 0u;
    uint32_t kv_features = 0u;
    uint32_t qk_features = 0u;
    uint32_t value_features = 0u;
    uint32_t conv_features = 0u;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    float eps = 1e-6f;
    float attn_scale = 0.0f;
    float gdn_q_scale = 0.0f;
    bool embed_tp_combine = false;
    bool tp_combine_f32 = false;
    bool vocab_parallel_lm_head = false;
    uint32_t lm_local_cols = 0u;
    bool emit_normed_token_hidden = false;
    uint32_t embed_weight = RT::kNoWeight;
    uint32_t lm_head_weight = RT::kNoWeight;
    uint32_t final_norm_param = RT::kNoParameter;
    std::vector<LayerSlots> layers;
    std::vector<uint32_t> hidden_taps;
    bool use_loop = false;
    uint32_t loop_depth = 1u;
    uint32_t core_start = 0u;
    uint32_t core_end = 0u;
    uint32_t entry_rank = 0u;
    uint32_t mixer_rank = 0u;
    uint32_t entry_a_w = RT::kNoWeight;
    uint32_t entry_b_w = RT::kNoWeight;
    uint32_t entry_norms_p = RT::kNoParameter;
    std::vector<uint32_t> entry_gates_p;
    std::vector<CoreStepSlots> core_steps;
    std::vector<LayerLoraSlots> coda_layers;
    float loop_cd_alpha = 0.0f;
    uint32_t loop_gate_mode = 0u;
    int32_t think_start_id = 0;
    int32_t think_end_id = 0;
    uint32_t num_gdn_states = 0u;
    uint32_t num_attn_states = 0u;
    uint32_t tp_barriers = 0u;
    uint64_t workspace_bytes = 0u;
};

struct Qwen35MtpDirectState {
    uint32_t hidden_size = 0u;
    uint32_t intermediate_size = 0u;
    uint32_t vocab_size = 0u;
    uint32_t q_heads = 0u;
    uint32_t kv_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t rotary_dim = 0u;
    uint32_t q_features = 0u;
    uint32_t kv_features = 0u;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    float attn_scale = 0.0f;
    uint32_t embed_weight = RT::kNoWeight;
    uint32_t lm_head_weight = RT::kNoWeight;
    uint32_t fc_weight = RT::kNoWeight;
    uint32_t attn_q = RT::kNoWeight;
    uint32_t attn_k = RT::kNoWeight;
    uint32_t attn_v = RT::kNoWeight;
    uint32_t attn_o = RT::kNoWeight;
    uint32_t mlp_gate = RT::kNoWeight;
    uint32_t mlp_up = RT::kNoWeight;
    uint32_t mlp_down = RT::kNoWeight;
    uint32_t p_enorm = RT::kNoParameter;
    uint32_t p_hnorm = RT::kNoParameter;
    uint32_t p_inorm = RT::kNoParameter;
    uint32_t p_postnorm = RT::kNoParameter;
    uint32_t p_qnorm = RT::kNoParameter;
    uint32_t p_knorm = RT::kNoParameter;
    uint32_t p_finalnorm = RT::kNoParameter;
    uint64_t workspace_bytes = 0u;
};

std::size_t tensor_element_count(const gpu::Tensor& t) {
    std::size_t n = 1u;
    for (std::size_t i = 0u; i < t.ndim(); ++i) n *= t.dim(i);
    return n;
}

Status validate_mtp_matrix(
    const MW& weight, uint32_t expected_rows, uint32_t expected_cols, const char* name) {
    if (weight.rows == expected_rows && weight.cols == expected_cols) return Status::make_ok();
    char msg[512];
    std::snprintf(msg, sizeof(msg), "invalid MTP matrix %s: expected [%u,%u], got [%u,%u]",
                  name, expected_rows, expected_cols, weight.rows, weight.cols);
    return Status::invalid_argument(msg, __FILE__, __LINE__);
}

Status validate_mtp_vector(const gpu::Tensor& tensor, uint32_t expected, const char* name) {
    const std::size_t got = tensor.ndim() == 0u ? 0u : tensor_element_count(tensor);
    if (tensor.ndim() != 0u && got == expected) return Status::make_ok();
    char msg[512];
    std::snprintf(msg, sizeof(msg), "invalid MTP vector %s: expected [%u], got [%zu]",
                  name, expected, got);
    return Status::invalid_argument(msg, __FILE__, __LINE__);
}

Status validate_qwen35_geometry(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const Qwen35TensorParallelContext* tp) {
    uint32_t hidden_size = 0u;
    uint32_t intermediate_size = 0u;
    Status st = checked_u32(config.hidden_size, "invalid hidden size", hidden_size);
    if (!st.ok()) return st;
    st = checked_u32(config.ffn.intermediate_size, "invalid intermediate size", intermediate_size);
    if (!st.ok()) return st;
    const bool tp_active = tp != nullptr && tp->tp_size > 1u;
    uint32_t local_q_heads = config.num_attention_heads;
    uint32_t local_kv_heads = config.num_key_value_heads;
    uint32_t local_k_heads = config.linear_num_key_heads;
    uint32_t local_v_heads = config.linear_num_value_heads;
    if (tp_active) {
        intermediate_size = tp->local_intermediate_size;
        local_q_heads = tp->local_attention_heads;
        local_kv_heads = tp->local_key_value_heads;
        local_k_heads = tp->local_gdn_key_heads;
        local_v_heads = tp->local_gdn_value_heads;
    }
    if (config.num_hidden_layers == 0u || weights.layers.size() != config.num_hidden_layers) {
        return Status::invalid_argument("Qwen3.5 layer metadata count mismatch", __FILE__, __LINE__);
    }
    if (!config.layer_types.empty() && config.layer_types.size() != config.num_hidden_layers) {
        return Status::invalid_argument("Qwen3.5 layer type count mismatch", __FILE__, __LINE__);
    }
    st = validate_matrix(weights.embed_tokens, RT::MatrixwiseShapeKey{weights.embed_tokens.rows, hidden_size},
                         "invalid embedding weight");
    if (!st.ok()) return st;
    if (!weights.lm_head_tied) {
        st = validate_matrix(weights.lm_head, RT::MatrixwiseShapeKey{weights.lm_head.rows, hidden_size},
                             "invalid lm head weight");
        if (!st.ok()) return st;
    }
    const RT::MatrixwiseShapeKey gate_shape{intermediate_size, hidden_size};
    const RT::MatrixwiseShapeKey down_shape{hidden_size, intermediate_size};
    for (uint32_t li = 0u; li < static_cast<uint32_t>(config.num_hidden_layers); ++li) {
        const auto& lw = weights.layers[li];
        bool is_gdn = lw.is_gdn;
        if (!config.layer_types.empty()) {
            const int lt = config.layer_types[li];
            if (lt != 0 && lt != 1) {
                return Status::unsupported("unknown Qwen3.5 layer type", __FILE__, __LINE__);
            }
            if ((lt == 0) != is_gdn) {
                return Status::invalid_argument(
                    "Qwen3.5 layer type conflicts with weight metadata", __FILE__, __LINE__);
            }
        }
        st = validate_matrix(lw.ffn.gate, gate_shape, "invalid MLP gate projection");
        if (!st.ok()) return st;
        st = validate_matrix(lw.ffn.up, gate_shape, "invalid MLP up projection");
        if (!st.ok()) return st;
        st = validate_matrix(lw.ffn.down, down_shape, "invalid MLP down projection");
        if (!st.ok()) return st;
        if (is_gdn) {
            uint32_t khd = 0u, vhd = 0u, ck = 0u;
            st = checked_u32(config.linear_key_head_dim, "invalid GDN key head dim", khd);
            if (!st.ok()) return st;
            st = checked_u32(config.linear_value_head_dim, "invalid GDN value head dim", vhd);
            if (!st.ok()) return st;
            st = checked_u32(config.linear_conv_kernel_dim, "invalid GDN conv kernel", ck);
            if (!st.ok()) return st;
            GdnGeometry geo{local_k_heads, local_v_heads, khd, vhd, ck};
            GdnWeightView view{&lw.attn_in_proj_qkv, &lw.attn_in_proj_z, &lw.attn_in_proj_b,
                               &lw.attn_in_proj_a, &lw.attn_out_proj};
            st = validate_gdn_geometry(geo, hidden_size, view);
            if (!st.ok()) return st;
        } else {
            uint32_t hd = 0u;
            st = checked_u32(config.attention_head_dim, "invalid attention head dim", hd);
            if (!st.ok()) return st;
            GatedAttentionGeometry geo{local_q_heads, local_kv_heads, hd, config.partial_rotary_factor};
            GatedAttentionWeightView view{&lw.attn_q_proj, &lw.attn_k_proj, &lw.attn_v_proj, &lw.attn_o_proj};
            st = validate_gated_attention_geometry(geo, hidden_size, view);
            if (!st.ok()) return st;
        }
    }
    return Status::make_ok();
}

LoraExecSpec resolve_lora_spec(
    const LoraPairSlot& slot, bool has_lora, uint32_t extra_e, bool is_coda) noexcept {
    if (!has_lora || slot.w_a == RT::kNoWeight || slot.w_b == RT::kNoWeight || slot.rank == 0u) {
        return {};
    }
    if (is_coda) {
        return LoraExecSpec{slot.w_a, slot.w_b, RT::kNoParameter, slot.coda_scale, slot.rank};
    }
    if (extra_e >= slot.gates.size()) return {};
    return LoraExecSpec{slot.w_a, slot.w_b, slot.gates[extra_e], 1.0f, slot.rank};
}

Status run_linear_maybe_lora(
    const RT::WeightSlot& w,
    const bf16_t* input,
    uint32_t input_stride,
    void* output,
    RT::ValueDType out_dtype,
    uint32_t out_stride,
    uint32_t rows,
    const LoraExecSpec& lora,
    DirectWorkspace& ws,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const DirectLinearOptions& opts) {
    if (!lora.active()) {
        return direct_linear(w, input, input_stride, output, out_dtype, out_stride, rows, ctx, stream, opts);
    }
    DirectWorkspace::Scope sc(ws);
    void* base_out = nullptr;
    if (out_dtype == RT::ValueDType::F32) {
        auto tmp = ws.alloc<float>(static_cast<uint64_t>(rows) * out_stride);
        if (!tmp.ok()) return tmp.status();
        base_out = tmp.value();
    } else {
        auto tmp = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * out_stride);
        if (!tmp.ok()) return tmp.status();
        base_out = tmp.value();
    }
    Status st = direct_linear(w, input, input_stride, base_out, out_dtype, out_stride, rows, ctx, stream, opts);
    if (!st.ok()) return st;
    const float* gate_ptr = lora.gate_param != RT::kNoParameter
        ? static_cast<const float*>(ctx.host_parameters[lora.gate_param].device_ptr)
        : nullptr;
    return direct_looped_lora_add(
        base_out, out_dtype, out_stride, input, input_stride, output, out_dtype, out_stride,
        ctx.weights[lora.w_a], ctx.weights[lora.w_b], gate_ptr, lora.uniform_scale,
        w.cols, w.rows, lora.rank, false, ctx, stream);
}

bool qwen35_attention_plan_sig(
    void* raw_state,
    const HostExecutionContext& ctx,
    bool use_prefill,
    uint32_t& out_key) {
    const auto* st = static_cast<const Qwen35DirectState*>(raw_state);
    if (st == nullptr || st->num_attn_states == 0u) {
        out_key = 0u;
        return true;
    }
    DirectPagedAttentionRequest req{};
    req.layer = 0u;
    req.q_features = st->q_features;
    req.head_dim = st->head_dim;
    req.scale = st->attn_scale;
    req.output_dtype = RT::ValueDType::F32;
    auto sig = direct_paged_attention_plan_signature(req, ctx, use_prefill);
    if (!sig.ok()) return false;
    out_key = sig.value();
    return true;
}

bool qwen35_mtp_attention_plan_sig(
    void* raw_state,
    const HostExecutionContext& ctx,
    bool use_prefill,
    uint32_t& out_key) {
    const auto* st = static_cast<const Qwen35MtpDirectState*>(raw_state);
    if (st == nullptr) {
        out_key = 0u;
        return true;
    }
    DirectPagedAttentionRequest req{};
    req.layer = 0u;
    req.q_features = st->q_features;
    req.head_dim = st->head_dim;
    req.scale = st->attn_scale;
    req.output_dtype = RT::ValueDType::F32;
    auto sig = direct_paged_attention_plan_signature(req, ctx, use_prefill);
    if (!sig.ok()) return false;
    out_key = sig.value();
    return true;
}

Status run_qwen35_body(
    const Qwen35DirectState& st,
    HostExecutionContext& ctx,
    DirectTpSession* tp,
    hipStream_t stream) {
    const uint32_t rows = ctx.actual_rows;
    if (rows == 0u) return Status::make_ok();
    if (ctx.external_inputs == nullptr || ctx.external_outputs == nullptr ||
        ctx.external_inputs[0] == nullptr || ctx.external_outputs[3] == nullptr) {
        return Status::invalid_state("qwen35 direct: missing external buffers", __FILE__, __LINE__);
    }
    const auto* token_ids = static_cast<const int32_t*>(ctx.external_inputs[0]);
    auto* token_hidden_out = static_cast<bf16_t*>(ctx.external_outputs[3]);

    DirectWorkspace ws(ctx.workspace, ctx.workspace_bytes);
    const uint32_t h = st.hidden_size;
    const uint32_t f = st.intermediate_size;
    const uint32_t q = st.q_features;
    const uint32_t kv = st.kv_features;
    const uint32_t d = st.head_dim;
    const uint32_t qk = st.qk_features;
    const uint32_t vfeat = st.value_features;
    const uint32_t cfeat = st.conv_features;
    const bool tp_on = tp != nullptr && tp->active();
    const RT::ValueDType reduce_dtype =
        (tp_on && st.tp_combine_f32) ? RT::ValueDType::F32 : RT::ValueDType::BF16;

    auto hidden_a_res = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
    auto hidden_b_res = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
    auto hidden_c_res = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
    auto hidden_d_res = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
    if (!hidden_a_res.ok()) return hidden_a_res.status();
    if (!hidden_b_res.ok()) return hidden_b_res.status();
    if (!hidden_c_res.ok()) return hidden_c_res.status();
    if (!hidden_d_res.ok()) return hidden_d_res.status();
    bf16_t* cur_hidden = hidden_a_res.value();
    bf16_t* next_hidden = hidden_b_res.value();
    bf16_t* res_scratch = hidden_c_res.value();
    bf16_t* deferred_out_scratch = hidden_d_res.value();

    Status s = direct_embedding(
        ctx.weights[st.embed_weight], token_ids, cur_hidden, rows, h, ctx, stream);
    if (!s.ok()) return s;
    if (tp_on && st.embed_tp_combine) {
        s = tp->combine_hidden_sum(cur_hidden, rows, h, h, RT::ValueDType::BF16, stream);
        if (!s.ok()) return s;
    }

    uint32_t next_gdn_state = 0u;
    uint32_t next_attn_state = 0u;

    auto is_hidden_tap_layer = [&](uint32_t li) {
        for (uint32_t t : st.hidden_taps) {
            if (t == li) return true;
        }
        return false;
    };

    auto valid_exl3_boundary_target = [&](const RT::WeightSlot& w) -> bool {
        if (w.format != quantization::WeightFormat::Exl3Mul24 ||
            w.has_exl3_linear_dense2b() || w.experts != 1u || w.k_padded != w.cols ||
            w.cols != 5120u || w.rows == 0u || (w.rows % 128u) != 0u ||
            w.output_col_total != 0u || w.output_col_offset != 0u ||
            !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh) {
            return false;
        }
        if (w.exl3_rate_blocks()) return w.payload.exl3.ka == 0u && !w.payload.exl3.half_rate;
        return w.payload.exl3.half_rate ? (w.payload.exl3.ka >= 2u && w.payload.exl3.ka <= 4u)
                                        : (w.payload.exl3.ka >= 3u && w.payload.exl3.ka <= 6u);
    };

    auto exl3_boundary_group_fits = [&](const RT::WeightSlot* const* ws_list, uint32_t count) -> bool {
        if (tp_on || rows == 0u || rows > 16u || h != 5120u ||
            ctx.exl3_xrot == nullptr || ctx.exl3_accum == nullptr ||
            ctx.value_trace != nullptr || ctx.layer_override_count != 0u) {
            return false;
        }
        uint64_t xoff = 0u, yoff = 0u;
        const uint32_t scale_stride = (5120u / 128u * 4u + 15u) & ~15u;
        auto a256 = [](uint64_t v) { return (v + 255u) & ~uint64_t{255u}; };
        for (uint32_t j = 0u; j < count; ++j) {
            const auto& w = *ws_list[j];
            if (!valid_exl3_boundary_target(w)) return false;
            const uint32_t scratch_rows = static_cast<uint32_t>(std::min<uint64_t>(
                ctx.exl3_accum_bytes / (static_cast<uint64_t>(w.rows) * 4u), UINT32_MAX));
            const uint32_t split_rows = ctx.splitk_tuning_rows != 0u ? ctx.splitk_tuning_rows : rows;
            const uint32_t splits = ::shelf::kernel::exl3_mul24_gemm_splits(
                split_rows, w.rows, 5120u, scratch_rows, w.payload.exl3.ka);
            xoff = a256(xoff) + static_cast<uint64_t>(rows) * 5120u;
            xoff = a256(xoff) + static_cast<uint64_t>(rows) * scale_stride;
            yoff = a256(yoff) + static_cast<uint64_t>(rows) * w.rows * splits * 4u;
            if (xoff > ctx.exl3_xrot_bytes || yoff > ctx.exl3_accum_bytes) return false;
        }
        return true;
    };

    bool has_deferred = false;
    BoundaryDeferred deferred_state{};
    bf16_t* deferred_prev_res = nullptr;
    bf16_t* deferred_out_buf = nullptr;

    auto flush_deferred = [&](const BoundaryDeferred& def, const bf16_t* prev_res,
                              bf16_t* res_dst) -> Status {
        const hipError_t herr = ::shelf::kernel::launch_exl3_mul24_rotate_out(
            def.yprime, def.svh, def.output, ::shelf::kernel::Exl3OutputDType::BF16,
            def.rows, def.features, def.output_stride, def.splits, stream);
        if (herr != hipSuccess) {
            return Status::hip_error("qwen35 direct boundary rotate fallback",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
        return direct_residual_add_bf16(
            static_cast<const bf16_t*>(def.output), def.output_stride,
            prev_res, h, res_dst, h, rows, h, stream);
    };

    auto exl3_producer_weight_ok = [&](const RT::WeightSlot& w) -> bool {
        if (w.format != quantization::WeightFormat::Exl3Mul24 ||
            w.has_exl3_linear_dense2b() || w.experts != 1u || w.k_padded != w.cols ||
            w.output_col_total != 0u || w.output_col_offset != 0u ||
            !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh) {
            return false;
        }
        if (!w.exl3_rate_blocks() && (w.payload.exl3.ka < 2u || w.payload.exl3.ka > 4u)) {
            return false;
        }
        if (w.payload.exl3.half_rate && (w.payload.exl3.ka < 2u || w.payload.exl3.ka > 4u)) {
            return false;
        }
        const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
            rows, w.rows, w.cols, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
        return layout.chunk_rows == rows;
    };

    auto run_layer = [&](uint32_t li, bool record_taps, const LayerLoraSlots* lora_slots,
                         uint32_t extra_e, bool is_coda, bool allow_next_boundary_defer) -> Status {
        const auto& l = st.layers[li];
        const bool has_lora = lora_slots != nullptr;
        DirectWorkspace::Scope layer_scope(ws);

        auto post_norm_buf = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        if (!post_norm_buf.ok()) return post_norm_buf.status();
        bf16_t* attn_residual = res_scratch;
        bf16_t* post_norm = post_norm_buf.value();

        const RT::WeightSlot* mlp_targets_ptr[2] = {&ctx.weights[l.mlp_gate], &ctx.weights[l.mlp_up]};
        const bool can_defer_attn = !has_lora && exl3_boundary_group_fits(mlp_targets_ptr, 2u);
        BoundaryDeferred attn_deferred{};
        bool attn_is_deferred = false;

        if (l.is_gdn) {
            const uint32_t gdn_idx = next_gdn_state++;
            DirectWorkspace::Scope gdn_scope(ws);
            auto norm_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
            auto qkv_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * cfeat);
            auto z_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * vfeat);
            auto b_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * st.value_heads);
            auto a_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * st.value_heads);
            auto q_f_r = ws.alloc<float>(static_cast<uint64_t>(rows) * qk);
            auto k_f_r = ws.alloc<float>(static_cast<uint64_t>(rows) * qk);
            auto v_b_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * vfeat);
            auto rec_r = ws.alloc<float>(static_cast<uint64_t>(rows) * vfeat);
            if (!norm_r.ok()) return norm_r.status();
            if (!qkv_r.ok()) return qkv_r.status();
            if (!z_r.ok()) return z_r.status();
            if (!b_r.ok()) return b_r.status();
            if (!a_r.ok()) return a_r.status();
            if (!q_f_r.ok()) return q_f_r.status();
            if (!k_f_r.ok()) return k_f_r.status();
            if (!v_b_r.ok()) return v_b_r.status();
            if (!rec_r.ok()) return rec_r.status();

            bf16_t* normed = norm_r.value();
            bf16_t* qkv_buf = qkv_r.value();
            bf16_t* z_buf = z_r.value();
            bf16_t* b_buf = b_r.value();
            bf16_t* a_buf = a_r.value();
            float* q_f = q_f_r.value();
            float* k_f = k_f_r.value();
            bf16_t* v_b = v_b_r.value();
            float* rec_out = rec_r.value();

            const auto& w_qkv = ctx.weights[l.gdn_qkv];
            const auto& w_z = ctx.weights[l.gdn_z];
            const auto& w_b = ctx.weights[l.gdn_b];
            const auto& w_a = ctx.weights[l.gdn_a];
            const auto* in_norm_w = static_cast<const bf16_t*>(ctx.host_parameters[l.input_norm].device_ptr);

            DirectExl3GroupTarget gdn_targets[4] = {
                {&w_qkv, qkv_buf, cfeat},
                {&w_z, z_buf, vfeat},
                {&w_b, b_buf, st.value_heads},
                {&w_a, a_buf, st.value_heads},
            };
            uint32_t gdn_exl3_count = 0u;
            if (!has_lora) {
                while (gdn_exl3_count < 4u) {
                    const auto& cw = *gdn_targets[gdn_exl3_count].weight;
                    if (cw.format != quantization::WeightFormat::Exl3Mul24 ||
                        cw.has_exl3_linear_dense2b() || cw.experts != 1u ||
                        cw.k_padded != cw.cols || cw.rows == 0u || (cw.rows % 128u) != 0u ||
                        cw.output_col_total != 0u || cw.output_col_offset != 0u) {
                        break;
                    }
                    ++gdn_exl3_count;
                }
            }

            uint32_t gdn_done_count = 0u;
            bool norm_done = false;
            if (!has_lora && gdn_exl3_count >= 2u) {
                if (has_deferred) {
                    DirectExl3BoundaryFusion bf{};
                    bf.res_a = deferred_out_buf;
                    bf.res_b = deferred_prev_res;
                    bf.residual_out = cur_hidden;
                    bf.norm_weight = in_norm_w;
                    bf.norm_output = normed;
                    bf.res_a_stride = h;
                    bf.res_b_stride = h;
                    bf.residual_out_stride = h;
                    bf.norm_output_stride = h;
                    bf.eps = st.eps;
                    bf.deferred = &deferred_state;
                    bf.deferred_is_first = true;
                    auto grp = direct_exl3_grouped_projections(
                        normed, h, rows, gdn_exl3_count, gdn_targets, ctx, stream, &bf);
                    if (!grp.ok()) return grp.status();
                    if (grp.value()) {
                        has_deferred = false;
                        norm_done = true;
                        gdn_done_count = gdn_exl3_count;
                    } else {
                        Status fst = flush_deferred(deferred_state, deferred_prev_res, cur_hidden);
                        if (!fst.ok()) return fst;
                        has_deferred = false;
                    }
                }
                if (!norm_done && !has_deferred) {
                    bf16_t* norm_opt = gdn_exl3_count < 4u ? normed : nullptr;
                    const uint32_t norm_opt_stride = gdn_exl3_count < 4u ? h : 0u;
                    auto pf = direct_exl3_norm_prefill_multi(
                        cur_hidden, h, nullptr, 0u, nullptr, 0u,
                        in_norm_w, st.eps, false, norm_opt, norm_opt_stride,
                        rows, h, gdn_exl3_count, gdn_targets, ctx, stream);
                    if (!pf.ok()) return pf.status();
                    if (pf.value()) {
                        norm_done = true;
                        gdn_done_count = gdn_exl3_count;
                    }
                }
            } else if (has_deferred) {
                Status fst = flush_deferred(deferred_state, deferred_prev_res, cur_hidden);
                if (!fst.ok()) return fst;
                has_deferred = false;
            }
            if (!norm_done) {
                Status st_n = direct_rmsnorm(
                    cur_hidden, kernel::RmsNormDataType::BF16,
                    in_norm_w, kernel::RmsNormDataType::BF16,
                    kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                    normed, kernel::RmsNormDataType::BF16,
                    rows, h, h, h, h, st.eps, stream);
                if (!st_n.ok()) return st_n;
                if (!has_lora && gdn_exl3_count >= 2u) {
                    auto grp = direct_exl3_grouped_projections(
                        normed, h, rows, gdn_exl3_count, gdn_targets, ctx, stream);
                    if (!grp.ok()) return grp.status();
                    if (grp.value()) gdn_done_count = gdn_exl3_count;
                }
            }
            if (gdn_done_count < 4u) {
                DirectLinearOptions in_opts{};
                const uint64_t qbytes = gdn_done_count == 0u
                    ? direct_activation_quant_workspace_bytes(w_qkv, rows)
                    : 0u;
                if (qbytes > 0u) {
                    auto qws = ws.alloc_bytes(qbytes);
                    if (!qws.ok()) return qws.status();
                    in_opts.act_quant_workspace = qws.value();
                    in_opts.act_quant_max_rows = rows;
                    Status qst = direct_quantize_activation_for_weight(
                        w_qkv, normed, h, qws.value(), rows, rows, stream);
                    if (!qst.ok()) return qst;
                    in_opts.act_quant_prequantized = true;
                }
                const auto lora_qkv = has_lora && lora_slots->is_gdn
                    ? resolve_lora_spec(lora_slots->gdn_qkv, true, extra_e, is_coda) : LoraExecSpec{};
                const auto lora_b = has_lora && lora_slots->is_gdn
                    ? resolve_lora_spec(lora_slots->gdn_b, true, extra_e, is_coda) : LoraExecSpec{};
                const auto lora_a = has_lora && lora_slots->is_gdn
                    ? resolve_lora_spec(lora_slots->gdn_a, true, extra_e, is_coda) : LoraExecSpec{};
                if (gdn_done_count <= 0u) {
                    Status ls = run_linear_maybe_lora(
                        w_qkv, normed, h, qkv_buf, RT::ValueDType::BF16, cfeat, rows,
                        lora_qkv, ws, ctx, stream, in_opts);
                    if (!ls.ok()) return ls;
                }
                if (gdn_done_count <= 1u) {
                    Status ls = direct_linear(w_z, normed, h, z_buf, RT::ValueDType::BF16, vfeat, rows, ctx, stream, in_opts);
                    if (!ls.ok()) return ls;
                }
                bool ba_paired = false;
                if (gdn_done_count <= 2u && !lora_b.active() && !lora_a.active()) {
                    auto pr = direct_linear_bf16_pair(
                        w_b, b_buf, RT::ValueDType::BF16, st.value_heads,
                        w_a, a_buf, RT::ValueDType::BF16, st.value_heads,
                        normed, h, rows, stream);
                    if (!pr.ok()) return pr.status();
                    ba_paired = pr.value();
                }
                if (!ba_paired && gdn_done_count <= 2u) {
                    DirectLinearOptions ba_opts{};
                    const uint64_t bq = direct_activation_quant_workspace_bytes(w_b, rows);
                    if (bq > 0u && !in_opts.act_quant_prequantized) {
                        auto bws = ws.alloc_bytes(bq);
                        if (!bws.ok()) return bws.status();
                        ba_opts.act_quant_workspace = bws.value();
                        ba_opts.act_quant_max_rows = rows;
                    }
                    Status ls = run_linear_maybe_lora(
                        w_b, normed, h, b_buf, RT::ValueDType::BF16, st.value_heads, rows,
                        lora_b, ws, ctx, stream, in_opts.act_quant_prequantized ? in_opts : ba_opts);
                    if (!ls.ok()) return ls;
                }
                if (!ba_paired && gdn_done_count <= 3u) {
                    DirectLinearOptions ba_opts{};
                    const uint64_t aq = direct_activation_quant_workspace_bytes(w_a, rows);
                    if (aq > 0u && !in_opts.act_quant_prequantized) {
                        auto aws = ws.alloc_bytes(aq);
                        if (!aws.ok()) return aws.status();
                        ba_opts.act_quant_workspace = aws.value();
                        ba_opts.act_quant_max_rows = rows;
                    }
                    Status ls = run_linear_maybe_lora(
                        w_a, normed, h, a_buf, RT::ValueDType::BF16, st.value_heads, rows,
                        lora_a, ws, ctx, stream, in_opts.act_quant_prequantized ? in_opts : ba_opts);
                    if (!ls.ok()) return ls;
                }
            }

            const auto* conv_w = static_cast<const bf16_t*>(ctx.host_parameters[l.conv_weight].device_ptr);
            bool conv_fused_ok = false;
            if (st.key_head_dim == 128u) {
                auto conv_fused = direct_gdn_conv1d_silu_qk_fused(
                    gdn_idx, qkv_buf, cfeat, conv_w, cfeat, qk,
                    q_f, qk, k_f, qk, v_b, vfeat,
                    1e-6f, 1e-6f, st.gdn_q_scale, ctx, stream);
                if (!conv_fused.ok()) return conv_fused.status();
                conv_fused_ok = conv_fused.value();
            }
            const bf16_t* v_for_rec = v_b;
            uint32_t v_rec_stride = vfeat;
            bf16_t* act_full = nullptr;
            if (!conv_fused_ok) {
                auto conv_f_r = ws.alloc<float>(static_cast<uint64_t>(rows) * cfeat);
                auto act_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * cfeat);
                auto q_n_r = ws.alloc<float>(static_cast<uint64_t>(rows) * qk);
                if (!conv_f_r.ok()) return conv_f_r.status();
                if (!act_r.ok()) return act_r.status();
                if (!q_n_r.ok()) return q_n_r.status();
                act_full = act_r.value();
                Status cs = direct_gdn_conv1d(
                    gdn_idx, qkv_buf, cfeat, conv_w, cfeat, conv_f_r.value(), cfeat, ctx, stream);
                if (!cs.ok()) return cs;
                cs = direct_silu_f32_to_bf16(conv_f_r.value(), cfeat, act_full, cfeat, rows, cfeat, stream);
                if (!cs.ok()) return cs;
                cs = direct_l2_normalize_bf16_f32(act_full, cfeat, q_n_r.value(), qk, rows, qk, st.key_head_dim, 1e-6f, stream);
                if (!cs.ok()) return cs;
                cs = direct_l2_normalize_bf16_f32(act_full + qk, cfeat, k_f, qk, rows, qk, st.key_head_dim, 1e-6f, stream);
                if (!cs.ok()) return cs;
                cs = direct_scale_f32(q_n_r.value(), qk, q_f, qk, rows, qk, st.gdn_q_scale, 0.0f, stream);
                if (!cs.ok()) return cs;
                v_for_rec = act_full + 2u * qk;
                v_rec_stride = cfeat;
            }

            const auto* dt_bias_w = static_cast<const bf16_t*>(ctx.host_parameters[l.dt_bias].device_ptr);
            const auto* a_log_w = static_cast<const bf16_t*>(ctx.host_parameters[l.a_log].device_ptr);
            Status rs = direct_gdn_recurrence(
                gdn_idx, q_f, qk, k_f, qk, v_for_rec, v_rec_stride,
                a_buf, st.value_heads, b_buf, st.value_heads,
                dt_bias_w, a_log_w, st.key_heads, rec_out, vfeat, ctx, stream);
            if (!rs.ok()) return rs;

            const auto& w_out = ctx.weights[l.gdn_out];
            const auto* gdn_norm_w = static_cast<const bf16_t*>(ctx.host_parameters[l.gdn_norm].device_ptr);
            const auto lora_out = has_lora && lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->gdn_out, true, extra_e, is_coda) : LoraExecSpec{};

            void* block_out_ptr = nullptr;
            if (reduce_dtype == RT::ValueDType::F32) {
                auto bo = ws.alloc<float>(static_cast<uint64_t>(rows) * h);
                if (!bo.ok()) return bo.status();
                block_out_ptr = bo.value();
            } else if (can_defer_attn) {
                block_out_ptr = deferred_out_scratch;
            } else {
                auto bo = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
                if (!bo.ok()) return bo.status();
                block_out_ptr = bo.value();
            }

            DirectLinearOptions out_opts{};
            if (tp_on && !lora_out.active()) {
                const std::size_t cbytes = static_cast<std::size_t>(rows) * h *
                    (reduce_dtype == RT::ValueDType::F32 ? 4u : 2u);
                Status pst = tp->arm_peer_write(cbytes, stream);
                if (!pst.ok()) return pst;
                out_opts.output_slot = kDirectTpPeerSlot;
            }

            const bool use_exl3_gdn_producer =
                !lora_out.active() && !ctx.tp_peer_armed &&
                ctx.num_prefill_requests == 0u && rows <= 64u &&
                st.value_head_dim == 128u &&
                (vfeat == 6144u || vfeat == 3072u || vfeat == 1536u) &&
                (h == 5120u || h == 2560u) &&
                exl3_producer_weight_ok(w_out) &&
                (reinterpret_cast<uintptr_t>(rec_out) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(z_buf) & 7u) == 0u &&
                (reinterpret_cast<uintptr_t>(gdn_norm_w) & 7u) == 0u;
            if (use_exl3_gdn_producer) {
                kernel::Exl3GdnProducer gdn_prod{rec_out, z_buf, gdn_norm_w, vfeat, vfeat, st.eps, false};
                out_opts.exl3_gdn = &gdn_prod;
                if (can_defer_attn) out_opts.boundary_deferred = &attn_deferred;
                Status os = direct_linear(
                    w_out, nullptr, vfeat, block_out_ptr, reduce_dtype, h, rows, ctx, stream, out_opts);
                if (!os.ok()) return os;
                attn_is_deferred = attn_deferred.yprime != nullptr;
            } else {
                auto gated_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * vfeat);
                if (!gated_r.ok()) return gated_r.status();
                bf16_t* gated_buf = gated_r.value();
                if (w_out.format == quantization::WeightFormat::Exl3Mul24 &&
                    st.value_head_dim == 128u &&
                    (vfeat == 6144u || vfeat == 3072u || vfeat == 1536u)) {
                    const hipError_t herr = launch_gdn_norm_gate_direct(
                        rec_out, gdn_norm_w, z_buf, gated_buf,
                        rows, vfeat, st.value_head_dim, vfeat, vfeat, vfeat, st.eps, false, stream);
                    if (herr != hipSuccess) {
                        return Status::hip_error("direct gdn norm gate", hipGetErrorString(herr),
                                                 __FILE__, __LINE__);
                    }
                } else {
                    auto rms_r = ws.alloc<float>(static_cast<uint64_t>(rows) * vfeat);
                    auto zs_r = ws.alloc<float>(static_cast<uint64_t>(rows) * vfeat);
                    if (!rms_r.ok()) return rms_r.status();
                    if (!zs_r.ok()) return zs_r.status();
                    Status ns = direct_rmsnorm(
                        rec_out, kernel::RmsNormDataType::F32,
                        gdn_norm_w, kernel::RmsNormDataType::BF16,
                        kernel::RmsNormWeightLayout::PER_GROUP, kernel::RmsNormWeightMode::DIRECT,
                        rms_r.value(), kernel::RmsNormDataType::F32,
                        rows, vfeat, st.value_head_dim, vfeat, vfeat, st.eps, stream);
                    if (!ns.ok()) return ns;
                    ns = direct_silu_bf16_to_f32(z_buf, vfeat, zs_r.value(), vfeat, rows, vfeat, stream);
                    if (!ns.ok()) return ns;
                    ns = direct_mul_f32_to_bf16(
                        rms_r.value(), vfeat, zs_r.value(), vfeat, gated_buf, vfeat, rows, vfeat, stream);
                    if (!ns.ok()) return ns;
                }
                const uint64_t oqbytes = direct_activation_quant_workspace_bytes(w_out, rows);
                if (oqbytes > 0u) {
                    auto oqws = ws.alloc_bytes(oqbytes);
                    if (!oqws.ok()) return oqws.status();
                    out_opts.act_quant_workspace = oqws.value();
                    out_opts.act_quant_max_rows = rows;
                }
                if (can_defer_attn && !lora_out.active() &&
                    w_out.format == quantization::WeightFormat::Exl3Mul24) {
                    out_opts.boundary_deferred = &attn_deferred;
                }
                Status os = run_linear_maybe_lora(
                    w_out, gated_buf, vfeat, block_out_ptr, reduce_dtype, h, rows,
                    lora_out, ws, ctx, stream, out_opts);
                if (!os.ok()) return os;
                attn_is_deferred = attn_deferred.yprime != nullptr;
            }

            if (tp_on) {
                Status cst = tp->combine_hidden_residual(
                    block_out_ptr, h, cur_hidden, h, attn_residual, h, rows, h, reduce_dtype, stream);
                if (!cst.ok()) return cst;
            } else if (!attn_is_deferred) {
                Status rst = direct_residual_add_bf16(
                    static_cast<const bf16_t*>(block_out_ptr), h, cur_hidden, h,
                    attn_residual, h, rows, h, stream);
                if (!rst.ok()) return rst;
            }
        } else {
            const uint32_t attn_idx = next_attn_state++;
            DirectWorkspace::Scope attn_scope(ws);
            auto norm_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
            auto qproj_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * (2u * q));
            auto k_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * kv);
            auto v_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * kv);
            auto q_split_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * q);
            auto gate_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * q);
            auto q_ready_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * q);
            auto k_ready_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * kv);
            auto ctx_r = ws.alloc<float>(static_cast<uint64_t>(rows) * q);
            if (!norm_r.ok()) return norm_r.status();
            if (!qproj_r.ok()) return qproj_r.status();
            if (!k_r.ok()) return k_r.status();
            if (!v_r.ok()) return v_r.status();
            if (!q_split_r.ok()) return q_split_r.status();
            if (!gate_r.ok()) return gate_r.status();
            if (!q_ready_r.ok()) return q_ready_r.status();
            if (!k_ready_r.ok()) return k_ready_r.status();
            if (!ctx_r.ok()) return ctx_r.status();

            bf16_t* normed = norm_r.value();
            bf16_t* qproj = qproj_r.value();
            bf16_t* k_raw = k_r.value();
            bf16_t* v_raw = v_r.value();
            bf16_t* q_split = q_split_r.value();
            bf16_t* gate_buf = gate_r.value();
            bf16_t* q_ready = q_ready_r.value();
            bf16_t* k_ready = k_ready_r.value();
            float* attn_ctx = ctx_r.value();

            const auto& w_q = ctx.weights[l.attn_q];
            const auto& w_k = ctx.weights[l.attn_k];
            const auto& w_v = ctx.weights[l.attn_v];
            const auto* in_norm_w = static_cast<const bf16_t*>(ctx.host_parameters[l.input_norm].device_ptr);

            bool qkv_done = false;
            if (!has_lora) {
                DirectExl3GroupTarget gtargets[3] = {
                    {&w_q, qproj, 2u * q},
                    {&w_k, k_raw, kv},
                    {&w_v, v_raw, kv},
                };
                if (has_deferred) {
                    DirectExl3BoundaryFusion bf{};
                    bf.res_a = deferred_out_buf;
                    bf.res_b = deferred_prev_res;
                    bf.residual_out = cur_hidden;
                    bf.norm_weight = in_norm_w;
                    bf.norm_output = normed;
                    bf.res_a_stride = h;
                    bf.res_b_stride = h;
                    bf.residual_out_stride = h;
                    bf.norm_output_stride = h;
                    bf.eps = st.eps;
                    bf.deferred = &deferred_state;
                    bf.deferred_is_first = true;
                    auto grp = direct_exl3_grouped_projections(
                        normed, h, rows, 3u, gtargets, ctx, stream, &bf);
                    if (!grp.ok()) return grp.status();
                    if (grp.value()) {
                        has_deferred = false;
                        qkv_done = true;
                    } else {
                        Status fst = flush_deferred(deferred_state, deferred_prev_res, cur_hidden);
                        if (!fst.ok()) return fst;
                        has_deferred = false;
                    }
                }
                if (!qkv_done && !has_deferred) {
                    auto pf = direct_exl3_norm_prefill_multi(
                        cur_hidden, h, nullptr, 0u, nullptr, 0u,
                        in_norm_w, st.eps, false, nullptr, 0u,
                        rows, h, 3u, gtargets, ctx, stream);
                    if (!pf.ok()) return pf.status();
                    if (pf.value()) qkv_done = true;
                }
            }
            if (!qkv_done) {
                Status st_n = direct_rmsnorm(
                    cur_hidden, kernel::RmsNormDataType::BF16,
                    in_norm_w, kernel::RmsNormDataType::BF16,
                    kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                    normed, kernel::RmsNormDataType::BF16,
                    rows, h, h, h, h, st.eps, stream);
                if (!st_n.ok()) return st_n;

                bool grouped_ok = false;
                if (!has_lora) {
                    DirectExl3GroupTarget gtargets[3] = {
                        {&w_q, qproj, 2u * q},
                        {&w_k, k_raw, kv},
                        {&w_v, v_raw, kv},
                    };
                    auto grp = direct_exl3_grouped_projections(
                        normed, h, rows, 3u, gtargets, ctx, stream);
                    if (!grp.ok()) return grp.status();
                    grouped_ok = grp.value();
                }
                if (!grouped_ok) {
                    DirectLinearOptions qkv_opts{};
                    const uint64_t qbytes = direct_activation_quant_workspace_bytes(w_q, rows);
                    if (qbytes > 0u) {
                        auto qws = ws.alloc_bytes(qbytes);
                        if (!qws.ok()) return qws.status();
                        qkv_opts.act_quant_workspace = qws.value();
                        qkv_opts.act_quant_max_rows = rows;
                        Status qst = direct_quantize_activation_for_weight(
                            w_q, normed, h, qws.value(), rows, rows, stream);
                        if (!qst.ok()) return qst;
                        qkv_opts.act_quant_prequantized = true;
                    }
                    const auto lora_q = has_lora && !lora_slots->is_gdn
                        ? resolve_lora_spec(lora_slots->attn_q, true, extra_e, is_coda) : LoraExecSpec{};
                    const auto lora_k = has_lora && !lora_slots->is_gdn
                        ? resolve_lora_spec(lora_slots->attn_k, true, extra_e, is_coda) : LoraExecSpec{};
                    const auto lora_v = has_lora && !lora_slots->is_gdn
                        ? resolve_lora_spec(lora_slots->attn_v, true, extra_e, is_coda) : LoraExecSpec{};
                    Status ls = run_linear_maybe_lora(
                        w_q, normed, h, qproj, RT::ValueDType::BF16, 2u * q, rows,
                        lora_q, ws, ctx, stream, qkv_opts);
                    if (!ls.ok()) return ls;
                    bool kv_paired = false;
                    if (!lora_k.active() && !lora_v.active()) {
                        auto pr = direct_linear_bf16_pair(
                            w_k, k_raw, RT::ValueDType::BF16, kv,
                            w_v, v_raw, RT::ValueDType::BF16, kv,
                            normed, h, rows, stream);
                        if (!pr.ok()) return pr.status();
                        kv_paired = pr.value();
                    }
                    if (!kv_paired) {
                        ls = run_linear_maybe_lora(
                            w_k, normed, h, k_raw, RT::ValueDType::BF16, kv, rows,
                            lora_k, ws, ctx, stream, qkv_opts);
                        if (!ls.ok()) return ls;
                        ls = run_linear_maybe_lora(
                            w_v, normed, h, v_raw, RT::ValueDType::BF16, kv, rows,
                            lora_v, ws, ctx, stream, qkv_opts);
                        if (!ls.ok()) return ls;
                    }
                }
            }

            const auto* q_norm_w = static_cast<const bf16_t*>(ctx.host_parameters[l.q_norm].device_ptr);
            const auto* k_norm_w = static_cast<const bf16_t*>(ctx.host_parameters[l.k_norm].device_ptr);
            const bool fused_q_pre =
                d == 256u && st.rotary_dim == 64u && rows <= 16u &&
                ctx.mrope_pos_3d == nullptr && ctx.rope_positions == nullptr &&
                ctx.rope_inv_freq != nullptr && ctx.row_positions != nullptr;
            if (fused_q_pre) {
                const hipError_t qerr = launch_attn_q_preprocess_direct(
                    qproj, q_norm_w, gate_buf, q_ready, ctx.row_positions, ctx.rope_inv_freq,
                    rows, 2u * q, q, q, st.q_heads,
                    st.eps, st.rope_attention_factor, stream);
                if (qerr != hipSuccess) {
                    return Status::hip_error("direct attn q preprocess", hipGetErrorString(qerr),
                                             __FILE__, __LINE__);
                }
            } else {
                auto qn_r = ws.alloc<float>(static_cast<uint64_t>(rows) * q);
                if (!qn_r.ok()) return qn_r.status();
                Status ss = direct_split_bf16(
                    qproj, 2u * q, q_split, q, gate_buf, q, rows, q,
                    kernel::ElementwiseSplitLayout::InterleavedHeads, d, stream);
                if (!ss.ok()) return ss;
                ss = direct_rmsnorm(
                    q_split, kernel::RmsNormDataType::BF16,
                    q_norm_w, kernel::RmsNormDataType::BF16,
                    st.q_heads == 1u ? kernel::RmsNormWeightLayout::PER_FEATURE
                                     : kernel::RmsNormWeightLayout::PER_GROUP,
                    kernel::RmsNormWeightMode::ONE_PLUS,
                    qn_r.value(), kernel::RmsNormDataType::F32,
                    rows, q, d, q, q, st.eps, stream);
                if (!ss.ok()) return ss;
                ss = direct_rope(
                    qn_r.value(), RT::ValueDType::F32, q, q_ready, q,
                    rows, q, d, st.rotary_dim, st.rope_theta, st.rope_attention_factor,
                    0u, false, ctx, stream);
                if (!ss.ok()) return ss;
            }

            const bool fused_kv_pre =
                d == 256u && st.rotary_dim == 64u && st.kv_heads == 4u &&
                rows <= 16u && ctx.num_prefill_requests == 0u && ctx.num_requests <= 1u &&
                ctx.mrope_pos_3d == nullptr && ctx.rope_positions == nullptr &&
                ctx.rope_inv_freq != nullptr && ctx.row_positions != nullptr &&
                ctx.row_sequence_slots != nullptr &&
                ctx.model_state.kv_dtype == static_cast<uint32_t>(kernel::KVCacheDType::BF16) &&
                ctx.model_state.kv_bf16.k_pool != nullptr &&
                ctx.model_state.kv_bf16.v_pool != nullptr &&
                ctx.model_state.block_table.block_tables != nullptr;
            if (fused_kv_pre) {
                const auto& kv_view = ctx.model_state.kv_bf16;
                const auto& bt_view = ctx.model_state.block_table;
                kernel::KvAppendCommonArgs kva{};
                kva.k_input = k_raw;
                kva.v_input = v_raw;
                kva.k_row_stride = kv;
                kva.v_row_stride = kv;
                kva.row_sequence_slots = ctx.row_sequence_slots;
                kva.row_positions = ctx.row_positions;
                kva.block_tables = bt_view.block_tables;
                kva.block_table_stride = bt_view.block_table_stride;
                kva.max_sequences = bt_view.max_sequences;
                kva.rows = rows;
                kva.layer = attn_idx;
                kva.page_tokens = kv_view.page_tokens;
                kva.num_pages = kv_view.num_pages;
                kva.num_attention_layers = kv_view.num_attention_layers;
                kva.kv_heads = kv_view.kv_heads;
                kva.head_dim = kv_view.head_dim;
                kva.elems_per_token = kv_view.elems_per_token;
                kva.elems_per_page = kv_view.elems_per_page;
                kva.elems_per_layer = kv_view.elems_per_layer;
                const hipError_t kverr = launch_attn_kv_preprocess_direct(
                    k_raw, k_norm_w, ctx.rope_inv_freq, ctx.row_positions, kva,
                    kv_view.k_pool, kv_view.v_pool, rows, kv,
                    st.eps, st.rope_attention_factor, stream);
                if (kverr != hipSuccess) {
                    return Status::hip_error("direct attn kv preprocess", hipGetErrorString(kverr),
                                             __FILE__, __LINE__);
                }
            } else {
                {
                    auto kn_r = ws.alloc<float>(static_cast<uint64_t>(rows) * kv);
                    if (!kn_r.ok()) return kn_r.status();
                    Status ks = direct_rmsnorm(
                        k_raw, kernel::RmsNormDataType::BF16,
                        k_norm_w, kernel::RmsNormDataType::BF16,
                        st.kv_heads == 1u ? kernel::RmsNormWeightLayout::PER_FEATURE
                                          : kernel::RmsNormWeightLayout::PER_GROUP,
                        kernel::RmsNormWeightMode::ONE_PLUS,
                        kn_r.value(), kernel::RmsNormDataType::F32,
                        rows, kv, d, kv, kv, st.eps, stream);
                    if (!ks.ok()) return ks;
                    ks = direct_rope(
                        kn_r.value(), RT::ValueDType::F32, kv, k_ready, kv,
                        rows, kv, d, st.rotary_dim, st.rope_theta, st.rope_attention_factor,
                        0u, false, ctx, stream);
                    if (!ks.ok()) return ks;
                }

                Status kvs = direct_kv_append(attn_idx, k_ready, kv, v_raw, kv, kv, d, ctx, stream);
                if (!kvs.ok()) return kvs;
            }

            DirectPagedAttentionRequest pa_req{};
            pa_req.layer = attn_idx;
            pa_req.q = q_ready;
            pa_req.q_row_stride = q;
            pa_req.output = attn_ctx;
            pa_req.output_dtype = RT::ValueDType::F32;
            pa_req.output_row_stride = q;
            pa_req.q_features = q;
            pa_req.head_dim = d;
            pa_req.scale = st.attn_scale;
            Status pas = direct_paged_attention(pa_req, ctx, stream);
            if (!pas.ok()) return pas;

            const auto& w_o = ctx.weights[l.attn_o];
            const auto lora_o = has_lora && !lora_slots->is_gdn
                ? resolve_lora_spec(lora_slots->attn_o, true, extra_e, is_coda) : LoraExecSpec{};

            void* block_out_ptr = nullptr;
            if (reduce_dtype == RT::ValueDType::F32) {
                auto bo = ws.alloc<float>(static_cast<uint64_t>(rows) * h);
                if (!bo.ok()) return bo.status();
                block_out_ptr = bo.value();
            } else if (can_defer_attn) {
                block_out_ptr = deferred_out_scratch;
            } else {
                auto bo = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
                if (!bo.ok()) return bo.status();
                block_out_ptr = bo.value();
            }

            DirectLinearOptions o_opts{};
            if (tp_on && !lora_o.active()) {
                const std::size_t cbytes = static_cast<std::size_t>(rows) * h *
                    (reduce_dtype == RT::ValueDType::F32 ? 4u : 2u);
                Status pst = tp->arm_peer_write(cbytes, stream);
                if (!pst.ok()) return pst;
                o_opts.output_slot = kDirectTpPeerSlot;
            }

            const uint32_t max_attn_prod_rows = ctx.num_prefill_requests == 0u ? 64u : 16u;
            const bool attn_prod_shape =
                ((h == 5120u || h == 2560u) && q == 6144u) ||
                (h == 6656u && q == 4096u) ||
                (h == 2560u && (q == 3072u || q == 1536u));
            const bool use_exl3_attn_producer =
                !lora_o.active() && !ctx.tp_peer_armed &&
                rows <= max_attn_prod_rows && attn_prod_shape &&
                exl3_producer_weight_ok(w_o) &&
                (reinterpret_cast<uintptr_t>(attn_ctx) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(gate_buf) & 7u) == 0u;
            if (use_exl3_attn_producer) {
                kernel::Exl3AttnProducer attn_prod{attn_ctx, gate_buf, q, q};
                o_opts.exl3_attn = &attn_prod;
                if (can_defer_attn) o_opts.boundary_deferred = &attn_deferred;
                Status os = direct_linear(
                    w_o, nullptr, q, block_out_ptr, reduce_dtype, h, rows, ctx, stream, o_opts);
                if (!os.ok()) return os;
                attn_is_deferred = attn_deferred.yprime != nullptr;
            } else {
                auto gs_r = ws.alloc<float>(static_cast<uint64_t>(rows) * q);
                auto att_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * q);
                if (!gs_r.ok()) return gs_r.status();
                if (!att_r.ok()) return att_r.status();
                Status gs = direct_sigmoid_bf16_to_f32(gate_buf, q, gs_r.value(), q, rows, q, stream);
                if (!gs.ok()) return gs;
                gs = direct_mul_f32_to_bf16(attn_ctx, q, gs_r.value(), q, att_r.value(), q, rows, q, stream);
                if (!gs.ok()) return gs;
                const uint64_t oqbytes = direct_activation_quant_workspace_bytes(w_o, rows);
                if (oqbytes > 0u) {
                    auto oqws = ws.alloc_bytes(oqbytes);
                    if (!oqws.ok()) return oqws.status();
                    o_opts.act_quant_workspace = oqws.value();
                    o_opts.act_quant_max_rows = rows;
                }
                if (can_defer_attn && !lora_o.active() &&
                    w_o.format == quantization::WeightFormat::Exl3Mul24) {
                    o_opts.boundary_deferred = &attn_deferred;
                }
                Status os = run_linear_maybe_lora(
                    w_o, att_r.value(), q, block_out_ptr, reduce_dtype, h, rows,
                    lora_o, ws, ctx, stream, o_opts);
                if (!os.ok()) return os;
                attn_is_deferred = attn_deferred.yprime != nullptr;
            }

            if (tp_on) {
                Status cst = tp->combine_hidden_residual(
                    block_out_ptr, h, cur_hidden, h, attn_residual, h, rows, h, reduce_dtype, stream);
                if (!cst.ok()) return cst;
            } else if (!attn_is_deferred) {
                Status rst = direct_residual_add_bf16(
                    static_cast<const bf16_t*>(block_out_ptr), h, cur_hidden, h,
                    attn_residual, h, rows, h, stream);
                if (!rst.ok()) return rst;
            }
        }

        {
            DirectWorkspace::Scope mlp_scope(ws);
            auto gate_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * f);
            auto up_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * f);
            if (!gate_r.ok()) return gate_r.status();
            if (!up_r.ok()) return up_r.status();
            bf16_t* mlp_gate = gate_r.value();
            bf16_t* mlp_up = up_r.value();

            const auto& w_gate = ctx.weights[l.mlp_gate];
            const auto& w_up = ctx.weights[l.mlp_up];
            const auto& w_down = ctx.weights[l.mlp_down];
            const auto* post_norm_w = static_cast<const bf16_t*>(ctx.host_parameters[l.post_norm].device_ptr);
            const auto lora_up = has_lora
                ? resolve_lora_spec(lora_slots->mlp_up, true, extra_e, is_coda) : LoraExecSpec{};
            const auto lora_down = has_lora
                ? resolve_lora_spec(lora_slots->mlp_down, true, extra_e, is_coda) : LoraExecSpec{};

            bool gu_done = false;
            if (!lora_up.active()) {
                DirectExl3GroupTarget gtargets[2] = {
                    {&w_gate, mlp_gate, f},
                    {&w_up, mlp_up, f},
                };
                if (attn_is_deferred) {
                    DirectExl3BoundaryFusion bf{};
                    bf.res_a = static_cast<const bf16_t*>(attn_deferred.output);
                    bf.res_b = cur_hidden;
                    bf.residual_out = attn_residual;
                    bf.norm_weight = post_norm_w;
                    bf.norm_output = post_norm;
                    bf.res_a_stride = h;
                    bf.res_b_stride = h;
                    bf.residual_out_stride = h;
                    bf.norm_output_stride = h;
                    bf.eps = st.eps;
                    bf.deferred = &attn_deferred;
                    bf.deferred_is_first = true;
                    auto grp = direct_exl3_grouped_projections(
                        post_norm, h, rows, 2u, gtargets, ctx, stream, &bf);
                    if (!grp.ok()) return grp.status();
                    if (grp.value()) {
                        attn_is_deferred = false;
                        gu_done = true;
                    } else {
                        Status fst = flush_deferred(attn_deferred, cur_hidden, attn_residual);
                        if (!fst.ok()) return fst;
                        attn_is_deferred = false;
                    }
                }
                if (!gu_done && !attn_is_deferred) {
                    auto pf = direct_exl3_norm_prefill_multi(
                        attn_residual, h, nullptr, 0u, nullptr, 0u,
                        post_norm_w, st.eps, false, nullptr, 0u,
                        rows, h, 2u, gtargets, ctx, stream);
                    if (!pf.ok()) return pf.status();
                    if (pf.value()) gu_done = true;
                }
            }
            if (!gu_done) {
                Status st_n = direct_rmsnorm(
                    attn_residual, kernel::RmsNormDataType::BF16,
                    post_norm_w, kernel::RmsNormDataType::BF16,
                    kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
                    post_norm, kernel::RmsNormDataType::BF16,
                    rows, h, h, h, h, st.eps, stream);
                if (!st_n.ok()) return st_n;

                bool grouped_ok = false;
                if (!lora_up.active()) {
                    DirectExl3GroupTarget gtargets[2] = {
                        {&w_gate, mlp_gate, f},
                        {&w_up, mlp_up, f},
                    };
                    auto grp = direct_exl3_grouped_projections(
                        post_norm, h, rows, 2u, gtargets, ctx, stream);
                    if (!grp.ok()) return grp.status();
                    grouped_ok = grp.value();
                }
                if (!grouped_ok) {
                    DirectLinearOptions gu_opts{};
                    const uint64_t qbytes = direct_activation_quant_workspace_bytes(w_gate, rows);
                    if (qbytes > 0u) {
                        auto qws = ws.alloc_bytes(qbytes);
                        if (!qws.ok()) return qws.status();
                        gu_opts.act_quant_workspace = qws.value();
                        gu_opts.act_quant_max_rows = rows;
                        Status qst = direct_quantize_activation_for_weight(
                            w_gate, post_norm, h, qws.value(), rows, rows, stream);
                        if (!qst.ok()) return qst;
                        gu_opts.act_quant_prequantized = true;
                    }
                    bool gu_paired = false;
                    if (!lora_up.active()) {
                        auto pr = direct_linear_bf16_pair(
                            w_gate, mlp_gate, RT::ValueDType::BF16, f,
                            w_up, mlp_up, RT::ValueDType::BF16, f,
                            post_norm, h, rows, stream);
                        if (!pr.ok()) return pr.status();
                        gu_paired = pr.value();
                    }
                    if (!gu_paired) {
                        Status ls = direct_linear(
                            w_gate, post_norm, h, mlp_gate, RT::ValueDType::BF16, f, rows, ctx, stream, gu_opts);
                        if (!ls.ok()) return ls;
                        ls = run_linear_maybe_lora(
                            w_up, post_norm, h, mlp_up, RT::ValueDType::BF16, f, rows,
                            lora_up, ws, ctx, stream, gu_opts);
                        if (!ls.ok()) return ls;
                    }
                }
            }

            const bool can_defer_down =
                allow_next_boundary_defer && !tp_on && !lora_down.active() &&
                !(record_taps && is_hidden_tap_layer(li)) &&
                h == 5120u && rows <= 16u &&
                w_down.format == quantization::WeightFormat::Exl3Mul24;
            void* down_out_ptr = nullptr;
            if (reduce_dtype == RT::ValueDType::F32) {
                auto dr = ws.alloc<float>(static_cast<uint64_t>(rows) * h);
                if (!dr.ok()) return dr.status();
                down_out_ptr = dr.value();
            } else if (can_defer_down) {
                down_out_ptr = deferred_out_scratch;
            } else {
                auto dr = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
                if (!dr.ok()) return dr.status();
                down_out_ptr = dr.value();
            }

            DirectLinearOptions down_opts{};
            if (tp_on && !lora_down.active()) {
                const std::size_t cbytes = static_cast<std::size_t>(rows) * h *
                    (reduce_dtype == RT::ValueDType::F32 ? 4u : 2u);
                Status pst = tp->arm_peer_write(cbytes, stream);
                if (!pst.ok()) return pst;
                down_opts.output_slot = kDirectTpPeerSlot;
            }

            BoundaryDeferred down_deferred{};
            const uint32_t max_swiglu_prod_rows = ctx.num_prefill_requests == 0u ? 64u : 16u;
            const bool swiglu_prod_shape =
                (h == 5120u && f == 17408u) ||
                (h == 6656u && f == 19968u) ||
                (h == 2560u && (f == 640u || f == 384u || f == 256u || f == 128u));
            const bool use_exl3_swiglu_producer =
                !lora_down.active() && !ctx.tp_peer_armed &&
                rows <= max_swiglu_prod_rows && swiglu_prod_shape &&
                exl3_producer_weight_ok(w_down);
            if (use_exl3_swiglu_producer) {
                kernel::Exl3SwigluProducer sw_prod{mlp_gate, mlp_up, f, f, false};
                down_opts.exl3_swiglu = &sw_prod;
                if (can_defer_down) down_opts.boundary_deferred = &down_deferred;
                Status ds = direct_linear(
                    w_down, nullptr, f, down_out_ptr, reduce_dtype, h, rows, ctx, stream, down_opts);
                if (!ds.ok()) return ds;
            } else {
                auto sw_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * f);
                if (!sw_r.ok()) return sw_r.status();
                Status sws = direct_swiglu_bf16(mlp_gate, f, mlp_up, f, sw_r.value(), f, rows, f, stream, false);
                if (!sws.ok()) return sws;
                const uint64_t dqbytes = direct_activation_quant_workspace_bytes(w_down, rows);
                if (dqbytes > 0u) {
                    auto dqws = ws.alloc_bytes(dqbytes);
                    if (!dqws.ok()) return dqws.status();
                    down_opts.act_quant_workspace = dqws.value();
                    down_opts.act_quant_max_rows = rows;
                }
                if (can_defer_down) down_opts.boundary_deferred = &down_deferred;
                Status ds = run_linear_maybe_lora(
                    w_down, sw_r.value(), f, down_out_ptr, reduce_dtype, h, rows,
                    lora_down, ws, ctx, stream, down_opts);
                if (!ds.ok()) return ds;
            }

            if (down_deferred.yprime != nullptr) {
                has_deferred = true;
                deferred_state = down_deferred;
                deferred_prev_res = attn_residual;
                deferred_out_buf = static_cast<bf16_t*>(down_out_ptr);
                std::swap(cur_hidden, next_hidden);
                std::swap(res_scratch, next_hidden);
                return Status::make_ok();
            }

            if (tp_on) {
                Status cst = tp->combine_hidden_residual(
                    down_out_ptr, h, attn_residual, h, next_hidden, h, rows, h, reduce_dtype, stream);
                if (!cst.ok()) return cst;
            } else {
                Status rst = direct_residual_add_bf16(
                    static_cast<const bf16_t*>(down_out_ptr), h, attn_residual, h,
                    next_hidden, h, rows, h, stream);
                if (!rst.ok()) return rst;
            }
            std::swap(cur_hidden, next_hidden);
        }

        if (record_taps && !st.hidden_taps.empty()) {
            for (size_t t = 0u; t < st.hidden_taps.size(); ++t) {
                if (st.hidden_taps[t] == li) {
                    void* tap_dst = ctx.external_outputs[4u + t];
                    if (tap_dst == nullptr) {
                        return Status::invalid_state("qwen35 direct: null hidden tap buffer",
                                                     __FILE__, __LINE__);
                    }
                    const hipError_t cerr = hipMemcpyAsync(
                        tap_dst, cur_hidden,
                        static_cast<size_t>(rows) * h * sizeof(bf16_t),
                        hipMemcpyDeviceToDevice, stream);
                    if (cerr != hipSuccess) {
                        return Status::hip_error("qwen35 direct hidden tap copy",
                                                 hipGetErrorString(cerr), __FILE__, __LINE__);
                    }
                }
            }
        }
        return Status::make_ok();
    };

    const uint32_t nlayers = static_cast<uint32_t>(st.layers.size());
    if (!st.use_loop) {
        for (uint32_t li = 0u; li < nlayers; ++li) {
            bool allow_next_defer = false;
            if (li + 1u < nlayers) {
                const auto& nl = st.layers[li + 1u];
                if (nl.is_gdn) {
                    const RT::WeightSlot* all_nws[4] = {
                        &ctx.weights[nl.gdn_qkv], &ctx.weights[nl.gdn_z],
                        &ctx.weights[nl.gdn_b], &ctx.weights[nl.gdn_a]};
                    uint32_t cnt = 0u;
                    while (cnt < 4u && valid_exl3_boundary_target(*all_nws[cnt])) ++cnt;
                    allow_next_defer = cnt >= 2u && exl3_boundary_group_fits(all_nws, cnt);
                } else {
                    const RT::WeightSlot* all_nws[3] = {
                        &ctx.weights[nl.attn_q], &ctx.weights[nl.attn_k], &ctx.weights[nl.attn_v]};
                    uint32_t cnt = 0u;
                    while (cnt < 3u && valid_exl3_boundary_target(*all_nws[cnt])) ++cnt;
                    allow_next_defer = cnt >= 2u && exl3_boundary_group_fits(all_nws, cnt);
                }
            }
            Status lst = run_layer(li, true, nullptr, 0u, false, allow_next_defer);
            if (!lst.ok()) return lst;
        }
    } else {
        for (uint32_t li = 0u; li < st.core_start; ++li) {
            Status lst = run_layer(li, true, nullptr, 0u, false, false);
            if (!lst.ok()) return lst;
        }
        auto anchor_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        auto mprev_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        if (!anchor_r.ok()) return anchor_r.status();
        if (!mprev_r.ok()) return mprev_r.status();
        bf16_t* anchor = anchor_r.value();
        bf16_t* m_prev = mprev_r.value();
        const size_t hbytes = static_cast<size_t>(rows) * h * sizeof(bf16_t);
        if (hipMemcpyAsync(anchor, cur_hidden, hbytes, hipMemcpyDeviceToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(m_prev, cur_hidden, hbytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) {
            return Status::hip_error("looped anchor copy", hipGetErrorString(hipGetLastError()),
                                     __FILE__, __LINE__);
        }
        for (uint32_t pass = 0u; pass < st.loop_depth; ++pass) {
            const uint32_t extra_e = pass > 0u ? (pass - 1u) : 0u;
            if (pass > 0u) {
                if (hipMemcpyAsync(m_prev, cur_hidden, hbytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) {
                    return Status::hip_error("looped m_prev copy", hipGetErrorString(hipGetLastError()),
                                             __FILE__, __LINE__);
                }
                Status wst = direct_looped_workspace_entry(
                    m_prev, h, anchor, h, next_hidden, h,
                    ctx.weights[st.entry_a_w], ctx.weights[st.entry_b_w],
                    static_cast<const float*>(ctx.host_parameters[st.entry_norms_p].device_ptr),
                    static_cast<const float*>(ctx.host_parameters[st.entry_gates_p[extra_e]].device_ptr),
                    h, st.entry_rank, 1u, 0u, 1e-5f, ctx, stream);
                if (!wst.ok()) return wst;
                std::swap(cur_hidden, next_hidden);
            }
            const bool final_pass = (pass + 1u == st.loop_depth);
            for (uint32_t i = 0u; i < st.core_end - st.core_start; ++i) {
                const uint32_t li = st.core_start + i;
                const LayerLoraSlots* lora_ptr = nullptr;
                if (pass > 0u) {
                    const auto& cs = st.core_steps[i];
                    Status mst = direct_looped_cross_pass_mixer(
                        cur_hidden, h, m_prev, h, next_hidden, h,
                        ctx.weights[cs.mix_a], ctx.weights[cs.mix_b],
                        static_cast<const float*>(ctx.host_parameters[cs.mix_norm].device_ptr),
                        static_cast<const float*>(ctx.host_parameters[cs.mix_gates[extra_e]].device_ptr),
                        h, st.mixer_rank, 1u, 1e-5f, ctx, stream);
                    if (!mst.ok()) return mst;
                    std::swap(cur_hidden, next_hidden);
                    lora_ptr = &cs.lora;
                }
                Status lst = run_layer(li, final_pass, lora_ptr, extra_e, false, false);
                if (!lst.ok()) return lst;
            }
        }
        if (st.loop_cd_alpha != 0.0f && st.loop_gate_mode != 0u) {
            Status cdst = direct_looped_cd_hidden(
                cur_hidden, h, m_prev, h, next_hidden, h, h,
                st.loop_cd_alpha, 1e-5f, st.loop_gate_mode,
                st.think_start_id, st.think_end_id, ctx, stream);
            if (!cdst.ok()) return cdst;
            std::swap(cur_hidden, next_hidden);
        }
        for (uint32_t li = st.core_end; li < nlayers; ++li) {
            const uint32_t coda_idx = li - st.core_end;
            const LayerLoraSlots* lora_ptr =
                coda_idx < st.coda_layers.size() ? &st.coda_layers[coda_idx] : nullptr;
            Status lst = run_layer(li, true, lora_ptr, 0u, true, false);
            if (!lst.ok()) return lst;
        }
    }

    const hipError_t cpy_err = hipMemcpyAsync(
        token_hidden_out, cur_hidden,
        static_cast<size_t>(rows) * h * sizeof(bf16_t),
        hipMemcpyDeviceToDevice, stream);
    if (cpy_err != hipSuccess) {
        return Status::hip_error("qwen35 token_hidden copy", hipGetErrorString(cpy_err),
                                 __FILE__, __LINE__);
    }

    const auto* final_norm_w = static_cast<const bf16_t*>(ctx.host_parameters[st.final_norm_param].device_ptr);
    if (st.emit_normed_token_hidden) {
        const uint32_t out_idx = 4u + static_cast<uint32_t>(st.hidden_taps.size());
        auto* normed_tok_out = static_cast<bf16_t*>(ctx.external_outputs[out_idx]);
        if (normed_tok_out == nullptr) {
            return Status::invalid_state("qwen35 direct: null normed_token_hidden", __FILE__, __LINE__);
        }
        Status nst = direct_rmsnorm(
            token_hidden_out, kernel::RmsNormDataType::BF16,
            final_norm_w, kernel::RmsNormDataType::BF16,
            kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
            normed_tok_out, kernel::RmsNormDataType::BF16,
            rows, h, h, h, h, st.eps, stream);
        if (!nst.ok()) return nst;
    }

    const uint32_t mo = ctx.actual_outputs;
    if (mo == 0u) return Status::make_ok();
    auto* selected = static_cast<bf16_t*>(ctx.external_outputs[0]);
    auto* logits = static_cast<float*>(ctx.external_outputs[1]);
    auto* sampled = static_cast<int32_t*>(ctx.external_outputs[2]);
    if (selected == nullptr || logits == nullptr || sampled == nullptr) {
        return Status::invalid_state("qwen35 tail: missing output buffers", __FILE__, __LINE__);
    }

    const auto& lmw = ctx.weights[st.lm_head_weight];
    DirectWorkspace::Scope tail_scope(ws);

    const bool use_final_producer =
        !st.vocab_parallel_lm_head && !ctx.num_prefill_requests &&
        mo <= 32u && rows <= 32u && ctx.batch_context != nullptr &&
        lmw.format == quantization::WeightFormat::Exl3Mul24 &&
        !lmw.has_exl3_linear_dense2b() &&
        lmw.rows == 248320u && lmw.payload.exl3.ka == 6u && !lmw.payload.exl3.half_rate &&
        (h == 2560u || h == 5120u) && (!tp_on || h == 2560u);

    if (use_final_producer) {
        FinalProducer fp{};
        fp.input = token_hidden_out;
        fp.gathered = selected;
        fp.weight = final_norm_w;
        fp.batch = ctx.batch_context;
        fp.input_stride = h;
        fp.gathered_stride = h;
        fp.eps = st.eps;
        fp.features = h;
        fp.zero_offset = false;
        DirectLinearOptions lm_opts{};
        lm_opts.final_producer = &fp;
        Status ls = direct_linear(lmw, nullptr, h, logits, RT::ValueDType::F32, st.out_vocab, mo, ctx, stream, lm_opts);
        if (!ls.ok()) return ls;
        return direct_sampling_f32(logits, st.out_vocab, st.out_vocab, sampled, ctx, stream);
    }

    auto norm_r = ws.alloc<bf16_t>(static_cast<uint64_t>(mo) * h);
    if (!norm_r.ok()) return norm_r.status();
    bf16_t* normalized = norm_r.value();

    Status gs = direct_output_gather(token_hidden_out, h, selected, h, h, RT::ValueDType::BF16, ctx, stream);
    if (!gs.ok()) return gs;
    gs = direct_rmsnorm(
        selected, kernel::RmsNormDataType::BF16,
        final_norm_w, kernel::RmsNormDataType::BF16,
        kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
        normalized, kernel::RmsNormDataType::BF16,
        mo, h, h, h, h, st.eps, stream);
    if (!gs.ok()) return gs;

    if (tp_on && st.vocab_parallel_lm_head) {
        Status pst = tp->prepare_vocab_logits(logits, mo, st.out_vocab, st.lm_local_cols, stream);
        if (!pst.ok()) return pst;
    }

    DirectLinearOptions lm_opts{};
    const uint64_t lmqbytes = direct_activation_quant_workspace_bytes(lmw, mo);
    if (lmqbytes > 0u) {
        auto lmws = ws.alloc_bytes(lmqbytes);
        if (!lmws.ok()) return lmws.status();
        lm_opts.act_quant_workspace = lmws.value();
        lm_opts.act_quant_max_rows = mo;
    }
    gs = direct_linear(lmw, normalized, h, logits, RT::ValueDType::F32, st.out_vocab, mo, ctx, stream, lm_opts);
    if (!gs.ok()) return gs;

    bool sampled_done = false;
    if (tp_on && st.vocab_parallel_lm_head) {
        auto comb = tp->combine_vocab_logits_or_argmax(
            logits, mo, st.out_vocab, st.lm_local_cols, sampled, stream);
        if (!comb.ok()) return comb.status();
        sampled_done = comb.value();
    }
    if (!sampled_done) {
        return direct_sampling_f32(logits, st.out_vocab, st.out_vocab, sampled, ctx, stream);
    }
    return Status::make_ok();
}

Status run_qwen35_direct(void* raw_state, HostExecutionContext& ctx, hipStream_t stream) {
    const auto* st = static_cast<const Qwen35DirectState*>(raw_state);
    if (st == nullptr) {
        return Status::invalid_state("qwen35 direct: null state", __FILE__, __LINE__);
    }
    return run_qwen35_body(*st, ctx, nullptr, stream);
}

Status run_qwen35_tp_direct(
    void* raw_state,
    HostExecutionContext& ctx,
    hipStream_t stream,
    RT::TpBarrierHook* tp_barrier,
    int tp_rank) {
    const auto* st = static_cast<const Qwen35DirectState*>(raw_state);
    if (st == nullptr) {
        return Status::invalid_state("qwen35 tp direct: null state", __FILE__, __LINE__);
    }
    uint32_t attn_sig = 0u;
    const bool use_prefill = ctx.role == RT::ExecutionRole::Prefill;
    if (!qwen35_attention_plan_sig(raw_state, ctx, use_prefill, attn_sig)) {
        attn_sig = UINT32_MAX;
    }
    const uint64_t hidden_bytes = static_cast<uint64_t>(ctx.actual_rows) * st->hidden_size *
        (st->tp_combine_f32 ? 4u : 2u);
    const bool argmax_ok = st->vocab_parallel_lm_head &&
        direct_tp_greedy_argmax_allowed(ctx) &&
        tp_barrier != nullptr && tp_barrier->supports_argmax_reduce();
    const uint64_t vocab_bytes = (st->vocab_parallel_lm_head && !argmax_ok)
        ? (static_cast<uint64_t>(ctx.actual_outputs) * st->out_vocab * sizeof(float))
        : 0u;
    const uint64_t max_bytes = std::max(hidden_bytes, vocab_bytes);
    auto body = [](void* ptr, DirectTpSession& session, hipStream_t s) -> Status {
        return run_qwen35_body(*static_cast<const Qwen35DirectState*>(ptr), session.ctx, &session, s);
    };
    return direct_tp_execute(
        ctx, tp_barrier, tp_rank, st->out_vocab, st->tp_barriers, max_bytes, attn_sig, stream,
        body, const_cast<Qwen35DirectState*>(st));
}

Status run_qwen35_mtp_direct(void* raw_state, HostExecutionContext& ctx, hipStream_t stream) {
    const auto* st = static_cast<const Qwen35MtpDirectState*>(raw_state);
    if (st == nullptr) {
        return Status::invalid_state("qwen35 mtp direct: null state", __FILE__, __LINE__);
    }
    const uint32_t rows = ctx.actual_rows;
    if (rows == 0u) return Status::make_ok();
    if (ctx.external_inputs == nullptr || ctx.external_outputs == nullptr ||
        ctx.external_inputs[0] == nullptr || ctx.external_inputs[1] == nullptr) {
        return Status::invalid_state("qwen35 mtp direct: missing external inputs", __FILE__, __LINE__);
    }
    const auto* token_ids = static_cast<const int32_t*>(ctx.external_inputs[0]);
    const auto* hidden_in = static_cast<const bf16_t*>(ctx.external_inputs[1]);

    DirectWorkspace ws(ctx.workspace, ctx.workspace_bytes);
    const uint32_t h = st->hidden_size;
    const uint32_t f = st->intermediate_size;
    const uint32_t q = st->q_features;
    const uint32_t kv = st->kv_features;
    const uint32_t d = st->head_dim;

    auto x_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
    auto layer_out_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
    if (!x_r.ok()) return x_r.status();
    if (!layer_out_r.ok()) return layer_out_r.status();
    bf16_t* x = x_r.value();
    bf16_t* layer_out = layer_out_r.value();

    {
        DirectWorkspace::Scope fc_scope(ws);
        auto emb_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        auto en_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        auto hn_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        auto cat_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * (2u * h));
        if (!emb_r.ok()) return emb_r.status();
        if (!en_r.ok()) return en_r.status();
        if (!hn_r.ok()) return hn_r.status();
        if (!cat_r.ok()) return cat_r.status();

        Status s = direct_embedding(ctx.weights[st->embed_weight], token_ids, emb_r.value(), rows, h, ctx, stream);
        if (!s.ok()) return s;
        s = direct_rmsnorm(
            emb_r.value(), kernel::RmsNormDataType::BF16,
            ctx.host_parameters[st->p_enorm].device_ptr, kernel::RmsNormDataType::BF16,
            kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
            en_r.value(), kernel::RmsNormDataType::BF16, rows, h, h, h, h, st->eps, stream);
        if (!s.ok()) return s;
        s = direct_rmsnorm(
            hidden_in, kernel::RmsNormDataType::BF16,
            ctx.host_parameters[st->p_hnorm].device_ptr, kernel::RmsNormDataType::BF16,
            kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
            hn_r.value(), kernel::RmsNormDataType::BF16, rows, h, h, h, h, st->eps, stream);
        if (!s.ok()) return s;
        s = direct_concat_bf16(en_r.value(), h, hn_r.value(), h, cat_r.value(), 2u * h, rows, h, h, stream);
        if (!s.ok()) return s;
        const auto& fcw = ctx.weights[st->fc_weight];
        DirectLinearOptions fc_opts{};
        const uint64_t fc_qb = direct_activation_quant_workspace_bytes(fcw, rows);
        if (fc_qb > 0u) {
            auto fws = ws.alloc_bytes(fc_qb);
            if (!fws.ok()) return fws.status();
            fc_opts.act_quant_workspace = fws.value();
            fc_opts.act_quant_max_rows = rows;
        }
        s = direct_linear(fcw, cat_r.value(), 2u * h, x, RT::ValueDType::BF16, h, rows, ctx, stream, fc_opts);
        if (!s.ok()) return s;
    }

    auto attn_res_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
    if (!attn_res_r.ok()) return attn_res_r.status();
    bf16_t* attn_residual = attn_res_r.value();

    {
        DirectWorkspace::Scope attn_scope(ws);
        auto norm_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        auto qproj_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * (2u * q));
        auto k_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * kv);
        auto v_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * kv);
        auto q_split_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * q);
        auto gate_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * q);
        auto qn_r = ws.alloc<float>(static_cast<uint64_t>(rows) * q);
        auto kn_r = ws.alloc<float>(static_cast<uint64_t>(rows) * kv);
        auto qr_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * q);
        auto kr_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * kv);
        auto ctx_r = ws.alloc<float>(static_cast<uint64_t>(rows) * q);
        auto bo_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        if (!norm_r.ok()) return norm_r.status();
        if (!qproj_r.ok()) return qproj_r.status();
        if (!k_r.ok()) return k_r.status();
        if (!v_r.ok()) return v_r.status();
        if (!q_split_r.ok()) return q_split_r.status();
        if (!gate_r.ok()) return gate_r.status();
        if (!qn_r.ok()) return qn_r.status();
        if (!kn_r.ok()) return kn_r.status();
        if (!qr_r.ok()) return qr_r.status();
        if (!kr_r.ok()) return kr_r.status();
        if (!ctx_r.ok()) return ctx_r.status();
        if (!bo_r.ok()) return bo_r.status();

        Status s = direct_rmsnorm(
            x, kernel::RmsNormDataType::BF16,
            ctx.host_parameters[st->p_inorm].device_ptr, kernel::RmsNormDataType::BF16,
            kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
            norm_r.value(), kernel::RmsNormDataType::BF16, rows, h, h, h, h, st->eps, stream);
        if (!s.ok()) return s;

        const auto& qw = ctx.weights[st->attn_q];
        DirectLinearOptions qkv_opts{};
        const uint64_t qkv_qb = direct_activation_quant_workspace_bytes(qw, rows);
        if (qkv_qb > 0u) {
            auto qws = ws.alloc_bytes(qkv_qb);
            if (!qws.ok()) return qws.status();
            qkv_opts.act_quant_workspace = qws.value();
            qkv_opts.act_quant_max_rows = rows;
            s = direct_quantize_activation_for_weight(qw, norm_r.value(), h, qws.value(), rows, rows, stream);
            if (!s.ok()) return s;
            qkv_opts.act_quant_prequantized = true;
        }
        s = direct_linear(qw, norm_r.value(), h, qproj_r.value(), RT::ValueDType::BF16, 2u * q, rows, ctx, stream, qkv_opts);
        if (!s.ok()) return s;
        s = direct_linear(ctx.weights[st->attn_k], norm_r.value(), h, k_r.value(), RT::ValueDType::BF16, kv, rows, ctx, stream, qkv_opts);
        if (!s.ok()) return s;
        s = direct_linear(ctx.weights[st->attn_v], norm_r.value(), h, v_r.value(), RT::ValueDType::BF16, kv, rows, ctx, stream, qkv_opts);
        if (!s.ok()) return s;

        s = direct_split_bf16(
            qproj_r.value(), 2u * q, q_split_r.value(), q, gate_r.value(), q, rows, q,
            kernel::ElementwiseSplitLayout::InterleavedHeads, d, stream);
        if (!s.ok()) return s;
        s = direct_rmsnorm(
            q_split_r.value(), kernel::RmsNormDataType::BF16,
            ctx.host_parameters[st->p_qnorm].device_ptr, kernel::RmsNormDataType::BF16,
            st->q_heads == 1u ? kernel::RmsNormWeightLayout::PER_FEATURE : kernel::RmsNormWeightLayout::PER_GROUP,
            kernel::RmsNormWeightMode::ONE_PLUS, qn_r.value(), kernel::RmsNormDataType::F32,
            rows, q, d, q, q, st->eps, stream);
        if (!s.ok()) return s;
        s = direct_rope(qn_r.value(), RT::ValueDType::F32, q, qr_r.value(), q,
                        rows, q, d, st->rotary_dim, st->rope_theta, st->rope_attention_factor, 0u, false, ctx, stream);
        if (!s.ok()) return s;
        s = direct_rmsnorm(
            k_r.value(), kernel::RmsNormDataType::BF16,
            ctx.host_parameters[st->p_knorm].device_ptr, kernel::RmsNormDataType::BF16,
            st->kv_heads == 1u ? kernel::RmsNormWeightLayout::PER_FEATURE : kernel::RmsNormWeightLayout::PER_GROUP,
            kernel::RmsNormWeightMode::ONE_PLUS, kn_r.value(), kernel::RmsNormDataType::F32,
            rows, kv, d, kv, kv, st->eps, stream);
        if (!s.ok()) return s;
        s = direct_rope(kn_r.value(), RT::ValueDType::F32, kv, kr_r.value(), kv,
                        rows, kv, d, st->rotary_dim, st->rope_theta, st->rope_attention_factor, 0u, false, ctx, stream);
        if (!s.ok()) return s;

        s = direct_kv_append(0u, kr_r.value(), kv, v_r.value(), kv, kv, d, ctx, stream);
        if (!s.ok()) return s;
        DirectPagedAttentionRequest pa_req{};
        pa_req.layer = 0u;
        pa_req.q = qr_r.value();
        pa_req.q_row_stride = q;
        pa_req.output = ctx_r.value();
        pa_req.output_dtype = RT::ValueDType::F32;
        pa_req.output_row_stride = q;
        pa_req.q_features = q;
        pa_req.head_dim = d;
        pa_req.scale = st->attn_scale;
        s = direct_paged_attention(pa_req, ctx, stream);
        if (!s.ok()) return s;

        auto gs_r = ws.alloc<float>(static_cast<uint64_t>(rows) * q);
        auto att_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * q);
        if (!gs_r.ok()) return gs_r.status();
        if (!att_r.ok()) return att_r.status();
        s = direct_sigmoid_bf16_to_f32(gate_r.value(), q, gs_r.value(), q, rows, q, stream);
        if (!s.ok()) return s;
        s = direct_mul_f32_to_bf16(ctx_r.value(), q, gs_r.value(), q, att_r.value(), q, rows, q, stream);
        if (!s.ok()) return s;

        const auto& ow = ctx.weights[st->attn_o];
        DirectLinearOptions o_opts{};
        const uint64_t o_qb = direct_activation_quant_workspace_bytes(ow, rows);
        if (o_qb > 0u) {
            auto ows = ws.alloc_bytes(o_qb);
            if (!ows.ok()) return ows.status();
            o_opts.act_quant_workspace = ows.value();
            o_opts.act_quant_max_rows = rows;
        }
        s = direct_linear(ow, att_r.value(), q, bo_r.value(), RT::ValueDType::BF16, h, rows, ctx, stream, o_opts);
        if (!s.ok()) return s;
        s = direct_residual_add_bf16(bo_r.value(), h, x, h, attn_residual, h, rows, h, stream);
        if (!s.ok()) return s;
    }

    {
        DirectWorkspace::Scope mlp_scope(ws);
        auto pn_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        auto gate_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * f);
        auto up_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * f);
        auto sw_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * f);
        auto dn_r = ws.alloc<bf16_t>(static_cast<uint64_t>(rows) * h);
        if (!pn_r.ok()) return pn_r.status();
        if (!gate_r.ok()) return gate_r.status();
        if (!up_r.ok()) return up_r.status();
        if (!sw_r.ok()) return sw_r.status();
        if (!dn_r.ok()) return dn_r.status();

        Status s = direct_rmsnorm(
            attn_residual, kernel::RmsNormDataType::BF16,
            ctx.host_parameters[st->p_postnorm].device_ptr, kernel::RmsNormDataType::BF16,
            kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
            pn_r.value(), kernel::RmsNormDataType::BF16, rows, h, h, h, h, st->eps, stream);
        if (!s.ok()) return s;

        const auto& gw = ctx.weights[st->mlp_gate];
        DirectLinearOptions gu_opts{};
        const uint64_t gu_qb = direct_activation_quant_workspace_bytes(gw, rows);
        if (gu_qb > 0u) {
            auto gws = ws.alloc_bytes(gu_qb);
            if (!gws.ok()) return gws.status();
            gu_opts.act_quant_workspace = gws.value();
            gu_opts.act_quant_max_rows = rows;
            s = direct_quantize_activation_for_weight(gw, pn_r.value(), h, gws.value(), rows, rows, stream);
            if (!s.ok()) return s;
            gu_opts.act_quant_prequantized = true;
        }
        s = direct_linear(gw, pn_r.value(), h, gate_r.value(), RT::ValueDType::BF16, f, rows, ctx, stream, gu_opts);
        if (!s.ok()) return s;
        s = direct_linear(ctx.weights[st->mlp_up], pn_r.value(), h, up_r.value(), RT::ValueDType::BF16, f, rows, ctx, stream, gu_opts);
        if (!s.ok()) return s;
        s = direct_swiglu_bf16(gate_r.value(), f, up_r.value(), f, sw_r.value(), f, rows, f, stream, false);
        if (!s.ok()) return s;

        const auto& dw = ctx.weights[st->mlp_down];
        DirectLinearOptions d_opts{};
        const uint64_t d_qb = direct_activation_quant_workspace_bytes(dw, rows);
        if (d_qb > 0u) {
            auto dws = ws.alloc_bytes(d_qb);
            if (!dws.ok()) return dws.status();
            d_opts.act_quant_workspace = dws.value();
            d_opts.act_quant_max_rows = rows;
        }
        s = direct_linear(dw, sw_r.value(), f, dn_r.value(), RT::ValueDType::BF16, h, rows, ctx, stream, d_opts);
        if (!s.ok()) return s;
        s = direct_residual_add_bf16(dn_r.value(), h, attn_residual, h, layer_out, h, rows, h, stream);
        if (!s.ok()) return s;
    }

    const uint32_t mo = ctx.actual_outputs;
    if (mo == 0u) return Status::make_ok();
    auto* selected = static_cast<bf16_t*>(ctx.external_outputs[0]);
    auto* logits = static_cast<float*>(ctx.external_outputs[1]);
    auto* sampled = static_cast<int32_t*>(ctx.external_outputs[2]);
    auto* normed_out = static_cast<bf16_t*>(ctx.external_outputs[3]);
    if (selected == nullptr || logits == nullptr || sampled == nullptr || normed_out == nullptr) {
        return Status::invalid_state("qwen35 mtp tail: missing output buffers", __FILE__, __LINE__);
    }
    Status s = direct_output_gather(layer_out, h, selected, h, h, RT::ValueDType::BF16, ctx, stream);
    if (!s.ok()) return s;
    s = direct_rmsnorm(
        selected, kernel::RmsNormDataType::BF16,
        ctx.host_parameters[st->p_finalnorm].device_ptr, kernel::RmsNormDataType::BF16,
        kernel::RmsNormWeightLayout::PER_FEATURE, kernel::RmsNormWeightMode::ONE_PLUS,
        normed_out, kernel::RmsNormDataType::BF16, mo, h, h, h, h, st->eps, stream);
    if (!s.ok()) return s;

    const auto& lmw = ctx.weights[st->lm_head_weight];
    DirectLinearOptions lm_opts{};
    const uint64_t lm_qb = direct_activation_quant_workspace_bytes(lmw, mo);
    if (lm_qb > 0u) {
        auto lmws = ws.alloc_bytes(lm_qb);
        if (!lmws.ok()) return lmws.status();
        lm_opts.act_quant_workspace = lmws.value();
        lm_opts.act_quant_max_rows = mo;
    }
    s = direct_linear(lmw, normed_out, h, logits, RT::ValueDType::F32, st->vocab_size, mo, ctx, stream, lm_opts);
    if (!s.ok()) return s;
    return direct_sampling_f32(logits, st->vocab_size, st->vocab_size, sampled, ctx, stream);
}

uint64_t compute_qwen35_workspace_bytes(
    const Qwen35DirectState& st,
    const std::vector<RT::WeightSlot>& weights,
    uint32_t max_rows,
    uint32_t max_outputs) {
    const uint64_t r = std::max<uint64_t>(1u, max_rows);
    const uint64_t mo = std::max<uint64_t>(1u, max_outputs);
    auto a = [](uint64_t bytes) { return DirectWorkspace::align_up(bytes, 256u); };

    uint64_t max_qbytes = 0u;
    for (const auto& w : weights) {
        max_qbytes = std::max(max_qbytes, direct_activation_quant_workspace_bytes(w, max_rows));
        max_qbytes = std::max(max_qbytes, direct_activation_quant_workspace_bytes(w, max_outputs));
    }
    const uint64_t h_bf16 = a(r * st.hidden_size * sizeof(bf16_t));
    const uint64_t h_f32 = a(r * st.hidden_size * sizeof(float));
    const uint64_t base = h_bf16 * (st.use_loop ? 7u : 5u);

    const uint64_t gdn_bytes =
        h_bf16 +
        a(r * st.conv_features * sizeof(bf16_t)) * 2u +
        a(r * st.conv_features * sizeof(float)) +
        a(r * st.value_features * sizeof(bf16_t)) * 3u +
        a(r * st.value_features * sizeof(float)) * 3u +
        a(r * st.value_heads * sizeof(bf16_t)) * 2u +
        a(r * st.qk_features * sizeof(float)) * 3u +
        h_f32 + a(max_qbytes) + (st.use_loop ? a(r * st.conv_features * sizeof(bf16_t)) : 0u);

    const uint64_t attn_bytes =
        h_bf16 +
        a(r * 2u * st.q_features * sizeof(bf16_t)) * (st.use_loop ? 2u : 1u) +
        a(r * st.kv_features * sizeof(bf16_t)) * 3u +
        a(r * st.q_features * sizeof(bf16_t)) * 4u +
        a(r * st.q_features * sizeof(float)) * 3u +
        a(r * st.kv_features * sizeof(float)) +
        h_f32 + a(max_qbytes);

    const uint64_t mlp_bytes =
        a(r * st.intermediate_size * sizeof(bf16_t)) * (st.use_loop ? 4u : 3u) +
        h_f32 * (st.use_loop ? 2u : 1u) + a(max_qbytes);

    const uint64_t tail_bytes = a(mo * st.hidden_size * sizeof(bf16_t)) + a(max_qbytes);
    return a(base + std::max({gdn_bytes, attn_bytes, mlp_bytes, tail_bytes}) + 4096u);
}

uint64_t compute_qwen35_mtp_workspace_bytes(
    const Qwen35MtpDirectState& st,
    const std::vector<RT::WeightSlot>& weights,
    uint32_t max_rows,
    uint32_t max_outputs) {
    const uint64_t r = std::max<uint64_t>(1u, max_rows);
    auto a = [](uint64_t bytes) { return DirectWorkspace::align_up(bytes, 256u); };
    uint64_t max_qbytes = 0u;
    for (const auto& w : weights) {
        max_qbytes = std::max(max_qbytes, direct_activation_quant_workspace_bytes(w, max_rows));
        max_qbytes = std::max(max_qbytes, direct_activation_quant_workspace_bytes(w, max_outputs));
    }
    const uint64_t h_bf16 = a(r * st.hidden_size * sizeof(bf16_t));
    const uint64_t fc_bytes = h_bf16 * 3u + a(r * 2u * st.hidden_size * sizeof(bf16_t)) + a(max_qbytes);
    const uint64_t attn_bytes =
        h_bf16 * 2u +
        a(r * 2u * st.q_features * sizeof(bf16_t)) +
        a(r * st.kv_features * sizeof(bf16_t)) * 3u +
        a(r * st.q_features * sizeof(bf16_t)) * 4u +
        a(r * st.q_features * sizeof(float)) * 3u +
        a(r * st.kv_features * sizeof(float)) +
        a(max_qbytes);
    const uint64_t mlp_bytes =
        h_bf16 * 2u + a(r * st.intermediate_size * sizeof(bf16_t)) * 3u + a(max_qbytes);
    return a(h_bf16 * 3u + std::max({fc_bytes, attn_bytes, mlp_bytes}) + 4096u);
}

}

Result<DirectBuildResult> build_qwen35_direct_forward(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const Qwen35DirectOptions& options) {
    Status st = validate_qwen35_geometry(config, weights, options.tp);
    if (!st.ok()) return st;

    const uint32_t num_layers = static_cast<uint32_t>(config.num_hidden_layers);
    for (size_t t = 0u; t < options.hidden_taps.size(); ++t) {
        if (options.hidden_taps[t] >= weights.layers.size()) {
            return Status::invalid_argument("hidden tap layer index out of range", __FILE__, __LINE__);
        }
        for (size_t u = 0u; u < t; ++u) {
            if (options.hidden_taps[u] == options.hidden_taps[t]) {
                return Status::invalid_argument("duplicate hidden tap layer index", __FILE__, __LINE__);
            }
        }
    }

    auto state = std::make_shared<Qwen35DirectState>();
    state->hidden_size = static_cast<uint32_t>(config.hidden_size);
    state->vocab_size = static_cast<uint32_t>(config.vocab_size);
    state->key_heads = static_cast<uint32_t>(config.linear_num_key_heads);
    state->value_heads = static_cast<uint32_t>(config.linear_num_value_heads);
    state->key_head_dim = static_cast<uint32_t>(config.linear_key_head_dim);
    state->value_head_dim = static_cast<uint32_t>(config.linear_value_head_dim);
    state->conv_kernel = static_cast<uint32_t>(config.linear_conv_kernel_dim);
    state->q_heads = static_cast<uint32_t>(config.num_attention_heads);
    state->kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    state->head_dim = static_cast<uint32_t>(config.attention_head_dim);
    state->intermediate_size = static_cast<uint32_t>(config.ffn.intermediate_size);
    const bool tp_active = options.tp != nullptr && options.tp->tp_size > 1u;
    if (tp_active) {
        state->key_heads = options.tp->local_gdn_key_heads;
        state->value_heads = options.tp->local_gdn_value_heads;
        state->q_heads = options.tp->local_attention_heads;
        state->kv_heads = options.tp->local_key_value_heads;
        state->intermediate_size = options.tp->local_intermediate_size;
    }
    state->rope_theta = config.rope_theta != 0.0f ? config.rope_theta : 10000000.0f;
    state->eps = config.rms_norm_eps != 0.0f ? config.rms_norm_eps : 1e-6f;
    const float partial = config.partial_rotary_factor != 0.0f ? config.partial_rotary_factor : 0.25f;
    state->rotary_dim = static_cast<uint32_t>(static_cast<double>(state->head_dim) * static_cast<double>(partial));
    state->rope_attention_factor = static_cast<float>(options.rope_profile.attention_factor);
    state->q_features = state->q_heads * state->head_dim;
    state->kv_features = state->kv_heads * state->head_dim;
    state->qk_features = state->key_heads * state->key_head_dim;
    state->value_features = state->value_heads * state->value_head_dim;
    state->conv_features = 2u * state->qk_features + state->value_features;
    state->attn_scale = state->head_dim != 0u ? (1.0f / std::sqrt(static_cast<float>(state->head_dim))) : 1.0f;
    state->gdn_q_scale = state->key_head_dim != 0u ? (1.0f / std::sqrt(static_cast<float>(state->key_head_dim))) : 1.0f;
    state->embed_tp_combine = weights.embed_tokens.partition.has_value();
    state->tp_combine_f32 = options.tp_combine_f32;
    state->emit_normed_token_hidden = options.emit_normed_token_hidden;
    state->hidden_taps.assign(options.hidden_taps.begin(), options.hidden_taps.end());

    DirectBuildResult out;
    bool needs_exl3 = false;
    auto add_weight = [&](const MW& w) -> uint32_t {
        auto slot = make_weight_slot(w);
        if (slot.format == quantization::WeightFormat::Exl3Mul24) needs_exl3 = true;
        out.weights.push_back(slot);
        return static_cast<uint32_t>(out.weights.size() - 1u);
    };
    auto reg_param = [&](const gpu::Tensor& t) -> uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = t.data<void>();
        s.elements = static_cast<uint32_t>(tensor_element_count(t));
        s.dtype = t.element_size() == 2u ? RT::ValueDType::BF16 : RT::ValueDType::F32;
        out.parameters.push_back(s);
        return static_cast<uint32_t>(out.parameters.size() - 1u);
    };

    state->embed_weight = add_weight(weights.embed_tokens);
    state->layers.resize(num_layers);
    for (uint32_t li = 0u; li < num_layers; ++li) {
        const auto& lw = weights.layers[li];
        auto& dst = state->layers[li];
        dst.is_gdn = lw.is_gdn;
        if (lw.is_gdn) {
            dst.gdn_qkv = add_weight(lw.attn_in_proj_qkv);
            dst.gdn_z = add_weight(lw.attn_in_proj_z);
            dst.gdn_b = add_weight(lw.attn_in_proj_b);
            dst.gdn_a = add_weight(lw.attn_in_proj_a);
            dst.gdn_out = add_weight(lw.attn_out_proj);
        } else {
            dst.attn_q = add_weight(lw.attn_q_proj);
            dst.attn_k = add_weight(lw.attn_k_proj);
            dst.attn_v = add_weight(lw.attn_v_proj);
            dst.attn_o = add_weight(lw.attn_o_proj);
        }
        dst.mlp_gate = add_weight(lw.ffn.gate);
        dst.mlp_up = add_weight(lw.ffn.up);
        dst.mlp_down = add_weight(lw.ffn.down);
    }
    const bool lm_tied = weights.lm_head_tied;
    state->lm_head_weight = lm_tied ? state->embed_weight : add_weight(weights.lm_head);

    for (uint32_t li = 0u; li < num_layers; ++li) {
        const auto& lw = weights.layers[li];
        auto& dst = state->layers[li];
        if (lw.input_layernorm_weight.ndim() > 0u) dst.input_norm = reg_param(lw.input_layernorm_weight);
        if (lw.post_attention_layernorm_weight.ndim() > 0u) dst.post_norm = reg_param(lw.post_attention_layernorm_weight);
        if (lw.is_gdn) {
            if (lw.attn_conv1d_weight.ndim() > 0u) dst.conv_weight = reg_param(lw.attn_conv1d_weight);
            if (lw.attn_norm_weight.ndim() > 0u) dst.gdn_norm = reg_param(lw.attn_norm_weight);
            if (lw.attn_dt_bias.ndim() > 0u) dst.dt_bias = reg_param(lw.attn_dt_bias);
            if (lw.attn_A_log.ndim() > 0u) dst.a_log = reg_param(lw.attn_A_log);
        } else {
            if (lw.attn_q_norm_weight.ndim() > 0u) dst.q_norm = reg_param(lw.attn_q_norm_weight);
            if (lw.attn_k_norm_weight.ndim() > 0u) dst.k_norm = reg_param(lw.attn_k_norm_weight);
        }
    }
    if (weights.final_norm_weight.ndim() > 0u) {
        state->final_norm_param = reg_param(weights.final_norm_weight);
    }

    const LoopedAdapterWeights* adapter = options.looped_adapter;
    const uint32_t loop_depth = (adapter != nullptr && options.loop_depth > 1u) ? options.loop_depth : 1u;
    const bool use_loop = loop_depth > 1u && adapter != nullptr && adapter->active();
    if (options.loop_depth > 1u && !use_loop) {
        return Status::invalid_argument("loop_depth > 1 requires a loaded looped adapter", __FILE__, __LINE__);
    }
    if (use_loop && tp_active) {
        return Status::unsupported("looped adapter does not support tensor parallelism", __FILE__, __LINE__);
    }
    if (use_loop && options.loop_depth != adapter->loop_depth) {
        return Status::invalid_argument("requested loop_depth differs from loaded adapter configuration", __FILE__, __LINE__);
    }
    if (use_loop && (adapter->meta.core_end > num_layers || adapter->meta.core_start >= adapter->meta.core_end)) {
        return Status::invalid_argument("looped adapter core range exceeds model layers", __FILE__, __LINE__);
    }

    state->use_loop = use_loop;
    state->loop_depth = loop_depth;
    if (use_loop) {
        const uint32_t extra_passes = loop_depth - 1u;
        state->core_start = adapter->meta.core_start;
        state->core_end = adapter->meta.core_end;
        state->entry_rank = adapter->meta.entry_rank;
        state->mixer_rank = adapter->meta.mixer_rank;
        state->loop_cd_alpha = options.loop_cd_alpha;
        state->loop_gate_mode = static_cast<uint32_t>(options.loop_gate);
        state->think_start_id = adapter->think_start_token_id;
        state->think_end_id = adapter->think_end_token_id;
        state->entry_a_w = add_weight(adapter->entry_a);
        state->entry_b_w = add_weight(adapter->entry_b);
        state->entry_norms_p = reg_param(adapter->entry_norms);
        state->entry_gates_p.resize(extra_passes);
        for (uint32_t e = 0u; e < extra_passes; ++e) {
            state->entry_gates_p[e] = reg_param(adapter->entry_gates[e]);
        }
        auto reg_lora_pair = [&](const LoopedLoraPair& src, uint32_t rank, bool with_gates) {
            LoraPairSlot dst;
            dst.w_a = add_weight(src.lora_a);
            dst.w_b = add_weight(src.lora_b);
            dst.coda_scale = src.coda_scale;
            dst.rank = rank;
            if (with_gates) {
                dst.gates.resize(extra_passes);
                for (uint32_t e = 0u; e < extra_passes; ++e) {
                    dst.gates[e] = reg_param(src.pass_gates[e]);
                }
            }
            return dst;
        };
        auto reg_layer_lora = [&](const LoopedLayerLoraWeights& src, uint32_t rank, bool with_gates) {
            LayerLoraSlots dst;
            dst.is_gdn = src.is_gdn;
            if (src.is_gdn) {
                dst.gdn_qkv = reg_lora_pair(src.gdn_qkv, rank, with_gates);
                dst.gdn_b = reg_lora_pair(src.gdn_b, rank, with_gates);
                dst.gdn_a = reg_lora_pair(src.gdn_a, rank, with_gates);
                dst.gdn_out = reg_lora_pair(src.gdn_out, rank, with_gates);
            } else {
                dst.attn_q = reg_lora_pair(src.attn_q, rank, with_gates);
                dst.attn_k = reg_lora_pair(src.attn_k, rank, with_gates);
                dst.attn_v = reg_lora_pair(src.attn_v, rank, with_gates);
                dst.attn_o = reg_lora_pair(src.attn_o, rank, with_gates);
            }
            dst.mlp_up = reg_lora_pair(src.mlp_up, rank, with_gates);
            dst.mlp_down = reg_lora_pair(src.mlp_down, rank, with_gates);
            return dst;
        };
        state->core_steps.resize(adapter->core_steps.size());
        for (size_t i = 0u; i < adapter->core_steps.size(); ++i) {
            const auto& src = adapter->core_steps[i];
            auto& dst = state->core_steps[i];
            dst.mix_a = add_weight(src.mix_a);
            dst.mix_b = add_weight(src.mix_b);
            dst.mix_norm = reg_param(src.mix_norm);
            dst.mix_gates.resize(extra_passes);
            for (uint32_t e = 0u; e < extra_passes; ++e) {
                dst.mix_gates[e] = reg_param(src.mix_gates[e]);
            }
            dst.lora = reg_layer_lora(src.lora, adapter->meta.lora_rank, true);
        }
        state->coda_layers.resize(adapter->coda_layers.size());
        for (size_t j = 0u; j < adapter->coda_layers.size(); ++j) {
            state->coda_layers[j] = reg_layer_lora(adapter->coda_layers[j], adapter->meta.coda_lora_rank, false);
        }
    }

    const MW* lmw = lm_tied ? &weights.embed_tokens : &weights.lm_head;
    const uint64_t global_vocab = config.vocab_size;
    bool vocab_parallel = false;
    uint32_t lm_col_offset = 0u;
    const bool shardable =
        lmw->encoding == shelf::weights::MatrixEncoding::Bf16 ||
        lmw->encoding == shelf::weights::MatrixEncoding::Int8W32 ||
        lmw->encoding == shelf::weights::MatrixEncoding::Exl3;
    if (!lm_tied && tp_active && options.tp->vocab_parallel_lm_head && shardable &&
        lmw->partition.has_value()) {
        const auto& part = lmw->partition.value();
        vocab_parallel = part.axis == 0 && part.count == options.tp->tp_size &&
            part.index == options.tp->tp_rank &&
            lmw->rows == options.tp->local_vocab_size &&
            static_cast<uint64_t>(lmw->rows) * part.count == global_vocab;
        if (vocab_parallel) {
            lm_col_offset = static_cast<uint32_t>(part.index) * lmw->rows;
        }
    }
    if (!vocab_parallel && lmw->rows != global_vocab) {
        return Status::unsupported("vocab sharded lm_head requires vocab parallel lowering", __FILE__, __LINE__);
    }
    state->vocab_parallel_lm_head = vocab_parallel;
    state->lm_local_cols = vocab_parallel ? lmw->rows : 0u;
    state->out_vocab = vocab_parallel ? static_cast<uint32_t>(global_vocab) : lmw->rows;
    if (vocab_parallel) {
        out.weights[state->lm_head_weight].output_col_offset = lm_col_offset;
        out.weights[state->lm_head_weight].output_col_total = state->out_vocab;
    }

    for (uint32_t li = 0u; li < num_layers; ++li) {
        if (state->layers[li].is_gdn) ++state->num_gdn_states;
        else ++state->num_attn_states;
    }
    if (use_loop) {
        const uint32_t extra = loop_depth - 1u;
        for (uint32_t li = state->core_start; li < state->core_end; ++li) {
            if (state->layers[li].is_gdn) state->num_gdn_states += extra;
            else state->num_attn_states += extra;
        }
    }
    state->tp_barriers = (state->embed_tp_combine ? 1u : 0u) + 2u * num_layers +
                         (state->vocab_parallel_lm_head ? 1u : 0u);
    state->workspace_bytes = compute_qwen35_workspace_bytes(
        *state, out.weights, options.max_batch_rows, options.max_output_rows);

    out.hooks.run = &run_qwen35_direct;
    out.hooks.run_tp = &run_qwen35_tp_direct;
    out.hooks.attention_plan_sig = &qwen35_attention_plan_sig;
    out.hooks.plan_spec.workspace_bytes = state->workspace_bytes;
    out.hooks.plan_spec.external_input_count = 1u;
    out.hooks.plan_spec.external_output_count =
        4u + static_cast<uint32_t>(state->hidden_taps.size()) +
        (state->emit_normed_token_hidden ? 1u : 0u);
    out.hooks.plan_spec.logits_width = state->out_vocab;
    out.hooks.plan_spec.needs_exl3_workspace = needs_exl3;
    out.hooks.plan_spec.head_screen_weight_slot = state->lm_head_weight;
    const std::size_t hidden_combine =
        static_cast<std::size_t>(std::max<uint32_t>(1u, options.max_batch_rows)) *
        state->hidden_size * (state->tp_combine_f32 ? sizeof(float) : sizeof(bf16_t));
    const std::size_t vocab_combine = state->vocab_parallel_lm_head
        ? static_cast<std::size_t>(std::max<uint32_t>(1u, options.max_output_rows)) *
              state->out_vocab * sizeof(float)
        : 0u;
    out.hooks.plan_spec.tp_max_combine_bytes = std::max(hidden_combine, vocab_combine);
    out.hooks.plan_spec.tp_has_vocab_argmax = state->vocab_parallel_lm_head;
    out.hooks.state = std::move(state);
    return out;
}

Result<DirectBuildResult> build_qwen35_mtp_direct_forward(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const EffectiveRopeProfile& rope_profile,
    const shelf::weights::MatrixWeight* lm_head_override,
    uint32_t max_batch_rows,
    uint32_t max_output_rows) {
    if (!weights.mtp.present) {
        return Status::unsupported("model has no MTP weights", __FILE__, __LINE__);
    }
    uint32_t h = 0u, fc_in = 0u, f = 0u, q = 0u, kv = 0u, qproj = 0u, d = 0u;
    Status st = checked_u32(config.hidden_size, "invalid MTP hidden size", h);
    if (!st.ok()) return st;
    st = checked_double(h, "invalid MTP fc geometry", fc_in);
    if (!st.ok()) return st;
    st = checked_u32(config.ffn.intermediate_size, "invalid MTP intermediate size", f);
    if (!st.ok()) return st;
    st = checked_product(config.num_attention_heads, config.attention_head_dim, "invalid MTP q geometry", q);
    if (!st.ok()) return st;
    st = checked_product(config.num_key_value_heads, config.attention_head_dim, "invalid MTP kv geometry", kv);
    if (!st.ok()) return st;
    st = checked_double(q, "invalid MTP gated q geometry", qproj);
    if (!st.ok()) return st;
    st = checked_u32(config.attention_head_dim, "invalid MTP head dim", d);
    if (!st.ok()) return st;

    const auto& m = weights.mtp;
    const auto& l = m.layer;
    st = validate_mtp_vector(m.pre_fc_norm_embedding_weight, h, "mtp.pre_fc_norm_embedding.weight");
    if (!st.ok()) return st;
    st = validate_mtp_vector(m.pre_fc_norm_hidden_weight, h, "mtp.pre_fc_norm_hidden.weight");
    if (!st.ok()) return st;
    st = validate_mtp_vector(m.final_norm_weight, h, "mtp.norm.weight");
    if (!st.ok()) return st;
    st = validate_mtp_matrix(m.fc, h, fc_in, "mtp.fc.weight");
    if (!st.ok()) return st;
    st = validate_mtp_vector(l.input_layernorm_weight, h, "mtp.layers.0.input_layernorm.weight");
    if (!st.ok()) return st;
    st = validate_mtp_vector(l.post_attention_layernorm_weight, h, "mtp.layers.0.post_attention_layernorm.weight");
    if (!st.ok()) return st;
    st = validate_mtp_matrix(l.ffn.gate, f, h, "mtp.layers.0.mlp.gate_proj.weight");
    if (!st.ok()) return st;
    st = validate_mtp_matrix(l.ffn.up, f, h, "mtp.layers.0.mlp.up_proj.weight");
    if (!st.ok()) return st;
    st = validate_mtp_matrix(l.ffn.down, h, f, "mtp.layers.0.mlp.down_proj.weight");
    if (!st.ok()) return st;
    st = validate_mtp_matrix(l.attn_q_proj, qproj, h, "mtp.layers.0.self_attn.q_proj.weight");
    if (!st.ok()) return st;
    st = validate_mtp_matrix(l.attn_k_proj, kv, h, "mtp.layers.0.self_attn.k_proj.weight");
    if (!st.ok()) return st;
    st = validate_mtp_matrix(l.attn_v_proj, kv, h, "mtp.layers.0.self_attn.v_proj.weight");
    if (!st.ok()) return st;
    st = validate_mtp_matrix(l.attn_o_proj, h, q, "mtp.layers.0.self_attn.o_proj.weight");
    if (!st.ok()) return st;
    st = validate_mtp_vector(l.attn_q_norm_weight, d, "mtp.layers.0.self_attn.q_norm.weight");
    if (!st.ok()) return st;
    st = validate_mtp_vector(l.attn_k_norm_weight, d, "mtp.layers.0.self_attn.k_norm.weight");
    if (!st.ok()) return st;

    const MW* lmw = lm_head_override != nullptr
        ? lm_head_override
        : (weights.lm_head_tied ? &weights.embed_tokens : &weights.lm_head);
    if (lmw->rows != config.vocab_size) {
        return Status::unsupported("mtp lowering requires an unsharded lm_head", __FILE__, __LINE__);
    }

    auto state = std::make_shared<Qwen35MtpDirectState>();
    state->hidden_size = h;
    state->intermediate_size = f;
    state->vocab_size = lmw->rows;
    state->q_heads = static_cast<uint32_t>(config.num_attention_heads);
    state->kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    state->head_dim = d;
    state->q_features = q;
    state->kv_features = kv;
    state->eps = config.rms_norm_eps != 0.0f ? config.rms_norm_eps : 1e-6f;
    state->rope_theta = config.rope_theta != 0.0f ? config.rope_theta : 10000000.0f;
    const float partial = config.partial_rotary_factor != 0.0f ? config.partial_rotary_factor : 0.25f;
    state->rotary_dim = static_cast<uint32_t>(static_cast<double>(d) * static_cast<double>(partial));
    state->rope_attention_factor = static_cast<float>(rope_profile.attention_factor);
    state->attn_scale = d != 0u ? (1.0f / std::sqrt(static_cast<float>(d))) : 1.0f;

    DirectBuildResult out;
    bool needs_exl3 = false;
    auto add_weight = [&](const MW& w) -> uint32_t {
        auto slot = make_weight_slot(w);
        if (slot.format == quantization::WeightFormat::Exl3Mul24) needs_exl3 = true;
        out.weights.push_back(slot);
        return static_cast<uint32_t>(out.weights.size() - 1u);
    };
    auto reg_param = [&](const gpu::Tensor& t) -> uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = t.data<void>();
        s.elements = static_cast<uint32_t>(tensor_element_count(t));
        s.dtype = t.element_size() == 2u ? RT::ValueDType::BF16 : RT::ValueDType::F32;
        out.parameters.push_back(s);
        return static_cast<uint32_t>(out.parameters.size() - 1u);
    };

    state->embed_weight = add_weight(weights.embed_tokens);
    state->lm_head_weight =
        (lm_head_override == nullptr && weights.lm_head_tied) ? state->embed_weight : add_weight(*lmw);
    state->fc_weight = add_weight(m.fc);
    state->attn_q = add_weight(l.attn_q_proj);
    state->attn_k = add_weight(l.attn_k_proj);
    state->attn_v = add_weight(l.attn_v_proj);
    state->attn_o = add_weight(l.attn_o_proj);
    state->mlp_gate = add_weight(l.ffn.gate);
    state->mlp_up = add_weight(l.ffn.up);
    state->mlp_down = add_weight(l.ffn.down);

    state->p_enorm = reg_param(m.pre_fc_norm_embedding_weight);
    state->p_hnorm = reg_param(m.pre_fc_norm_hidden_weight);
    state->p_inorm = reg_param(l.input_layernorm_weight);
    state->p_postnorm = reg_param(l.post_attention_layernorm_weight);
    state->p_qnorm = reg_param(l.attn_q_norm_weight);
    state->p_knorm = reg_param(l.attn_k_norm_weight);
    state->p_finalnorm = reg_param(m.final_norm_weight);

    state->workspace_bytes = compute_qwen35_mtp_workspace_bytes(
        *state, out.weights, max_batch_rows, max_output_rows);

    out.hooks.run = &run_qwen35_mtp_direct;
    out.hooks.attention_plan_sig = &qwen35_mtp_attention_plan_sig;
    out.hooks.plan_spec.workspace_bytes = state->workspace_bytes;
    out.hooks.plan_spec.external_input_count = 2u;
    out.hooks.plan_spec.external_output_count = 4u;
    out.hooks.plan_spec.logits_width = state->vocab_size;
    out.hooks.plan_spec.needs_exl3_workspace = needs_exl3;
    out.hooks.plan_spec.head_screen_weight_slot = state->lm_head_weight;
    out.hooks.state = std::move(state);
    return out;
}

}
