#include <shelf/models/hunyuan_dense/model/direct_forward.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/models/common/weight_slot.h>
#include <shelf/models/hunyuan_dense/kernels/decode.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace shelf::hunyuan_dense {
namespace {

using namespace ::shelf::execution;
namespace RT = ::shelf::runtime;

std::uint32_t padded_rows(std::uint32_t max_rows) noexcept {
    auto br = RT::resolve_row_bucket(max_rows > 0u ? max_rows : 1u);
    if (br.ok()) {
        const std::uint32_t lim = RT::row_bucket_limit(br.value());
        if (lim > max_rows) return lim;
    }
    return max_rows > 0u ? max_rows : 16u;
}

std::size_t compute_workspace_bytes(
    const DirectModelState& st,
    const std::vector<RT::WeightSlot>& weights,
    std::uint32_t max_rows,
    std::uint32_t max_outputs) noexcept {
    const std::uint64_t r = padded_rows(max_rows);
    const std::uint64_t mo = std::max<std::uint64_t>(1u, max_outputs);
    const auto a256 = [](std::uint64_t v) { return DirectWorkspace::align_up(v, 256u); };

    std::uint64_t max_quant_attn = 0u;
    std::uint64_t max_quant_mlp = 0u;
    std::uint64_t max_quant_tail =
        direct_activation_quant_workspace_bytes(weights[st.lm_head_weight], static_cast<std::uint32_t>(mo));
    for (const auto& l : st.layers) {
        max_quant_attn = std::max(max_quant_attn, direct_activation_quant_workspace_bytes(weights[l.q_proj], static_cast<std::uint32_t>(r)));
        max_quant_attn = std::max(max_quant_attn, direct_activation_quant_workspace_bytes(weights[l.o_proj], static_cast<std::uint32_t>(r)));
        max_quant_mlp = std::max(max_quant_mlp, direct_activation_quant_workspace_bytes(weights[l.gate_proj], static_cast<std::uint32_t>(r)));
        max_quant_mlp = std::max(max_quant_mlp, direct_activation_quant_workspace_bytes(weights[l.down_proj], static_cast<std::uint32_t>(r)));
    }

    const std::uint64_t h_bytes = a256(r * st.hidden_size * sizeof(bf16_t));
    const std::uint64_t q_bytes = a256(r * st.q_features * sizeof(bf16_t));
    const std::uint64_t kv_bytes = a256(r * st.kv_features * sizeof(bf16_t));
    const std::uint64_t f_bytes = a256(r * st.intermediate_size * sizeof(bf16_t));
    const std::uint64_t mo_h_bytes = a256(mo * st.hidden_size * sizeof(bf16_t));

    const std::uint64_t attn_bytes =
        h_bytes * 3u + q_bytes * 3u + kv_bytes * 4u + a256(max_quant_attn);
    const std::uint64_t mlp_bytes =
        h_bytes * 3u + f_bytes * 3u + a256(max_quant_mlp);
    const std::uint64_t tail_bytes = mo_h_bytes + a256(max_quant_tail);

    return static_cast<std::size_t>(std::max({attn_bytes, mlp_bytes, tail_bytes}) + 1024u);
}

bool try_hunyuan_qk_rope_norm_kv_append_direct(
    const DirectModelState& st,
    const DirectLayerSlots& l,
    std::uint32_t layer_idx,
    const bf16_t* q_in,
    const bf16_t* k_in,
    const bf16_t* v_in,
    bf16_t* q_out,
    HostExecutionContext& ctx,
    hipStream_t stream,
    Status& out_status) {
    if (ctx.actual_rows < 2u || ctx.actual_rows > 65535u || st.head_dim != 128u ||
        ctx.tp_active || ctx.value_trace || ctx.layer_override_count ||
        ctx.rope_positions != nullptr || ctx.mrope_pos_3d != nullptr ||
        ctx.prefix_capture_count != 0u ||
        ctx.row_positions == nullptr || ctx.row_sequence_slots == nullptr ||
        ctx.host_parameters == nullptr || ctx.rope_inv_freq == nullptr ||
        ctx.rope_table_stride < 64u || ctx.rope_table_count == 0u) {
        return false;
    }
    const bool is_bf16 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::BF16);
    const bool is_fp8 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::FP8_E4M3);
    if (!is_bf16 && !is_fp8) return false;
    if (l.query_layernorm >= ctx.host_parameter_count ||
        l.key_layernorm >= ctx.host_parameter_count) {
        return false;
    }
    const auto& qp = ctx.host_parameters[l.query_layernorm];
    const auto& kp = ctx.host_parameters[l.key_layernorm];
    if (qp.dtype != RT::ValueDType::BF16 || qp.elements != 128u || !qp.device_ptr ||
        kp.dtype != RT::ValueDType::BF16 || kp.elements != 128u || !kp.device_ptr) {
        return false;
    }
    const auto& table = ctx.model_state.block_table;
    if (!table.block_tables || !table.max_sequences || !table.block_table_stride) return false;
    if (is_bf16) {
        const auto& kv = ctx.model_state.kv_bf16;
        if (layer_idx >= kv.num_attention_layers || kv.head_dim != 128u ||
            kv.kv_heads != st.num_key_value_heads || !kv.k_pool || !kv.v_pool ||
            !kv.page_tokens || !kv.num_pages) {
            return false;
        }
    } else {
        const auto& kv = ctx.model_state.kv_fp8;
        if (layer_idx >= kv.num_attention_layers || kv.head_dim != 128u ||
            kv.kv_heads != st.num_key_value_heads || !kv.k_pool || !kv.v_pool ||
            !kv.k_scale_pool || !kv.v_scale_pool || !kv.page_tokens || !kv.num_pages) {
            return false;
        }
    }

    kernel::HunyuanQkRopeNormKvArgs args{};
    args.q_in = q_in;
    args.k_in = k_in;
    args.v_in = v_in;
    args.q_out = q_out;
    args.q_norm = static_cast<const bf16_t*>(qp.device_ptr);
    args.k_norm = static_cast<const bf16_t*>(kp.device_ptr);
    args.inv_freq = ctx.rope_inv_freq;
    args.positions = ctx.row_positions;
    args.slots = ctx.row_sequence_slots;
    args.table = table;
    args.kv_bf16 = ctx.model_state.kv_bf16;
    args.kv_fp8 = ctx.model_state.kv_fp8;
    args.rows = ctx.actual_rows;
    args.q_heads = st.num_attention_heads;
    args.kv_heads = st.num_key_value_heads;
    args.q_in_stride = st.q_features;
    args.k_in_stride = st.kv_features;
    args.v_in_stride = st.kv_features;
    args.q_out_stride = st.q_features;
    args.layer = layer_idx;
    args.kv_is_fp8 = is_fp8 ? 1u : 0u;
    args.eps = st.rms_norm_eps;
    args.mode = 0u;

    const hipError_t err = kernel::launch_hunyuan_qk_rope_norm_kv_append(args, stream);
    if (err != hipSuccess) {
        out_status = Status::hip_error("hunyuan qk_rope_norm_kv_append", hipGetErrorString(err),
                                       __FILE__, __LINE__);
        return true;
    }
    record_physical_launch(1);
    for (std::uint32_t j = 0u; j < 5u; ++j) record_optimized_op();
    out_status = Status::make_ok();
    return true;
}

bool hunyuan_attention_plan_sig(
    void* model_state,
    const HostExecutionContext& ctx,
    bool use_prefill,
    std::uint32_t& out_key) {
    const auto* st = static_cast<const DirectModelState*>(model_state);
    if (st == nullptr || st->layers.empty() || ctx.workspace == nullptr) {
        out_key = 0u;
        return true;
    }
    DirectPagedAttentionRequest req{};
    req.layer = 0u;
    req.q = reinterpret_cast<const bf16_t*>(ctx.workspace);
    req.q_row_stride = st->q_features;
    req.output = ctx.workspace;
    req.output_dtype = RT::ValueDType::BF16;
    req.output_row_stride = st->q_features;
    req.q_features = st->q_features;
    req.head_dim = st->head_dim;
    req.scale = st->attn_scale;
    req.sliding_window = 0u;
    auto sig = direct_paged_attention_plan_signature(req, ctx, use_prefill);
    if (!sig.ok()) return false;
    out_key = sig.value();
    return true;
}

Status run_hunyuan_dense_direct(
    void* model_state,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto* st = static_cast<const DirectModelState*>(model_state);
    if (st == nullptr) {
        return Status::invalid_state("hunyuan_dense direct: null state", __FILE__, __LINE__);
    }
    if (ctx.external_input_count < 1u || ctx.external_output_count < 4u ||
        ctx.weights == nullptr || ctx.host_parameters == nullptr) {
        return Status::invalid_state("hunyuan_dense direct: incomplete context", __FILE__, __LINE__);
    }
    const std::uint32_t rows = ctx.actual_rows;
    const auto* token_ids = static_cast<const std::int32_t*>(ctx.external_inputs[0]);
    auto* token_hidden = static_cast<bf16_t*>(ctx.external_outputs[3]);
    if (token_ids == nullptr || token_hidden == nullptr) {
        return Status::invalid_state("hunyuan_dense direct: missing io buffers", __FILE__, __LINE__);
    }

    DirectWorkspace ws(ctx.workspace, st->workspace_bytes);
    const std::uint32_t h = st->hidden_size;
    const std::uint32_t d = st->head_dim;
    const std::uint32_t q = st->q_features;
    const std::uint32_t kv = st->kv_features;
    const std::uint32_t f = st->intermediate_size;
    const bool small_qk_group = (d == 128u);

    Status s = direct_embedding(
        ctx.weights[st->embed_weight], token_ids, token_hidden, rows, h, ctx, stream);
    if (!s.ok()) return s;

    for (std::uint32_t i = 0u; i < static_cast<std::uint32_t>(st->layers.size()); ++i) {
        const auto& l = st->layers[i];
        DirectWorkspace::Scope layer_scope(ws);

        auto ar_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
        if (!ar_res.ok()) return ar_res.status();
        bf16_t* ar = ar_res.value();

        {
            DirectWorkspace::Scope attn_scope(ws);
            auto norm_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            auto qraw_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
            auto kraw_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * kv);
            auto v_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * kv);
            auto qn_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
            auto context_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
            auto o_out_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            if (!norm_res.ok()) return norm_res.status();
            if (!qraw_res.ok()) return qraw_res.status();
            if (!kraw_res.ok()) return kraw_res.status();
            if (!v_res.ok()) return v_res.status();
            if (!qn_res.ok()) return qn_res.status();
            if (!context_res.ok()) return context_res.status();
            if (!o_out_res.ok()) return o_out_res.status();

            bf16_t* norm_buf = norm_res.value();
            bf16_t* qraw = qraw_res.value();
            bf16_t* kraw = kraw_res.value();
            bf16_t* v = v_res.value();
            bf16_t* qn = qn_res.value();
            bf16_t* context = context_res.value();
            bf16_t* o_out = o_out_res.value();

            s = direct_rmsnorm_offset_bf16(
                token_hidden,
                static_cast<const bf16_t*>(ctx.host_parameters[l.input_layernorm].device_ptr),
                norm_buf, rows, h, h, h, h, true, st->rms_norm_eps, 0.0f, stream, false);
            if (!s.ok()) return s;

            const auto& qw = ctx.weights[l.q_proj];
            const auto& kw = ctx.weights[l.k_proj];
            const auto& vw = ctx.weights[l.v_proj];
            DirectLinearOptions qkv_opts{};
            const std::uint64_t qkv_qbytes = direct_activation_quant_workspace_bytes(qw, rows);
            if (qkv_qbytes > 0u) {
                auto qws = ws.alloc_bytes(qkv_qbytes);
                if (!qws.ok()) return qws.status();
                qkv_opts.act_quant_workspace = qws.value();
                qkv_opts.act_quant_max_rows = rows;
                s = direct_quantize_activation_for_weight(qw, norm_buf, h, qws.value(), rows, rows, stream);
                if (!s.ok()) return s;
                qkv_opts.act_quant_prequantized = true;
            }
            s = direct_linear(qw, norm_buf, h, qraw, RT::ValueDType::BF16, q, rows, ctx, stream, qkv_opts);
            if (!s.ok()) return s;
            s = direct_linear(kw, norm_buf, h, kraw, RT::ValueDType::BF16, kv, rows, ctx, stream, qkv_opts);
            if (!s.ok()) return s;
            s = direct_linear(vw, norm_buf, h, v, RT::ValueDType::BF16, kv, rows, ctx, stream, qkv_opts);
            if (!s.ok()) return s;

            Status fused_st = Status::make_ok();
            if (try_hunyuan_qk_rope_norm_kv_append_direct(
                    *st, l, i, qraw, kraw, v, qn, ctx, stream, fused_st)) {
                if (!fused_st.ok()) return fused_st;
            } else {
                DirectWorkspace::Scope qk_scope(ws);
                auto qr_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
                auto kr_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * kv);
                auto kn_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * kv);
                if (!qr_res.ok()) return qr_res.status();
                if (!kr_res.ok()) return kr_res.status();
                if (!kn_res.ok()) return kn_res.status();
                bf16_t* qr = qr_res.value();
                bf16_t* kr = kr_res.value();
                bf16_t* kn = kn_res.value();

                s = direct_rope(qraw, RT::ValueDType::BF16, q, qr, q, rows, q, d, d,
                                st->rope_theta, 1.0f, 0u, true, ctx, stream);
                if (!s.ok()) return s;
                s = direct_rope(kraw, RT::ValueDType::BF16, kv, kr, kv, rows, kv, d, d,
                                st->rope_theta, 1.0f, 0u, true, ctx, stream);
                if (!s.ok()) return s;
                s = direct_rmsnorm_offset_bf16(
                    qr, static_cast<const bf16_t*>(ctx.host_parameters[l.query_layernorm].device_ptr),
                    qn, rows, q, d, q, q, false, st->rms_norm_eps, 0.0f, stream, small_qk_group);
                if (!s.ok()) return s;
                s = direct_rmsnorm_offset_bf16(
                    kr, static_cast<const bf16_t*>(ctx.host_parameters[l.key_layernorm].device_ptr),
                    kn, rows, kv, d, kv, kv, false, st->rms_norm_eps, 0.0f, stream, small_qk_group);
                if (!s.ok()) return s;
                s = direct_kv_append(i, kn, kv, v, kv, kv, d, ctx, stream);
                if (!s.ok()) return s;
            }

            DirectPagedAttentionRequest attn_req{};
            attn_req.layer = i;
            attn_req.q = qn;
            attn_req.q_row_stride = q;
            attn_req.output = context;
            attn_req.output_dtype = RT::ValueDType::BF16;
            attn_req.output_row_stride = q;
            attn_req.q_features = q;
            attn_req.head_dim = d;
            attn_req.scale = st->attn_scale;
            s = direct_paged_attention(attn_req, ctx, stream);
            if (!s.ok()) return s;

            const auto& ow = ctx.weights[l.o_proj];
            DirectLinearOptions o_opts{};
            const std::uint64_t o_qbytes = direct_activation_quant_workspace_bytes(ow, rows);
            if (o_qbytes > 0u) {
                auto ows = ws.alloc_bytes(o_qbytes);
                if (!ows.ok()) return ows.status();
                o_opts.act_quant_workspace = ows.value();
                o_opts.act_quant_max_rows = rows;
            }
            s = direct_linear(ow, context, q, o_out, RT::ValueDType::BF16, h, rows, ctx, stream, o_opts);
            if (!s.ok()) return s;
            s = direct_residual_add_bf16(token_hidden, h, o_out, h, ar, h, rows, h, stream);
            if (!s.ok()) return s;
        }

        {
            DirectWorkspace::Scope mlp_scope(ws);
            auto norm_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            auto gate_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
            auto up_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
            auto prod_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
            auto down_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            if (!norm_res.ok()) return norm_res.status();
            if (!gate_res.ok()) return gate_res.status();
            if (!up_res.ok()) return up_res.status();
            if (!prod_res.ok()) return prod_res.status();
            if (!down_res.ok()) return down_res.status();

            bf16_t* norm_buf = norm_res.value();
            bf16_t* gate = gate_res.value();
            bf16_t* up = up_res.value();
            bf16_t* prod = prod_res.value();
            bf16_t* down = down_res.value();

            s = direct_rmsnorm_offset_bf16(
                ar,
                static_cast<const bf16_t*>(ctx.host_parameters[l.post_attention_layernorm].device_ptr),
                norm_buf, rows, h, h, h, h, true, st->rms_norm_eps, 0.0f, stream, false);
            if (!s.ok()) return s;

            const auto& gw = ctx.weights[l.gate_proj];
            const auto& uw = ctx.weights[l.up_proj];
            DirectLinearOptions gu_opts{};
            const std::uint64_t gu_qbytes = direct_activation_quant_workspace_bytes(gw, rows);
            if (gu_qbytes > 0u) {
                auto gws = ws.alloc_bytes(gu_qbytes);
                if (!gws.ok()) return gws.status();
                gu_opts.act_quant_workspace = gws.value();
                gu_opts.act_quant_max_rows = rows;
                s = direct_quantize_activation_for_weight(gw, norm_buf, h, gws.value(), rows, rows, stream);
                if (!s.ok()) return s;
                gu_opts.act_quant_prequantized = true;
            }
            s = direct_linear(gw, norm_buf, h, gate, RT::ValueDType::BF16, f, rows, ctx, stream, gu_opts);
            if (!s.ok()) return s;
            s = direct_linear(uw, norm_buf, h, up, RT::ValueDType::BF16, f, rows, ctx, stream, gu_opts);
            if (!s.ok()) return s;

            s = direct_swiglu_bf16(gate, f, up, f, prod, f, rows, f, stream, true);
            if (!s.ok()) return s;

            const auto& dw = ctx.weights[l.down_proj];
            DirectLinearOptions d_opts{};
            const std::uint64_t d_qbytes = direct_activation_quant_workspace_bytes(dw, rows);
            if (d_qbytes > 0u) {
                auto dws = ws.alloc_bytes(d_qbytes);
                if (!dws.ok()) return dws.status();
                d_opts.act_quant_workspace = dws.value();
                d_opts.act_quant_max_rows = rows;
            }
            s = direct_linear(dw, prod, f, down, RT::ValueDType::BF16, h, rows, ctx, stream, d_opts);
            if (!s.ok()) return s;
            s = direct_residual_add_bf16(ar, h, down, h, token_hidden, h, rows, h, stream);
            if (!s.ok()) return s;
        }
    }

    return run_hunyuan_dense_tail_direct(*st, ctx, token_hidden, stream);
}

}

Status run_hunyuan_dense_tail_direct(
    const DirectModelState& st,
    HostExecutionContext& ctx,
    const bf16_t* hidden_in,
    hipStream_t stream) {
    const std::uint32_t mo = ctx.actual_outputs;
    if (mo == 0u) return Status::make_ok();
    const std::uint32_t h = st.hidden_size;
    auto* selected = static_cast<bf16_t*>(ctx.external_outputs[0]);
    auto* logits = static_cast<float*>(ctx.external_outputs[1]);
    auto* sampled = static_cast<std::int32_t*>(ctx.external_outputs[2]);
    if (selected == nullptr || logits == nullptr || sampled == nullptr) {
        return Status::invalid_state("hunyuan_dense tail: missing output buffers", __FILE__, __LINE__);
    }
    DirectWorkspace ws(ctx.workspace, st.workspace_bytes);
    auto norm_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(mo) * h);
    if (!norm_res.ok()) return norm_res.status();
    bf16_t* normalized = norm_res.value();

    Status s = direct_output_gather(hidden_in, h, selected, h, h, RT::ValueDType::BF16, ctx, stream);
    if (!s.ok()) return s;
    s = direct_rmsnorm_offset_bf16(
        selected,
        static_cast<const bf16_t*>(ctx.host_parameters[st.final_norm_param].device_ptr),
        normalized, mo, h, h, h, h, true, st.rms_norm_eps, 0.0f, stream, false);
    if (!s.ok()) return s;

    const auto& lmw = ctx.weights[st.lm_head_weight];
    DirectLinearOptions lm_opts{};
    const std::uint64_t lm_qbytes = direct_activation_quant_workspace_bytes(lmw, mo);
    if (lm_qbytes > 0u) {
        auto lmws = ws.alloc_bytes(lm_qbytes);
        if (!lmws.ok()) return lmws.status();
        lm_opts.act_quant_workspace = lmws.value();
        lm_opts.act_quant_max_rows = mo;
    }
    s = direct_linear(lmw, normalized, h, logits, RT::ValueDType::F32, st.lm_head_rows, mo, ctx, stream, lm_opts);
    if (!s.ok()) return s;
    return direct_sampling_f32(logits, st.lm_head_rows, st.vocab_size, sampled, ctx, stream);
}

Result<bool> try_hunyuan_megakernel_direct(
    const RT::Program&,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto* st = static_cast<const DirectModelState*>(ctx.direct_model_state);
    if (st == nullptr) return false;
    if (ctx.role != RT::ExecutionRole::Decode || ctx.actual_rows != 1u ||
        ctx.num_requests != 1u || ctx.num_decode_requests != 1u ||
        ctx.num_prefill_requests != 0u || ctx.num_verify_requests != 0u ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u || ctx.tp_active ||
        ctx.rope_positions != nullptr || ctx.mrope_pos_3d != nullptr ||
        ctx.spec.tree_anc_offsets != nullptr || ctx.splitk_tuning_rows != 0u ||
        ctx.attention_tuning_rows != 0u || ctx.prefix_capture_count != 0u) {
        return false;
    }
    const bool is_bf16 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::BF16);
    const bool is_fp8 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::FP8_E4M3);
    if (!is_bf16 && !is_fp8) return false;

    const std::uint32_t h = st->hidden_size;
    if ((h != 2048u && h != 4096u) || st->head_dim != 128u ||
        st->q_features != h || st->kv_features != h / 4u ||
        st->intermediate_size != (h == 2048u ? 6144u : 14336u) ||
        st->layers.empty() || st->layers.size() > kernel::kHunyuanMaxLayers) {
        return false;
    }
    if (!ctx.rope_inv_freq || ctx.rope_table_stride < 64u || !ctx.weights ||
        !ctx.device_weights || !ctx.host_parameters || !ctx.parameters ||
        !ctx.exl3_accum || (reinterpret_cast<uintptr_t>(ctx.exl3_accum) % 256u) != 0u ||
        ctx.exl3_accum_bytes < kernel::kHunyuanMegakernelWorkspaceBytes ||
        !ctx.row_positions || !ctx.row_sequence_slots || !ctx.error_word) {
        return false;
    }

    const std::uint32_t grid = kernel::hunyuan_megakernel_grid_size(h, is_fp8);
    if (grid == 0u) return false;

    kernel::HunyuanMegakernelArgs args{};
    args.hidden_size = h;
    args.grid_size = grid;
    args.kv_is_fp8 = is_fp8 ? 1u : 0u;
    args.eps = st->rms_norm_eps;
    args.scale = st->attn_scale;
    args.weights = ctx.device_weights;
    args.params = ctx.parameters;
    args.positions = ctx.row_positions;
    args.slots = ctx.row_sequence_slots;
    args.table = ctx.model_state.block_table;
    args.kv_bf16 = ctx.model_state.kv_bf16;
    args.kv_fp8 = ctx.model_state.kv_fp8;
    args.workspace = ctx.exl3_accum;
    args.error_word = ctx.error_word;
    args.inv_freq = ctx.rope_inv_freq;

    if (!args.table.block_tables || !args.table.max_sequences || !args.table.block_table_stride) {
        return false;
    }
    const std::uint32_t kv = st->kv_features;
    std::uint32_t num_attn_layers = 0u;
    if (!is_fp8) {
        const auto& k = args.kv_bf16;
        if (k.head_dim != 128u || k.kv_heads * 128u != kv || !k.k_pool || !k.v_pool ||
            !k.page_tokens || !k.num_pages || k.elems_per_token != kv ||
            std::uint64_t(kv) * k.page_tokens != k.elems_per_page ||
            std::uint64_t(k.elems_per_page) * k.num_pages != k.elems_per_layer) {
            return false;
        }
        num_attn_layers = k.num_attention_layers;
    } else {
        const auto& k = args.kv_fp8;
        if (k.head_dim != 128u || k.kv_heads * 128u != kv || !k.k_pool || !k.v_pool ||
            (reinterpret_cast<uintptr_t>(k.k_pool) & 3u) != 0u ||
            (reinterpret_cast<uintptr_t>(k.v_pool) & 3u) != 0u ||
            !k.k_scale_pool || !k.v_scale_pool || !k.page_tokens || !k.num_pages ||
            k.elems_per_token != kv || std::uint64_t(kv) * k.page_tokens != k.elems_per_page ||
            std::uint64_t(k.elems_per_page) * k.num_pages != k.elems_per_layer) {
            return false;
        }
        num_attn_layers = k.num_attention_layers;
    }
    if (st->layers.size() > num_attn_layers) return false;

    const std::uint32_t f = st->intermediate_size;
    const std::uint32_t norm_widths[4] = {h, 128u, 128u, h};
    const std::uint32_t lin_n[7] = {h, kv, kv, h, f, f, h};
    const std::uint32_t lin_k[7] = {h, h, h, h, h, h, f};
    for (std::uint32_t i = 0u; i < static_cast<std::uint32_t>(st->layers.size()); ++i) {
        const auto& l = st->layers[i];
        auto& desc = args.layers[i];
        const std::uint32_t p_idx[4] = {
            l.input_layernorm, l.query_layernorm, l.key_layernorm, l.post_attention_layernorm};
        for (std::uint32_t j = 0u; j < 4u; ++j) {
            if (p_idx[j] >= ctx.host_parameter_count || p_idx[j] > UINT16_MAX) return false;
            const auto& slot = ctx.host_parameters[p_idx[j]];
            if (!slot.device_ptr || slot.elements != norm_widths[j] ||
                slot.dtype != RT::ValueDType::BF16) {
                return false;
            }
            desc.params[j] = static_cast<std::uint16_t>(p_idx[j]);
        }
        const std::uint32_t w_idx[7] = {
            l.q_proj, l.k_proj, l.v_proj, l.o_proj, l.gate_proj, l.up_proj, l.down_proj};
        for (std::uint32_t j = 0u; j < 7u; ++j) {
            if (w_idx[j] >= ctx.weight_count || w_idx[j] > UINT16_MAX) return false;
            const auto& w = ctx.weights[w_idx[j]];
            if (w.cols != lin_k[j] || w.rows != lin_n[j] || w.k_padded != lin_k[j] ||
                w.format != quantization::WeightFormat::Exl3Mul24 ||
                w.payload.exl3.ka != 4u || w.experts != 1u || w.payload.exl3.half_rate ||
                w.output_col_total || w.output_col_offset ||
                !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh) {
                return false;
            }
            desc.weights[j] = static_cast<std::uint16_t>(w_idx[j]);
        }
    }
    args.layer_count = static_cast<std::uint32_t>(st->layers.size());

    auto* token_hidden = static_cast<bf16_t*>(ctx.external_outputs[3]);
    const auto* token_ids = static_cast<const std::int32_t*>(ctx.external_inputs[0]);
    if (token_hidden == nullptr || token_ids == nullptr ||
        (reinterpret_cast<uintptr_t>(token_hidden) % alignof(uint2)) != 0u) {
        return false;
    }

    DirectWorkspace ws(ctx.workspace, st->workspace_bytes);
    auto in_res = ws.alloc<bf16_t>(h);
    if (!in_res.ok()) return in_res.status();
    bf16_t* embed_buf = in_res.value();

    Status s = direct_embedding(ctx.weights[st->embed_weight], token_ids, embed_buf, 1u, h, ctx, stream);
    if (!s.ok()) return s;

    args.input = embed_buf;
    args.output = token_hidden;
    const hipError_t err = kernel::launch_hunyuan_megakernel(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("hunyuan persistent megakernel", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    s = run_hunyuan_dense_tail_direct(*st, ctx, token_hidden, stream);
    if (!s.ok()) return s;
    return true;
}

Result<DirectBuildResult> build_direct_forward(
    const Config& c,
    const ModelWeights& w,
    std::uint32_t max_batch_rows,
    std::uint32_t max_output_rows) {
    if (w.layers.size() != c.num_hidden_layers || c.head_dim == 0 ||
        c.num_key_value_heads == 0 || c.num_attention_heads == 0 ||
        c.num_attention_heads % c.num_key_value_heads != 0 ||
        c.hidden_size == 0 || c.intermediate_size == 0 || c.vocab_size == 0 ||
        c.hidden_size > UINT32_MAX || c.intermediate_size > UINT32_MAX / 2 ||
        c.vocab_size > UINT32_MAX || w.lm_head.rows < c.vocab_size ||
        c.num_attention_heads > UINT32_MAX / c.head_dim ||
        c.num_key_value_heads > UINT32_MAX / c.head_dim) {
        return Status::invalid_argument(
            "hunyuan_v1_dense: invalid geometry", __FILE__, __LINE__);
    }

    auto state = std::make_shared<DirectModelState>();
    state->hidden_size = static_cast<std::uint32_t>(c.hidden_size);
    state->head_dim = static_cast<std::uint32_t>(c.head_dim);
    state->num_attention_heads = static_cast<std::uint32_t>(c.num_attention_heads);
    state->num_key_value_heads = static_cast<std::uint32_t>(c.num_key_value_heads);
    state->q_features = state->num_attention_heads * state->head_dim;
    state->kv_features = state->num_key_value_heads * state->head_dim;
    state->intermediate_size = static_cast<std::uint32_t>(c.intermediate_size);
    state->vocab_size = static_cast<std::uint32_t>(c.vocab_size);
    state->lm_head_rows = w.lm_head.rows;
    state->rms_norm_eps = static_cast<float>(c.rms_norm_eps);
    state->rope_theta = static_cast<float>(c.rope_theta);
    state->attn_scale = 1.0f / std::sqrt(static_cast<float>(state->head_dim));

    DirectBuildResult out;
    bool needs_exl3 = false;
    auto add_weight = [&](const shelf::weights::MatrixWeight& m) {
        auto slot = ::shelf::models::make_weight_slot(m);
        if (slot.format == quantization::WeightFormat::Exl3Mul24) needs_exl3 = true;
        out.weights.push_back(slot);
        return static_cast<std::uint32_t>(out.weights.size() - 1u);
    };
    auto add_param = [&](const gpu::Tensor& t) {
        RT::StaticParameterSlot p{};
        p.device_ptr = t.data();
        p.elements = t.ndim() == 1 ? static_cast<std::uint32_t>(t.dim(0)) : 0u;
        p.dtype = RT::ValueDType::BF16;
        out.parameters.push_back(p);
        return static_cast<std::uint32_t>(out.parameters.size() - 1u);
    };

    state->embed_weight = add_weight(w.embed_tokens);
    state->layers.resize(w.layers.size());
    for (std::size_t i = 0u; i < w.layers.size(); ++i) {
        const auto& l = w.layers[i];
        auto& dst = state->layers[i];
        dst.input_layernorm = add_param(l.input_layernorm);
        dst.q_proj = add_weight(l.q_proj);
        dst.k_proj = add_weight(l.k_proj);
        dst.v_proj = add_weight(l.v_proj);
        dst.query_layernorm = add_param(l.query_layernorm);
        dst.key_layernorm = add_param(l.key_layernorm);
        dst.o_proj = add_weight(l.o_proj);
        dst.post_attention_layernorm = add_param(l.post_attention_layernorm);
        dst.gate_proj = add_weight(l.gate_proj);
        dst.up_proj = add_weight(l.up_proj);
        dst.down_proj = add_weight(l.down_proj);
    }
    state->final_norm_param = add_param(w.final_norm);
    state->lm_head_weight = add_weight(w.lm_head);
    state->workspace_bytes = compute_workspace_bytes(*state, out.weights, max_batch_rows, max_output_rows);

    out.hooks.run = &run_hunyuan_dense_direct;
    out.hooks.attention_plan_sig = &hunyuan_attention_plan_sig;
    out.hooks.plan_spec.workspace_bytes = state->workspace_bytes;
    out.hooks.plan_spec.external_input_count = 1u;
    out.hooks.plan_spec.external_output_count = 4u;
    out.hooks.plan_spec.logits_width = state->lm_head_rows;
    out.hooks.plan_spec.needs_exl3_workspace = needs_exl3;
    out.hooks.plan_spec.head_screen_weight_slot = state->lm_head_weight;
    out.hooks.state = std::move(state);
    return out;
}

}
