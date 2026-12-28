#include <shelf/models/plamo3/model/direct_forward.h>
#include <shelf/models/plamo3/model/megakernel_dispatch.h>
#include <shelf/models/plamo3/kernels/megakernel.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/models/common/weight_slot.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace shelf::plamo3 {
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
        const std::uint32_t first_attn = l.split_projections ? l.q : l.qkv;
        const std::uint32_t first_mlp = l.split_projections ? l.gate : l.gate_up;
        max_quant_attn = std::max(max_quant_attn, direct_activation_quant_workspace_bytes(weights[first_attn], static_cast<std::uint32_t>(r)));
        max_quant_attn = std::max(max_quant_attn, direct_activation_quant_workspace_bytes(weights[l.o_proj], static_cast<std::uint32_t>(r)));
        max_quant_mlp = std::max(max_quant_mlp, direct_activation_quant_workspace_bytes(weights[first_mlp], static_cast<std::uint32_t>(r)));
        max_quant_mlp = std::max(max_quant_mlp, direct_activation_quant_workspace_bytes(weights[l.down], static_cast<std::uint32_t>(r)));
    }

    const std::uint64_t h_bytes = a256(r * st.hidden_size * sizeof(bf16_t));
    const std::uint64_t q_bytes = a256(r * st.q_features * sizeof(bf16_t));
    const std::uint64_t kv_bytes = a256(r * st.kv_features * sizeof(bf16_t));
    const std::uint64_t qkv_bytes = a256(r * (st.q_features + 2u * st.kv_features) * sizeof(bf16_t));
    const std::uint64_t f_bytes = a256(r * st.intermediate_size * sizeof(bf16_t));
    const std::uint64_t gu_bytes = a256(r * (2u * st.intermediate_size) * sizeof(bf16_t));
    const std::uint64_t mo_h_bytes = a256(mo * st.hidden_size * sizeof(bf16_t));
    const std::uint64_t mo_v_bytes = a256(mo * st.lm_head_rows * sizeof(bf16_t));

    const std::uint64_t attn_bytes =
        h_bytes * 4u + qkv_bytes + q_bytes * 4u + kv_bytes * 6u + a256(max_quant_attn);
    const std::uint64_t mlp_bytes =
        h_bytes * 4u + gu_bytes + f_bytes * 4u + a256(max_quant_mlp);
    const std::uint64_t tail_bytes = mo_h_bytes + mo_v_bytes + a256(max_quant_tail);

    return static_cast<std::size_t>(std::max({attn_bytes, mlp_bytes, tail_bytes}) + 1024u);
}

bool plamo3_attention_plan_sig(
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

Status run_plamo3_direct(
    void* model_state,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto* st = static_cast<const DirectModelState*>(model_state);
    if (st == nullptr) {
        return Status::invalid_state("plamo3 direct: null state", __FILE__, __LINE__);
    }
    if (ctx.external_input_count < 1u || ctx.external_output_count < 4u ||
        ctx.weights == nullptr || ctx.host_parameters == nullptr) {
        return Status::invalid_state("plamo3 direct: incomplete context", __FILE__, __LINE__);
    }
    const std::uint32_t rows = ctx.actual_rows;
    const auto* token_ids = static_cast<const std::int32_t*>(ctx.external_inputs[0]);
    auto* token_hidden = static_cast<bf16_t*>(ctx.external_outputs[3]);
    if (token_ids == nullptr || token_hidden == nullptr) {
        return Status::invalid_state("plamo3 direct: missing io buffers", __FILE__, __LINE__);
    }

    DirectWorkspace ws(ctx.workspace, st->workspace_bytes);
    const std::uint32_t h = st->hidden_size;
    const std::uint32_t d = st->head_dim;
    const std::uint32_t q = st->q_features;
    const std::uint32_t kv = st->kv_features;
    const std::uint32_t f = st->intermediate_size;
    const bool small_qk_group = st->exl3_2b && d == 128u;
    const float post_mlp_offset = static_cast<float>(1.0 / std::pow(5.0, 1.5));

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
            auto kn_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * kv);
            auto qr_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
            auto kr_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * kv);
            auto context_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * q);
            auto o_out_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            auto post_o_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            if (!norm_res.ok()) return norm_res.status();
            if (!qraw_res.ok()) return qraw_res.status();
            if (!kraw_res.ok()) return kraw_res.status();
            if (!v_res.ok()) return v_res.status();
            if (!qn_res.ok()) return qn_res.status();
            if (!kn_res.ok()) return kn_res.status();
            if (!qr_res.ok()) return qr_res.status();
            if (!kr_res.ok()) return kr_res.status();
            if (!context_res.ok()) return context_res.status();
            if (!o_out_res.ok()) return o_out_res.status();
            if (!post_o_res.ok()) return post_o_res.status();

            bf16_t* norm_buf = norm_res.value();
            bf16_t* qraw = qraw_res.value();
            bf16_t* kraw = kraw_res.value();
            bf16_t* v = v_res.value();
            bf16_t* qn = qn_res.value();
            bf16_t* kn = kn_res.value();
            bf16_t* qr = qr_res.value();
            bf16_t* kr = kr_res.value();
            bf16_t* context = context_res.value();
            bf16_t* o_out = o_out_res.value();
            bf16_t* post_o = post_o_res.value();

            s = direct_rmsnorm_offset_bf16(
                token_hidden,
                static_cast<const bf16_t*>(ctx.host_parameters[l.pre_mixer_norm].device_ptr),
                norm_buf, rows, h, h, h, h, true, st->rms_norm_eps, 1.0f, stream, false);
            if (!s.ok()) return s;

            if (l.split_projections) {
                const auto& qw = ctx.weights[l.q];
                DirectLinearOptions opts{};
                const std::uint64_t qbytes = direct_activation_quant_workspace_bytes(qw, rows);
                if (qbytes > 0u) {
                    auto qws = ws.alloc_bytes(qbytes);
                    if (!qws.ok()) return qws.status();
                    opts.act_quant_workspace = qws.value();
                    opts.act_quant_max_rows = rows;
                    s = direct_quantize_activation_for_weight(qw, norm_buf, h, qws.value(), rows, rows, stream);
                    if (!s.ok()) return s;
                    opts.act_quant_prequantized = true;
                }
                s = direct_linear(qw, norm_buf, h, qraw, RT::ValueDType::BF16, q, rows, ctx, stream, opts);
                if (!s.ok()) return s;
                s = direct_linear(ctx.weights[l.k], norm_buf, h, kraw, RT::ValueDType::BF16, kv, rows, ctx, stream, opts);
                if (!s.ok()) return s;
                s = direct_linear(ctx.weights[l.v], norm_buf, h, v, RT::ValueDType::BF16, kv, rows, ctx, stream, opts);
                if (!s.ok()) return s;
            } else {
                DirectWorkspace::Scope qkv_scope(ws);
                const std::uint32_t qkv_w = q + 2u * kv;
                auto qkv_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * qkv_w);
                auto kvraw_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * (2u * kv));
                if (!qkv_res.ok()) return qkv_res.status();
                if (!kvraw_res.ok()) return kvraw_res.status();
                const auto& qkvw = ctx.weights[l.qkv];
                DirectLinearOptions opts{};
                const std::uint64_t qbytes = direct_activation_quant_workspace_bytes(qkvw, rows);
                if (qbytes > 0u) {
                    auto qws = ws.alloc_bytes(qbytes);
                    if (!qws.ok()) return qws.status();
                    opts.act_quant_workspace = qws.value();
                    opts.act_quant_max_rows = rows;
                }
                s = direct_linear(qkvw, norm_buf, h, qkv_res.value(), RT::ValueDType::BF16, qkv_w, rows, ctx, stream, opts);
                if (!s.ok()) return s;
                s = direct_split_uneven_bf16(qkv_res.value(), qkv_w, qraw, q, kvraw_res.value(), 2u * kv, rows, q, 2u * kv, stream);
                if (!s.ok()) return s;
                s = direct_split_bf16(kvraw_res.value(), 2u * kv, kraw, kv, v, kv, rows, kv,
                                      kernel::ElementwiseSplitLayout::Halves, 0u, stream);
                if (!s.ok()) return s;
            }

            s = direct_rmsnorm_offset_bf16(
                qraw, static_cast<const bf16_t*>(ctx.host_parameters[l.q_norm].device_ptr),
                qn, rows, q, d, q, q, false, st->rms_norm_eps, 1.0f, stream, small_qk_group);
            if (!s.ok()) return s;
            s = direct_rmsnorm_offset_bf16(
                kraw, static_cast<const bf16_t*>(ctx.host_parameters[l.k_norm].device_ptr),
                kn, rows, kv, d, kv, kv, false, st->rms_norm_eps, 1.0f, stream, small_qk_group);
            if (!s.ok()) return s;

            const float rope_theta = l.full_attention ? st->full_rope_theta : st->local_rope_theta;
            const float rope_attn_factor = l.full_attention ? st->full_rope_factor : 1.0f;
            const std::uint32_t rope_table = l.full_attention ? 1u : 0u;
            s = direct_rope(qn, RT::ValueDType::BF16, q, qr, q, rows, q, d, d,
                            rope_theta, rope_attn_factor, rope_table, true, ctx, stream);
            if (!s.ok()) return s;
            s = direct_rope(kn, RT::ValueDType::BF16, kv, kr, kv, rows, kv, d, d,
                            rope_theta, rope_attn_factor, rope_table, true, ctx, stream);
            if (!s.ok()) return s;

            s = direct_kv_append(i, kr, kv, v, kv, kv, d, ctx, stream);
            if (!s.ok()) return s;

            DirectPagedAttentionRequest attn_req{};
            attn_req.layer = i;
            attn_req.q = qr;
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
            s = direct_rmsnorm_offset_bf16(
                o_out, static_cast<const bf16_t*>(ctx.host_parameters[l.post_mixer_norm].device_ptr),
                post_o, rows, h, h, h, h, true, st->rms_norm_eps, 0.2f, stream, false);
            if (!s.ok()) return s;
            s = direct_residual_add_bf16(token_hidden, h, post_o, h, ar, h, rows, h, stream);
            if (!s.ok()) return s;
        }

        {
            DirectWorkspace::Scope mlp_scope(ws);
            auto norm_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            auto gate_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
            auto up_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
            auto prod_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
            auto down_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            auto post_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * h);
            if (!norm_res.ok()) return norm_res.status();
            if (!gate_res.ok()) return gate_res.status();
            if (!up_res.ok()) return up_res.status();
            if (!prod_res.ok()) return prod_res.status();
            if (!down_res.ok()) return down_res.status();
            if (!post_res.ok()) return post_res.status();

            bf16_t* norm_buf = norm_res.value();
            bf16_t* gate = gate_res.value();
            bf16_t* up = up_res.value();
            bf16_t* prod = prod_res.value();
            bf16_t* down = down_res.value();
            bf16_t* post_mlp = post_res.value();

            s = direct_rmsnorm_offset_bf16(
                ar, static_cast<const bf16_t*>(ctx.host_parameters[l.pre_mlp_norm].device_ptr),
                norm_buf, rows, h, h, h, h, true, st->rms_norm_eps, 1.0f, stream, false);
            if (!s.ok()) return s;

            if (l.split_projections) {
                const auto& gw = ctx.weights[l.gate];
                DirectLinearOptions opts{};
                const std::uint64_t qbytes = direct_activation_quant_workspace_bytes(gw, rows);
                if (qbytes > 0u) {
                    auto qws = ws.alloc_bytes(qbytes);
                    if (!qws.ok()) return qws.status();
                    opts.act_quant_workspace = qws.value();
                    opts.act_quant_max_rows = rows;
                    s = direct_quantize_activation_for_weight(gw, norm_buf, h, qws.value(), rows, rows, stream);
                    if (!s.ok()) return s;
                    opts.act_quant_prequantized = true;
                }
                s = direct_linear(gw, norm_buf, h, gate, RT::ValueDType::BF16, f, rows, ctx, stream, opts);
                if (!s.ok()) return s;
                s = direct_linear(ctx.weights[l.up], norm_buf, h, up, RT::ValueDType::BF16, f, rows, ctx, stream, opts);
                if (!s.ok()) return s;
                s = direct_swiglu_bf16(gate, f, up, f, prod, f, rows, f, stream, true);
                if (!s.ok()) return s;
            } else {
                DirectWorkspace::Scope gu_scope(ws);
                auto gu_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * (2u * f));
                auto act_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(rows) * f);
                if (!gu_res.ok()) return gu_res.status();
                if (!act_res.ok()) return act_res.status();
                const auto& guw = ctx.weights[l.gate_up];
                DirectLinearOptions opts{};
                const std::uint64_t qbytes = direct_activation_quant_workspace_bytes(guw, rows);
                if (qbytes > 0u) {
                    auto qws = ws.alloc_bytes(qbytes);
                    if (!qws.ok()) return qws.status();
                    opts.act_quant_workspace = qws.value();
                    opts.act_quant_max_rows = rows;
                }
                s = direct_linear(guw, norm_buf, h, gu_res.value(), RT::ValueDType::BF16, 2u * f, rows, ctx, stream, opts);
                if (!s.ok()) return s;
                s = direct_split_bf16(gu_res.value(), 2u * f, gate, f, up, f, rows, f,
                                      kernel::ElementwiseSplitLayout::Halves, 0u, stream);
                if (!s.ok()) return s;
                s = direct_silu_bf16(gate, f, act_res.value(), f, rows, f, 1.0f, stream);
                if (!s.ok()) return s;
                s = direct_mul_bf16(act_res.value(), f, up, f, prod, f, rows, f, stream);
                if (!s.ok()) return s;
            }

            const auto& dw = ctx.weights[l.down];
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
            s = direct_rmsnorm_offset_bf16(
                down, static_cast<const bf16_t*>(ctx.host_parameters[l.post_mlp_norm].device_ptr),
                post_mlp, rows, h, h, h, h, true, st->rms_norm_eps, post_mlp_offset, stream, false);
            if (!s.ok()) return s;
            s = direct_residual_add_bf16(ar, h, post_mlp, h, token_hidden, h, rows, h, stream);
            if (!s.ok()) return s;
        }
    }

    return run_plamo3_tail_direct(*st, ctx, token_hidden, stream);
}

bool match_plamo3_geometry(const DirectModelState& st, kernel::Plamo3Geometry& out) noexcept {
    const kernel::Plamo3Geometry candidates[3] = {
        kernel::kPlamo3Geometry08, kernel::kPlamo3Geometry2b, kernel::kPlamo3Geometry8b};
    for (const auto& g : candidates) {
        if (st.hidden_size == g.hidden && st.q_features == g.query &&
            st.kv_features == g.kv && st.intermediate_size == g.intermediate &&
            st.head_dim == 128u) {
            out = g;
            return true;
        }
    }
    return false;
}

bool fill_plamo3_linear_slot(
    std::uint32_t weight_idx,
    const HostExecutionContext& ctx,
    std::uint32_t projection,
    std::uint32_t rows,
    std::uint32_t cols,
    bool bf16,
    kernel::Plamo3Layer& dst) noexcept {
    if (weight_idx >= ctx.weight_count || weight_idx > UINT16_MAX || ctx.weights == nullptr) {
        return false;
    }
    const auto& w = ctx.weights[weight_idx];
    if (w.rows != rows || w.cols != cols || w.k_padded != cols || w.experts != 1u ||
        w.output_col_offset != 0u || w.output_col_total != 0u) {
        return false;
    }
    dst.weights[projection] = static_cast<std::uint16_t>(weight_idx);
    if (bf16) {
        if (w.format != quantization::WeightFormat::Bf16 || !w.payload.bf16.data ||
            w.payload_dtype != RT::ValueDType::BF16 ||
            (reinterpret_cast<uintptr_t>(w.payload.bf16.data) & 15u) != 0u ||
            (w.payload.bf16.bytes != 0u &&
             w.payload.bf16.bytes < std::uint64_t(rows) * cols * sizeof(bf16_t))) {
            return false;
        }
        dst.bits[projection] = 0u;
        dst.splits[projection] = 0u;
        return true;
    }
    if (w.format != quantization::WeightFormat::Exl3Mul24 || !w.has_exl3_linear_dense2b() ||
        !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh ||
        w.exl3_rate_blocks() || w.payload.exl3.cpu_nmajor ||
        w.payload.exl3.exl3_mod4_packed != 0u || w.payload.exl3.half_rate ||
        (w.payload.exl3.ka != 4u && w.payload.exl3.ka != 5u) ||
        (reinterpret_cast<uintptr_t>(w.payload.exl3.codes) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(w.payload.exl3.suh) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(w.payload.exl3.svh) & 1u) != 0u) {
        return false;
    }
    if (!ctx.exl3_accum || ctx.exl3_accum_bytes == 0u) return false;
    const auto scratch = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        ctx.exl3_accum_bytes / (std::uint64_t(w.rows) * sizeof(float)), UINT32_MAX));
    const std::uint32_t splits =
        kernel::exl3_mul24_gemm_splits(1, w.rows, w.cols, scratch, w.payload.exl3.ka);
    if (splits == 0u || splits > 16u) return false;
    dst.bits[projection] = static_cast<std::uint8_t>(w.payload.exl3.ka);
    dst.splits[projection] = static_cast<std::uint8_t>(splits);
    return true;
}

}

Status run_plamo3_tail_direct(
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
        return Status::invalid_state("plamo3 tail: missing output buffers", __FILE__, __LINE__);
    }
    DirectWorkspace ws(ctx.workspace, st.workspace_bytes);
    auto norm_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(mo) * h);
    auto logits_bf16_res = ws.alloc<bf16_t>(static_cast<std::uint64_t>(mo) * st.lm_head_rows);
    if (!norm_res.ok()) return norm_res.status();
    if (!logits_bf16_res.ok()) return logits_bf16_res.status();
    bf16_t* normalized = norm_res.value();
    bf16_t* logits_bf16 = logits_bf16_res.value();

    Status s = direct_output_gather(hidden_in, h, selected, h, h, RT::ValueDType::BF16, ctx, stream);
    if (!s.ok()) return s;
    s = direct_rmsnorm_offset_bf16(
        selected,
        static_cast<const bf16_t*>(ctx.host_parameters[st.final_norm_param].device_ptr),
        normalized, mo, h, h, h, h, true, st.rms_norm_eps, 1.0f, stream, false);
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
    s = direct_linear(lmw, normalized, h, logits_bf16, RT::ValueDType::BF16, st.lm_head_rows, mo, ctx, stream, lm_opts);
    if (!s.ok()) return s;
    s = direct_scale_bf16_to_f32(logits_bf16, st.lm_head_rows, logits, st.lm_head_rows, mo, st.lm_head_rows, 1.0f, stream);
    if (!s.ok()) return s;
    return direct_sampling_f32(logits, st.lm_head_rows, st.lm_head_rows, sampled, ctx, stream);
}

Result<bool> try_plamo3_megakernel_direct(
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto* st = static_cast<const DirectModelState*>(ctx.direct_model_state);
    if (st == nullptr || !plamo3_megakernel_eligible(ctx)) return false;
    if (ctx.external_input_count != 1u || ctx.external_output_count != 4u ||
        !ctx.rope_inv_freq || ctx.rope_table_stride < 64u ||
        !ctx.weights || !ctx.device_weights || !ctx.host_parameters || !ctx.parameters ||
        st->layers.empty() || st->layers.size() > kernel::kPlamo3MaxLayers) {
        return false;
    }

    kernel::Plamo3MegakernelArgs args{};
    if (!match_plamo3_geometry(*st, args.geometry)) return false;
    args.eps = st->rms_norm_eps;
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
        args.workspace_bytes < kernel::plamo3_megakernel_workspace_bytes(args.geometry) ||
        !args.positions || !args.slots || !args.table.block_tables || !args.table.max_sequences ||
        !args.table.block_table_stride || !args.kv.k_pool || !args.kv.v_pool ||
        !args.kv.page_tokens || (args.kv.page_tokens % 8u) != 0u || !args.kv.num_pages ||
        args.kv.head_dim != 128u || args.kv.kv_heads != args.geometry.kv / 128u ||
        args.kv.elems_per_token != args.geometry.kv ||
        args.kv.elems_per_page != std::uint64_t(args.kv.page_tokens) * args.geometry.kv ||
        args.kv.elems_per_layer != std::uint64_t(args.kv.elems_per_page) * args.kv.num_pages ||
        !args.error_word || st->layers.size() != args.kv.num_attention_layers) {
        return false;
    }

    const std::uint32_t h = args.geometry.hidden;
    const std::uint32_t q = args.geometry.query;
    const std::uint32_t k = args.geometry.kv;
    const std::uint32_t f = args.geometry.intermediate;
    const std::uint32_t norm_widths[6] = {h, 128u, 128u, h, h, h};

    for (std::uint32_t i = 0u; i < static_cast<std::uint32_t>(st->layers.size()); ++i) {
        const auto& l = st->layers[i];
        auto& dst = args.layers[i];
        const std::uint32_t first_w = l.split_projections ? l.q : l.qkv;
        if (first_w >= ctx.weight_count) return false;
        const bool bf16 = ctx.weights[first_w].format == quantization::WeightFormat::Bf16;
        if (i == 0u) {
            args.flags = bf16 ? kernel::kPlamo3Bf16 : 0u;
        } else if (bf16 != ((args.flags & kernel::kPlamo3Bf16) != 0u)) {
            return false;
        }
        const bool fused_qkv = !l.split_projections;
        const bool fused_mlp = !l.split_projections;
        if ((fused_qkv || fused_mlp) && !bf16) return false;
        dst.bf16 = static_cast<std::uint8_t>(bf16);
        dst.grouped_qkv = static_cast<std::uint8_t>(fused_qkv);
        dst.grouped_mlp = static_cast<std::uint8_t>(fused_mlp);

        const std::uint32_t p_idx[6] = {
            l.pre_mixer_norm, l.q_norm, l.k_norm,
            l.post_mixer_norm, l.pre_mlp_norm, l.post_mlp_norm};
        for (std::uint32_t j = 0u; j < 6u; ++j) {
            if (p_idx[j] >= ctx.host_parameter_count || p_idx[j] > UINT16_MAX) return false;
            const auto& p = ctx.host_parameters[p_idx[j]];
            if (p.dtype != RT::ValueDType::BF16 || p.elements != norm_widths[j] || !p.device_ptr) {
                return false;
            }
            dst.params[j] = static_cast<std::uint16_t>(p_idx[j]);
        }

        if (fused_qkv) {
            if (!fill_plamo3_linear_slot(l.qkv, ctx, kernel::PlamoQ, q + 2u * k, h, bf16, dst)) {
                return false;
            }
            dst.weights[kernel::PlamoK] = dst.weights[kernel::PlamoQ];
            dst.weights[kernel::PlamoV] = dst.weights[kernel::PlamoQ];
        } else {
            if (!fill_plamo3_linear_slot(l.q, ctx, kernel::PlamoQ, q, h, bf16, dst) ||
                !fill_plamo3_linear_slot(l.k, ctx, kernel::PlamoK, k, h, bf16, dst) ||
                !fill_plamo3_linear_slot(l.v, ctx, kernel::PlamoV, k, h, bf16, dst)) {
                return false;
            }
        }
        if (!fill_plamo3_linear_slot(l.o_proj, ctx, kernel::PlamoO, h, q, bf16, dst)) return false;
        if (fused_mlp) {
            if (!fill_plamo3_linear_slot(l.gate_up, ctx, kernel::PlamoGate, 2u * f, h, bf16, dst)) {
                return false;
            }
            dst.weights[kernel::PlamoUp] = dst.weights[kernel::PlamoGate];
        } else {
            if (!fill_plamo3_linear_slot(l.gate, ctx, kernel::PlamoGate, f, h, bf16, dst) ||
                !fill_plamo3_linear_slot(l.up, ctx, kernel::PlamoUp, f, h, bf16, dst)) {
                return false;
            }
        }
        if (!fill_plamo3_linear_slot(l.down, ctx, kernel::PlamoDown, h, f, bf16, dst)) return false;

        const std::uint32_t rope_idx = l.full_attention ? 1u : 0u;
        if (rope_idx >= ctx.rope_table_count) return false;
        dst.rope = ctx.rope_inv_freq + static_cast<std::size_t>(rope_idx) * ctx.rope_table_stride;
        dst.rope_scale = l.full_attention ? st->full_rope_factor : 1.0f;

        if (!bf16) {
            const std::uint32_t widths[7] = {q, k, k, h, f, f, h};
            const std::uint32_t cap = kernel::plamo3_megakernel_accum_floats(args.geometry);
            const std::uint64_t qkv_cap =
                std::uint64_t(widths[kernel::PlamoQ]) * dst.splits[kernel::PlamoQ] +
                std::uint64_t(widths[kernel::PlamoK]) * dst.splits[kernel::PlamoK] +
                std::uint64_t(widths[kernel::PlamoV]) * dst.splits[kernel::PlamoV];
            const std::uint64_t gu_cap =
                std::uint64_t(widths[kernel::PlamoGate]) * dst.splits[kernel::PlamoGate] +
                std::uint64_t(widths[kernel::PlamoUp]) * dst.splits[kernel::PlamoUp];
            if (cap == 0u || qkv_cap > cap || gu_cap > cap ||
                std::uint64_t(widths[kernel::PlamoO]) * dst.splits[kernel::PlamoO] > cap ||
                std::uint64_t(widths[kernel::PlamoDown]) * dst.splits[kernel::PlamoDown] > cap) {
                return false;
            }
        }
    }
    args.layer_count = static_cast<std::uint32_t>(st->layers.size());

    if (!kernel::plamo3_megakernel_supported(args.geometry, (args.flags & kernel::kPlamo3Bf16) != 0u)) {
        return false;
    }

    auto* token_hidden = static_cast<bf16_t*>(ctx.external_outputs[3]);
    const auto* token_ids = static_cast<const std::int32_t*>(ctx.external_inputs[0]);
    if (token_hidden == nullptr || token_ids == nullptr ||
        (reinterpret_cast<uintptr_t>(token_hidden) & 15u) != 0u) {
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
    const hipError_t err = kernel::launch_plamo3_megakernel(args, stream);
    if (err == hipErrorInvalidValue || err == hipErrorNotSupported ||
        err == hipErrorCooperativeLaunchTooLarge || err == hipErrorLaunchOutOfResources) {
        return false;
    }
    if (err != hipSuccess) {
        return Status::hip_error("PLaMo-3 persistent decode", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    s = run_plamo3_tail_direct(*st, ctx, token_hidden, stream);
    if (!s.ok()) return s;
    return true;
}

Result<DirectBuildResult> build_direct_forward(
    const Config& c,
    const ModelWeights& w,
    std::uint32_t max_batch_rows,
    std::uint32_t max_output_rows) {
    if (w.layers.size() != c.num_hidden_layers || c.sliding_window_pattern == 0 ||
        c.head_dim == 0 || c.num_key_value_heads == 0 ||
        c.num_attention_heads % c.num_key_value_heads != 0 ||
        c.hidden_size > UINT32_MAX || c.intermediate_size > UINT32_MAX / 2 ||
        c.num_attention_heads > UINT32_MAX / c.head_dim ||
        c.num_key_value_heads > UINT32_MAX / c.head_dim) {
        return Status::invalid_argument("plamo3: invalid geometry", __FILE__, __LINE__);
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
    state->local_rope_theta = static_cast<float>(c.local_rope.theta);
    state->full_rope_theta = static_cast<float>(c.full_rope.theta);
    state->full_rope_factor = static_cast<float>(1.0 + 0.1 * std::log(c.full_rope.factor));
    state->attn_scale = 1.0f / std::sqrt(static_cast<float>(state->head_dim));
    state->exl3_2b = c.hidden_size == 2560 && c.intermediate_size == 10240 &&
        c.vocab_size == 107520 && c.num_hidden_layers == 24 && c.num_attention_heads == 24 &&
        c.num_key_value_heads == 4 && c.head_dim == 128 && !w.layers.empty() &&
        w.layers[0].q.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
        w.layers[0].q.exl3_ka == 5 && w.layers[0].down.exl3_ka == 4 &&
        w.lm_head.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
        w.lm_head.exl3_ka == 8;

    DirectBuildResult out;
    bool needs_exl3 = false;
    auto add_weight = [&](const shelf::weights::MatrixWeight& m) {
        auto slot = ::shelf::models::make_weight_slot(m);
        if (state->exl3_2b && !m.exl3_half &&
            m.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
            (m.exl3_ka == 4 || m.exl3_ka == 5 || m.exl3_ka == 8)) {
            slot.exl3_layout_flags |= RT::kExl3LayoutLinearDense2b;
        }
        if (slot.format == quantization::WeightFormat::Exl3Mul24 ||
            slot.format == quantization::WeightFormat::Srd) needs_exl3 = true;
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
        dst.split_projections = l.split_projections;
        dst.full_attention = c.is_full_attention(i);
        dst.pre_mixer_norm = add_param(l.pre_mixer_norm);
        if (l.split_projections) {
            dst.q = add_weight(l.q);
            dst.k = add_weight(l.k);
            dst.v = add_weight(l.v);
        } else {
            dst.qkv = add_weight(l.qkv);
        }
        dst.q_norm = add_param(l.q_norm);
        dst.k_norm = add_param(l.k_norm);
        dst.o_proj = add_weight(l.o_proj);
        dst.post_mixer_norm = add_param(l.post_mixer_norm);
        dst.pre_mlp_norm = add_param(l.pre_mlp_norm);
        if (l.split_projections) {
            dst.gate = add_weight(l.gate);
            dst.up = add_weight(l.up);
        } else {
            dst.gate_up = add_weight(l.gate_up);
        }
        dst.down = add_weight(l.down);
        if (state->exl3_2b &&
            l.down.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
            l.down.exl3_ka == 4 && l.down.rows == 2560 && l.down.cols == 10240) {
            out.weights[dst.down].exl3_layout_flags |= RT::kExl3LayoutSplit4;
        }
        dst.post_mlp_norm = add_param(l.post_mlp_norm);
    }
    state->final_norm_param = add_param(w.final_norm);
    state->lm_head_weight = add_weight(w.lm_head);
    state->workspace_bytes = compute_workspace_bytes(*state, out.weights, max_batch_rows, max_output_rows);

    out.hooks.run = &run_plamo3_direct;
    out.hooks.attention_plan_sig = &plamo3_attention_plan_sig;
    out.hooks.plan_spec.workspace_bytes = state->workspace_bytes;
    out.hooks.plan_spec.external_input_count = 1u;
    out.hooks.plan_spec.external_output_count = 4u;
    out.hooks.plan_spec.logits_width = state->lm_head_rows;
    out.hooks.plan_spec.needs_exl3_workspace = needs_exl3;
    out.hooks.plan_spec.head_screen_weight_slot = UINT32_MAX;
    out.hooks.state = std::move(state);
    return out;
}

}
