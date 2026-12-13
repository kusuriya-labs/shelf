#include <shelf/models/qwen4/clef/clef_head_cpu.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace shelf::qwen4::clef {
namespace {

inline float bf16_to_f32(bf16_t v) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float gelu_exact(float x) noexcept {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

void layernorm_cpu(
    const float* input,
    const ClefNormHost& norm,
    float* output,
    std::size_t rows,
    std::size_t dim,
    float eps) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* x = input + r * dim;
        float* y = output + r * dim;
        double sum = 0.0;
        for (std::size_t c = 0; c < dim; ++c) sum += static_cast<double>(x[c]);
        const double mean = sum / static_cast<double>(dim);
        double var_sum = 0.0;
        for (std::size_t c = 0; c < dim; ++c) {
            const double d = static_cast<double>(x[c]) - mean;
            var_sum += d * d;
        }
        const float inv_std =
            static_cast<float>(1.0 / std::sqrt(var_sum / static_cast<double>(dim) + eps));
        const float mean_f = static_cast<float>(mean);
        for (std::size_t c = 0; c < dim; ++c) {
            const float w = bf16_to_f32(norm.weight[c]);
            const float b = bf16_to_f32(norm.bias[c]);
            y[c] = (x[c] - mean_f) * inv_std * w + b;
        }
    }
}

void linear_bf16_cpu(
    const float* input,
    const bf16_t* weight,
    const bf16_t* bias,
    float* output,
    std::size_t rows,
    std::size_t out_features,
    std::size_t in_features,
    bool apply_gelu = false,
    const float* residual = nullptr) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* x = input + r * in_features;
        float* y = output + r * out_features;
        const float* res = residual != nullptr ? residual + r * out_features : nullptr;
        for (std::size_t o = 0; o < out_features; ++o) {
            const bf16_t* w = weight + o * in_features;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            std::size_t k = 0u;
            for (; k + 4u <= in_features; k += 4u) {
                acc0 += x[k + 0u] * bf16_to_f32(w[k + 0u]);
                acc1 += x[k + 1u] * bf16_to_f32(w[k + 1u]);
                acc2 += x[k + 2u] * bf16_to_f32(w[k + 2u]);
                acc3 += x[k + 3u] * bf16_to_f32(w[k + 3u]);
            }
            float val = (acc0 + acc1) + (acc2 + acc3);
            for (; k < in_features; ++k) {
                val += x[k] * bf16_to_f32(w[k]);
            }
            if (bias != nullptr) val += bf16_to_f32(bias[o]);
            if (apply_gelu) val = gelu_exact(val);
            if (res != nullptr) val += res[o];
            y[o] = val;
        }
    }
}

void mha_cpu(
    const float* q,
    const float* k,
    const float* v,
    float* output,
    std::size_t nq,
    std::size_t nkv,
    std::size_t num_heads,
    std::size_t head_dim) {
    const std::size_t width = num_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(nkv);
    for (std::size_t qi = 0; qi < nq; ++qi) {
        for (std::size_t h = 0; h < num_heads; ++h) {
            const float* q_ptr = q + qi * width + h * head_dim;
            float max_s = -std::numeric_limits<float>::infinity();
            for (std::size_t ki = 0; ki < nkv; ++ki) {
                const float* k_ptr = k + ki * width + h * head_dim;
                float dot = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) dot += q_ptr[d] * k_ptr[d];
                const float s = dot * scale;
                scores[ki] = s;
                if (s > max_s) max_s = s;
            }
            float sum_exp = 0.0f;
            for (std::size_t ki = 0; ki < nkv; ++ki) {
                const float p = std::exp(scores[ki] - max_s);
                scores[ki] = p;
                sum_exp += p;
            }
            const float inv_sum = 1.0f / sum_exp;
            float* out_ptr = output + qi * width + h * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) out_ptr[d] = 0.0f;
            for (std::size_t ki = 0; ki < nkv; ++ki) {
                const float p = scores[ki] * inv_sum;
                const float* v_ptr = v + ki * width + h * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d) out_ptr[d] += p * v_ptr[d];
            }
        }
    }
}

}

Result<std::vector<std::vector<float>>> clef_head_forward_cpu(
    const ClefHeadHostWeights& weights,
    const bf16_t* hidden_states,
    std::uint32_t seq_len,
    const bf16_t* lm_head_weight,
    std::size_t vocab_size,
    const ClefDecideRequest& request,
    bool hidden_already_normalized) {
    if (hidden_states == nullptr || lm_head_weight == nullptr) {
        return Status::invalid_argument("null input pointer in clef_head_forward_cpu",
                                        __FILE__, __LINE__);
    }
    const Status cfg_st = validate_clef_head_config(weights.config);
    if (!cfg_st.ok()) return cfg_st;
    const Status req_st =
        validate_clef_decide_request(request, kClefMaxPromptTokens, vocab_size);
    if (!req_st.ok()) return req_st;
    if (seq_len != request.input_ids.size()) {
        return Status::invalid_argument("seq_len must match request.input_ids.size()",
                                        __FILE__, __LINE__);
    }

    const std::size_t n = seq_len;
    const std::size_t e = weights.config.hidden_size;
    const std::size_t w = weights.config.width;
    const std::size_t h = weights.config.heads;
    const std::size_t hd = weights.config.head_dim();
    const std::size_t f = weights.config.feedforward;
    const std::size_t q_count = request.questions.size();

    std::vector<std::size_t> opt_to_q;
    std::vector<std::size_t> opt_cu(q_count + 1u, 0u);
    for (std::size_t qi = 0; qi < q_count; ++qi) {
        const std::size_t cnt = request.questions[qi].option_spans.size();
        for (std::size_t j = 0; j < cnt; ++j) opt_to_q.push_back(qi);
        opt_cu[qi + 1u] = opt_cu[qi] + cnt;
    }
    const std::size_t o_count = opt_to_q.size();

    std::vector<float> h_raw(n * e);
    for (std::size_t i = 0; i < n * e; ++i) h_raw[i] = bf16_to_f32(hidden_states[i]);

    std::vector<float> hn(n * e);
    if (hidden_already_normalized) {
        hn = std::move(h_raw);
    } else {
        layernorm_cpu(h_raw.data(), weights.hidden_norm, hn.data(), n, e, kClefLayerNormEps);
    }

    std::vector<float> mem(n * w);
    linear_bf16_cpu(hn.data(), weights.memory_projection.data(), nullptr, mem.data(), n, w, e);

    const float* global_vec = hn.data() + (n - 1u) * e;

    std::vector<float> q_vecs(q_count * e, 0.0f);
    for (std::size_t qi = 0; qi < q_count; ++qi) {
        const ClefSpan span = request.questions[qi].question_span;
        const float inv = 1.0f / static_cast<float>(span.end - span.begin);
        float* dst = q_vecs.data() + qi * e;
        for (std::uint32_t t = span.begin; t < span.end; ++t) {
            const float* src = hn.data() + static_cast<std::size_t>(t) * e;
            for (std::size_t c = 0; c < e; ++c) dst[c] += src[c];
        }
        for (std::size_t c = 0; c < e; ++c) dst[c] *= inv;
    }

    std::vector<float> opt_ctx(o_count * e, 0.0f);
    std::vector<float> opt_lex(o_count * e, 0.0f);
    {
        std::size_t oi = 0u;
        for (std::size_t qi = 0; qi < q_count; ++qi) {
            for (const ClefSpan& span : request.questions[qi].option_spans) {
                const float inv = 1.0f / static_cast<float>(span.end - span.begin);
                float* dst_ctx = opt_ctx.data() + oi * e;
                float* dst_lex = opt_lex.data() + oi * e;
                for (std::uint32_t t = span.begin; t < span.end; ++t) {
                    const float* h_src = hn.data() + static_cast<std::size_t>(t) * e;
                    const std::size_t tid = static_cast<std::size_t>(request.input_ids[t]);
                    const bf16_t* lm_row = lm_head_weight + tid * e;
                    for (std::size_t c = 0; c < e; ++c) {
                        dst_ctx[c] += h_src[c];
                        dst_lex[c] += bf16_to_f32(lm_row[c]);
                    }
                }
                for (std::size_t c = 0; c < e; ++c) {
                    dst_ctx[c] *= inv;
                    dst_lex[c] *= inv;
                }
                ++oi;
            }
        }
    }

    std::vector<float> opt_ctx_p(o_count * w);
    std::vector<float> opt_lex_p(o_count * w);
    std::vector<float> opt_q_p(q_count * w);
    linear_bf16_cpu(opt_ctx.data(), weights.option_context_projection.data(), nullptr,
                    opt_ctx_p.data(), o_count, w, e);
    linear_bf16_cpu(opt_lex.data(), weights.option_lexical_projection.data(), nullptr,
                    opt_lex_p.data(), o_count, w, e);
    linear_bf16_cpu(q_vecs.data(), weights.option_question_projection.data(), nullptr,
                    opt_q_p.data(), q_count, w, e);

    std::vector<float> routed(o_count * w);
    for (std::size_t oi = 0; oi < o_count; ++oi) {
        const std::size_t qi = opt_to_q[oi];
        for (std::size_t c = 0; c < w; ++c) {
            routed[oi * w + c] =
                opt_ctx_p[oi * w + c] + opt_lex_p[oi * w + c] + opt_q_p[qi * w + c];
        }
    }

    std::vector<float> opt_normed(o_count * w);
    std::vector<float> mem_normed(n * w);
    std::vector<float> q_proj(o_count * w);
    std::vector<float> k_proj(n * w);
    std::vector<float> v_proj(n * w);
    std::vector<float> attn_raw(o_count * w);
    std::vector<float> ff_mid(o_count * f);

    for (const ClefEvidenceLayerHost& el : weights.evidence_layers) {
        layernorm_cpu(routed.data(), el.query_norm, opt_normed.data(), o_count, w,
                      kClefLayerNormEps);
        layernorm_cpu(mem.data(), el.memory_norm, mem_normed.data(), n, w, kClefLayerNormEps);

        const bf16_t* w_q = el.attn_in_proj.weight.data();
        const bf16_t* w_k = w_q + w * w;
        const bf16_t* w_v = w_k + w * w;
        const bf16_t* b_q = el.attn_in_proj.bias.data();
        const bf16_t* b_k = b_q + w;
        const bf16_t* b_v = b_k + w;

        linear_bf16_cpu(opt_normed.data(), w_q, b_q, q_proj.data(), o_count, w, w);
        linear_bf16_cpu(mem_normed.data(), w_k, b_k, k_proj.data(), n, w, w);
        linear_bf16_cpu(mem_normed.data(), w_v, b_v, v_proj.data(), n, w, w);

        mha_cpu(q_proj.data(), k_proj.data(), v_proj.data(), attn_raw.data(), o_count, n, h, hd);
        linear_bf16_cpu(attn_raw.data(), el.attn_out_proj.weight.data(),
                        el.attn_out_proj.bias.data(), routed.data(), o_count, w, w, false,
                        routed.data());

        layernorm_cpu(routed.data(), el.ff_norm, opt_normed.data(), o_count, w, kClefLayerNormEps);
        linear_bf16_cpu(opt_normed.data(), el.ff_0.weight.data(), el.ff_0.bias.data(),
                        ff_mid.data(), o_count, f, w, true);
        linear_bf16_cpu(ff_mid.data(), el.ff_3.weight.data(), el.ff_3.bias.data(),
                        routed.data(), o_count, w, f, false, routed.data());
    }

    std::vector<float> base_fields(q_count * w);
    linear_bf16_cpu(q_vecs.data(), weights.question_projection.data(), nullptr,
                    base_fields.data(), q_count, w, e);

    std::vector<float> opt_summary(q_count * w, 0.0f);
    const float inv_sqrt_w = 1.0f / std::sqrt(static_cast<float>(w));
    for (std::size_t qi = 0; qi < q_count; ++qi) {
        const std::size_t begin = opt_cu[qi];
        const std::size_t end = opt_cu[qi + 1u];
        const std::size_t cnt = end - begin;
        std::vector<float> sw(cnt);
        float max_s = -std::numeric_limits<float>::infinity();
        const float* bf = base_fields.data() + qi * w;
        for (std::size_t j = 0; j < cnt; ++j) {
            const float* ro = routed.data() + (begin + j) * w;
            float dot = 0.0f;
            for (std::size_t c = 0; c < w; ++c) dot += ro[c] * bf[c];
            sw[j] = dot * inv_sqrt_w;
            if (sw[j] > max_s) max_s = sw[j];
        }
        float sum_e = 0.0f;
        for (std::size_t j = 0; j < cnt; ++j) {
            sw[j] = std::exp(sw[j] - max_s);
            sum_e += sw[j];
        }
        const float inv_e = 1.0f / sum_e;
        float* dst = opt_summary.data() + qi * w;
        for (std::size_t j = 0; j < cnt; ++j) {
            const float p = sw[j] * inv_e;
            const float* ro = routed.data() + (begin + j) * w;
            for (std::size_t c = 0; c < w; ++c) dst[c] += p * ro[c];
        }
    }

    std::vector<float> opt_summary_n(q_count * w);
    layernorm_cpu(opt_summary.data(), weights.option_summary_norm, opt_summary_n.data(),
                  q_count, w, kClefLayerNormEps);

    std::vector<float> global_p(w);
    linear_bf16_cpu(global_vec, weights.global_projection.data(), nullptr,
                    global_p.data(), 1u, w, e);

    std::vector<float> fields(q_count * w);
    for (std::size_t qi = 0; qi < q_count; ++qi) {
        const std::size_t tid = request.questions[qi].type_id;
        for (std::size_t c = 0; c < w; ++c) {
            fields[qi * w + c] =
                base_fields[qi * w + c] + opt_summary_n[qi * w + c] + global_p[c] +
                bf16_to_f32(weights.type_embedding[tid * w + c]);
        }
    }

    std::vector<float> f_normed(q_count * w);
    std::vector<float> sa_q(q_count * w);
    std::vector<float> sa_k(q_count * w);
    std::vector<float> sa_v(q_count * w);
    std::vector<float> f_attn(q_count * w);
    std::vector<float> f_ff_mid(q_count * f);

    for (const ClefDecoderLayerHost& dl : weights.layers) {
        layernorm_cpu(fields.data(), dl.norm1, f_normed.data(), q_count, w, kClefLayerNormEps);
        const bf16_t* sw_q = dl.self_attn_in_proj.weight.data();
        const bf16_t* sw_k = sw_q + w * w;
        const bf16_t* sw_v = sw_k + w * w;
        const bf16_t* sb_q = dl.self_attn_in_proj.bias.data();
        const bf16_t* sb_k = sb_q + w;
        const bf16_t* sb_v = sb_k + w;

        linear_bf16_cpu(f_normed.data(), sw_q, sb_q, sa_q.data(), q_count, w, w);
        linear_bf16_cpu(f_normed.data(), sw_k, sb_k, sa_k.data(), q_count, w, w);
        linear_bf16_cpu(f_normed.data(), sw_v, sb_v, sa_v.data(), q_count, w, w);
        mha_cpu(sa_q.data(), sa_k.data(), sa_v.data(), f_attn.data(), q_count, q_count, h, hd);
        linear_bf16_cpu(f_attn.data(), dl.self_attn_out_proj.weight.data(),
                        dl.self_attn_out_proj.bias.data(), fields.data(), q_count, w, w, false,
                        fields.data());

        layernorm_cpu(fields.data(), dl.norm2, f_normed.data(), q_count, w, kClefLayerNormEps);
        const bf16_t* cw_q = dl.cross_attn_in_proj.weight.data();
        const bf16_t* cw_k = cw_q + w * w;
        const bf16_t* cw_v = cw_k + w * w;
        const bf16_t* cb_q = dl.cross_attn_in_proj.bias.data();
        const bf16_t* cb_k = cb_q + w;
        const bf16_t* cb_v = cb_k + w;

        linear_bf16_cpu(f_normed.data(), cw_q, cb_q, sa_q.data(), q_count, w, w);
        linear_bf16_cpu(mem.data(), cw_k, cb_k, k_proj.data(), n, w, w);
        linear_bf16_cpu(mem.data(), cw_v, cb_v, v_proj.data(), n, w, w);
        mha_cpu(sa_q.data(), k_proj.data(), v_proj.data(), f_attn.data(), q_count, n, h, hd);
        linear_bf16_cpu(f_attn.data(), dl.cross_attn_out_proj.weight.data(),
                        dl.cross_attn_out_proj.bias.data(), fields.data(), q_count, w, w, false,
                        fields.data());

        layernorm_cpu(fields.data(), dl.norm3, f_normed.data(), q_count, w, kClefLayerNormEps);
        linear_bf16_cpu(f_normed.data(), dl.linear1.weight.data(), dl.linear1.bias.data(),
                        f_ff_mid.data(), q_count, f, w, true);
        linear_bf16_cpu(f_ff_mid.data(), dl.linear2.weight.data(), dl.linear2.bias.data(),
                        fields.data(), q_count, w, f, false, fields.data());
    }

    std::vector<float> fields_f(q_count * w);
    std::vector<float> options_f(o_count * w);
    layernorm_cpu(fields.data(), weights.field_norm, fields_f.data(), q_count, w,
                  kClefLayerNormEps);
    layernorm_cpu(routed.data(), weights.option_norm, options_f.data(), o_count, w,
                  kClefLayerNormEps);

    const float log100 = std::log(100.0f);
    const float prior_scale = std::exp(std::min(weights.prior_logit_scale, log100));
    const float joint_scale = std::exp(std::min(weights.joint_logit_scale, log100));
    const float res_gate = 1.0f / (1.0f + std::exp(-weights.residual_gate));
    const float rs3_bias = bf16_to_f32(weights.residual_scorer_3.bias[0]);

    std::vector<float> feat(4u * w);
    std::vector<float> res_hidden(w);
    std::vector<std::vector<float>> results(q_count);

    for (std::size_t qi = 0; qi < q_count; ++qi) {
        const std::size_t begin = opt_cu[qi];
        const std::size_t end = opt_cu[qi + 1u];
        results[qi].resize(end - begin);

        const float* qv = q_vecs.data() + qi * e;
        std::vector<float> anchor(e);
        double anchor_sq = 0.0;
        for (std::size_t c = 0; c < e; ++c) {
            anchor[c] = qv[c] + global_vec[c];
            anchor_sq += static_cast<double>(anchor[c]) * static_cast<double>(anchor[c]);
        }
        const float anchor_norm = std::max(static_cast<float>(std::sqrt(anchor_sq)), 1e-12f);
        for (std::size_t c = 0; c < e; ++c) anchor[c] /= anchor_norm;

        const float* fq = fields_f.data() + qi * w;
        double fq_sq = 0.0;
        for (std::size_t c = 0; c < w; ++c) fq_sq += static_cast<double>(fq[c]) * fq[c];
        const float fq_norm = std::max(static_cast<float>(std::sqrt(fq_sq)), 1e-8f);

        for (std::size_t oi = begin; oi < end; ++oi) {
            const float* lex = opt_lex.data() + oi * e;
            double lex_sq = 0.0;
            double prior_dot = 0.0;
            for (std::size_t c = 0; c < e; ++c) {
                lex_sq += static_cast<double>(lex[c]) * static_cast<double>(lex[c]);
                prior_dot += static_cast<double>(lex[c]) * static_cast<double>(anchor[c]);
            }
            const float lex_norm = std::max(static_cast<float>(std::sqrt(lex_sq)), 1e-12f);
            const float prior = prior_scale * static_cast<float>(prior_dot / lex_norm);

            const float* oo = options_f.data() + oi * w;
            double oo_sq = 0.0;
            double cos_dot = 0.0;
            for (std::size_t c = 0; c < w; ++c) {
                oo_sq += static_cast<double>(oo[c]) * static_cast<double>(oo[c]);
                cos_dot += static_cast<double>(fq[c]) * static_cast<double>(oo[c]);
                feat[c] = fq[c];
                feat[w + c] = oo[c];
                feat[2u * w + c] = fq[c] * oo[c];
                feat[3u * w + c] = std::fabs(fq[c] - oo[c]);
            }
            const float oo_norm = std::max(static_cast<float>(std::sqrt(oo_sq)), 1e-8f);
            const float cosine = static_cast<float>(cos_dot) / (fq_norm * oo_norm);

            linear_bf16_cpu(feat.data(), weights.residual_scorer_0.weight.data(),
                            weights.residual_scorer_0.bias.data(), res_hidden.data(),
                            1u, w, 4u * w, true);
            float res = rs3_bias;
            for (std::size_t c = 0; c < w; ++c) {
                res += res_hidden[c] * bf16_to_f32(weights.residual_scorer_3.weight[c]);
            }
            results[qi][oi - begin] = prior + res_gate * (joint_scale * cosine + res);
        }
    }

    return results;
}

}
