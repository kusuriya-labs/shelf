#pragma once

#include <shelf/core/memory/types.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::qwen4::clef {

hipError_t launch_clef_layernorm_bf16(
    const bf16_t* input,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    hipStream_t stream);

hipError_t launch_clef_bias_act_res_bf16(
    const bf16_t* input,
    const bf16_t* bias,
    const bf16_t* residual,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t cols,
    bool apply_gelu,
    bool add_residual,
    hipStream_t stream);

hipError_t launch_clef_span_mean_bf16(
    const bf16_t* src,
    const std::uint32_t* span_begins,
    const std::uint32_t* span_ends,
    bf16_t* output,
    std::uint32_t num_spans,
    std::uint32_t dim,
    hipStream_t stream);

hipError_t launch_clef_lex_span_mean_bf16(
    const bf16_t* lm_head,
    const std::int32_t* lex_ids,
    const std::uint32_t* lex_offsets,
    bf16_t* output,
    std::uint32_t num_options,
    std::uint32_t dim,
    hipStream_t stream);

hipError_t launch_clef_init_option_queries_bf16(
    const bf16_t* opt_ctx_proj,
    const bf16_t* opt_lex_proj,
    const bf16_t* opt_q_proj,
    const std::uint32_t* opt_to_q,
    bf16_t* output,
    std::uint32_t num_options,
    std::uint32_t width,
    hipStream_t stream);

hipError_t launch_clef_mha_bf16(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* output,
    std::uint32_t nq,
    std::uint32_t nkv,
    std::uint32_t num_heads,
    std::uint32_t head_dim,
    hipStream_t stream);

hipError_t launch_clef_option_summary_pool_bf16(
    const bf16_t* routed_opts,
    const bf16_t* base_fields,
    const std::uint32_t* opt_cu,
    bf16_t* output,
    std::uint32_t num_questions,
    std::uint32_t width,
    hipStream_t stream);

hipError_t launch_clef_init_fields_bf16(
    const bf16_t* base_fields,
    const bf16_t* opt_summary_normed,
    const bf16_t* global_proj,
    const bf16_t* type_embedding,
    const std::uint32_t* type_ids,
    bf16_t* output,
    std::uint32_t num_questions,
    std::uint32_t width,
    hipStream_t stream);

hipError_t launch_clef_scorer_prep_bf16(
    const bf16_t* fields,
    const bf16_t* options,
    const bf16_t* question_vecs,
    const bf16_t* global_vec,
    const bf16_t* lex_vecs,
    const std::uint32_t* opt_to_q,
    bf16_t* features_out,
    float* prior_cos_out,
    float* joint_cos_out,
    std::uint32_t num_options,
    std::uint32_t width,
    std::uint32_t hidden_size,
    hipStream_t stream);

hipError_t launch_clef_scorer_combine_f32(
    const bf16_t* res_hidden,
    const bf16_t* rs3_weight,
    const bf16_t* rs3_bias,
    const float* prior_cos,
    const float* joint_cos,
    float prior_scale,
    float joint_scale,
    float residual_gate,
    float* logits_out,
    std::uint32_t num_options,
    std::uint32_t width,
    hipStream_t stream);

hipError_t launch_clef_scatter_hn_pages_bf16(
    const bf16_t* hn_chunk,
    const std::uint32_t* slot_ids,
    std::uint32_t num_pages,
    std::uint32_t page_tokens,
    std::uint32_t hidden_size,
    bf16_t* page_pool,
    hipStream_t stream);

hipError_t launch_clef_gather_hn_pages_bf16(
    const bf16_t* page_pool,
    const std::uint32_t* slot_ids,
    std::uint32_t num_pages,
    std::uint32_t page_tokens,
    std::uint32_t hidden_size,
    bf16_t* hn_out,
    hipStream_t stream);

}
