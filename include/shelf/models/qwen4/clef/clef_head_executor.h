#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/clef/clef_head_config.h>
#include <shelf/models/qwen4/clef/clef_head_weights.h>
#include <shelf/models/qwen4/clef/clef_hidden_cache.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::qwen4::clef {

class ClefHeadExecutor {
 public:
    ClefHeadExecutor() = default;

    static std::size_t scratch_bytes(
        const ClefHeadConfig& config,
        std::uint32_t max_prompt_tokens) noexcept;

    static Result<ClefHeadExecutor> create(
        const ClefHeadGpuWeights* weights,
        std::uint32_t max_prompt_tokens,
        gpu::GpuArena& arena);

    [[nodiscard]] std::uint32_t max_prompt_tokens() const noexcept {
        return max_prompt_tokens_;
    }
    [[nodiscard]] bf16_t* normalized_hidden_buffer() const noexcept {
        return hn_all_.data<bf16_t>();
    }
    [[nodiscard]] std::size_t scratch_reserved_bytes() const noexcept {
        return scratch_bytes_;
    }

    Status normalize_hidden_chunk(
        const bf16_t* raw_hidden,
        std::uint32_t dst_offset,
        std::uint32_t rows,
        hipStream_t stream);

    Result<std::vector<std::vector<float>>> forward_normalized(
        std::uint32_t seq_len,
        const ClefDecideRequest& request,
        const bf16_t* lm_head_weight,
        std::size_t vocab_size,
        hipStream_t stream,
        double* out_head_ms = nullptr);

 private:
    const ClefHeadGpuWeights* weights_ = nullptr;
    std::uint32_t max_prompt_tokens_ = 0u;
    std::size_t scratch_bytes_ = 0u;

    gpu::Tensor hn_all_;
    gpu::Tensor mem_;
    gpu::Tensor mem_normed_;
    gpu::Tensor k_mem_;
    gpu::Tensor v_mem_;

    gpu::Tensor q_vecs_;
    gpu::Tensor opt_ctx_;
    gpu::Tensor opt_lex_;
    gpu::Tensor opt_ctx_proj_;
    gpu::Tensor opt_lex_proj_;
    gpu::Tensor opt_q_proj_;
    gpu::Tensor routed_opts_;
    gpu::Tensor opt_normed_;
    gpu::Tensor opt_q_;
    gpu::Tensor opt_attn_;
    gpu::Tensor opt_proj_;
    gpu::Tensor opt_ff1_;

    gpu::Tensor base_fields_;
    gpu::Tensor global_proj_;
    gpu::Tensor opt_summary_;
    gpu::Tensor opt_summary_normed_;
    gpu::Tensor fields_;
    gpu::Tensor field_normed_;
    gpu::Tensor field_qkv_;
    gpu::Tensor field_attn_;
    gpu::Tensor field_proj_;
    gpu::Tensor field_ff1_;

    gpu::Tensor fields_final_;
    gpu::Tensor options_final_;
    gpu::Tensor scorer_feat_;
    gpu::Tensor scorer_hidden_;
    gpu::Tensor prior_cos_;
    gpu::Tensor joint_cos_;
    gpu::Tensor logits_dev_;

    gpu::Tensor q_span_begins_;
    gpu::Tensor q_span_ends_;
    gpu::Tensor opt_span_begins_;
    gpu::Tensor opt_span_ends_;
    gpu::Tensor opt_to_q_;
    gpu::Tensor opt_cu_;
    gpu::Tensor type_ids_;
    gpu::Tensor lex_ids_;
    gpu::Tensor lex_offsets_;
};

struct ClefHeadRuntime {
    ClefHeadGpuWeights weights;
    ClefHeadExecutor executor;
    ClefHiddenCache hidden_cache;

    static std::size_t total_reserve_bytes(
        const ClefHeadConfig& config,
        std::uint32_t max_prompt_tokens,
        std::uint32_t cache_pages,
        std::uint32_t page_tokens) noexcept;
};

}
