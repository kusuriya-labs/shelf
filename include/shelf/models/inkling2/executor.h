#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/models/inkling2/gpu_ops.h>
#include <shelf/weights/matrix_weight.h>

#include <memory>

namespace shelf::inkling2 {

class ModelWeights {
public:
    static Result<ModelWeights> load(const std::string& dir, gpu::GpuArena& arena,
                                     hipStream_t stream);
    const Config& config() const noexcept { return config_; }
    const weights::MatrixWeight& embedding() const noexcept { return embedding_; }
    const weights::MatrixWeight& lm_head() const noexcept { return lm_head_; }

private:
    friend class Executor;

    struct Layer {
        std::array<const float*, 3> attn_query{};
        const float *mlp_query, *attn_message, *kv_message, *router_bias;
        std::array<const bf16_t*, 3> attn_norm;
        const bf16_t *mlp_norm, *q, *k, *v, *r, *gate, *sink, *o;
        const bf16_t *q_scale, *r_scale, *relative, *attn_conv, *mlp_conv;
        const bf16_t *k_conv, *v_conv, *k_taps, *v_taps, *router;
        std::array<gpu_ops::Controller, 4> controllers;
        gpu_ops::Packed gate_up, down;
        std::array<weights::MatrixWeight, 4> projections;
        std::array<gpu_ops::ExpertPlanes, 2> exl_experts{};
    };

    Config config_{};
    int device_ = -1;
    weights::MatrixWeight embedding_, lm_head_;
    const bf16_t *embed_norm_, *norm_;
    const float* output_query_;
    std::array<Layer, Config::layers> layers_{};
};

class Executor {
public:
    enum class Output { All, Last };

    Executor(Executor&&) noexcept = default;
    Executor& operator=(Executor&&) noexcept = default;

    static Result<Executor> create(std::shared_ptr<const ModelWeights> weights, gpu::GpuArena& arena,
                                   std::size_t max_tokens, hipStream_t stream);
    Result<std::vector<float>> forward(std::span<const std::uint32_t> tokens,
                                       Output output = Output::All);
    void reset() noexcept { position_ = 0; }
    std::size_t position() const noexcept { return position_; }
    std::size_t kv_bytes() const noexcept { return kv_bytes_; }
    bool fast_experts() const noexcept { return fast_experts_; }

private:
    Executor() = default;
    Status step(std::uint32_t token, int position, bool emit);

    struct State {
        bf16_t *key, *value, *k_conv, *v_conv, *attn_conv, *mlp_conv;
        int capacity;
    };

    struct Scratch {
        float *stack, *prelude, *bank, *mixed, *message, *rank;
        float *q, *k, *v, *r, *gate, *sink, *k_taps, *v_taps;
        float *attn_out, *conv_out, *mlp_out, *router, *routes, *gate_up, *down, *logits;
        bf16_t *attn, *mlp, *pair, *attended, *active;
        int* experts;
        std::int8_t* codes;
        float *scales, *accum;
        bf16_t* grouped;
        std::uint32_t* group_rows;
        std::int32_t* row_token;
    } work_{};

    std::shared_ptr<const ModelWeights> weights_;
    hipStream_t stream_{};
    std::array<State, 48> state_{};
    std::array<Visit, 48> plan_{};
    std::size_t limit_ = 0, position_ = 0;
    std::size_t kv_bytes_ = 0;
    bool fast_experts_ = false;
    bool failed_ = false;
};

}
