#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/models/inkling2/executor.h>

#include <array>
#include <cstdint>
#include <string>

namespace shelf::inkling2 {

// The checkpoint's DSpark drafter (mtp.safetensors): a 3-layer block-parallel draft over 8 rows
// [anchor, mask x 7] that attends to context K/V derived from four target taps, followed by a
// Markov recurrence that turns the 7 mask rows into 7 greedy tokens. Weights and arithmetic follow
// the reference TorchDraft (BF16 GEMMs, FP32 norms / RoPE / softmax / gates). The draft only
// proposes tokens; the target's verify pass decides, so the output is the target's greedy output.
class DSpark {
public:
    static constexpr int block = 8, drafts = block - 1, layers = 3, hidden = 2304, kv_heads = 8, q_heads = 24,
                         head_dim = 128, rank = 256, taps = 4;

    static Result<DSpark> load(const std::string& dir, const ModelWeights& target, gpu::GpuArena& arena,
                               std::size_t max_positions, hipStream_t stream);
    DSpark(DSpark&&) noexcept = default;
    DSpark& operator=(DSpark&&) noexcept = default;

    // features: device [rows][taps][hidden] BF16, the target taps of positions first .. first + rows - 1.
    Status append(const bf16_t* features, int rows, int first);
    // Proposes drafts[0..7) for positions c + 1 .. c + 7. `anchor` is the token at position c and `previous`
    // the device taps (one [taps][hidden] row) of position c - 1. Synchronizes the stream.
    Status propose(std::uint32_t anchor, int c, const bf16_t* previous, std::array<std::uint32_t, drafts>& tokens,
                   std::array<float, drafts>& confidence);
    // Draft length rule: the largest k with prod(confidence[0..k)) >= theta, at least 1.
    static int length(const std::array<float, drafts>& confidence, float theta);

private:
    DSpark() = default;

    struct Layer {
        const bf16_t *qkv, *kv_ctx, *o, *gate_up, *down;
        const float *in_ln, *post_ln, *dflare, *q_norm, *k_norm, *k_norm_ctx;
        bf16_t *key, *value;
    };

    std::array<Layer, layers> layer_{};
    const ModelWeights* target_ = nullptr;
    hipStream_t stream_{};
    int positions_ = 0, vocab_ = 0;
    float cap_ = 0;
    const float *norm_, *alpha_, *m_norm_, *rnn_b_, *w_rec_, *w_ctx_, *inv_freq_;
    const bf16_t *mask_embed_, *w1_, *fold_w_, *fold_b_;
    struct Work {
        bf16_t *x, *h, *residual, *attn, *act, *query, *feature;
        float *qkv, *proj, *gate_up, *context, *base, *partial;
        bf16_t *state, *latent;
        std::uint32_t* token;
        float* confidence;
        int* position;
    } work_{};
};

}
