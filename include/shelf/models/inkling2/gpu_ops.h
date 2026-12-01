#pragma once

#include <shelf/models/inkling2/checkpoint.h>

#include <hip/hip_runtime.h>

namespace shelf::inkling2::gpu_ops {

struct Controller {
    const bf16_t *down, *gain, *forget, *norm;
};

struct Packed {
    const std::uint8_t *codes, *scales;
    const float *amax, *denominator;
    int rows, cols;
};

struct Conv {
    const bf16_t* weight;
    const float* dynamic;
    bf16_t* history;
    int width, taps, head_dim;
};

struct ExpertPlanes {
    const void *trellis, *suh, *svh;
    std::uint32_t n, k;
};

hipError_t exl_experts(const bf16_t* x, ExpertPlanes w, const int* ids, std::uint32_t* rows,
                       std::int32_t* tokens, bf16_t* grouped, float* out, int top,
                       bool broadcast, hipStream_t stream);
void finish_linear(float* x, int n, float cap, hipStream_t stream);

struct Attention {
    const float *q, *r, *gate, *sink;
    const bf16_t* relative;
    const bf16_t *keys, *values;
    int q_heads, kv_heads, dim, d_rel, extent, capacity, window, position;
};

inline constexpr int stack_rows = 1 + Config::layers / Config::block_layers;

void rms(const float* x, const bf16_t* norm, float* out, int width, float eps, hipStream_t stream);
void rms(const float* x, const bf16_t* norm, bf16_t* out, int width, float eps, hipStream_t stream);
void mix(const float* stack, int count, const float* addend, const float* query,
         float* mixed, const bf16_t* norm, bf16_t* out,
         int width, bool normalize, float eps, hipStream_t stream);
void blend(float* dest, const float* message, Controller weights, bf16_t* pair, float* rank,
           bf16_t* out, int width, float eps, hipStream_t stream);
void linear(const bf16_t* x, const bf16_t* w, float* out, int rows, int cols, bool round,
            float softcap, hipStream_t stream);
void embed(const bf16_t* table, int token, float* out, int width, hipStream_t stream);
void conv(const float* x, Conv weights, int position, const float* addend, const float* residual,
          float* out, hipStream_t stream);
void clip(float* x, const bf16_t* scale, int heads, int width, float threshold,
          float tau, hipStream_t stream);
void cache(const float* x, bf16_t* dst, int heads, int dim, float threshold, float eps,
           hipStream_t stream);
void attend(Attention attention, bf16_t* out, hipStream_t stream);
void route(const float* logits, const float* bias, int* ids, float* weights,
           int experts, int top_k, float scale, hipStream_t stream);
void packed_linear(const bf16_t* x, Packed weight, const int* ids, float* out, int top_k,
                    bool broadcast, hipStream_t stream, bool fast = false);
void unpack_row(Packed weight, int expert, int row, bf16_t* out, hipStream_t stream);
void swiglu(const float* gate_up, const float* routes, bf16_t* out, int width, int top_k,
            float gate_cap, float up_cap, hipStream_t stream);
void combine(const float* experts, float* out, int width, int top_k, hipStream_t stream);

}
