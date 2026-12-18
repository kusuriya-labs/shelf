#pragma once

#include <shelf/models/inkling2/checkpoint.h>

#include <hip/hip_runtime.h>

namespace shelf::inkling2::gpu_ops {

struct Controller {
    const bf16_t *down = nullptr, *gain = nullptr, *forget = nullptr, *norm = nullptr;
    const std::int8_t *down_codes = nullptr, *gain_codes = nullptr, *forget_codes = nullptr;
    const fp16_t *down_scales = nullptr, *gain_scales = nullptr, *forget_scales = nullptr;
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

// Group plan built from group_experts(tile_rows = 16): one group per 16-row tile of one expert.
// mode 0 launches the plain grouped kernel, 1 fuses two groups per expert block, 2 also rotates the activations once.
struct ExpertPlan {
    const std::uint32_t *expert, *rows, *count, *begin;
    const std::int32_t *tokens, *routes, *route_row;
    std::int8_t* pre_codes;
    float* pre_scales;
    int capacity, mode;
};

void exl_plan(const int* tiles, const int* routes, const int* counts, std::uint32_t* expert,
              std::uint32_t* rows, std::uint32_t* count, std::uint32_t* begin, std::int32_t* tokens,
              std::int32_t* route_ids, std::int32_t* route_row, int batch, int top, int experts,
              hipStream_t stream);
// out[batch * top][n] (F32, BF16-rounded) = expert projections; x is [batch][k] when broadcast, else [batch * top][k].
hipError_t exl_experts(const bf16_t* x, ExpertPlanes w, const ExpertPlan& plan, bf16_t* grouped, float* out,
                       int batch, int top, bool broadcast, hipStream_t stream);
void finish_linear(float* x, int n, float cap, hipStream_t stream);
// rows x width F32 values (already BF16 representable) -> BF16 rows with a destination stride.
void tap(const float* x, bf16_t* dst, int rows, int dst_stride, int width, hipStream_t stream);

struct Attention {
    const float *q, *r, *gate, *sink;
    const bf16_t* relative;
    const bf16_t *keys, *values;
    const bf16_t *chunk_keys, *chunk_values;
    int q_heads, kv_heads, dim, d_rel, extent, capacity, window, position;
    const std::uint16_t *k_rot_codes = nullptr, *k_rot_scales = nullptr;
    const std::uint16_t *v_rot_codes = nullptr, *v_rot_scales = nullptr;
};

// Short-convolution history slots per channel. More than the taps, so that a verify pass of up to
// history_ring - taps rows can be rolled back by moving the position alone.
inline constexpr int history_ring = 16;
inline constexpr int stack_rows = 1 + Config::layers / Config::block_layers;
inline constexpr int attention_splits = 16;
inline constexpr int attention_batch = 16;
inline constexpr int expert_tile = 64;

hipError_t prepare();
void rms(const float* x, const bf16_t* norm, bf16_t* out, int width, float eps, hipStream_t stream,
         int batch = 1);
void mix(const float* stack, int count, const float* addend, const float* query,
         float* mixed, const bf16_t* norm, bf16_t* out,
         int width, bool normalize, float eps, hipStream_t stream, int batch = 1, int stride = 0);
hipError_t blend(float* dest, const float* message, Controller weights, bf16_t* pair, float* rank,
                 bf16_t* out, int width, float eps, hipStream_t stream, int batch = 1);
hipError_t linear(const bf16_t* x, const bf16_t* w, float* out, int rows, int cols, bool round,
                   float softcap, hipStream_t stream, int batch);
hipError_t linear_int8_w32(const bf16_t* x, const std::int8_t* codes, const fp16_t* scales,
                           float* out, int rows, int cols, bool round, float softcap,
                           hipStream_t stream, int batch);
void embed(const bf16_t* table, const std::uint32_t* tokens, const bf16_t* norm, float* out,
           int width, float eps, hipStream_t stream, int batch);
void embed_int8_w32(const std::int8_t* codes, const fp16_t* scales, const std::uint32_t* tokens,
                    const bf16_t* norm, float* out, int width, float eps, hipStream_t stream,
                    int batch);
void conv(const float* x, Conv weights, int position, const float* addend, const float* residual,
           float* out, hipStream_t stream, int batch);
void clip(float* x, const bf16_t* scale, int heads, int width, float threshold,
           int position, float alpha, float floor, hipStream_t stream, int batch);
void cache(const float* x, bf16_t* dst, int heads, int dim, std::size_t offset, float threshold, float eps,
           hipStream_t stream, int batch);
void commit_cache(const bf16_t* keys, const bf16_t* values, bf16_t* key_ring, bf16_t* value_ring,
                  int width, int position, int capacity, hipStream_t stream, int batch);
void commit_cache_rotg4(const bf16_t* keys, const bf16_t* values,
                        std::uint16_t* k_codes, std::uint16_t* k_scales,
                        std::uint16_t* v_codes, std::uint16_t* v_scales,
                        int kv_heads, int position, int capacity, hipStream_t stream, int batch);
void attend(Attention attention, bf16_t* out, float* partial, hipStream_t stream, int batch);
void route(const float* logits, const float* bias, int* ids, float* weights,
            int experts, int top_k, float scale, hipStream_t stream, int batch = 1);
void packed_linear(const bf16_t* x, Packed weight, const int* ids, float* out, int top_k,
                   bool broadcast, hipStream_t stream, bool fast = false, int batch = 1);
void group_experts(const int* ids, int* routes, int* counts, int* tiles, int experts,
                    int batch, int top_k, int tile_rows, hipStream_t stream);
void grouped_linear(const bf16_t* x, Packed weight, const int* routes, const int* counts,
                     const int* tiles, float* out, int experts, int batch, int top_k, int tile_rows,
                     bool broadcast, hipStream_t stream);
void grouped_moe(const bf16_t* x, Packed gate_up, Packed down, const int* routes, const int* counts,
                 const int* tiles, const float* gains, bf16_t* active, bf16_t* slots, float* out,
                 int experts, int batch, int top_k, int tile_rows, float gate_cap, float up_cap,
                 hipStream_t stream);
void unpack_row(Packed weight, int expert, int row, bf16_t* out, hipStream_t stream);
void swiglu(const float* gate_up, const float* routes, bf16_t* out, int width, int top_k,
             float gate_cap, float up_cap, hipStream_t stream, int batch = 1);
void combine(const float* experts, float* out, int width, int top_k, hipStream_t stream, int batch);

}
