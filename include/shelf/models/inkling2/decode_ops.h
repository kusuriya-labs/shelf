#pragma once

#include <shelf/models/inkling2/gpu_ops.h>

#include <array>

namespace shelf::inkling2::decode_ops {

inline constexpr int hidden = 2304, q_heads = 24, kv_heads = 8, head_dim = 128, d_rel = 16;
inline constexpr int taps = 4, experts = 128, top_k = 8, intermediate = 1152;
inline constexpr int gate_rank = Config::gate_rank, max_streams = 3, attention_splits = 16;
inline constexpr int q_width = q_heads * head_dim, kv_width = kv_heads * head_dim;

bool supports(const Config& config);

struct Stream {
    const float *query, *message_query;
    const bf16_t* norm;
    bf16_t* out;
    float *mixed, *message, *rank;
    bf16_t* pair;
    gpu_ops::Controller controller;
};

struct Streams {
    std::array<Stream, max_streams> item;
    int count;
};

struct Task {
    const bf16_t *weight = nullptr, *x = nullptr;
    float* out = nullptr;
    int rows = 0, cols = 0, blocks = 0;
    float cap = 0;
    bool round = false;
    const std::int8_t* codes = nullptr;
    const fp16_t* scales = nullptr;
};

struct Tasks {
    std::array<Task, 8> item;
    int count = 0;
    void add(const bf16_t* weight, const bf16_t* x, float* out, int rows, int cols, bool round, float cap = 0);
    void add_int8_w32(const std::int8_t* codes, const fp16_t* scales, const bf16_t* x, float* out,
                      int rows, int cols, bool round, float cap = 0);
};

struct Prepare {
    const float *k, *v, *k_taps, *v_taps;
    float *q, *r;
    const bf16_t *k_conv, *v_conv, *q_scale, *r_scale;
    bf16_t *k_history, *v_history, *key_ring, *value_ring;
    const int* position;
    int capacity, kernel;
    float qk_clip, rel_clip, eps, alpha, floor;
    std::uint16_t *k_rot_codes = nullptr, *k_rot_scales = nullptr;
    std::uint16_t *v_rot_codes = nullptr, *v_rot_scales = nullptr;
};

struct Attention {
    const float *q, *r, *gate, *sink;
    const bf16_t *relative, *keys, *values;
    float* partial;
    bf16_t* out;
    const int* position;
    int capacity, window, extent, dim;
    const std::uint16_t *k_rot_codes = nullptr, *k_rot_scales = nullptr;
    const std::uint16_t *v_rot_codes = nullptr, *v_rot_scales = nullptr;
};

struct Conv {
    const bf16_t* weight;
    bf16_t* history;
    const int* position;
    int kernel;
};

struct Router {
    const bf16_t *weight, *x;
    const float* bias;
    float* logits;
    int* ids;
    float* routes;
    unsigned* counter;
    float scale;
};

struct ExpertTail {
    const float *residual, *addend;
    float* out;
    Conv conv;
};

void mix(const float* stack, int rows, int stride, const float* addend, const Streams& streams,
         bool normalize, float eps, hipStream_t stream);
void mix_controlled(const float* stack, int rows, int stride, const float* addend, const float* bank,
                    const Streams& streams, bool normalize, float eps, hipStream_t stream);
void controller_rank(const Streams& streams, hipStream_t stream);
void controller_blend(const Streams& streams, float eps, hipStream_t stream);
void project(const Tasks& tasks, hipStream_t stream);
void prepare(const Prepare& prepare, hipStream_t stream);
void attend(const Attention& attention, hipStream_t stream);
void output_projection(const bf16_t* weight, const bf16_t* x, float* out, Conv conv, hipStream_t stream);
void route(const Router& router, hipStream_t stream);
void expert_gate_up(const bf16_t* x, gpu_ops::Packed weight, const int* ids, const float* routes,
                    bf16_t* active, float gate_cap, float up_cap, hipStream_t stream);
void expert_down(const bf16_t* active, gpu_ops::Packed weight, const int* ids, const ExpertTail& tail,
                 hipStream_t stream);

}
