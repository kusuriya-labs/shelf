#include <shelf/models/inkling2/decode_ops.h>
#include <shelf/models/inkling2/rotg4_128.h>

namespace shelf::inkling2::decode_ops {
namespace {

constexpr int threads = 128, per_thread = hidden / threads;
constexpr int blend_threads = hidden / 4;
constexpr int rows_per_block = 8;
constexpr int bank_rows = 2, exact_rows_min = 128;

using Short2 = short __attribute__((ext_vector_type(2)));

__device__ float value(bf16_t x) {
    return __uint_as_float(static_cast<unsigned>(x.data) << 16);
}

__device__ bf16_t encode(float x) {
    const unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return {0x7fc0u};
    return {static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16)};
}

__device__ float bf(float x) { return value(encode(x)); }
__device__ float lane_value(float x) {
    asm volatile("" : "+v"(x));
    return x;
}
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float soft(float x, float cap) { return cap * tanhf(x / cap); }
__device__ float lo(unsigned word) { return __uint_as_float(word << 16); }
__device__ float hi(unsigned word) { return __uint_as_float(word & 0xffff0000u); }

template <int N>
__device__ void sum_many(float (&v)[N], float (*scratch)[threads], int lane, bool contributes = true) {
    if (contributes) {
        #pragma unroll
        for (int i = 0; i < N; ++i) scratch[i][lane] = v[i];
    }
    __syncthreads();
    if (lane < 32) {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            float x = (scratch[i][lane] + scratch[i][lane + 64]) + (scratch[i][lane + 32] + scratch[i][lane + 96]);
            for (int step = 16; step; step /= 2) x += __shfl_down(x, step, 32);
            v[i] = x;
        }
        if (!lane) {
            #pragma unroll
            for (int i = 0; i < N; ++i) scratch[i][0] = v[i];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < N; ++i) v[i] = scratch[i][0];
    __syncthreads();
}

__device__ float sum128(float x, float (*scratch)[threads], int lane, bool contributes = true) {
    float v[1] = {x};
    sum_many<1>(v, scratch, lane, contributes);
    return v[0];
}

__device__ void mix_core(const float* stack, int rows, int stride, const float* addend, const float* query,
                         bool normalize, int width, float (&mixed)[per_thread], float (*scratch)[threads]) {
    const int t = threadIdx.x;
    float x[gpu_ops::stack_rows][per_thread];
    float reduced[2 * gpu_ops::stack_rows] = {};
    #pragma unroll
    for (int j = 0; j < gpu_ops::stack_rows; ++j) {
        if (j >= rows) break;
        float dot = 0, sq = 0;
        #pragma unroll
        for (int k = 0; k < per_thread; ++k) {
            const int i = t + k * threads;
            const float v = stack[static_cast<std::size_t>(j) * stride + i] +
                            (addend && j == rows - 1 ? addend[i] : 0.f);
            x[j][k] = v;
            dot += v * query[i];
            sq += v * v;
        }
        reduced[j] = dot;
        reduced[gpu_ops::stack_rows + j] = sq;
    }
    sum_many<2 * gpu_ops::stack_rows>(reduced, scratch, t);
    __shared__ float scores[gpu_ops::stack_rows], inv[gpu_ops::stack_rows];
    for (int j = 0; j < rows; ++j) {
        const float scale = rsqrtf(reduced[gpu_ops::stack_rows + j] / width + 1e-6f);
        const float score = reduced[j] * rsqrtf(static_cast<float>(width)) * scale;
        if (t == 0) {
            scores[j] = score;
            inv[j] = scale;
        }
    }
    if (t == 0) {
        float maximum = scores[0], total = 0;
        for (int j = 1; j < rows; ++j) maximum = fmaxf(maximum, scores[j]);
        for (int j = 0; j < rows; ++j) total += (scores[j] = expf(scores[j] - maximum));
        for (int j = 0; j < rows; ++j) scores[j] = scores[j] / total * (normalize ? inv[j] : 1.f);
    }
    __syncthreads();
    float score[gpu_ops::stack_rows];
    #pragma unroll
    for (int j = 0; j < gpu_ops::stack_rows; ++j) score[j] = j < rows ? scores[j] : 0.f;
    #pragma unroll
    for (int k = 0; k < per_thread; ++k) {
        float result = 0;
        #pragma unroll
        for (int j = 0; j < gpu_ops::stack_rows; ++j) {
            if (j >= rows) break;
            result += score[j] * x[j][k];
        }
        mixed[k] = result;
    }
}

template <bool controlled>
__global__ __launch_bounds__(threads) void inkling2_dec_mix(const float* stack, int rows, int stride,
                                                           const float* addend, const float* bank,
                                                           Streams streams, bool normalize, float eps, int width) {
    __shared__ float scratch[2 * gpu_ops::stack_rows][threads];
    const Stream s = streams.item[blockIdx.x];
    const int t = threadIdx.x;
    float mixed[per_thread];
    mix_core(stack, rows, stride, addend, s.query, normalize, width, mixed, scratch);
    if constexpr (!controlled) {
        float squares = 0;
        #pragma unroll
        for (int k = 0; k < per_thread; ++k) squares += mixed[k] * mixed[k];
        const float inv = rsqrtf(lane_value(sum128(squares, scratch, t) / width + eps));
        #pragma unroll
        for (int k = 0; k < per_thread; ++k) {
            const int i = t + k * threads;
            s.out[i] = encode(mixed[k] * inv * value(s.norm[i]));
        }
    } else {
        float message[per_thread];
        mix_core(bank, bank_rows, stride, nullptr, s.message_query, true, width, message, scratch);
        float squares[2] = {};
        #pragma unroll
        for (int k = 0; k < per_thread; ++k) {
            squares[0] += mixed[k] * mixed[k];
            squares[1] += message[k] * message[k];
        }
        sum_many<2>(squares, scratch, t);
        const float inv_mixed = rsqrtf(squares[0] / width + 1e-6f);
        const float inv_message = rsqrtf(squares[1] / width + 1e-6f);
        #pragma unroll
        for (int k = 0; k < per_thread; ++k) {
            const int i = t + k * threads;
            s.mixed[i] = mixed[k];
            s.message[i] = message[k];
            s.pair[i] = encode(mixed[k] * inv_mixed);
            s.pair[hidden + i] = encode(message[k] * inv_message);
        }
    }
}

__device__ float row_dot(const bf16_t* w, const bf16_t* x, int iters, int lane) {
    float acc = 0.f;
    int i = 0;
    for (; i + 4 <= iters; i += 4) {
        uint4 wv[4], xv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int off = ((i + u) << 8) + (lane << 3);
            wv[u] = *reinterpret_cast<const uint4*>(w + off);
            xv[u] = *reinterpret_cast<const uint4*>(x + off);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc += lo(wv[u].x) * lo(xv[u].x);
            acc += hi(wv[u].x) * hi(xv[u].x);
            acc += lo(wv[u].y) * lo(xv[u].y);
            acc += hi(wv[u].y) * hi(xv[u].y);
            acc += lo(wv[u].z) * lo(xv[u].z);
            acc += hi(wv[u].z) * hi(xv[u].z);
            acc += lo(wv[u].w) * lo(xv[u].w);
            acc += hi(wv[u].w) * hi(xv[u].w);
        }
    }
    for (; i < iters; ++i) {
        const int off = (i << 8) + (lane << 3);
        const uint4 wv = *reinterpret_cast<const uint4*>(w + off);
        const uint4 xv = *reinterpret_cast<const uint4*>(x + off);
        acc += lo(wv.x) * lo(xv.x);
        acc += hi(wv.x) * hi(xv.x);
        acc += lo(wv.y) * lo(xv.y);
        acc += hi(wv.y) * hi(xv.y);
        acc += lo(wv.z) * lo(xv.z);
        acc += hi(wv.z) * hi(xv.z);
        acc += lo(wv.w) * lo(xv.w);
        acc += hi(wv.w) * hi(xv.w);
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1) acc += __shfl_down(acc, step, 32);
    return acc;
}

__device__ float row_dot_int8_chunk(uint2 wv, uint4 xv, float s) {
    auto i8 = [](unsigned word, unsigned shift) -> float {
        return static_cast<float>(static_cast<std::int8_t>((word >> shift) & 0xFFu));
    };
    float d = i8(wv.x, 0u) * lo(xv.x);
    d += i8(wv.x, 8u) * hi(xv.x);
    d += i8(wv.x, 16u) * lo(xv.y);
    d += i8(wv.x, 24u) * hi(xv.y);
    d += i8(wv.y, 0u) * lo(xv.z);
    d += i8(wv.y, 8u) * hi(xv.z);
    d += i8(wv.y, 16u) * lo(xv.w);
    d += i8(wv.y, 24u) * hi(xv.w);
    return d * s;
}

__device__ float row_dot_int8_w32(const std::int8_t* codes, const fp16_t* scales,
                                    const bf16_t* x, int iters, int lane) {
    float acc = 0.f;
    const int scale_lane = lane >> 2;
    int i = 0;
    for (; i + 4 <= iters; i += 4) {
        uint2 wv[4];
        uint4 xv[4];
        float sv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int it = i + u;
            const int off = (it << 8) + (lane << 3);
            wv[u] = *reinterpret_cast<const uint2*>(codes + off);
            xv[u] = *reinterpret_cast<const uint4*>(x + off);
            sv[u] = static_cast<float>(scales[(it << 3) + scale_lane].value);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) acc += row_dot_int8_chunk(wv[u], xv[u], sv[u]);
    }
    for (; i < iters; ++i) {
        const int off = (i << 8) + (lane << 3);
        const uint2 wv = *reinterpret_cast<const uint2*>(codes + off);
        const uint4 xv = *reinterpret_cast<const uint4*>(x + off);
        const float sv = static_cast<float>(scales[(i << 3) + scale_lane].value);
        acc += row_dot_int8_chunk(wv, xv, sv);
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1) acc += __shfl_down(acc, step, 32);
    return acc;
}

__device__ float strided_dot(const bf16_t* w, const bf16_t* x, int cols, int lane, float (*scratch)[threads]) {
    float dot = 0;
    for (int i = lane; i < cols; i += threads) dot += value(x[i]) * value(w[i]);
    return sum128(dot, scratch, lane);
}

__device__ float strided_dot_int8_w32(const std::int8_t* codes, const fp16_t* scales, const bf16_t* x,
                                        int cols, int lane, float (*scratch)[threads]) {
    float dot = 0;
    for (int i = lane; i < cols; i += threads) {
        dot += value(x[i]) * (static_cast<float>(codes[i]) * static_cast<float>(scales[i >> 5].value));
    }
    return sum128(dot, scratch, lane);
}

__global__ __launch_bounds__(threads) void inkling2_dec_down(Streams streams) {
    __shared__ float scratch[1][threads];
    const Stream s = streams.item[blockIdx.x / gate_rank];
    const int row = blockIdx.x % gate_rank;
    const float dot = s.controller.down_codes
        ? strided_dot_int8_w32(s.controller.down_codes + static_cast<std::size_t>(row) * 2 * hidden,
                               s.controller.down_scales + static_cast<std::size_t>(row) * (2 * hidden / 32),
                               s.pair, 2 * hidden, threadIdx.x, scratch)
        : strided_dot(s.controller.down + static_cast<std::size_t>(row) * 2 * hidden, s.pair,
                      2 * hidden, threadIdx.x, scratch);
    if (!threadIdx.x) s.rank[row] = bf(dot);
}

__device__ float rank_dot_64_bf16(const bf16_t* w, const float* rank) {
    float acc = 0.f;
    #pragma unroll
    for (int j = 0; j < gate_rank; j += 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(w + j);
        acc += rank[j] * lo(v.x);
        acc += rank[j + 1] * hi(v.x);
        acc += rank[j + 2] * lo(v.y);
        acc += rank[j + 3] * hi(v.y);
        acc += rank[j + 4] * lo(v.z);
        acc += rank[j + 5] * hi(v.z);
        acc += rank[j + 6] * lo(v.w);
        acc += rank[j + 7] * hi(v.w);
    }
    return acc;
}

__device__ float rank_dot_16_i8(uint4 v, const float* rank) {
    const unsigned words[4] = {v.x, v.y, v.z, v.w};
    float acc = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const unsigned word = words[w];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const std::int8_t q = static_cast<std::int8_t>((word >> (8 * b)) & 0xFFu);
            acc += rank[w * 4 + b] * static_cast<float>(q);
        }
    }
    return acc;
}

__device__ float rank_dot_64_int8_w32(const std::int8_t* codes, const fp16_t* scales, const float* rank) {
    const uint4 c0 = *reinterpret_cast<const uint4*>(codes);
    const uint4 c1 = *reinterpret_cast<const uint4*>(codes + 16);
    const uint4 c2 = *reinterpret_cast<const uint4*>(codes + 32);
    const uint4 c3 = *reinterpret_cast<const uint4*>(codes + 48);
    const float s0 = static_cast<float>(scales[0].value);
    const float s1 = static_cast<float>(scales[1].value);
    const float d0 = rank_dot_16_i8(c0, rank) + rank_dot_16_i8(c1, rank + 16);
    const float d1 = rank_dot_16_i8(c2, rank + 32) + rank_dot_16_i8(c3, rank + 48);
    return d0 * s0 + d1 * s1;
}

__global__ __launch_bounds__(blend_threads) void inkling2_dec_blend(Streams streams, float eps, int width) {
    __shared__ float rank[gate_rank], dest[hidden], scratch[1][threads];
    const Stream s = streams.item[blockIdx.x];
    const int t = threadIdx.x;
    if (t < gate_rank) rank[t] = s.rank[t];
    __syncthreads();
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int i = t + e * blend_threads;
        const float gain = s.controller.gain_codes
            ? rank_dot_64_int8_w32(s.controller.gain_codes + static_cast<std::size_t>(i) * gate_rank,
                                   s.controller.gain_scales + static_cast<std::size_t>(i) * 2, rank)
            : rank_dot_64_bf16(s.controller.gain + static_cast<std::size_t>(i) * gate_rank, rank);
        const float forget = s.controller.forget_codes
            ? rank_dot_64_int8_w32(s.controller.forget_codes + static_cast<std::size_t>(i) * gate_rank,
                                   s.controller.forget_scales + static_cast<std::size_t>(i) * 2, rank)
            : rank_dot_64_bf16(s.controller.forget + static_cast<std::size_t>(i) * gate_rank, rank);
        dest[i] = (1.f - tanhf(forget)) * s.mixed[i] + tanhf(gain) * s.message[i];
    }
    __syncthreads();
    float squares = 0;
    if (t < threads)
        for (int i = t; i < hidden; i += threads) squares += dest[i] * dest[i];
    const float inv = rsqrtf(sum128(squares, scratch, t, t < threads) / width + eps);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int i = t + e * blend_threads;
        s.out[i] = encode(dest[i] * inv * value(s.controller.norm[i]));
    }
}

__device__ float epilogue(float dot, float cap, bool round) {
    return cap ? soft(dot, cap) : (round ? bf(dot) : dot);
}

__global__ __launch_bounds__(256) void inkling2_dec_proj(Tasks tasks) {
    __shared__ float scratch[2][1][threads];
    int block = blockIdx.x, index = 0;
    while (index + 1 < tasks.count && block >= tasks.item[index].blocks) block -= tasks.item[index++].blocks;
    const Task t = tasks.item[index];
    if (t.rows < exact_rows_min || (t.cols & 255) != 0) {
        const int half = threadIdx.x / threads, lane = threadIdx.x % threads, row = block * 2 + half;
        float dot = 0;
        if (row < t.rows) {
            if (t.codes) {
                const std::int8_t* wc = t.codes + static_cast<std::size_t>(row) * t.cols;
                const fp16_t* ws = t.scales + static_cast<std::size_t>(row) * (t.cols >> 5);
                for (int i = lane; i < t.cols; i += threads) {
                    dot += value(t.x[i]) * (static_cast<float>(wc[i]) * static_cast<float>(ws[i >> 5].value));
                }
            } else {
                const bf16_t* w = t.weight + static_cast<std::size_t>(row) * t.cols;
                for (int i = lane; i < t.cols; i += threads) dot += value(t.x[i]) * value(w[i]);
            }
        }
        dot = sum128(dot, scratch[half], lane);
        if (!lane && row < t.rows) t.out[row] = epilogue(dot, t.cap, t.round);
        return;
    }
    const int row = block * rows_per_block + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= t.rows) return;
    const float dot = t.codes
        ? row_dot_int8_w32(t.codes + static_cast<std::size_t>(row) * t.cols,
                           t.scales + static_cast<std::size_t>(row) * (t.cols >> 5), t.x, t.cols >> 8, lane)
        : row_dot(t.weight + static_cast<std::size_t>(row) * t.cols, t.x, t.cols >> 8, lane);
    if (!lane) t.out[row] = epilogue(dot, t.cap, t.round);
}

__device__ float conv_channel(const bf16_t* weight, const float* dynamic, bf16_t* history, int pos, int ch,
                              int width, int head_dim_width, int kernel, float x) {
    const bool dyn = dynamic != nullptr;
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < taps; ++k) {
        const int lag = dyn ? k : taps - 1 - k;
        if (lag > pos) continue;
        const float tap = dyn ? value(weight[k * width + ch]) + dynamic[ch / head_dim_width * taps + k]
                              : value(weight[ch * taps + k]);
        const float sample = lag ? value(history[(pos - lag) % gpu_ops::history_ring * width + ch]) : x;
        acc += sample * tap;
    }
    history[pos % gpu_ops::history_ring * width + ch] = encode(x);
    return bf((acc + x) * rsqrtf(static_cast<float>(kernel * (dyn ? 2 : 1) + 1)));
}

__global__ __launch_bounds__(threads) void inkling2_dec_prepare(Prepare p) {
    __shared__ float scratch[1][threads];
    const int t = threadIdx.x, pos = *p.position;
    const int block = blockIdx.x;
    if (block < 2 * kv_heads) {
        const bool value_path = block >= kv_heads;
        const int head = value_path ? block - kv_heads : block, ch = head * head_dim + t;
        const float* source = value_path ? p.v : p.k;
        const float* dynamic = value_path ? p.v_taps : p.k_taps;
        const float x = conv_channel(value_path ? p.v_conv : p.k_conv, dynamic,
                                     value_path ? p.v_history : p.k_history, pos, ch, kv_width, head_dim, p.kernel,
                                     source[ch]);
        const float total = sum128(x * x, scratch, t);
        const float gain = value_path ? rsqrtf(total / head_dim + p.eps)
                                      : fminf(1.f, p.qk_clip / (sqrtf(total) + 1e-6f));
        if (p.k_rot_codes != nullptr) {
            scratch[0][t] = bf(x * gain);
            __syncthreads();
            if (t < 32) {
                float vec[4] = {scratch[0][t * 4 + 0], scratch[0][t * 4 + 1],
                                scratch[0][t * 4 + 2], scratch[0][t * 4 + 3]};
                const std::size_t slot = static_cast<std::size_t>(head) * p.capacity + static_cast<std::size_t>(pos % p.capacity);
                rotg4_128::encode_warp(
                    vec, static_cast<uint32_t>(t),
                    value_path ? rotg4_128::kSaltVO : rotg4_128::kSaltKQ,
                    (value_path ? p.v_rot_codes : p.k_rot_codes) + slot * rotg4_128::kCodeU16PerHead,
                    (value_path ? p.v_rot_scales : p.k_rot_scales) + slot * rotg4_128::kScaleU16PerHead);
            }
            return;
        }
        (value_path ? p.value_ring : p.key_ring)[static_cast<std::size_t>(pos % p.capacity) * kv_width + ch] =
            encode(x * gain);
        return;
    }
    const float tau = p.alpha ? 1.f + p.alpha * logf(fmaxf(1.f, (pos + 1.f) / p.floor)) : 1.f;
    if (block < 2 * kv_heads + q_heads) {
        const int index = (block - 2 * kv_heads) * head_dim + t;
        const float x = p.q[index], scale = value(p.q_scale[index]);
        const float y = x * scale;
        const float total = sum128(y * y, scratch, t);
        const float gain = fminf(1.f, p.qk_clip / (sqrtf(total) + 1e-6f));
        p.q[index] = bf(bf(x * scale * gain) * tau);
        return;
    }
    const int index = (block - 2 * kv_heads - q_heads) * threads + t;
    const float x = p.r[index], scale = value(p.r_scale[index]);
    const float y = x * scale;
    float total = y * y;
    for (int step = 8; step; step >>= 1) total += __shfl_down(total, step, 16);
    total = __shfl(total, 0, 16);
    const float gain = fminf(1.f, p.rel_clip / (sqrtf(total) + 1e-6f));
    p.r[index] = bf(bf(x * scale * gain) * tau);
}

__host__ __device__ int split_count(int length) {
    return (length + 63) / 64 < attention_splits ? (length + 63) / 64 : attention_splits;
}

__global__ __launch_bounds__(128) void inkling2_dec_attention(Attention a) {
    constexpr int tile = 16;
    __shared__ float weights[tile], previous;
    const int pos = *a.position;
    const int head = blockIdx.x, split = blockIdx.y;
    const int i = threadIdx.x, lane = i % 32, wave = i / 32;
    const int length = a.window ? min(pos + 1, a.window) : pos + 1;
    const int splits = split_count(length);
    if (split >= splits) return;
    const int begin = pos + 1 - length + length * split / splits;
    const int end = pos + 1 - length + length * (split + 1) / splits;
    const int kv = head / (q_heads / kv_heads);
    const float* q = a.q + head * head_dim;
    const float* r = a.r + head * d_rel;
    const float q0 = q[lane], q1 = q[lane + 32], q2 = q[lane + 64], q3 = q[lane + 96];
    float result = 0, maximum = split == 0 ? a.sink[head] : -INFINITY;
    float denom = split == 0 ? 1.f : 0.f;
    const float scale = rsqrtf(static_cast<float>(a.dim));
    for (int base = begin; base < end; base += tile) {
        const int count = min(tile, end - base);
        float rel = 0;
        if (lane < 4) {
            const int j = wave + 4 * lane, lag = pos - (base + j);
            if (j < count && lag < a.extent)
                for (int d = 0; d < d_rel; ++d) rel += r[d] * value(a.relative[d * a.extent + lag]);
        }
        float dots[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int j = wave + 4 * m;
            const bf16_t* k = a.keys + (static_cast<std::size_t>((base + (j < count ? j : 0)) % a.capacity) * kv_heads + kv) * head_dim;
            const float k0 = value(k[lane]), k1 = value(k[lane + 32]), k2 = value(k[lane + 64]), k3 = value(k[lane + 96]);
            {
                #pragma clang fp contract(off)
                const float p0 = q0 * k0, p1 = q1 * k1, p2 = q2 * k2, p3 = q3 * k3;
                dots[m] = (p0 + p2) + (p1 + p3);
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float dot = dots[m];
            for (int step = 16; step; step /= 2) dot += __shfl_down(dot, step, 32);
            const float bias = bf(__shfl(rel, m));
            const int j = wave + 4 * m;
            if (!lane && j < count) weights[j] = dot * scale + bias;
        }
        __syncthreads();
        if (!i) {
            float next = maximum;
            for (int j = 0; j < count; ++j) next = fmaxf(next, weights[j]);
            previous = expf(maximum - next);
            denom *= previous;
            for (int j = 0; j < count; ++j) denom += (weights[j] = expf(weights[j] - next));
            maximum = next;
        }
        __syncthreads();
        {
            #pragma clang fp contract(off)
            result *= previous;
        }
        #pragma unroll 4
        for (int j = 0; j < count; ++j) {
            const bf16_t* v = a.values + (static_cast<std::size_t>((base + j) % a.capacity) * kv_heads + kv) * head_dim;
            result += weights[j] * value(v[i]);
        }
        __syncthreads();
    }
    float* partial = a.partial + (head * attention_splits + split) * (head_dim + 2);
    partial[i] = result;
    if (!i) {
        partial[head_dim] = maximum;
        partial[head_dim + 1] = denom;
    }
}

__global__ __launch_bounds__(128) void inkling2_dec_attention_reduce(Attention a) {
    __shared__ float weights[attention_splits];
    const int i = threadIdx.x, head = blockIdx.x, pos = *a.position;
    const int splits = split_count(a.window ? min(pos + 1, a.window) : pos + 1);
    const float* partial = a.partial + head * attention_splits * (head_dim + 2);
    constexpr int stride = head_dim + 2;
    if (i < splits) {
        float max_score = partial[head_dim];
        for (int s = 1; s < splits; ++s) max_score = fmaxf(max_score, partial[s * stride + head_dim]);
        weights[i] = expf(partial[i * stride + head_dim] - max_score);
    }
    __syncthreads();
    float result = 0, denom = 0;
    for (int s = 0; s < splits; ++s) {
        result += weights[s] * partial[s * stride + i];
        denom += weights[s] * partial[s * stride + head_dim + 1];
    }
    const int offset = head * head_dim + i;
    a.out[offset] = encode(result * (1.f / denom) * sigmoid(a.gate[offset]));
}

__global__ __launch_bounds__(128) void inkling2_dec_attention_rotg4(Attention a) {
    constexpr int tile = 16;
    __shared__ float weights[tile], previous, g4_lut[16], v_buf[4][head_dim];
    const int pos = *a.position;
    const int head = blockIdx.x, split = blockIdx.y;
    const int i = threadIdx.x, lane = i & 31, wave = i >> 5;
    rotg4_128::fill_g4_lut(g4_lut, static_cast<uint32_t>(i));
    __syncthreads();
    const int length = a.window ? min(pos + 1, a.window) : pos + 1;
    const int splits = split_count(length);
    if (split >= splits) return;
    const int begin = pos + 1 - length + length * split / splits;
    const int end = pos + 1 - length + length * (split + 1) / splits;
    const int kv = head / (q_heads / kv_heads);
    const float* q = a.q + head * head_dim;
    const float* r = a.r + head * d_rel;
    float q_rot[4] = {q[lane * 4 + 0], q[lane * 4 + 1], q[lane * 4 + 2], q[lane * 4 + 3]};
    rotg4_128::rotate_forward_warp(q_rot, static_cast<uint32_t>(lane), rotg4_128::kSaltKQ);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float maximum = split == 0 ? a.sink[head] : -INFINITY;
    float denom = split == 0 ? 1.f : 0.f;
    const float scale = rsqrtf(static_cast<float>(a.dim));
    const uint32_t grp = static_cast<uint32_t>(lane >> 3);
    for (int base = begin; base < end; base += tile) {
        const int count = min(tile, end - base);
        for (int j = wave; j < count; j += 4) {
            const int t = base + j, lag = pos - t;
            const std::size_t slot = static_cast<std::size_t>(kv) * a.capacity + static_cast<std::size_t>(t % a.capacity);
            const uint16_t kpk = a.k_rot_codes[slot * rotg4_128::kCodeU16PerHead + lane];
            const uint2 khdr = *reinterpret_cast<const uint2*>(a.k_rot_scales + slot * rotg4_128::kScaleU16PerHead);
            float kd[4];
            rotg4_128::decode4_with_lut(kpk, khdr, grp, g4_lut, kd);
            float dot = (q_rot[0] * kd[0] + q_rot[2] * kd[2]) + (q_rot[1] * kd[1] + q_rot[3] * kd[3]);
            for (int step = 16; step; step >>= 1) dot += __shfl_down(dot, step, 32);
            if (!lane) {
                float rel = 0.f;
                if (lag < a.extent)
                    for (int d = 0; d < d_rel; ++d) rel += r[d] * value(a.relative[d * a.extent + lag]);
                weights[j] = dot * scale + bf(rel);
            }
        }
        __syncthreads();
        if (!i) {
            float next = maximum;
            for (int j = 0; j < count; ++j) next = fmaxf(next, weights[j]);
            previous = expf(maximum - next);
            denom *= previous;
            for (int j = 0; j < count; ++j) denom += (weights[j] = expf(weights[j] - next));
            maximum = next;
        }
        __syncthreads();
        acc[0] *= previous;
        acc[1] *= previous;
        acc[2] *= previous;
        acc[3] *= previous;
        for (int j = wave; j < count; j += 4) {
            const int t = base + j;
            const std::size_t slot = static_cast<std::size_t>(kv) * a.capacity + static_cast<std::size_t>(t % a.capacity);
            const uint16_t vpk = a.v_rot_codes[slot * rotg4_128::kCodeU16PerHead + lane];
            const uint2 vhdr = *reinterpret_cast<const uint2*>(a.v_rot_scales + slot * rotg4_128::kScaleU16PerHead);
            float vd[4];
            rotg4_128::decode4_with_lut(vpk, vhdr, grp, g4_lut, vd);
            const float w = weights[j];
            acc[0] += w * vd[0];
            acc[1] += w * vd[1];
            acc[2] += w * vd[2];
            acc[3] += w * vd[3];
        }
        __syncthreads();
    }
    v_buf[wave][lane * 4 + 0] = acc[0];
    v_buf[wave][lane * 4 + 1] = acc[1];
    v_buf[wave][lane * 4 + 2] = acc[2];
    v_buf[wave][lane * 4 + 3] = acc[3];
    __syncthreads();
    float* partial = a.partial + (head * attention_splits + split) * (head_dim + 2);
    partial[i] = v_buf[0][i] + v_buf[1][i] + v_buf[2][i] + v_buf[3][i];
    if (!i) {
        partial[head_dim] = maximum;
        partial[head_dim + 1] = denom;
    }
}

__global__ __launch_bounds__(128) void inkling2_dec_attention_reduce_rotg4(Attention a) {
    __shared__ float weights[attention_splits], o_rot[head_dim], inv_den;
    const int i = threadIdx.x, head = blockIdx.x, pos = *a.position;
    const int splits = split_count(a.window ? min(pos + 1, a.window) : pos + 1);
    const float* partial = a.partial + head * attention_splits * (head_dim + 2);
    constexpr int stride = head_dim + 2;
    if (i < splits) {
        float max_score = partial[head_dim];
        for (int s = 1; s < splits; ++s) max_score = fmaxf(max_score, partial[s * stride + head_dim]);
        weights[i] = expf(partial[i * stride + head_dim] - max_score);
    }
    __syncthreads();
    float result = 0.f, denom = 0.f;
    for (int s = 0; s < splits; ++s) {
        result += weights[s] * partial[s * stride + i];
        denom += weights[s] * partial[s * stride + head_dim + 1];
    }
    o_rot[i] = result;
    if (!i) inv_den = 1.f / denom;
    __syncthreads();
    if (i < 32) {
        float ov[4] = {o_rot[i * 4 + 0], o_rot[i * 4 + 1], o_rot[i * 4 + 2], o_rot[i * 4 + 3]};
        rotg4_128::rotate_inverse_warp(ov, static_cast<uint32_t>(i), rotg4_128::kSaltVO);
        const float id = inv_den;
        const int base = head * head_dim + i * 4;
        a.out[base + 0] = encode(ov[0] * id * sigmoid(a.gate[base + 0]));
        a.out[base + 1] = encode(ov[1] * id * sigmoid(a.gate[base + 1]));
        a.out[base + 2] = encode(ov[2] * id * sigmoid(a.gate[base + 2]));
        a.out[base + 3] = encode(ov[3] * id * sigmoid(a.gate[base + 3]));
    }
}

__global__ __launch_bounds__(256) void inkling2_dec_oproj(const bf16_t* weight, const bf16_t* x, float* out,
                                                         Conv c) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * rows_per_block + (threadIdx.x >> 5);
    if (row >= hidden) return;
    const float dot = row_dot(weight + static_cast<std::size_t>(row) * q_width, x, q_width >> 8, lane);
    if (lane) return;
    const int pos = *c.position;
    const float result = conv_channel(c.weight, nullptr, c.history, pos, row, hidden, 0, c.kernel, bf(dot));
    out[row] = bf(0.f + result);
}

__global__ __launch_bounds__(256) void inkling2_dec_router(Router r) {
    __shared__ bool last;
    const int lane = threadIdx.x & 31, row = blockIdx.x * rows_per_block + (threadIdx.x >> 5);
    if (row < experts) {
        const float dot = row_dot(r.weight + static_cast<std::size_t>(row) * hidden, r.x, hidden >> 8, lane);
        if (!lane) r.logits[row] = dot;
    }
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) last = atomicAdd(r.counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x >= 32) return;
    float keys[experts / 32];
    #pragma unroll
    for (int c = 0; c < experts / 32; ++c) {
        const int e = lane + 32 * c;
        const float key = sigmoid(r.logits[e]) + r.bias[e];
        keys[c] = isnan(key) ? -INFINITY : key;
    }
    float weights[top_k];
    #pragma unroll
    for (int s = 0; s < top_k; ++s) {
        int id = experts;
        float best = -INFINITY;
        #pragma unroll
        for (int c = 0; c < experts / 32; ++c) {
            const int e = lane + 32 * c;
            if (keys[c] > best || (keys[c] == best && e < id)) {
                best = keys[c];
                id = e;
            }
        }
        for (int step = 16; step; step >>= 1) {
            const float other_key = __shfl_xor(best, step, 32);
            const int other = __shfl_xor(id, step, 32);
            if (other_key > best || (other_key == best && other < id)) {
                best = other_key;
                id = other;
            }
        }
        #pragma unroll
        for (int c = 0; c < experts / 32; ++c)
            if (id == lane + 32 * c) keys[c] = NAN;
        const float logit = r.logits[id];
        weights[s] = fminf(logit, 0.f) - log1pf(expf(-fabsf(logit)));
        if (!lane) r.ids[s] = id;
    }
    if (lane) return;
    float maximum = weights[0], total = 0;
    #pragma unroll
    for (int s = 1; s < top_k; ++s) maximum = fmaxf(maximum, weights[s]);
    #pragma unroll
    for (int s = 0; s < top_k; ++s) total += (weights[s] = expf(weights[s] - maximum));
    #pragma unroll
    for (int s = 0; s < top_k; ++s) r.routes[s] = weights[s] * (r.scale / total);
    *r.counter = 0;
}

__device__ float2 fast_e4m3_pair([[maybe_unused]] unsigned code) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const auto pair = __builtin_amdgcn_cvt_pk_f32_fp8(code, false);
    return make_float2(pair[0], pair[1]);
#else
    return make_float2(0.f, 0.f);
#endif
}

__device__ float fdot2(unsigned a, unsigned b, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(Short2, a), __builtin_bit_cast(Short2, b), acc, false);
}

__device__ void fill_table(unsigned* table) {
    const unsigned t = threadIdx.x;
    auto code = [](unsigned nibble) {
        const unsigned m = nibble & 7u;
        return (m > 1u ? 0x3f00u + 64u * m : m ? 0x3f00u : 0u) | ((nibble & 8u) << 12);
    };
    table[t] = code(t & 15u) | (code(t >> 4) << 16);
}

__device__ float chunk_dot(uint4 code, const uint4 (&x)[4], const unsigned* table, unsigned scales) {
    float s0 = 0.f, s1 = 0.f;
    s0 = fdot2(table[code.x & 255u], x[0].x, s0);
    s0 = fdot2(table[(code.x >> 8) & 255u], x[0].y, s0);
    s0 = fdot2(table[(code.x >> 16) & 255u], x[0].z, s0);
    s0 = fdot2(table[code.x >> 24], x[0].w, s0);
    s0 = fdot2(table[code.y & 255u], x[1].x, s0);
    s0 = fdot2(table[(code.y >> 8) & 255u], x[1].y, s0);
    s0 = fdot2(table[(code.y >> 16) & 255u], x[1].z, s0);
    s0 = fdot2(table[code.y >> 24], x[1].w, s0);
    s1 = fdot2(table[code.z & 255u], x[2].x, s1);
    s1 = fdot2(table[(code.z >> 8) & 255u], x[2].y, s1);
    s1 = fdot2(table[(code.z >> 16) & 255u], x[2].z, s1);
    s1 = fdot2(table[code.z >> 24], x[2].w, s1);
    s1 = fdot2(table[code.w & 255u], x[3].x, s1);
    s1 = fdot2(table[(code.w >> 8) & 255u], x[3].y, s1);
    s1 = fdot2(table[(code.w >> 16) & 255u], x[3].z, s1);
    s1 = fdot2(table[code.w >> 24], x[3].w, s1);
    const float2 scale = fast_e4m3_pair(scales);
    return scale.x * s0 + scale.y * s1;
}

template <int lanes>
__device__ float lane_sum(float acc) {
    #pragma unroll
    for (int m = 1; m < lanes; m <<= 1) acc += __shfl_xor(acc, m, 32);
    return acc;
}

template <int lanes, int iterations>
__device__ float nvfp4_row(const std::uint8_t* codes, const std::uint8_t* scales, const bf16_t* x,
                           const unsigned* table, int sub) {
    constexpr int chunk_bytes = 16, stride = lanes * chunk_bytes;
    uint4 code[iterations];
    unsigned scale[iterations];
    #pragma unroll
    for (int it = 0; it < iterations; ++it) {
        code[it] = *reinterpret_cast<const uint4*>(codes + it * stride + sub * chunk_bytes);
        scale[it] = *reinterpret_cast<const std::uint16_t*>(scales + it * (stride / 8) + sub * 2);
    }
    float acc = 0.f;
    #pragma unroll
    for (int it = 0; it < iterations; ++it) {
        const bf16_t* xp = x + (it * stride + sub * chunk_bytes) * 2;
        uint4 xv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) xv[q] = *reinterpret_cast<const uint4*>(xp + q * 8);
        acc += chunk_dot(code[it], xv, table, scale[it]);
    }
    return lane_sum<lanes>(acc);
}

template <bool upper>
__device__ unsigned bf16_pair([[maybe_unused]] unsigned code) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const auto pair = __builtin_amdgcn_cvt_pk_f32_fp8(code, upper);
    return (__float_as_uint(pair[0]) >> 16) | (__float_as_uint(pair[1]) & 0xffff0000u);
#else
    return 0;
#endif
}

__device__ float e8m0_scale(unsigned scale) {
    return __uint_as_float(scale == 0 ? 0x00400000u : scale == 255 ? 0x7fc00000u : scale << 23);
}

template <int lanes, int iterations>
__device__ float mxfp8_row(const std::uint8_t* codes, const std::uint8_t* scales, const bf16_t* x, int sub) {
    float acc = 0.f;
    #pragma unroll 6
    for (int it = 0; it < iterations; ++it) {
        const int chunk = it * lanes + sub;
        const uint4 code = *reinterpret_cast<const uint4*>(codes + chunk * 16);
        const unsigned scale = scales[chunk >> 1];
        const uint4 x0 = *reinterpret_cast<const uint4*>(x + chunk * 16);
        const uint4 x1 = *reinterpret_cast<const uint4*>(x + chunk * 16 + 8);
        float sum = 0.f;
        sum = fdot2(bf16_pair<false>(code.x), x0.x, sum);
        sum = fdot2(bf16_pair<true>(code.x), x0.y, sum);
        sum = fdot2(bf16_pair<false>(code.y), x0.z, sum);
        sum = fdot2(bf16_pair<true>(code.y), x0.w, sum);
        sum = fdot2(bf16_pair<false>(code.z), x1.x, sum);
        sum = fdot2(bf16_pair<true>(code.z), x1.y, sum);
        sum = fdot2(bf16_pair<false>(code.w), x1.z, sum);
        sum = fdot2(bf16_pair<true>(code.w), x1.w, sum);
        acc += sum * e8m0_scale(scale);
    }
    return lane_sum<lanes>(acc);
}

template <bool nv, int lanes, int cols>
__device__ float expert_row(const gpu_ops::Packed& w, int expert, int row, const bf16_t* x, const unsigned* table,
                            int sub) {
    constexpr int code_bytes = nv ? cols / 2 : cols, scale_bytes = nv ? cols / 16 : cols / 32;
    const std::size_t at = static_cast<std::size_t>(expert) * w.rows + row;
    if constexpr (nv)
        return nvfp4_row<lanes, cols / (lanes * 32)>(w.codes + at * code_bytes, w.scales + at * scale_bytes, x,
                                                     table, sub);
    else
        return mxfp8_row<lanes, cols / (lanes * 16)>(w.codes + at * code_bytes, w.scales + at * scale_bytes, x, sub);
}

template <bool nv>
__global__ __launch_bounds__(256) void inkling2_dec_gate_up(const bf16_t* x, gpu_ops::Packed w, const int* ids,
                                                           const float* routes, bf16_t* active,
                                                           float gate_cap, float up_cap) {
    __shared__ unsigned table[256];
    if constexpr (nv) {
        fill_table(table);
        __syncthreads();
    }
    constexpr int lanes = 8;
    const int slot = blockIdx.y, expert = ids[slot];
    const int lane = threadIdx.x & 31, sub = lane & (lanes - 1);
    const int pair = blockIdx.x * 32 + (threadIdx.x >> 5) * 4 + (lane >> 3);
    const float gate = expert_row<nv, lanes, hidden>(w, expert, 2 * pair, x, table, sub);
    const float up = expert_row<nv, lanes, hidden>(w, expert, 2 * pair + 1, x, table, sub);
    if (sub) return;
    const float outer = nv ? w.amax[expert] / *w.denominator : 1.f;
    const float g = bf(gate * outer), u = bf(up * outer);
    active[slot * intermediate + pair] = encode(soft(g, gate_cap) * sigmoid(g) * soft(u, up_cap) * routes[slot]);
}

template <bool nv>
__global__ __launch_bounds__(256) void inkling2_dec_down_experts(const bf16_t* active, gpu_ops::Packed w,
                                                                const int* ids, ExpertTail tail) {
    __shared__ unsigned table[256];
    __shared__ float part[top_k][rows_per_block];
    if constexpr (nv) {
        fill_table(table);
        __syncthreads();
    }
    constexpr int lanes = 4;
    const int slot = threadIdx.x >> 5, expert = ids[slot];
    const int lane = threadIdx.x & 31, sub = lane & (lanes - 1), group = lane >> 2;
    const float dot = expert_row<nv, lanes, intermediate>(w, expert, blockIdx.x * rows_per_block + group,
                                                           active + slot * intermediate, table, sub);
    const float outer = nv ? w.amax[expert] / *w.denominator : 1.f;
    if (!sub) part[slot][group] = bf(dot * outer);
    __syncthreads();
    if (threadIdx.x >= rows_per_block) return;
    float sum = 0.f;
    #pragma unroll
    for (int s = 0; s < top_k; ++s) sum += part[s][threadIdx.x];
    const int ch = blockIdx.x * rows_per_block + threadIdx.x;
    const float result = conv_channel(tail.conv.weight, nullptr, tail.conv.history, *tail.conv.position, ch,
                                      hidden, 0, tail.conv.kernel, bf(sum));
    tail.out[ch] = bf((tail.residual ? tail.residual[ch] : 0.f) + (tail.addend ? tail.addend[ch] : 0.f) + result);
}

unsigned blocks_for(int rows) { return (rows + rows_per_block - 1) / rows_per_block; }

}

bool supports(const Config& c) {
    return c.hidden == hidden && c.full.query == q_heads && c.swa.query == q_heads && c.full.kv == kv_heads &&
           c.swa.kv == kv_heads && c.full.dim == head_dim && c.swa.dim == head_dim && c.d_rel == d_rel &&
           c.kernel == taps && c.experts == experts && c.top_k == top_k && c.intermediate == intermediate &&
           c.extent == c.window;
}

void Tasks::add(const bf16_t* weight, const bf16_t* x, float* out, int rows, int cols, bool round, float cap) {
    item[count++] = {weight, x, out, rows, cols,
                     rows < exact_rows_min ? (rows + 1) / 2 : static_cast<int>(blocks_for(rows)), cap, round,
                     nullptr, nullptr};
}

void Tasks::add_int8_w32(const std::int8_t* codes, const fp16_t* scales, const bf16_t* x, float* out,
                         int rows, int cols, bool round, float cap) {
    const int blocks = (rows < exact_rows_min || (cols & 255) != 0)
        ? (rows + 1) / 2
        : static_cast<int>(blocks_for(rows));
    item[count++] = {nullptr, x, out, rows, cols, blocks, cap, round, codes, scales};
}

void mix(const float* stack, int rows, int stride, const float* addend, const Streams& streams,
         bool normalize, float eps, hipStream_t s) {
    inkling2_dec_mix<false><<<streams.count, threads, 0, s>>>(stack, rows, stride, addend, nullptr,
                                                                  streams, normalize, eps, hidden);
}

void mix_controlled(const float* stack, int rows, int stride, const float* addend, const float* bank,
                    const Streams& streams, bool normalize, float eps, hipStream_t s) {
    inkling2_dec_mix<true><<<streams.count, threads, 0, s>>>(stack, rows, stride, addend, bank,
                                                                 streams, normalize, eps, hidden);
}

void controller_rank(const Streams& streams, hipStream_t s) {
    inkling2_dec_down<<<streams.count * gate_rank, threads, 0, s>>>(streams);
}

void controller_blend(const Streams& streams, float eps, hipStream_t s) {
    inkling2_dec_blend<<<streams.count, blend_threads, 0, s>>>(streams, eps, hidden);
}

void project(const Tasks& tasks, hipStream_t s) {
    unsigned blocks = 0;
    for (int i = 0; i < tasks.count; ++i) blocks += tasks.item[i].blocks;
    inkling2_dec_proj<<<blocks, 256, 0, s>>>(tasks);
}

void prepare(const Prepare& p, hipStream_t s) {
    inkling2_dec_prepare<<<2 * kv_heads + q_heads + q_heads * d_rel / 128, 128, 0, s>>>(p);
}

void attend(const Attention& a, hipStream_t s) {
    if (a.k_rot_codes != nullptr) {
        inkling2_dec_attention_rotg4<<<dim3(q_heads, attention_splits), 128, 0, s>>>(a);
        inkling2_dec_attention_reduce_rotg4<<<q_heads, 128, 0, s>>>(a);
        return;
    }
    inkling2_dec_attention<<<dim3(q_heads, attention_splits), 128, 0, s>>>(a);
    inkling2_dec_attention_reduce<<<q_heads, 128, 0, s>>>(a);
}

void output_projection(const bf16_t* weight, const bf16_t* x, float* out, Conv c, hipStream_t s) {
    inkling2_dec_oproj<<<blocks_for(hidden), 256, 0, s>>>(weight, x, out, c);
}

void route(const Router& r, hipStream_t s) {
    inkling2_dec_router<<<blocks_for(experts), 256, 0, s>>>(r);
}

void expert_gate_up(const bf16_t* x, gpu_ops::Packed w, const int* ids, const float* routes, bf16_t* active,
                    float gate_cap, float up_cap, hipStream_t s) {
    const dim3 blocks(intermediate / 32, top_k);
    if (w.amax) inkling2_dec_gate_up<true><<<blocks, 256, 0, s>>>(x, w, ids, routes, active, gate_cap, up_cap);
    else inkling2_dec_gate_up<false><<<blocks, 256, 0, s>>>(x, w, ids, routes, active, gate_cap, up_cap);
}

void expert_down(const bf16_t* active, gpu_ops::Packed w, const int* ids, const ExpertTail& tail, hipStream_t s) {
    if (w.amax) inkling2_dec_down_experts<true><<<blocks_for(hidden), 256, 0, s>>>(active, w, ids, tail);
    else inkling2_dec_down_experts<false><<<blocks_for(hidden), 256, 0, s>>>(active, w, ids, tail);
}

}
