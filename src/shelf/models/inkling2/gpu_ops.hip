#include <shelf/models/inkling2/gpu_ops.h>
#include <shelf/models/inkling2/rotg4_128.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/grouped.h>

namespace shelf::inkling2::gpu_ops {
namespace {

constexpr int threads = 128;

__device__ float value(bf16_t x) {
    return __uint_as_float(static_cast<unsigned>(x.data) << 16);
}

__device__ bf16_t encode(float x) {
    const unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return {0x7fc0u};
    return {static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16)};
}

__device__ float bf(float x) { return value(encode(x)); }
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float soft(float x, float cap) { return cap * tanhf(x / cap); }

__device__ float sum(float x, float* scratch) {
    const int lane = threadIdx.x;
    scratch[lane] = x;
    __syncthreads();
    if (lane < 32) {
        x = (x + scratch[lane + 64]) + (scratch[lane + 32] + scratch[lane + 96]);
        for (int step = 16; step; step /= 2) x += __shfl_down(x, step, 32);
        if (!lane) scratch[0] = x;
    }
    __syncthreads();
    const float result = scratch[0];
    __syncthreads();
    return result;
}

__device__ void norm_row(const float* x, const bf16_t* norm, bf16_t* out, int d,
                         float eps, float* scratch) {
    float squares = 0;
    for (int i = threadIdx.x; i < d; i += threads) squares += x[i] * x[i];
    const float inv = rsqrtf(sum(squares, scratch) / d + eps);
    for (int i = threadIdx.x; i < d; i += threads)
        out[i] = encode(x[i] * inv * value(norm[i]));
}

__global__ void inkling2_rms(const float* x, const bf16_t* norm, bf16_t* out, int d, float eps) {
    __shared__ float scratch[threads];
    const auto offset = static_cast<std::size_t>(blockIdx.x) * d;
    norm_row(x + offset, norm, out + offset, d, eps, scratch);
}

__global__ void inkling2_mix(const float* stack, int n, const float* addend, const float* query,
                            float* mixed, const bf16_t* norm, bf16_t* out, int d, bool normalize, float eps,
                            int stride) {
    __shared__ float scratch[threads], scores[stack_rows], inv[stack_rows];
    const auto offset = static_cast<std::size_t>(blockIdx.x) * d;
    stack += offset;
    mixed += offset;
    if (addend) addend += offset;
    if (out) out += offset;
    for (int j = 0; j < n; ++j) {
        const float* row = stack + static_cast<std::size_t>(j) * stride;
        float dot = 0, sq = 0;
        for (int i = threadIdx.x; i < d; i += threads) {
            const float x = row[i] + (addend && j == n - 1 ? addend[i] : 0.f);
            dot += x * query[i];
            sq += x * x;
        }
        const float scale = rsqrtf(sum(sq, scratch) / d + 1e-6f);
        const float score = sum(dot, scratch) * rsqrtf(static_cast<float>(d)) * scale;
        if (threadIdx.x == 0) {
            scores[j] = score;
            inv[j] = scale;
        }
    }
    if (threadIdx.x == 0) {
        float max = scores[0], total = 0;
        for (int j = 1; j < n; ++j) max = fmaxf(max, scores[j]);
        for (int j = 0; j < n; ++j) total += (scores[j] = expf(scores[j] - max));
        for (int j = 0; j < n; ++j) scores[j] = scores[j] / total * (normalize ? inv[j] : 1.f);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += threads) {
        float result = 0;
        for (int j = 0; j < n; ++j) {
            const float x = stack[static_cast<std::size_t>(j) * stride + i]
                          + (addend && j == n - 1 ? addend[i] : 0.f);
            result += scores[j] * x;
        }
        mixed[i] = result;
    }
    if (norm) {
        __syncthreads();
        norm_row(mixed, norm, out, d, eps, scratch);
    }
}

__global__ void inkling2_pair(const float* dest, const float* message, bf16_t* pair, int d) {
    __shared__ float scratch[threads];
    const auto* x = (blockIdx.x == 0 ? dest : message) + static_cast<std::size_t>(blockIdx.y) * d;
    float squares = 0;
    for (int i = threadIdx.x; i < d; i += threads) squares += x[i] * x[i];
    const float inv = rsqrtf(sum(squares, scratch) / d + 1e-6f);
    pair += (2 * blockIdx.y + blockIdx.x) * d;
    for (int i = threadIdx.x; i < d; i += threads) pair[i] = encode(x[i] * inv);
}

__global__ void inkling2_blend(float* dest, const float* message, Controller w,
                              const float* rank, bf16_t* out, int d, float eps) {
    __shared__ float scratch[threads];
    const auto offset = static_cast<std::size_t>(blockIdx.x) * d;
    dest += offset;
    message += offset;
    out += offset;
    rank += blockIdx.x * Config::gate_rank;
    const bool gain_i8 = w.gain_codes != nullptr;
    const bool forget_i8 = w.forget_codes != nullptr;
    for (int i = threadIdx.x; i < d; i += threads) {
        constexpr int r = Config::gate_rank;
        const std::size_t row = static_cast<std::size_t>(i) * r;
        const std::size_t srow = static_cast<std::size_t>(i) * (r >> 5);
        float gain = 0, forget = 0;
        for (int j = 0; j < r; ++j) {
            const float gv = gain_i8
                ? static_cast<float>(w.gain_codes[row + j]) *
                      static_cast<float>(w.gain_scales[srow + (j >> 5)].value)
                : value(w.gain[row + j]);
            const float fv = forget_i8
                ? static_cast<float>(w.forget_codes[row + j]) *
                      static_cast<float>(w.forget_scales[srow + (j >> 5)].value)
                : value(w.forget[row + j]);
            gain += rank[j] * gv;
            forget += rank[j] * fv;
        }
        dest[i] = (1.f - tanhf(forget)) * dest[i] + tanhf(gain) * message[i];
    }
    __syncthreads();
    norm_row(dest, w.norm, out, d, eps, scratch);
}

__global__ void inkling2_linear(const bf16_t* x, const bf16_t* w, float* out, int cols,
                               int rows, bool round, float cap) {
    __shared__ float scratch[threads];
    const auto* row = w + static_cast<std::size_t>(blockIdx.x) * cols;
    x += static_cast<std::size_t>(blockIdx.y) * cols;
    float dot = 0;
    for (int i = threadIdx.x; i < cols; i += threads) dot += value(x[i]) * value(row[i]);
    dot = sum(dot, scratch);
    if (threadIdx.x == 0) out[blockIdx.y * rows + blockIdx.x] = cap ? soft(dot, cap) : (round ? bf(dot) : dot);
}

__global__ void inkling2_linear_int8_w32(const bf16_t* x, const std::int8_t* codes,
                                        const fp16_t* scales, float* out, int cols,
                                        int rows, bool round, float cap) {
    __shared__ float scratch[threads];
    const std::size_t r = static_cast<std::size_t>(blockIdx.x);
    const auto* code_row = codes + r * cols;
    const auto* scale_row = scales + r * (cols >> 5);
    x += static_cast<std::size_t>(blockIdx.y) * cols;
    float dot = 0;
    for (int i = threadIdx.x; i < cols; i += threads) {
        const float w = static_cast<float>(code_row[i]) *
                        static_cast<float>(scale_row[i >> 5].value);
        dot += value(x[i]) * w;
    }
    dot = sum(dot, scratch);
    if (threadIdx.x == 0) out[blockIdx.y * rows + blockIdx.x] = cap ? soft(dot, cap) : (round ? bf(dot) : dot);
}

__global__ void inkling2_projection_epilogue(float* out, int count, float cap) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count) out[i] = cap ? soft(out[i], cap) : bf(out[i]);
}

__global__ void inkling2_embed(const bf16_t* table, const std::uint32_t* tokens, const bf16_t* norm,
                             float* out, int d, float eps) {
    __shared__ float scratch[threads];
    table += static_cast<std::size_t>(tokens[blockIdx.x]) * d;
    out += static_cast<std::size_t>(blockIdx.x) * d;
    float squares = 0;
    for (int i = threadIdx.x; i < d; i += threads) {
        const float x = value(table[i]);
        squares += x * x;
    }
    const float inv = rsqrtf(sum(squares, scratch) / d + eps);
    for (int i = threadIdx.x; i < d; i += threads) out[i] = bf(value(table[i]) * inv * value(norm[i]));
}

__global__ void inkling2_embed_int8_w32(const std::int8_t* codes, const fp16_t* scales,
                                        const std::uint32_t* tokens, const bf16_t* norm,
                                        float* out, int d, float eps) {
    __shared__ float scratch[threads];
    const std::size_t tok = static_cast<std::size_t>(tokens[blockIdx.x]);
    codes += tok * d;
    scales += tok * (d >> 5);
    out += static_cast<std::size_t>(blockIdx.x) * d;
    float squares = 0;
    for (int i = threadIdx.x; i < d; i += threads) {
        const float x = static_cast<float>(codes[i]) * static_cast<float>(scales[i >> 5].value);
        squares += x * x;
    }
    const float inv = rsqrtf(sum(squares, scratch) / d + eps);
    for (int i = threadIdx.x; i < d; i += threads) {
        const float x = static_cast<float>(codes[i]) * static_cast<float>(scales[i >> 5].value);
        out[i] = bf(x * inv * value(norm[i]));
    }
}

__global__ void inkling2_conv(const float* x, Conv w, int pos, const float* addend,
                             const float* residual, float* out) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= w.width) return;
    const bool dyn = w.dynamic != nullptr;
    float acc = 0;
    for (int k = 0; k < w.taps; ++k) {
        const int lag = dyn ? k : w.taps - 1 - k;
        if (lag > pos) continue;
        const float tap = dyn ? value(w.weight[k * w.width + i]) + w.dynamic[i / w.head_dim * w.taps + k]
                              : value(w.weight[i * w.taps + k]);
        const float sample = lag ? value(w.history[(pos - lag) % history_ring * w.width + i]) : x[i];
        acc += sample * tap;
    }
    w.history[pos % history_ring * w.width + i] = encode(x[i]);
    const float result = bf((acc + x[i]) * rsqrtf(static_cast<float>(w.taps * (dyn ? 2 : 1) + 1)));
    out[i] = bf((residual ? residual[i] : 0.f) + (addend ? addend[i] : 0.f) + result);
}

__global__ void inkling2_conv_batch(const float* x, Conv w, int pos, const float* addend,
                                   const float* residual, float* out, int batch) {
    constexpr int channels = 32, rows = 32;
    __shared__ bf16_t history[32][channels];
    const int lane = threadIdx.x % channels;
    const int i = blockIdx.x * channels + lane;
    if (!blockIdx.y) {
        for (int tap = threadIdx.x / channels; tap < w.taps; tap += threads / channels) {
            if (i < w.width && tap < pos)
                history[tap][lane] = w.history[((pos - 1 - tap) % history_ring) * w.width + i];
        }
        __syncthreads();
    }
    if (i >= w.width) return;
    const bool dyn = w.dynamic != nullptr;
    const float scale = rsqrtf(static_cast<float>(w.taps * (dyn ? 2 : 1) + 1));
    const int first = blockIdx.y * rows, end = min(first + rows, batch);
    for (int t = first + threadIdx.x / channels; t < end; t += threads / channels) {
        const int at = pos + t, idx = t * w.width + i;
        float acc = 0;
        for (int k = 0; k < w.taps; ++k) {
            const int lag = dyn ? k : w.taps - 1 - k;
            if (lag > at) continue;
            const float tap = dyn ? value(w.weight[k * w.width + i])
                                  + w.dynamic[(t * (w.width / w.head_dim) + i / w.head_dim) * w.taps + k]
                                  : value(w.weight[i * w.taps + k]);
            const float sample = lag == 0 ? x[idx] : lag <= t ? bf(x[(t - lag) * w.width + i])
                                                             : value(history[lag - t - 1][lane]);
            acc += sample * tap;
        }
        const float result = bf((acc + x[idx]) * scale);
        out[idx] = bf((residual ? residual[idx] : 0.f) + (addend ? addend[idx] : 0.f) + result);
    }
    if (!blockIdx.y) {
        for (int t = max(0, batch - history_ring) + threadIdx.x / channels; t < batch; t += threads / channels)
            w.history[((pos + t) % history_ring) * w.width + i] = encode(x[t * w.width + i]);
    }
}

__global__ void inkling2_clip(float* x, const bf16_t* scale, int d, float threshold,
                             int pos, float alpha, float floor) {
    __shared__ float scratch[threads];
    x += (blockIdx.y * gridDim.x + blockIdx.x) * d;
    scale += blockIdx.x * d;
    const float tau = alpha ? 1.f + alpha * logf(fmaxf(1.f, (pos + blockIdx.y + 1.f) / floor)) : 1.f;
    float squares = 0;
    for (int i = threadIdx.x; i < d; i += threads) {
        const float y = x[i] * value(scale[i]);
        squares += y * y;
    }
    const float gain = fminf(1.f, threshold / (sqrtf(sum(squares, scratch)) + 1e-6f));
    for (int i = threadIdx.x; i < d; i += threads)
        x[i] = bf(bf(x[i] * value(scale[i]) * gain) * tau);
}

__global__ void inkling2_cache(const float* x, bf16_t* dst, int dim, std::size_t offset, float threshold, float eps) {
    __shared__ float scratch[threads];
    const auto index = (blockIdx.y * gridDim.x + blockIdx.x) * dim;
    x += index;
    dst += index + offset;
    float squares = 0;
    for (int i = threadIdx.x; i < dim; i += threads) squares += x[i] * x[i];
    const float total = sum(squares, scratch);
    const float gain = threshold ? fminf(1.f, threshold / (sqrtf(total) + 1e-6f))
                                 : rsqrtf(total / dim + eps);
    for (int i = threadIdx.x; i < dim; i += threads) dst[i] = encode(x[i] * gain);
}

__global__ void inkling2_commit_cache(const bf16_t* keys, const bf16_t* values, bf16_t* key_ring,
                                    bf16_t* value_ring, int width, int pos, int capacity, int first) {
    const int i = blockIdx.x * threads + threadIdx.x, t = first + blockIdx.y;
    if (i >= width) return;
    const auto dst = static_cast<std::size_t>((pos + t) % capacity) * width + i;
    key_ring[dst] = keys[t * width + i];
    value_ring[dst] = values[t * width + i];
}

__global__ __launch_bounds__(64) void inkling2_commit_cache_rotg4(
    const bf16_t* keys, const bf16_t* values,
    std::uint16_t* k_codes, std::uint16_t* k_scales,
    std::uint16_t* v_codes, std::uint16_t* v_scales,
    int kv_heads, int pos, int capacity, int first) {
    const int kv = blockIdx.x;
    const int t = first + blockIdx.y;
    const uint32_t wave = static_cast<uint32_t>(threadIdx.x >> 5);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
    const std::size_t src_off = (static_cast<std::size_t>(t) * kv_heads + kv) * 128u + lane * 4u;
    const std::size_t slot = static_cast<std::size_t>(kv) * capacity + static_cast<std::size_t>((pos + t) % capacity);
    const bf16_t* src = (wave == 0u ? keys : values) + src_off;
    float x[4] = {value(src[0]), value(src[1]), value(src[2]), value(src[3])};
    rotg4_128::encode_warp(
        x, lane, wave == 0u ? rotg4_128::kSaltKQ : rotg4_128::kSaltVO,
        (wave == 0u ? k_codes : v_codes) + slot * rotg4_128::kCodeU16PerHead,
        (wave == 0u ? k_scales : v_scales) + slot * rotg4_128::kScaleU16PerHead);
}

__host__ __device__ int split_count(int length) {
    return (length + 63) / 64 < attention_splits ? (length + 63) / 64 : attention_splits;
}

__device__ const bf16_t* kv_at(const Attention& a, const bf16_t* history, const bf16_t* chunk,
                               int position, int kv) {
    const bool pending = chunk && position >= a.position;
    const auto row = static_cast<std::size_t>(pending ? position - a.position : position % a.capacity);
    return (pending ? chunk : history) + (row * a.kv_heads + kv) * a.dim;
}

template <bool direct>
__global__ void inkling2_attention(Attention a, float* partial, bf16_t* out) {
    constexpr int tile = 16;
    __shared__ float weights[tile], previous;
    const int head = blockIdx.x, row = blockIdx.y, split = blockIdx.z;
    const int i = threadIdx.x, lane = i % 32, wave = i / 32;
    const int pos = a.position + row;
    const int length = a.window ? min(pos + 1, a.window) : pos + 1;
    const int splits = direct ? 1 : split_count(length);
    if (split >= splits) return;
    const int begin = pos + 1 - length + length * split / splits;
    const int end = pos + 1 - length + length * (split + 1) / splits;
    const int kv = head / (a.q_heads / a.kv_heads);
    const int query = row * a.q_heads + head;
    const auto* q = a.q + query * a.dim;
    const auto* r = a.r + query * a.d_rel;
    float q0 = lane < a.dim ? q[lane] : 0.f;
    float q1 = lane + 32 < a.dim ? q[lane + 32] : 0.f;
    float q2 = lane + 64 < a.dim ? q[lane + 64] : 0.f;
    float q3 = lane + 96 < a.dim ? q[lane + 96] : 0.f;
    float result = 0, maximum = split == 0 ? a.sink[query] : -INFINITY;
    float denom = split == 0 ? 1.f : 0.f;
    const float scale = rsqrtf(static_cast<float>(a.dim));
    for (int base = begin; base < end; base += tile) {
        const int count = min(tile, end - base);
        for (int j = wave; j < count; j += threads / 32) {
            const int t = base + j, lag = pos - t;
            const auto* k = kv_at(a, a.keys, a.chunk_keys, t, kv);
            const float p0 = lane < a.dim ? q0 * value(k[lane]) : 0.f;
            const float p1 = lane + 32 < a.dim ? q1 * value(k[lane + 32]) : 0.f;
            const float p2 = lane + 64 < a.dim ? q2 * value(k[lane + 64]) : 0.f;
            const float p3 = lane + 96 < a.dim ? q3 * value(k[lane + 96]) : 0.f;
            float dot = (p0 + p2) + (p1 + p3);
            for (int step = 16; step; step /= 2) dot += __shfl_down(dot, step, 32);
            if (!lane) {
                float rel = 0;
                if (lag < a.extent)
                    for (int d = 0; d < a.d_rel; ++d)
                        rel += r[d] * value(a.relative[d * a.extent + lag]);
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
        if (i < a.dim) {
            result *= previous;
            for (int j = 0; j < count; ++j) {
                const auto* v = kv_at(a, a.values, a.chunk_values, base + j, kv);
                result += weights[j] * value(v[i]);
            }
        }
        __syncthreads();
    }
    if constexpr (direct) {
        if (!i) previous = 1.f / denom;
        __syncthreads();
        if (i < a.dim) {
            const int offset = query * a.dim + i;
            out[offset] = encode(result * previous * sigmoid(a.gate[offset]));
        }
    } else {
        partial += (query * attention_splits + split) * (a.dim + 2);
        if (i < a.dim) partial[i] = result;
        if (!i) {
            partial[a.dim] = maximum;
            partial[a.dim + 1] = denom;
        }
    }
}

template <bool direct>
__global__ void inkling2_attention_rotg4(Attention a, float* partial, bf16_t* out) {
    constexpr int tile = 16;
    __shared__ float weights[tile], previous, g4_lut[16], v_buf[4][128];
    const int head = blockIdx.x, row = blockIdx.y, split = blockIdx.z;
    const int i = threadIdx.x, lane = i & 31, wave = i >> 5;
    rotg4_128::fill_g4_lut(g4_lut, static_cast<uint32_t>(i));
    __syncthreads();
    const int pos = a.position + row;
    const int length = a.window ? min(pos + 1, a.window) : pos + 1;
    const int splits = direct ? 1 : split_count(length);
    if (split >= splits) return;
    const int begin = pos + 1 - length + length * split / splits;
    const int end = pos + 1 - length + length * (split + 1) / splits;
    const int kv = head / (a.q_heads / a.kv_heads);
    const int query = row * a.q_heads + head;
    const auto* q = a.q + query * 128;
    const auto* r = a.r + query * a.d_rel;
    float q_raw[4] = {q[lane * 4 + 0], q[lane * 4 + 1], q[lane * 4 + 2], q[lane * 4 + 3]};
    float q_rot[4] = {q_raw[0], q_raw[1], q_raw[2], q_raw[3]};
    rotg4_128::rotate_forward_warp(q_rot, static_cast<uint32_t>(lane), rotg4_128::kSaltKQ);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float maximum = split == 0 ? a.sink[query] : -INFINITY;
    float denom = split == 0 ? 1.f : 0.f;
    const float scale = rsqrtf(128.f);
    const uint32_t g = static_cast<uint32_t>(lane >> 3);
    for (int base = begin; base < end; base += tile) {
        const int count = min(tile, end - base);
        for (int j = wave; j < count; j += threads / 32) {
            const int t = base + j, lag = pos - t;
            const bool pending = a.chunk_keys != nullptr && t >= a.position;
            float dot = 0.f;
            if (pending) {
                const bf16_t* k = a.chunk_keys + (static_cast<std::size_t>(t - a.position) * a.kv_heads + kv) * 128 + lane * 4;
                dot = (q_raw[0] * value(k[0]) + q_raw[2] * value(k[2])) +
                      (q_raw[1] * value(k[1]) + q_raw[3] * value(k[3]));
            } else {
                const std::size_t slot = static_cast<std::size_t>(kv) * a.capacity + static_cast<std::size_t>(t % a.capacity);
                const uint16_t pk = a.k_rot_codes[slot * rotg4_128::kCodeU16PerHead + lane];
                const uint2 hdr = *reinterpret_cast<const uint2*>(a.k_rot_scales + slot * rotg4_128::kScaleU16PerHead);
                float kd[4];
                rotg4_128::decode4_with_lut(pk, hdr, g, g4_lut, kd);
                dot = (q_rot[0] * kd[0] + q_rot[2] * kd[2]) + (q_rot[1] * kd[1] + q_rot[3] * kd[3]);
            }
            for (int step = 16; step; step >>= 1) dot += __shfl_down(dot, step, 32);
            if (!lane) {
                float rel = 0.f;
                if (lag < a.extent)
                    for (int d = 0; d < a.d_rel; ++d)
                        rel += r[d] * value(a.relative[d * a.extent + lag]);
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
        for (int j = wave; j < count; j += threads / 32) {
            const int t = base + j;
            const bool pending = a.chunk_values != nullptr && t >= a.position;
            float vd[4];
            if (pending) {
                const bf16_t* v = a.chunk_values + (static_cast<std::size_t>(t - a.position) * a.kv_heads + kv) * 128 + lane * 4;
                vd[0] = value(v[0]); vd[1] = value(v[1]); vd[2] = value(v[2]); vd[3] = value(v[3]);
            } else {
                const std::size_t slot = static_cast<std::size_t>(kv) * a.capacity + static_cast<std::size_t>(t % a.capacity);
                const uint16_t pk = a.v_rot_codes[slot * rotg4_128::kCodeU16PerHead + lane];
                const uint2 hdr = *reinterpret_cast<const uint2*>(a.v_rot_scales + slot * rotg4_128::kScaleU16PerHead);
                rotg4_128::decode4_with_lut(pk, hdr, g, g4_lut, vd);
                rotg4_128::rotate_inverse_warp(vd, static_cast<uint32_t>(lane), rotg4_128::kSaltVO);
            }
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
    const float result = v_buf[0][i] + v_buf[1][i] + v_buf[2][i] + v_buf[3][i];
    if constexpr (direct) {
        if (!i) previous = 1.f / denom;
        __syncthreads();
        const int offset = query * 128 + i;
        out[offset] = encode(result * previous * sigmoid(a.gate[offset]));
    } else {
        partial += (query * attention_splits + split) * (128 + 2);
        partial[i] = result;
        if (!i) {
            partial[128] = maximum;
            partial[129] = denom;
        }
    }
}

__global__ void inkling2_attention_reduce(Attention a, const float* partial, bf16_t* out) {
    __shared__ float weights[attention_splits];
    const int i = threadIdx.x, head = blockIdx.x, row = blockIdx.y;
    const int pos = a.position + row;
    const int splits = split_count(a.window ? min(pos + 1, a.window) : pos + 1);
    const int query = row * a.q_heads + head, stride = a.dim + 2;
    partial += query * attention_splits * stride;
    if (i < splits) {
        float max_score = partial[a.dim];
        for (int s = 1; s < splits; ++s) max_score = fmaxf(max_score, partial[s * stride + a.dim]);
        weights[i] = expf(partial[i * stride + a.dim] - max_score);
    }
    __syncthreads();
    if (i < a.dim) {
        float result = 0, denom = 0;
        for (int s = 0; s < splits; ++s) {
            result += weights[s] * partial[s * stride + i];
            denom += weights[s] * partial[s * stride + a.dim + 1];
        }
        const int offset = query * a.dim + i;
        out[offset] = encode(result * (1.f / denom) * sigmoid(a.gate[offset]));
    }
}

__global__ void inkling2_route(const float* logits, const float* bias, int* ids, float* weights,
                               int experts, int top_k, float scale) {
    __shared__ float keys[1024], best_key[threads / 32];
    __shared__ int best_id[threads / 32], selected;
    logits += blockIdx.x * experts;
    ids += blockIdx.x * top_k;
    weights += blockIdx.x * top_k;
    const int thread = threadIdx.x, lane = thread % 32, wave = thread / 32;
    for (int e = thread; e < experts; e += threads) {
        const float key = sigmoid(logits[e]) + bias[e];
        keys[e] = isnan(key) ? -INFINITY : key;
    }
    __syncthreads();
    for (int s = 0; s < top_k; ++s) {
        int id = experts;
        float best = -INFINITY;
        for (int e = thread; e < experts; e += threads) {
            const float key = keys[e];
            if (key > best || (key == best && e < id)) {
                best = key;
                id = e;
            }
        }
        for (int step = 16; step; step /= 2) {
            const auto key = __shfl_down(best, step, 32);
            const auto other = __shfl_down(id, step, 32);
            if (key > best || (key == best && other < id)) {
                best = key;
                id = other;
            }
        }
        if (!lane) {
            best_key[wave] = best;
            best_id[wave] = id;
        }
        __syncthreads();
        if (!thread) {
            for (int w = 1; w < threads / 32; ++w)
                if (best_key[w] > best || (best_key[w] == best && best_id[w] < id)) {
                    best = best_key[w];
                    id = best_id[w];
                }
            selected = id;
            ids[s] = id;
            const float logit = logits[id];
            weights[s] = fminf(logit, 0.f) - log1pf(expf(-fabsf(logit)));
        }
        __syncthreads();
        if (thread == selected % threads) keys[selected] = NAN;
        __syncthreads();
    }
    if (thread) return;
    float maximum = weights[0], total = 0;
    for (int s = 1; s < top_k; ++s) maximum = fmaxf(maximum, weights[s]);
    for (int s = 0; s < top_k; ++s) total += (weights[s] = expf(weights[s] - maximum));
    for (int s = 0; s < top_k; ++s) weights[s] *= scale / total;
}

__device__ float e4m3(std::uint8_t code) {
    const int exponent = (code >> 3) & 15, mantissa = code & 7;
    const float magnitude = exponent == 0 ? ldexpf(static_cast<float>(mantissa), -9)
        : (exponent == 15 && mantissa == 7) ? __uint_as_float(0x7fc00000u)
        : ldexpf(static_cast<float>(8 + mantissa), exponent - 10);
    return code & 128 ? -magnitude : magnitude;
}

__device__ float e2m1(unsigned code) {
    const unsigned exp = (code >> 1) & 3, frac = code & 1;
    const float mag = exp ? ldexpf(static_cast<float>(2 + frac), static_cast<int>(exp) - 2)
                          : 0.5f * frac;
    return code & 8 ? -mag : mag;
}

__device__ bf16_t unpack(Packed w, std::size_t row, int col, float outer) {
    const bool nv = w.amax != nullptr;
    if (nv) {
        const auto code = w.codes[row * (w.cols / 2) + col / 2] >> (4 * (col % 2));
        const auto scale = w.scales[row * (w.cols / 16) + col / 16];
        return encode(e2m1(code) * e4m3(scale) * outer);
    }
    const auto scale = w.scales[row * (w.cols / 32) + col / 32];
    const float factor = scale == 255 ? __uint_as_float(0x7fc00000u) : ldexpf(1.f, scale - 127);
    return encode(e4m3(w.codes[row * w.cols + col]) * factor);
}

__global__ void inkling2_unpack(Packed w, int expert, int row, bf16_t* out) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < w.cols)
        out[i] = unpack(w, static_cast<std::size_t>(expert) * w.rows + row, i,
                        w.amax ? w.amax[expert] / *w.denominator : 1.f);
}

__global__ void inkling2_packed_linear(const bf16_t* x, Packed w, const int* ids, float* out,
                                      bool broadcast) {
    __shared__ float scratch[threads];
    const int slot = blockIdx.z * gridDim.y + blockIdx.y, expert = ids[slot];
    const auto row = static_cast<std::size_t>(expert) * w.rows + blockIdx.x;
    const float outer = w.amax ? w.amax[expert] / *w.denominator : 1.f;
    x += static_cast<std::size_t>(broadcast ? blockIdx.z : slot) * w.cols;
    float dot = 0;
    for (int i = threadIdx.x; i < w.cols; i += threads) dot += value(x[i]) * value(unpack(w, row, i, outer));
    dot = sum(dot, scratch);
    if (threadIdx.x == 0) out[slot * w.rows + blockIdx.x] = bf(dot);
}

__device__ float fast_e4m3(unsigned code) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_cvt_f32_fp8(code, 0);
#else
    return e4m3(static_cast<std::uint8_t>(code));
#endif
}

__device__ float fast_e2m1(unsigned code) {
    const auto magnitude = (0xc8643210u >> (4 * (code & 7u))) & 15u;
    return copysignf(0.5f * magnitude, (code & 8u) ? -1.f : 1.f);
}

__device__ float fast_e8m0(unsigned scale) {
    const unsigned bits = scale == 0 ? 0x00400000u : scale == 255 ? 0x7fc00000u : scale << 23;
    return __uint_as_float(bits);
}

template <bool nv>
__device__ float decode_weight(const std::uint8_t* codes, const std::uint8_t* scales, int i, float outer) {
    if constexpr (nv)
        return (fast_e2m1(codes[i / 2] >> (4 * (i & 1))) * fast_e4m3(scales[i / 16])) * outer;
    else
        return fast_e4m3(codes[i]) * fast_e8m0(scales[i / 32]);
}

template <bool nv>
__global__ void inkling2_packed_linear_fast(const bf16_t* x, Packed w, const int* ids,
                                           float* out, bool broadcast) {
    const int slot = blockIdx.z * gridDim.y + blockIdx.y, expert = ids[slot];
    const int lane = threadIdx.x % 32;
    const int feature = blockIdx.x * (threads / 32) + threadIdx.x / 32;
    if (feature >= w.rows) return;
    const auto row = static_cast<std::size_t>(expert) * w.rows + feature;
    constexpr int group = nv ? 16 : 32, packing = nv ? 2 : 1;
    const auto* codes = w.codes + row * (w.cols / packing);
    const auto* scales = w.scales + row * (w.cols / group);
    const float outer = nv ? w.amax[expert] / *w.denominator : 1.f;
    x += static_cast<std::size_t>(broadcast ? blockIdx.z : slot) * w.cols;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int i = lane; i < w.cols; i += threads) {
        d0 += value(x[i]) * bf(decode_weight<nv>(codes, scales, i, outer));
        if (i + 32 < w.cols) d1 += value(x[i + 32]) * bf(decode_weight<nv>(codes, scales, i + 32, outer));
        if (i + 64 < w.cols) d2 += value(x[i + 64]) * bf(decode_weight<nv>(codes, scales, i + 64, outer));
        if (i + 96 < w.cols) d3 += value(x[i + 96]) * bf(decode_weight<nv>(codes, scales, i + 96, outer));
    }
    float dot = (d0 + d2) + (d1 + d3);
    for (int step = 16; step; step /= 2) dot += __shfl_down(dot, step, 32);
    if (!lane) out[slot * w.rows + feature] = bf(dot);
}

__global__ void inkling2_group_experts(const int* ids, int* routes, int* counts, int batch, int top_k) {
    constexpr int waves = threads / 32;
    extern __shared__ int selected[];
    __shared__ int sizes[waves];
    const int expert = blockIdx.x;
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int rows = (batch + waves - 1) / waves;
    const int first = wave * rows * top_k, end = min(first + rows * top_k, batch * top_k);
    auto* local = selected + wave * rows;
    int n = 0;
    for (int base = first; base < end; base += 32) {
        const int slot = base + lane;
        const bool hit = slot < end && ids[slot] == expert;
        const auto mask = static_cast<unsigned>(__ballot(hit));
        if (hit) local[n + __popc(mask & ((1u << lane) - 1))] = slot;
        n += __popc(mask);
    }
    if (!lane) sizes[wave] = n;
    __syncthreads();
    int offset = 0;
    for (int j = 0; j < wave; ++j) offset += sizes[j];
    for (int i = lane; i < n; i += 32) routes[expert * batch + offset + i] = local[i];
    if (!threadIdx.x) counts[expert] = sizes[0] + sizes[1] + sizes[2] + sizes[3];
}

__global__ void inkling2_group_expert_tiles(const int* counts, int* tiles, int experts, int batch, int tile_rows) {
    int n = 0;
    for (int expert = 0; expert < experts; ++expert)
        for (int start = 0; start < counts[expert]; start += tile_rows)
            tiles[++n] = expert * batch + start;
    tiles[0] = n;
}

using Frag = short __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));

[[maybe_unused]] __device__ Frag fragment([[maybe_unused]] const bf16_t* x, [[maybe_unused]] int k) {
    const auto lo = *reinterpret_cast<const uint2*>(x + k), hi = *reinterpret_cast<const uint2*>(x + k + 8);
    const uint4 v{lo.x, lo.y, hi.x, hi.y};
    return __builtin_bit_cast(Frag, v);
}

[[maybe_unused]] __device__ uint4 decode_int8_w32_8(const std::int8_t* codes, const fp16_t* scales,
                                       std::size_t row, int col, int k) {
    const auto raw = *reinterpret_cast<const uint2*>(codes + row * k + col);
    const float s = static_cast<float>(scales[row * (k >> 5) + (col >> 5)].value);
    auto pack2 = [&](unsigned word, unsigned shift) -> unsigned {
        const std::int8_t b0 = static_cast<std::int8_t>((word >> shift) & 0xFFu);
        const std::int8_t b1 = static_cast<std::int8_t>((word >> (shift + 8u)) & 0xFFu);
        const unsigned h0 = encode(static_cast<float>(b0) * s).data;
        const unsigned h1 = encode(static_cast<float>(b1) * s).data;
        return h0 | (h1 << 16);
    };
    return uint4{pack2(raw.x, 0u), pack2(raw.x, 16u), pack2(raw.y, 0u), pack2(raw.y, 16u)};
}

template <bool wide, bool int8_w32 = false>
__global__ void inkling2_prefill_projection([[maybe_unused]] const bf16_t* x, [[maybe_unused]] const bf16_t* w,
                                           [[maybe_unused]] const std::int8_t* w_codes, [[maybe_unused]] const fp16_t* w_scales,
                                           [[maybe_unused]] float* out, [[maybe_unused]] int n, [[maybe_unused]] int k,
                                           [[maybe_unused]] int batch, [[maybe_unused]] bool round) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int panel = 32, pitch = panel + 8, width = wide ? 64 : 16, height = wide ? 64 : 16;
    constexpr int nthreads = wide ? 128 : 32, wavecols = wide ? 2 : 1, subtiles = wide ? 2 : 1;
    __shared__ __align__(16) bf16_t xs[height][pitch], ws[width][pitch];
    const int t = threadIdx.x, wave = t / 32, lane = t & 15, half = (t >> 4) & 1;
    const int xrow = blockIdx.y * height, wrow = blockIdx.x * width;
    const int q = (wave / wavecols) * 16 * subtiles, f = (wave % wavecols) * 16 * subtiles;
    Acc acc[subtiles][subtiles]{};
    for (int base = 0; base < k; base += panel) {
        #pragma unroll
        for (int j = 0; j < height * panel / 8; j += nthreads) {
            const int i = j + t, r = i / (panel / 8), c = (i % (panel / 8)) * 8;
            uint4 v{};
            if (xrow + r < batch)
                v = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(xrow + r) * k + base + c);
            *reinterpret_cast<uint4*>(&xs[r][c]) = v;
        }
        #pragma unroll
        for (int j = 0; j < width * panel / 8; j += nthreads) {
            const int i = j + t, r = i / (panel / 8), c = (i % (panel / 8)) * 8;
            uint4 v{};
            if (wrow + r < n) {
                if constexpr (int8_w32)
                    v = decode_int8_w32_8(w_codes, w_scales, static_cast<std::size_t>(wrow + r), base + c, k);
                else
                    v = *reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(wrow + r) * k + base + c);
            }
            *reinterpret_cast<uint4*>(&ws[r][c]) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < panel; p += 16) {
            const int kk = p + half * 4;
            #pragma unroll
            for (int a = 0; a < subtiles; ++a) {
                const auto weight = fragment(ws[f + a * 16 + lane], kk);
                #pragma unroll
                for (int b = 0; b < subtiles; ++b) {
                    acc[b][a] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        weight, fragment(xs[q + b * 16 + lane], kk), acc[b][a]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int b = 0; b < subtiles; ++b) {
        const int r = xrow + q + b * 16 + lane;
        if (r >= batch) continue;
        #pragma unroll
        for (int a = 0; a < subtiles; ++a) {
            const int c = wrow + f + a * 16 + half * 8;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (c + e < n) out[static_cast<std::size_t>(r) * n + c + e] = round ? bf(acc[b][a][e]) : acc[b][a][e];
            }
        }
    }
#endif
}

__global__ void inkling2_prefill_controller([[maybe_unused]] float* dest, [[maybe_unused]] const float* message, [[maybe_unused]] Controller w,
                                           [[maybe_unused]] const float* rank, [[maybe_unused]] int d, [[maybe_unused]] int batch) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int tokens = 32, width = 64, k = Config::gate_rank, pitch = k + 8;
    static_assert(k == 64);
    __shared__ __align__(16) bf16_t gain[width][pitch], forget[width][pitch], ranks[tokens][pitch];
    const int t = threadIdx.x, wave = t / 32, lane = t & 15, half = (t >> 4) & 1;
    const int row = blockIdx.y * tokens, col = blockIdx.x * width;
    const bool gain_i8 = w.gain_codes != nullptr;
    const bool forget_i8 = w.forget_codes != nullptr;
    #pragma unroll
    for (int j = 0; j < width * k / 8; j += threads) {
        const int i = j + t, r = i / (k / 8), c = (i % (k / 8)) * 8;
        const std::size_t row_idx = static_cast<std::size_t>(col + r);
        const auto offset = row_idx * k + c;
        *reinterpret_cast<uint4*>(&gain[r][c]) = gain_i8
            ? decode_int8_w32_8(w.gain_codes, w.gain_scales, row_idx, c, k)
            : *reinterpret_cast<const uint4*>(w.gain + offset);
        *reinterpret_cast<uint4*>(&forget[r][c]) = forget_i8
            ? decode_int8_w32_8(w.forget_codes, w.forget_scales, row_idx, c, k)
            : *reinterpret_cast<const uint4*>(w.forget + offset);
    }
    #pragma unroll
    for (int j = 0; j < tokens * k / 4; j += threads) {
        const int i = j + t, r = i / (k / 4), c = (i % (k / 4)) * 4;
        uint4 v{};
        if (row + r < batch) v = *reinterpret_cast<const uint4*>(rank + (row + r) * k + c);
        *reinterpret_cast<uint2*>(&ranks[r][c]) = {(v.x >> 16) | (v.y & 0xffff0000u),
                                                   (v.z >> 16) | (v.w & 0xffff0000u)};
    }
    __syncthreads();
    Acc g0{}, g1{}, f0{}, f1{};
    #pragma unroll
    for (int j = 0; j < k; j += 16) {
        const int p = j + half * 4, fc = wave * 16 + lane;
        const auto g = fragment(gain[fc], p), f = fragment(forget[fc], p);
        const auto x0 = fragment(ranks[lane], p), x1 = fragment(ranks[lane + 16], p);
        g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(g, x0, g0);
        g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(g, x1, g1);
        f0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(f, x0, f0);
        f1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(f, x1, f1);
    }
    const int offset = (row + lane) * d + col + wave * 16 + half * 8;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (row + lane < batch) {
            const int i = offset + e;
            dest[i] = (1.f - tanhf(f0[e])) * dest[i] + tanhf(g0[e]) * message[i];
        }
        if (row + lane + 16 < batch) {
            const int i = offset + 16 * d + e;
            dest[i] = (1.f - tanhf(f1[e])) * dest[i] + tanhf(g1[e]) * message[i];
        }
    }
#endif
}

template <bool nv>
__device__ Frag weight_fragment(const std::uint8_t* codes, const std::uint8_t* scales, int k, float outer) {
    Frag a{};
    if constexpr (nv) {
        const float scale = fast_e4m3(scales[k / 16]);
        const unsigned lo = *reinterpret_cast<const std::uint16_t*>(codes + k / 2);
        const unsigned hi = *reinterpret_cast<const std::uint16_t*>(codes + k / 2 + 4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] = encode((fast_e2m1(lo >> (4 * j)) * scale) * outer).data;
            a[j + 4] = encode((fast_e2m1(hi >> (4 * j)) * scale) * outer).data;
        }
    } else {
        const float scale = fast_e8m0(scales[k / 32]);
        const auto lo = *reinterpret_cast<const std::uint32_t*>(codes + k);
        const auto hi = *reinterpret_cast<const std::uint32_t*>(codes + k + 8);
#if defined(__gfx1200__) || defined(__gfx1201__)
        const auto lo01 = __builtin_amdgcn_cvt_pk_f32_fp8(lo, false);
        const auto lo23 = __builtin_amdgcn_cvt_pk_f32_fp8(lo, true);
        const auto hi01 = __builtin_amdgcn_cvt_pk_f32_fp8(hi, false);
        const auto hi23 = __builtin_amdgcn_cvt_pk_f32_fp8(hi, true);
        a = {static_cast<short>(encode(lo01[0] * scale).data), static_cast<short>(encode(lo01[1] * scale).data),
             static_cast<short>(encode(lo23[0] * scale).data), static_cast<short>(encode(lo23[1] * scale).data),
             static_cast<short>(encode(hi01[0] * scale).data), static_cast<short>(encode(hi01[1] * scale).data),
             static_cast<short>(encode(hi23[0] * scale).data), static_cast<short>(encode(hi23[1] * scale).data)};
#else
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] = encode(fast_e4m3((lo >> (8 * j)) & 255u) * scale).data;
            a[j + 4] = encode(fast_e4m3((hi >> (8 * j)) & 255u) * scale).data;
        }
#endif
    }
    return a;
}

template <bool nv>
__global__ void inkling2_grouped_linear([[maybe_unused]] const bf16_t* x, [[maybe_unused]] Packed w, [[maybe_unused]] const int* routes,
                                       [[maybe_unused]] const int* counts, [[maybe_unused]] const int* tiles, [[maybe_unused]] float* out, [[maybe_unused]] int batch,
                                       [[maybe_unused]] int top_k, [[maybe_unused]] bool broadcast) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (static_cast<int>(blockIdx.y) >= tiles[0]) return;
    const int tile = tiles[blockIdx.y + 1], expert = tile / batch;
    const int start_row = tile % batch + blockIdx.z * 32;
    if (start_row >= counts[expert]) return;
    const int slot = (threadIdx.x & 15) + start_row;
    const bool valid = slot < counts[expert];
    const bool second = start_row + 16 < counts[expert];
    const bool valid_second = slot + 16 < counts[expert];
    const int id = valid ? routes[expert * batch + slot] : 0;
    const int id_second = valid_second ? routes[expert * batch + slot + 16] : 0;
    const auto* x0 = x + static_cast<std::size_t>(broadcast ? id / top_k : id) * w.cols;
    const auto* x1 = x + static_cast<std::size_t>(broadcast ? id_second / top_k : id_second) * w.cols;
    const int first = blockIdx.x * 32, lane = threadIdx.x & 15, half = threadIdx.x >> 4;
    const int r0 = first + lane, r1 = r0 + 16;
    const float outer = nv ? w.amax[expert] / *w.denominator : 1.f;
    constexpr int group = nv ? 16 : 32, packing = nv ? 2 : 1;
    const auto idx = static_cast<std::size_t>(expert) * w.rows + r0;
    const auto* codes = w.codes + idx * (w.cols / packing);
    const auto* scales = w.scales + idx * (w.cols / group);
    Acc acc0{}, acc1{}, acc2{}, acc3{};
    for (int start = 0; start < w.cols; start += 16) {
        const int k = start + half * 4;
        const Frag b = valid ? fragment(x0, k) : Frag{};
        const Frag a0 = r0 < w.rows ? weight_fragment<nv>(codes, scales, k, outer) : Frag{};
        const Frag a1 = r1 < w.rows ? weight_fragment<nv>(codes + 16 * (w.cols / packing),
                                                          scales + 16 * (w.cols / group), k, outer) : Frag{};
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b, acc1);
        if (second) {
            const Frag b1 = valid_second ? fragment(x1, k) : Frag{};
            acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b1, acc2);
            acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc3);
        }
    }
    const int feature = first + half * 8;
    auto* dst0 = out + static_cast<std::size_t>(id) * w.rows;
    auto* dst1 = out + static_cast<std::size_t>(id_second) * w.rows;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (feature + j < w.rows) {
            if (valid) dst0[feature + j] = bf(acc0[j]);
            if (valid_second) dst1[feature + j] = bf(acc2[j]);
        }
        if (feature + 16 + j < w.rows) {
            if (valid) dst0[feature + 16 + j] = bf(acc1[j]);
            if (valid_second) dst1[feature + 16 + j] = bf(acc3[j]);
        }
    }
#endif
}

[[maybe_unused]] __device__ float fp4([[maybe_unused]] unsigned code) {
    const unsigned mag = code & 7u;
    const unsigned bits = mag >= 2 ? (252u + mag) << 22 : mag * 0x3f000000u;
    return __uint_as_float(bits | ((code & 8u) << 28));
}

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ uint4 expand_mxfp8(unsigned lo, unsigned hi, float scale) {
    unsigned p[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto word = j < 2 ? lo : hi;
        const auto v = (j & 1) ? __builtin_amdgcn_cvt_pk_f32_fp8(word, true)
                               : __builtin_amdgcn_cvt_pk_f32_fp8(word, false);
        p[j] = static_cast<unsigned>(encode(v[0] * scale).data)
             | (static_cast<unsigned>(encode(v[1] * scale).data) << 16);
    }
    return {p[0], p[1], p[2], p[3]};
}

__device__ uint2 expand_nvfp4_four(unsigned codes, uint4 table, unsigned sign) {
    const unsigned pairs = (codes & 0xffu) | ((codes & 0xff00u) << 8);
    const unsigned nibbles = (pairs & 0x000f000fu) | ((pairs & 0x00f000f0u) << 4);
    const unsigned mag = nibbles & 0x07070707u;
    const unsigned lo = __builtin_amdgcn_perm(table.y, table.x, mag);
    const unsigned hi = __builtin_amdgcn_perm(table.w, table.z, mag)
                      ^ (((nibbles & 0x08080808u) << 4) ^ sign);
    return {__builtin_amdgcn_perm(hi, lo, 0x05010400u),
            __builtin_amdgcn_perm(hi, lo, 0x07030602u)};
}

__device__ uint4 expand_nvfp4(unsigned codes, uint4 table, unsigned scale) {
    if ((scale & 127u) == 127u) return {0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u};
    const unsigned sign = (0u - (scale >> 7)) & 0x80808080u;
    const auto lo = expand_nvfp4_four(codes, table, sign);
    const auto hi = expand_nvfp4_four(codes >> 16, table, sign);
    return {lo.x, lo.y, hi.x, hi.y};
}
#endif

template <bool nv, bool gate, int rows, int features>
__global__ void inkling2_grouped_wmma([[maybe_unused]] const bf16_t* x, [[maybe_unused]] Packed w, [[maybe_unused]] const int* routes,
                                     [[maybe_unused]] const int* counts, [[maybe_unused]] const int* tiles, [[maybe_unused]] const float* gains,
                                     [[maybe_unused]] bf16_t* out, [[maybe_unused]] int batch, [[maybe_unused]] int top_k, [[maybe_unused]] float gate_cap, [[maybe_unused]] float up_cap) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int panel = 64, pitch = panel + 8, col_waves = features / 32, row_waves = threads / 32 / col_waves;
    constexpr int wave_rows = rows / row_waves / 16;
    __shared__ __align__(16) bf16_t ws[features][pitch], xs[rows][pitch];
    __shared__ int ids[rows];
    __shared__ uint4 table[nv ? 128 : 1];
    if (static_cast<int>(blockIdx.y) >= tiles[0]) return;
    const int tile = tiles[blockIdx.y + 1], expert = tile / batch, start = tile % batch;
    const int count = min(rows, counts[expert] - start);
    const int tid = threadIdx.x, lane = tid & 15, half = (tid >> 4) & 1, wave = tid / 32;
    const int row_wave = wave / col_waves, col_wave = (wave % col_waves) * 32;
    const int first = blockIdx.x * features;
    if (tid < count) ids[tid] = routes[tile + tid];
    const int xrow = tid / (panel / 8), xk = (tid % (panel / 8)) * 8;
    const int wrow = tid / (panel / 16), wk = (tid % (panel / 16)) * 16;
    constexpr int group = nv ? 16 : 32, packing = nv ? 2 : 1;
    const float outer = nv ? w.amax[expert] / *w.denominator : 1.f;
    if constexpr (nv) {
        const float scale = fast_e4m3(tid);
        uint4 packed{};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned low = encode((fp4(j) * scale) * outer).data;
            const unsigned high = encode((fp4(j + 4) * scale) * outer).data;
            packed.x |= (low & 255u) << (8 * j);
            packed.y |= (high & 255u) << (8 * j);
            packed.z |= (low >> 8) << (8 * j);
            packed.w |= (high >> 8) << (8 * j);
        }
        table[tid] = packed;
    }
    __syncthreads();
    Acc a0[wave_rows]{}, a1[wave_rows]{};
    for (int start_k = 0; start_k < w.cols; start_k += panel) {
        #pragma unroll
        for (int r = 0; r < rows; r += threads / (panel / 8)) {
            const int row = r + xrow;
            uint4 v{};
            if (row < count) {
                const int slot = ids[row];
                const auto off = static_cast<std::size_t>(gate ? slot / top_k : slot) * w.cols;
                v = *reinterpret_cast<const uint4*>(x + off + start_k + xk);
            }
            *reinterpret_cast<uint4*>(&xs[row][xk]) = v;
        }
        #pragma unroll
        for (int f = 0; f < features; f += threads / (panel / 16)) {
            const int r = f + wrow, k = start_k + wk;
            const auto ix = static_cast<std::size_t>(expert) * w.rows + first + r;
            const auto* codes = w.codes + ix * (w.cols / packing);
            const auto* scales = w.scales + ix * (w.cols / group);
            const unsigned code = scales[k / group];
            uint4 low, high;
            if constexpr (nv) {
                const auto v = *reinterpret_cast<const uint2*>(codes + k / 2);
                const auto decoded = table[code & 127u];
                low = expand_nvfp4(v.x, decoded, code);
                high = expand_nvfp4(v.y, decoded, code);
            } else {
                const auto v = *reinterpret_cast<const uint4*>(codes + k);
                const float scale = fast_e8m0(code);
                low = expand_mxfp8(v.x, v.y, scale);
                high = expand_mxfp8(v.z, v.w, scale);
            }
            *reinterpret_cast<uint4*>(&ws[r][wk]) = low;
            *reinterpret_cast<uint4*>(&ws[r][wk + 8]) = high;
        }
        __syncthreads();
        if (row_wave * 16 < count) {
            #pragma unroll
            for (int j = 0; j < panel; j += 16) {
                const int kk = j + half * 4;
                const auto w0 = fragment(ws[col_wave + lane], kk), w1 = fragment(ws[col_wave + lane + 16], kk);
                #pragma unroll
                for (int r = 0; r < wave_rows; ++r) {
                    const int block = (r * row_waves + row_wave) * 16;
                    if (block >= count) continue;
                    const auto b = fragment(xs[block + lane], kk);
                    a0[r] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w0, b, a0[r]);
                    a1[r] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w1, b, a1[r]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < wave_rows; ++r) {
        const int row = (r * row_waves + row_wave) * 16 + lane;
        if (row >= count) continue;
        const int id = ids[row], col = first + col_wave + half * 8;
        if constexpr (gate) {
            const float gain = gains[id];
            auto* dst = out + static_cast<std::size_t>(id) * (w.rows / 2) + col / 2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g0 = bf(a0[r][2 * j]), u0 = bf(a0[r][2 * j + 1]);
                const float g1 = bf(a1[r][2 * j]), u1 = bf(a1[r][2 * j + 1]);
                dst[j] = encode(soft(g0, gate_cap) * sigmoid(g0) * soft(u0, up_cap) * gain);
                dst[8 + j] = encode(soft(g1, gate_cap) * sigmoid(g1) * soft(u1, up_cap) * gain);
            }
        } else {
            auto* dst = out + static_cast<std::size_t>(id) * w.rows + col;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[j] = encode(a0[r][j]);
                dst[16 + j] = encode(a1[r][j]);
            }
        }
    }
#endif
}

template <bool use_rotg4>
__global__ __launch_bounds__(96, 1) void inkling2_flash_prefill([[maybe_unused]] Attention a, [[maybe_unused]] bf16_t* out, [[maybe_unused]] int batch) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int heads = 3, qtile = 16, ktile = 32, dim = 128, lags = 48;
    __shared__ __align__(16) bf16_t keys[ktile][dim + 8], values[dim][ktile + 8];
    __shared__ __align__(16) bf16_t biases[heads][qtile][lags], weights[3][heads][qtile][ktile];
    __shared__ float g4_lut[use_rotg4 ? 16 : 1];
    const int i = threadIdx.x, lane = i & 15, half = (i >> 4) & 1, head = i / 32;
    [[maybe_unused]] const uint32_t wlane = static_cast<uint32_t>(i & 31);
    [[maybe_unused]] const uint32_t g4_grp = wlane >> 3u;
    if constexpr (use_rotg4) {
        rotg4_128::fill_g4_lut(g4_lut, static_cast<uint32_t>(i));
        __syncthreads();
    }
    const int kv = blockIdx.y, first = blockIdx.x * qtile;
    const int row = first + lane, pos = a.position + row, end = a.position + min(first + qtile, batch);
    const int query = row * a.q_heads + kv * heads + head;
    const int oldest = a.window ? max(0, a.position + first + 1 - a.window) : 0;
    const int begin = a.window ? max(0, pos + 1 - a.window) : 0;
    Frag r{}, ar{};
    float maximum = 0.f, denom = 1.f;
    if (row < batch) {
        maximum = a.sink[query];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = half * 4 + (e & 3) + (e / 4) * 8;
            r[e] = static_cast<short>(__float_as_uint(a.r[query * 16 + d]) >> 16);
            ar[e] = r[e] & 0x7fff;
        }
    }
    Acc result[dim / 16]{};
    for (int base = oldest / ktile * ktile; base < end; base += ktile) {
        const int lag0 = a.position + first - base - (ktile - 1);
        const bool has_bias = lag0 < a.extent;
        if constexpr (use_rotg4) {
            for (int tok = head; tok < ktile; tok += heads) {
                const int pos_t = base + tok;
                if (pos_t >= oldest && pos_t < end) {
                    if (a.chunk_keys != nullptr && pos_t >= a.position) {
                        const std::size_t coff = (static_cast<std::size_t>(pos_t - a.position) * a.kv_heads + kv) * dim + wlane * 4u;
                        const uint2 kv_u2 = *reinterpret_cast<const uint2*>(a.chunk_keys + coff);
                        const uint2 vv_u2 = *reinterpret_cast<const uint2*>(a.chunk_values + coff);
                        *reinterpret_cast<uint2*>(&keys[tok][wlane * 4u]) = kv_u2;
                        values[wlane * 4u + 0u][tok] = {static_cast<std::uint16_t>(vv_u2.x & 0xffffu)};
                        values[wlane * 4u + 1u][tok] = {static_cast<std::uint16_t>(vv_u2.x >> 16u)};
                        values[wlane * 4u + 2u][tok] = {static_cast<std::uint16_t>(vv_u2.y & 0xffffu)};
                        values[wlane * 4u + 3u][tok] = {static_cast<std::uint16_t>(vv_u2.y >> 16u)};
                    } else {
                        const std::size_t slot = static_cast<std::size_t>(kv) * a.capacity + static_cast<std::size_t>(pos_t % a.capacity);
                        const uint16_t kpk = a.k_rot_codes[slot * rotg4_128::kCodeU16PerHead + wlane];
                        const uint2 khdr = *reinterpret_cast<const uint2*>(a.k_rot_scales + slot * rotg4_128::kScaleU16PerHead);
                        float kd[4];
                        rotg4_128::decode4_with_lut(kpk, khdr, g4_grp, g4_lut, kd);
                        rotg4_128::rotate_inverse_warp(kd, wlane, rotg4_128::kSaltKQ);
                        keys[tok][wlane * 4u + 0u] = encode(kd[0]);
                        keys[tok][wlane * 4u + 1u] = encode(kd[1]);
                        keys[tok][wlane * 4u + 2u] = encode(kd[2]);
                        keys[tok][wlane * 4u + 3u] = encode(kd[3]);
                        const uint16_t vpk = a.v_rot_codes[slot * rotg4_128::kCodeU16PerHead + wlane];
                        const uint2 vhdr = *reinterpret_cast<const uint2*>(a.v_rot_scales + slot * rotg4_128::kScaleU16PerHead);
                        float vd[4];
                        rotg4_128::decode4_with_lut(vpk, vhdr, g4_grp, g4_lut, vd);
                        rotg4_128::rotate_inverse_warp(vd, wlane, rotg4_128::kSaltVO);
                        values[wlane * 4u + 0u][tok] = encode(vd[0]);
                        values[wlane * 4u + 1u][tok] = encode(vd[1]);
                        values[wlane * 4u + 2u][tok] = encode(vd[2]);
                        values[wlane * 4u + 3u][tok] = encode(vd[3]);
                    }
                } else {
                    *reinterpret_cast<uint2*>(&keys[tok][wlane * 4u]) = make_uint2(0u, 0u);
                    values[wlane * 4u + 0u][tok] = {0u};
                    values[wlane * 4u + 1u][tok] = {0u};
                    values[wlane * 4u + 2u][tok] = {0u};
                    values[wlane * 4u + 3u][tok] = {0u};
                }
            }
        } else {
            #pragma unroll
            for (int step = 0; step < ktile * (dim / 8); step += 32 * heads) {
                const int j = step + i;
                if (j >= ktile * (dim / 8)) continue;
                const int tok = j / (dim / 8), d = (j % (dim / 8)) * 8;
                uint4 k{}, v{};
                if (base + tok >= oldest && base + tok < end) {
                    k = *reinterpret_cast<const uint4*>(kv_at(a, a.keys, a.chunk_keys, base + tok, kv) + d);
                    v = *reinterpret_cast<const uint4*>(kv_at(a, a.values, a.chunk_values, base + tok, kv) + d);
                }
                *reinterpret_cast<uint4*>(&keys[tok][d]) = k;
                const auto pieces = __builtin_bit_cast(Frag, v);
                #pragma unroll
                for (int e = 0; e < 8; ++e) values[d + e][tok] = {static_cast<std::uint16_t>(pieces[e])};
            }
        }
        if (has_bias) {
            #pragma unroll
            for (int l = 0; l < lags; l += 16) {
                const int lag = lag0 + l + lane;
                Frag rel{}, absrel{};
                if (lag >= 0 && lag < a.extent) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int d = half * 4 + (e & 3) + (e / 4) * 8;
                        rel[e] = a.relative[d * a.extent + lag].data;
                        absrel[e] = rel[e] & 0x7fff;
                    }
                }
                const auto v = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(rel, r, Acc{});
                const auto mag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(absrel, ar, Acc{});
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int index = lag0 + l + half * 8 + e;
                    const float err = mag[e] * 0x1p-18f;
                    float b = v[e];
                    if (row < batch && index >= 0 && index < a.extent &&
                        encode(b - err).data != encode(b + err).data) {
                        b = 0;
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) b += a.r[query * 16 + d] * value(a.relative[d * a.extent + index]);
                    }
                    biases[head][lane][l + half * 8 + e] = encode(b);
                }
            }
        }
        __syncthreads();
        Acc scores[ktile / 16]{};
        #pragma unroll
        for (int d = 0; d < dim / 16; ++d) {
            const int k = d * 16 + half * 4;
            Frag q{};
            if (row < batch) {
                const auto* ptr = reinterpret_cast<const uint4*>(a.q + query * dim + k);
                const auto lo = ptr[0], hi = ptr[2];
                q = {static_cast<short>(lo.x >> 16), static_cast<short>(lo.y >> 16),
                     static_cast<short>(lo.z >> 16), static_cast<short>(lo.w >> 16),
                     static_cast<short>(hi.x >> 16), static_cast<short>(hi.y >> 16),
                     static_cast<short>(hi.z >> 16), static_cast<short>(hi.w >> 16)};
            }
            #pragma unroll
            for (int j = 0; j < ktile / 16; ++j) {
                scores[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    fragment(keys[j * 16 + lane], k), q, scores[j]);
            }
        }
        float peak = -INFINITY;
        #pragma unroll
        for (int j = 0; j < ktile / 16; ++j) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = j * 16 + half * 8 + e;
                const float bias = has_bias ? value(biases[head][lane][lane + ktile - 1 - t]) : 0.f;
                const bool visible = row < batch && base + t >= begin && base + t <= pos;
                const float score = visible ? scores[j][e] * 0.08838834764831845f + bias : -INFINITY;
                scores[j][e] = score;
                peak = fmaxf(peak, score);
            }
        }
        peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
        if (peak == -INFINITY) peak = maximum;
        const float next = fmaxf(peak, maximum);
        const float previous = expf(maximum - next);
        const float gain = expf(peak - next);
        float total = 0.f;
        #pragma unroll
        for (int j = 0; j < ktile / 16; ++j) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = j * 16 + half * 8 + e;
                const float p = expf(scores[j][e] - peak);
                const auto hi = encode(p);
                const float rem = p - value(hi);
                const auto lo = encode(rem);
                weights[0][head][lane][t] = hi;
                weights[1][head][lane][t] = lo;
                weights[2][head][lane][t] = encode(rem - value(lo));
                total += p;
            }
        }
        denom = denom * previous + gain * (total + __shfl_xor(total, 16, 32));
        maximum = next;
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < dim / 16; ++d) {
            Acc tile{};
            #pragma unroll
            for (int j = 0; j < ktile; j += 16) {
                const int k = j + half * 4;
                const auto v = fragment(values[d * 16 + lane], k);
                #pragma unroll
                for (int term = 0; term < 3; ++term)
                    tile = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        v, fragment(weights[term][head][lane], k), tile);
            }
            result[d] = result[d] * previous + tile * gain;
        }
        __syncthreads();
    }
    if (row >= batch) return;
    const float inv = 1.f / denom;
    #pragma unroll
    for (int d = 0; d < dim / 16; ++d) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int j = query * dim + d * 16 + half * 8 + e;
            out[j] = encode(result[d][e] * inv * sigmoid(a.gate[j]));
        }
    }
#endif
}

__global__ void inkling2_swiglu(const float* x, const float* routes, bf16_t* out, int width,
                               float gate_cap, float up_cap) {
    const int i = blockIdx.x * threads + threadIdx.x, s = blockIdx.y + blockIdx.z * gridDim.y;
    if (i >= width) return;
    x += s * 2 * width;
    const float gate = x[2 * i], up = x[2 * i + 1];
    out[s * width + i] = encode(soft(gate, gate_cap) * sigmoid(gate) * soft(up, up_cap) * routes[s]);
}

template <class T>
__global__ void inkling2_combine(const T* x, float* out, int width, int top_k) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= width) return;
    x += blockIdx.y * width * top_k;
    out += blockIdx.y * width;
    float result = 0;
    for (int s = 0; s < top_k; ++s) {
        if constexpr (sizeof(T) == sizeof(bf16_t)) result += value(x[s * width + i]);
        else result += x[s * width + i];
    }
    out[i] = bf(result);
}

unsigned grid(int d) { return (static_cast<unsigned>(d) + threads - 1) / threads; }

__global__ void inkling2_tap(const float* x, bf16_t* dst, int dst_stride, int width) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < width) dst[static_cast<std::size_t>(blockIdx.y) * dst_stride + i] = encode(x[static_cast<std::size_t>(blockIdx.y) * width + i]);
}

__global__ void inkling2_finish_linear(float* x, int n, float cap) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n) x[i] = cap ? soft(x[i], cap) : bf(x[i]);
}

// One thread per group. tiles[1 + g] = expert * batch + first route index in routes[].
__global__ void inkling2_exl_plan(const int* tiles, const int* routes, const int* counts, std::uint32_t* expert,
                                  std::uint32_t* rows, std::uint32_t* count, std::uint32_t* begin, std::int32_t* tokens,
                                  std::int32_t* routes_out, std::int32_t* route_row, int batch, int top) {
    const int g = blockIdx.x * threads + threadIdx.x, n = tiles[0];
    if (g == 0) *count = n;
    if (g >= n) return;
    const int tile = tiles[1 + g], e = tile / batch, start = tile % batch;
    const int live = min(static_cast<int>(kernel::kExl3W16A16RowTile), counts[e] - start);
    expert[g] = e;
    if (!g || tiles[g] / batch != e) begin[e] = g;
    rows[g] = live;
    for (int r = 0; r < live; ++r) {
        const int route = routes[tile + r];
        tokens[g * kernel::kExl3W16A16RowTile + r] = route / top;
        routes_out[g * kernel::kExl3W16A16RowTile + r] = route;
        route_row[route] = g * kernel::kExl3W16A16RowTile + r;
    }
}

// Group rows -> route order, widening to F32.
__global__ void inkling2_gather(const bf16_t* grouped, const std::int32_t* route_row, float* y, int n) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n) y[blockIdx.y * n + i] = value(grouped[static_cast<std::size_t>(route_row[blockIdx.y]) * n + i]);
}

}

void exl_plan(const int* tiles, const int* routes, const int* counts, std::uint32_t* expert, std::uint32_t* rows,
              std::uint32_t* count, std::uint32_t* begin, std::int32_t* tokens, std::int32_t* routes_out,
              std::int32_t* route_row, int batch, int top, int experts, hipStream_t s) {
    const int groups = experts + batch * top / static_cast<int>(kernel::kExl3W16A16RowTile) + 1;
    inkling2_exl_plan<<<(groups + threads - 1) / threads, threads, 0, s>>>(tiles, routes, counts, expert, rows,
                                                                            count, begin, tokens, routes_out, route_row, batch, top);
}

hipError_t exl_experts(const bf16_t* x, ExpertPlanes w, const ExpertPlan& plan, bf16_t* grouped, float* out,
                       int batch, int top, bool broadcast, hipStream_t s) {
    const std::int32_t* row_token = broadcast ? plan.tokens : plan.routes;
    const auto trellis_stride = static_cast<std::uint64_t>(w.k) * w.n / 2;
    if (plan.mode) {
        kernel::Exl3GroupedArgs args{};
        args.trellis = w.trellis; args.suh = w.suh; args.svh = w.svh;
        args.input = x; args.output = grouped;
        args.out_features = args.output_row_stride = w.n;
        args.k = args.input_row_stride = w.k;
        args.ka = 4;
        args.trellis_batch_stride = trellis_stride;
        args.suh_batch_stride = 2 * w.k; args.svh_batch_stride = 2 * w.n;
        args.group_expert = plan.expert; args.group_rows = plan.rows; args.group_count = plan.count;
        args.expert_group_begin = plan.begin;
        args.row_token = row_token;
        args.group_capacity = plan.capacity;
        if (plan.mode > 1) {
            auto err = kernel::launch_exl3_grouped_activate(x, w.suh, plan.pre_codes, plan.pre_scales, plan.expert,
                                                            plan.rows, plan.count, nullptr, row_token,
                                                            plan.capacity * kernel::kExl3W16A16RowTile, w.k, w.k,
                                                            2 * w.k, s);
            if (err != hipSuccess) return err;
            args.pre_rotated_codes = plan.pre_codes;
            args.pre_rotated_scales = plan.pre_scales;
        }
        auto err = kernel::launch_gemm_exl3_int8_grouped(args, s);
        if (err != hipSuccess) return err;
    } else {
        kernel::Exl3GemmArgs args{};
        args.trellis = w.trellis; args.suh = w.suh; args.svh = w.svh;
        args.k = args.input_row_stride = w.k;
        args.out_features = args.output_row_stride = w.n;
        args.input = x; args.output = grouped; args.ka = 4;
        args.group_rows = plan.rows; args.group_count = plan.count;
        args.group_expert = plan.expert;
        args.row_token = row_token;
        args.trellis_batch_stride = trellis_stride;
        args.suh_batch_stride = 2 * w.k; args.svh_batch_stride = 2 * w.n;
        auto err = kernel::launch_exl3_mul24_grouped(args, 1, w.n / kernel::kExl3W16A16OutBlock, plan.capacity, s);
        if (err != hipSuccess) return err;
    }
    inkling2_gather<<<dim3(grid(w.n), batch * top), threads, 0, s>>>(grouped, plan.route_row, out, w.n);
    return hipGetLastError();
}

void tap(const float* x, bf16_t* dst, int rows, int dst_stride, int width, hipStream_t s) {
    inkling2_tap<<<dim3(grid(width), rows), threads, 0, s>>>(x, dst, dst_stride, width);
}

void finish_linear(float* x, int n, float cap, hipStream_t s) {
    inkling2_finish_linear<<<grid(n), threads, 0, s>>>(x, n, cap);
}

hipError_t prepare() {
    hipFuncAttributes attrs{};
    return hipFuncGetAttributes(&attrs, reinterpret_cast<const void*>(inkling2_embed));
}

void rms(const float* x, const bf16_t* norm, bf16_t* out, int d, float eps, hipStream_t s, int batch) {
    inkling2_rms<<<batch, threads, 0, s>>>(x, norm, out, d, eps);
}

void mix(const float* stack, int n, const float* addend, const float* query,
         float* mixed, const bf16_t* norm, bf16_t* out, int d, bool normalize, float eps, hipStream_t s,
         int batch, int stride) {
    inkling2_mix<<<batch, threads, 0, s>>>(stack, n, addend, query, mixed, norm, out, d, normalize,
                                          eps, stride ? stride : batch * d);
}

hipError_t blend(float* dest, const float* message, Controller w, bf16_t* pair, float* rank,
                 bf16_t* out, int d, float eps, hipStream_t s, int batch) {
    inkling2_pair<<<dim3(2, batch), threads, 0, s>>>(dest, message, pair, d);
    const auto status = w.down_codes
        ? linear_int8_w32(pair, w.down_codes, w.down_scales, rank, Config::gate_rank, 2 * d, true, 0, s, batch)
        : linear(pair, w.down, rank, Config::gate_rank, 2 * d, true, 0, s, batch);
    if (status != hipSuccess) return status;
    if (batch >= 128 && d % 64 == 0) {
        inkling2_prefill_controller<<<dim3(d / 64, (batch + 31) / 32), threads, 0, s>>>(
            dest, message, w, rank, d, batch);
        rms(dest, w.norm, out, d, eps, s, batch);
    } else {
        inkling2_blend<<<batch, threads, 0, s>>>(dest, message, w, rank, out, d, eps);
    }
    return hipGetLastError();
}

hipError_t linear(const bf16_t* x, const bf16_t* w, float* out, int rows, int cols, bool round,
                   float softcap, hipStream_t s, int batch) {
    if (batch >= 128 && cols % 32 == 0 && !softcap) {
        if (rows >= 128)
            inkling2_prefill_projection<true><<<dim3((rows + 63) / 64, (batch + 63) / 64), 128, 0, s>>>(
                x, w, nullptr, nullptr, out, rows, cols, batch, round);
        else
            inkling2_prefill_projection<false><<<dim3((rows + 15) / 16, (batch + 15) / 16), 32, 0, s>>>(
                x, w, nullptr, nullptr, out, rows, cols, batch, round);
        return hipGetLastError();
    }
    if (cols % 8 != 0 || (batch < 16 && rows < 128)) {
        inkling2_linear<<<dim3(rows, batch), threads, 0, s>>>(x, w, out, cols, rows, round, softcap);
        return hipGetLastError();
    }
    const auto config = batch < 16 ? kernel::Bf16GemmConfig{kernel::Bf16GemmConfigId::ExactRows,
                                                           static_cast<std::uint8_t>(batch)}
                                   : kernel::Bf16GemmConfig{kernel::Bf16GemmConfigId::WmmaWide};
    const auto status = kernel::launch_gemm_bf16(config, w, x, out, kernel::Bf16GemmOutputDType::F32,
                                                 batch, rows, cols, cols, rows, s);
    if (status != hipSuccess || (!round && !softcap)) return status;
    inkling2_projection_epilogue<<<grid(batch * rows), threads, 0, s>>>(out, batch * rows, softcap);
    return hipGetLastError();
}

hipError_t linear_int8_w32(const bf16_t* x, const std::int8_t* codes, const fp16_t* scales,
                           float* out, int rows, int cols, bool round, float softcap,
                           hipStream_t s, int batch) {
    if (!x || !codes || !scales || !out || rows <= 0 || cols <= 0 || (cols % 32) != 0 || batch <= 0)
        return hipErrorInvalidValue;
    if (batch >= 16 && !softcap) {
        if (rows >= 128 && batch >= 32)
            inkling2_prefill_projection<true, true><<<dim3((rows + 63) / 64, (batch + 63) / 64), 128, 0, s>>>(
                x, nullptr, codes, scales, out, rows, cols, batch, round);
        else
            inkling2_prefill_projection<false, true><<<dim3((rows + 15) / 16, (batch + 15) / 16), 32, 0, s>>>(
                x, nullptr, codes, scales, out, rows, cols, batch, round);
        return hipGetLastError();
    }
    inkling2_linear_int8_w32<<<dim3(rows, batch), threads, 0, s>>>(
        x, codes, scales, out, cols, rows, round, softcap);
    return hipGetLastError();
}

void embed(const bf16_t* table, const std::uint32_t* tokens, const bf16_t* norm, float* out,
           int d, float eps, hipStream_t s, int batch) {
    inkling2_embed<<<batch, threads, 0, s>>>(table, tokens, norm, out, d, eps);
}

void embed_int8_w32(const std::int8_t* codes, const fp16_t* scales, const std::uint32_t* tokens,
                    const bf16_t* norm, float* out, int d, float eps, hipStream_t s, int batch) {
    inkling2_embed_int8_w32<<<batch, threads, 0, s>>>(codes, scales, tokens, norm, out, d, eps);
}

void conv(const float* x, Conv w, int pos, const float* addend, const float* residual,
          float* out, hipStream_t s, int batch) {
    if (batch == 1)
        inkling2_conv<<<grid(w.width), threads, 0, s>>>(x, w, pos, addend, residual, out);
    else
        inkling2_conv_batch<<<dim3((w.width + 31) / 32, (batch + 31) / 32), threads, 0, s>>>(
            x, w, pos, addend, residual, out, batch);
}

void clip(float* x, const bf16_t* scale, int heads, int d, float threshold,
          int pos, float alpha, float floor, hipStream_t s, int batch) {
    inkling2_clip<<<dim3(heads, batch), threads, 0, s>>>(x, scale, d, threshold, pos, alpha, floor);
}

void cache(const float* x, bf16_t* dst, int heads, int dim, std::size_t offset, float threshold, float eps,
           hipStream_t s, int batch) {
    inkling2_cache<<<dim3(heads, batch), threads, 0, s>>>(x, dst, dim, offset, threshold, eps);
}

void commit_cache(const bf16_t* keys, const bf16_t* values, bf16_t* key_ring, bf16_t* value_ring,
                  int width, int pos, int capacity, hipStream_t s, int batch) {
    const int rows = batch < capacity ? batch : capacity;
    inkling2_commit_cache<<<dim3(grid(width), rows), threads, 0, s>>>(
        keys, values, key_ring, value_ring, width, pos, capacity, batch - rows);
}

void commit_cache_rotg4(const bf16_t* keys, const bf16_t* values,
                        std::uint16_t* k_codes, std::uint16_t* k_scales,
                        std::uint16_t* v_codes, std::uint16_t* v_scales,
                        int kv_heads, int pos, int capacity, hipStream_t s, int batch) {
    const int rows = batch < capacity ? batch : capacity;
    inkling2_commit_cache_rotg4<<<dim3(kv_heads, rows), 64, 0, s>>>(
        keys, values, k_codes, k_scales, v_codes, v_scales, kv_heads, pos, capacity, batch - rows);
}

void attend(Attention a, bf16_t* out, float* partial, hipStream_t s, int batch) {
    if (batch >= 32 && a.dim == 128 && a.d_rel == 16 && a.q_heads == 3 * a.kv_heads) {
        if (a.k_rot_codes != nullptr) {
            inkling2_flash_prefill<true><<<dim3((batch + 15) / 16, a.kv_heads), 96, 0, s>>>(a, out, batch);
        } else {
            inkling2_flash_prefill<false><<<dim3((batch + 15) / 16, a.kv_heads), 96, 0, s>>>(a, out, batch);
        }
        return;
    }
    if (a.k_rot_codes != nullptr) {
        if (batch >= attention_batch) {
            inkling2_attention_rotg4<true><<<dim3(a.q_heads, batch), threads, 0, s>>>(a, nullptr, out);
            return;
        }
        const int end = a.position + batch;
        const int splits = split_count(a.window && end > a.window ? a.window : end);
        inkling2_attention_rotg4<false><<<dim3(a.q_heads, batch, splits), threads, 0, s>>>(a, partial, nullptr);
        inkling2_attention_reduce<<<dim3(a.q_heads, batch), threads, 0, s>>>(a, partial, out);
        return;
    }
    if (batch >= attention_batch) {
        inkling2_attention<true><<<dim3(a.q_heads, batch), threads, 0, s>>>(a, nullptr, out);
        return;
    }
    const int end = a.position + batch;
    const int splits = split_count(a.window && end > a.window ? a.window : end);
    inkling2_attention<false><<<dim3(a.q_heads, batch, splits), threads, 0, s>>>(a, partial, nullptr);
    inkling2_attention_reduce<<<dim3(a.q_heads, batch), threads, 0, s>>>(a, partial, out);
}

void route(const float* logits, const float* bias, int* ids, float* weights,
           int experts, int top_k, float scale, hipStream_t s, int batch) {
    inkling2_route<<<batch, threads, 0, s>>>(logits, bias, ids, weights, experts, top_k, scale);
}

void packed_linear(const bf16_t* x, Packed w, const int* ids, float* out, int top_k,
                   bool broadcast, hipStream_t s, bool fast, int batch) {
    constexpr int waves = threads / 32;
    if (!fast) inkling2_packed_linear<<<dim3(w.rows, top_k, batch), threads, 0, s>>>(x, w, ids, out, broadcast);
    else {
        const dim3 blocks((w.rows + waves - 1) / waves, top_k, batch);
        if (w.amax) inkling2_packed_linear_fast<true><<<blocks, threads, 0, s>>>(x, w, ids, out, broadcast);
        else inkling2_packed_linear_fast<false><<<blocks, threads, 0, s>>>(x, w, ids, out, broadcast);
    }
}

void group_experts(const int* ids, int* routes, int* counts, int* tiles, int experts,
                   int batch, int top_k, int tile_rows, hipStream_t s) {
    const int rows = (batch + threads / 32 - 1) / (threads / 32);
    inkling2_group_experts<<<experts, threads, rows * (threads / 32) * sizeof(int), s>>>(
        ids, routes, counts, batch, top_k);
    inkling2_group_expert_tiles<<<1, 1, 0, s>>>(counts, tiles, experts, batch, tile_rows);
}

void grouped_linear(const bf16_t* x, Packed w, const int* routes, const int* counts,
                     const int* tiles, float* out, int experts, int batch, int top_k, int tile_rows,
                     bool broadcast, hipStream_t s) {
    const int total = batch * top_k, upper = experts + total / tile_rows;
    const dim3 blocks((w.rows + 31) / 32, total < upper ? total : upper, tile_rows / 32);
    if (w.amax)
        inkling2_grouped_linear<true><<<blocks, 32, 0, s>>>(x, w, routes, counts, tiles, out, batch, top_k, broadcast);
    else
        inkling2_grouped_linear<false><<<blocks, 32, 0, s>>>(x, w, routes, counts, tiles, out, batch, top_k, broadcast);
}

void grouped_moe(const bf16_t* x, Packed gate_up, Packed down, const int* routes, const int* counts,
                 const int* tiles, const float* gains, bf16_t* active, bf16_t* slots, float* out,
                 int experts, int batch, int top_k, int tile_rows, float gate_cap, float up_cap,
                 hipStream_t s) {
    const int total = batch * top_k, upper = experts + total / tile_rows;
    auto launch = [&]<bool gate, int rows>(const bf16_t* input, Packed w, bf16_t* output) {
        auto run = [&]<int features>() {
            const dim3 blocks(w.rows / features, total < upper ? total : upper);
            if (w.amax)
                inkling2_grouped_wmma<true, gate, rows, features><<<blocks, threads, 0, s>>>(
                    input, w, routes, counts, tiles, gains, output, batch, top_k, gate_cap, up_cap);
            else
                inkling2_grouped_wmma<false, gate, rows, features><<<blocks, threads, 0, s>>>(
                    input, w, routes, counts, tiles, gains, output, batch, top_k, gate_cap, up_cap);
        };
        if constexpr (rows == 64) {
            if (w.rows % 128 == 0) {
                run.template operator()<128>();
                return;
            }
        }
        run.template operator()<64>();
    };
    if (tile_rows == 128) {
        launch.template operator()<true, 128>(x, gate_up, active);
        launch.template operator()<false, 128>(active, down, slots);
    } else {
        launch.template operator()<true, 64>(x, gate_up, active);
        launch.template operator()<false, 64>(active, down, slots);
    }
    inkling2_combine<<<dim3(grid(down.rows), batch), threads, 0, s>>>(slots, out, down.rows, top_k);
}

void unpack_row(Packed w, int expert, int row, bf16_t* out, hipStream_t s) {
    inkling2_unpack<<<grid(w.cols), threads, 0, s>>>(w, expert, row, out);
}

void swiglu(const float* x, const float* routes, bf16_t* out, int d, int top_k,
             float gate_cap, float up_cap, hipStream_t s, int batch) {
    inkling2_swiglu<<<dim3(grid(d), top_k, batch), threads, 0, s>>>(x, routes, out, d, gate_cap, up_cap);
}

void combine(const float* x, float* out, int d, int top_k, hipStream_t s, int batch) {
    inkling2_combine<<<dim3(grid(d), batch), threads, 0, s>>>(x, out, d, top_k);
}

}
