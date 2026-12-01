#include <shelf/models/inkling2/gpu_ops.h>
#include <shelf/kernels/optimized/linear/bf16.h>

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
    for (int i = threadIdx.x; i < d; i += threads) {
        constexpr int r = Config::gate_rank;
        const auto* g = w.gain + static_cast<std::size_t>(i) * r;
        const auto* f = w.forget + static_cast<std::size_t>(i) * r;
        float gain = 0, forget = 0;
        for (int j = 0; j < r; ++j) {
            gain += rank[j] * value(g[j]);
            forget += rank[j] * value(f[j]);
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
        const float sample = lag ? value(w.history[(pos - lag) % w.taps * w.width + i]) : x[i];
        acc += sample * tap;
    }
    w.history[pos % w.taps * w.width + i] = encode(x[i]);
    const float result = bf((acc + x[i]) * rsqrtf(static_cast<float>(w.taps * (dyn ? 2 : 1) + 1)));
    out[i] = bf((residual ? residual[i] : 0.f) + (addend ? addend[i] : 0.f) + result);
}

__global__ void inkling2_conv_batch(const float* x, Conv w, int pos, const float* addend,
                                   const float* residual, float* out, int batch) {
    constexpr int channels = 32;
    __shared__ bf16_t history[32][channels];
    const int lane = threadIdx.x % channels;
    const int i = blockIdx.x * channels + lane;
    for (int tap = threadIdx.x / channels; tap < w.taps; tap += threads / channels) {
        if (i < w.width && tap < pos)
            history[tap][lane] = w.history[((pos - 1 - tap) % w.taps) * w.width + i];
    }
    __syncthreads();
    if (i >= w.width) return;
    const bool dyn = w.dynamic != nullptr;
    const float scale = rsqrtf(static_cast<float>(w.taps * (dyn ? 2 : 1) + 1));
    for (int t = threadIdx.x / channels; t < batch; t += threads / channels) {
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
        if (t >= batch - w.taps) w.history[(at % w.taps) * w.width + i] = encode(x[idx]);
        const float result = bf((acc + x[idx]) * scale);
        out[idx] = bf((residual ? residual[idx] : 0.f) + (addend ? addend[idx] : 0.f) + result);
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
#if defined(__gfx1201__)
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

__global__ void inkling2_group_experts(const int* ids, int* routes, int* counts, int* tiles,
                                     int experts, int batch, int top_k) {
    for (int expert = threadIdx.x; expert < experts; expert += threads) {
        int n = 0;
        for (int i = 0; i < batch * top_k; ++i)
            if (ids[i] == expert) routes[expert * batch + n++] = i;
        counts[expert] = n;
    }
    __syncthreads();
    if (!threadIdx.x) {
        int n = 0;
        for (int expert = 0; expert < experts; ++expert)
            for (int start = 0; start < counts[expert]; start += expert_tile)
                tiles[++n] = expert * batch + start;
        tiles[0] = n;
    }
}

using Frag = short __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));

__device__ Frag fragment(const bf16_t* x, int k) {
    const uint4 v{*reinterpret_cast<const unsigned*>(x + k),
                  *reinterpret_cast<const unsigned*>(x + k + 2),
                  *reinterpret_cast<const unsigned*>(x + k + 8),
                  *reinterpret_cast<const unsigned*>(x + k + 10)};
    return __builtin_bit_cast(Frag, v);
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
#if defined(__gfx1201__)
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
__global__ void inkling2_grouped_linear(const bf16_t* x, Packed w, const int* routes,
                                       const int* counts, const int* tiles, float* out, int batch,
                                       int top_k, bool broadcast) {
#if defined(__gfx1201__)
    if (static_cast<int>(blockIdx.y) >= tiles[0]) return;
    const int tile = tiles[blockIdx.y + 1], expert = tile / batch;
    const int slot = (threadIdx.x & 15) + tile % batch;
    const bool valid = slot < counts[expert];
    const bool second = tile % batch + 16 < counts[expert];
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

__global__ void inkling2_swiglu(const float* x, const float* routes, bf16_t* out, int width,
                               float gate_cap, float up_cap) {
    const int i = blockIdx.x * threads + threadIdx.x, s = blockIdx.y + blockIdx.z * gridDim.y;
    if (i >= width) return;
    x += s * 2 * width;
    const float gate = x[2 * i], up = x[2 * i + 1];
    out[s * width + i] = encode(soft(gate, gate_cap) * sigmoid(gate) * soft(up, up_cap) * routes[s]);
}

__global__ void inkling2_combine(const float* x, float* out, int width, int top_k) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= width) return;
    x += blockIdx.y * width * top_k;
    out += blockIdx.y * width;
    float result = 0;
    for (int s = 0; s < top_k; ++s) result += x[s * width + i];
    out[i] = bf(result);
}

unsigned grid(int d) { return (static_cast<unsigned>(d) + threads - 1) / threads; }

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
    const auto status = linear(pair, w.down, rank, Config::gate_rank, 2 * d, true, 0, s, batch);
    if (status != hipSuccess) return status;
    inkling2_blend<<<batch, threads, 0, s>>>(dest, message, w, rank, out, d, eps);
    return hipGetLastError();
}

hipError_t linear(const bf16_t* x, const bf16_t* w, float* out, int rows, int cols, bool round,
                   float softcap, hipStream_t s, int batch) {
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

void embed(const bf16_t* table, const std::uint32_t* tokens, const bf16_t* norm, float* out,
           int d, float eps, hipStream_t s, int batch) {
    inkling2_embed<<<batch, threads, 0, s>>>(table, tokens, norm, out, d, eps);
}

void conv(const float* x, Conv w, int pos, const float* addend, const float* residual,
          float* out, hipStream_t s, int batch) {
    if (batch == 1)
        inkling2_conv<<<grid(w.width), threads, 0, s>>>(x, w, pos, addend, residual, out);
    else
        inkling2_conv_batch<<<(w.width + 31) / 32, threads, 0, s>>>(x, w, pos, addend, residual, out, batch);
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

void attend(Attention a, bf16_t* out, float* partial, hipStream_t s, int batch) {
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
                   int batch, int top_k, hipStream_t s) {
    inkling2_group_experts<<<1, threads, 0, s>>>(ids, routes, counts, tiles, experts, batch, top_k);
}

void grouped_linear(const bf16_t* x, Packed w, const int* routes, const int* counts,
                    const int* tiles, float* out, int experts, int batch, int top_k,
                    bool broadcast, hipStream_t s) {
    const int total = batch * top_k, upper = experts + total / expert_tile;
    const dim3 blocks((w.rows + 31) / 32, total < upper ? total : upper);
    if (w.amax)
        inkling2_grouped_linear<true><<<blocks, 32, 0, s>>>(x, w, routes, counts, tiles, out, batch, top_k, broadcast);
    else
        inkling2_grouped_linear<false><<<blocks, 32, 0, s>>>(x, w, routes, counts, tiles, out, batch, top_k, broadcast);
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
