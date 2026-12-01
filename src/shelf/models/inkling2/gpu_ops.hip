#include <shelf/models/inkling2/gpu_ops.h>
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
    for (int step = threads / 2; step != 0; step /= 2) {
        if (lane < step) scratch[lane] += scratch[lane + step];
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}

__device__ void norm_row(const float* x, const bf16_t* norm, float* out, bf16_t* narrow, int d,
                         float eps, float* scratch) {
    float squares = 0;
    for (int i = threadIdx.x; i < d; i += threads) squares += x[i] * x[i];
    const float inv = rsqrtf(sum(squares, scratch) / d + eps);
    for (int i = threadIdx.x; i < d; i += threads) {
        const auto y = encode(x[i] * inv * value(norm[i]));
        if (narrow) narrow[i] = y;
        else out[i] = value(y);
    }
}

__global__ void inkling2_rms(const float* x, const bf16_t* norm, float* out, bf16_t* narrow, int d, float eps) {
    __shared__ float scratch[threads];
    norm_row(x, norm, out, narrow, d, eps, scratch);
}

__global__ void inkling2_mix(const float* stack, int n, const float* addend, const float* query,
                            float* mixed, const bf16_t* norm, bf16_t* out, int d, bool normalize, float eps) {
    __shared__ float scratch[threads], scores[stack_rows], inv[stack_rows];
    for (int j = 0; j < n; ++j) {
        const float* row = stack + static_cast<std::size_t>(j) * d;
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
            const float x = stack[static_cast<std::size_t>(j) * d + i]
                          + (addend && j == n - 1 ? addend[i] : 0.f);
            result += scores[j] * x;
        }
        mixed[i] = result;
    }
    if (norm) {
        __syncthreads();
        norm_row(mixed, norm, nullptr, out, d, eps, scratch);
    }
}

__global__ void inkling2_pair(const float* dest, const float* message, bf16_t* pair, int d) {
    __shared__ float scratch[threads];
    const float* x = blockIdx.x == 0 ? dest : message;
    float squares = 0;
    for (int i = threadIdx.x; i < d; i += threads) squares += x[i] * x[i];
    const float inv = rsqrtf(sum(squares, scratch) / d + 1e-6f);
    for (int i = threadIdx.x; i < d; i += threads) pair[blockIdx.x * d + i] = encode(x[i] * inv);
}

__global__ void inkling2_blend(float* dest, const float* message, Controller w,
                              const float* rank, bf16_t* out, int d, float eps) {
    __shared__ float scratch[threads];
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
    norm_row(dest, w.norm, nullptr, out, d, eps, scratch);
}

__global__ void inkling2_linear(const bf16_t* x, const bf16_t* w, float* out, int cols,
                               bool round, float cap) {
    __shared__ float scratch[threads];
    const auto* row = w + static_cast<std::size_t>(blockIdx.x) * cols;
    float dot = 0;
    for (int i = threadIdx.x; i < cols; i += threads) dot += value(x[i]) * value(row[i]);
    dot = sum(dot, scratch);
    if (threadIdx.x == 0) out[blockIdx.x] = cap ? soft(dot, cap) : (round ? bf(dot) : dot);
}

__global__ void inkling2_embed(const bf16_t* table, int token, float* out, int d) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < d) out[i] = value(table[static_cast<std::size_t>(token) * d + i]);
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

__global__ void inkling2_clip(float* x, const bf16_t* scale, int d, float threshold, float tau) {
    __shared__ float scratch[threads];
    x += blockIdx.x * d;
    scale += blockIdx.x * d;
    float squares = 0;
    for (int i = threadIdx.x; i < d; i += threads) {
        const float y = x[i] * value(scale[i]);
        squares += y * y;
    }
    const float gain = fminf(1.f, threshold / (sqrtf(sum(squares, scratch)) + 1e-6f));
    for (int i = threadIdx.x; i < d; i += threads)
        x[i] = bf(bf(x[i] * value(scale[i]) * gain) * tau);
}

__global__ void inkling2_cache(const float* x, bf16_t* dst, int dim, float threshold, float eps) {
    __shared__ float scratch[threads];
    x += blockIdx.x * dim;
    dst += blockIdx.x * dim;
    float squares = 0;
    for (int i = threadIdx.x; i < dim; i += threads) squares += x[i] * x[i];
    const float total = sum(squares, scratch);
    const float gain = threshold ? fminf(1.f, threshold / (sqrtf(total) + 1e-6f))
                                 : rsqrtf(total / dim + eps);
    for (int i = threadIdx.x; i < dim; i += threads) dst[i] = encode(x[i] * gain);
}

__global__ void inkling2_attention(Attention a, bf16_t* out) {
    __shared__ float scratch[threads], old_weight, new_weight, inv;
    const int head = blockIdx.x, i = threadIdx.x;
    const int kv = head / (a.q_heads / a.kv_heads), qoff = head * a.dim;
    const float q = i < a.dim ? a.q[qoff + i] : 0.f;
    const int begin = a.window ? max(0, a.position + 1 - a.window) : 0;
    float result = 0, maximum = a.sink[head], denominator = 1;
    for (int t = begin; t <= a.position; ++t) {
        const auto offset = (static_cast<std::size_t>(t % a.capacity) * a.kv_heads + kv) * a.dim;
        const float dot = sum(i < a.dim ? q * value(a.keys[offset + i]) : 0.f, scratch);
        if (i == 0) {
            const int lag = a.position - t;
            float relative = 0;
            if (lag < a.extent)
                for (int j = 0; j < a.d_rel; ++j)
                    relative += a.r[head * a.d_rel + j] * value(a.relative[j * a.extent + lag]);
            const float score = dot * rsqrtf(static_cast<float>(a.dim)) + bf(relative);
            const float next = fmaxf(maximum, score);
            old_weight = expf(maximum - next);
            new_weight = expf(score - next);
            denominator = denominator * old_weight + new_weight;
            maximum = next;
        }
        __syncthreads();
        if (i < a.dim) result = result * old_weight + new_weight * value(a.values[offset + i]);
        __syncthreads();
    }
    if (i == 0) inv = 1.f / denominator;
    __syncthreads();
    if (i < a.dim) out[qoff + i] = encode(result * inv * sigmoid(a.gate[qoff + i]));
}

__global__ void inkling2_route(const float* logits, const float* bias, int* ids, float* weights,
                              int experts, int top_k, float scale) {
    for (int s = 0; s < top_k; ++s) {
        int selected = -1;
        float best = -INFINITY;
        for (int e = 0; e < experts; ++e) {
            const float key = sigmoid(logits[e]) + bias[e];
            if (selected >= 0 && !(key > best)) continue;
            bool used = false;
            for (int j = 0; j < s; ++j) used |= ids[j] == e;
            if (!used) {
                best = key;
                selected = e;
            }
        }
        ids[s] = selected;
        const float logit = logits[selected];
        weights[s] = fminf(logit, 0.f) - log1pf(expf(-fabsf(logit)));
    }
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
    const int slot = blockIdx.y, expert = ids[slot];
    const auto row = static_cast<std::size_t>(expert) * w.rows + blockIdx.x;
    const float outer = w.amax ? w.amax[expert] / *w.denominator : 1.f;
    if (!broadcast) x += static_cast<std::size_t>(slot) * w.cols;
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

template <bool nv>
__global__ void inkling2_packed_linear_fast(const bf16_t* x, Packed w, const int* ids,
                                           float* out, bool broadcast) {
    __shared__ float scratch[threads];
    const int slot = blockIdx.y, expert = ids[slot];
    const int lane = threadIdx.x;
    const auto row = static_cast<std::size_t>(expert) * w.rows + blockIdx.x;
    constexpr int group = nv ? 16 : 32, packing = nv ? 2 : 1;
    const auto* codes = w.codes + row * (w.cols / packing);
    const auto* scales = w.scales + row * (w.cols / group);
    const float outer = nv ? w.amax[expert] / *w.denominator : 1.f;
    if (!broadcast) x += static_cast<std::size_t>(slot) * w.cols;
    float dot = 0;
    for (int i = lane; i < w.cols; i += threads) {
        const unsigned scale = scales[i / group];
        float decoded;
        if constexpr (nv) {
            const unsigned code = codes[i / 2] >> (4 * (lane & 1));
            const auto magnitude = (0xc8643210u >> (4 * (code & 7u))) & 15u;
            const float fp4 = copysignf(0.5f * magnitude, (code & 8u) ? -1.f : 1.f);
            decoded = (fp4 * fast_e4m3(scale)) * outer;
        } else {
            const unsigned bits = scale == 0 ? 0x00400000u : scale == 255 ? 0x7fc00000u : scale << 23;
            decoded = fast_e4m3(codes[i]) * __uint_as_float(bits);
        }
        dot += value(x[i]) * bf(decoded);
    }
    scratch[lane] = dot;
    __syncthreads();
    if (lane < 32) {
        dot = (dot + scratch[lane + 64]) + (scratch[lane + 32] + scratch[lane + 96]);
        for (int offset = 16; offset; offset /= 2) dot += __shfl_down(dot, offset, 32);
        if (lane == 0) out[slot * w.rows + blockIdx.x] = bf(dot);
    }
}

__global__ void inkling2_swiglu(const float* x, const float* routes, bf16_t* out, int width,
                               float gate_cap, float up_cap) {
    const int i = blockIdx.x * threads + threadIdx.x, s = blockIdx.y;
    if (i >= width) return;
    x += s * 2 * width;
    const float gate = x[2 * i], up = x[2 * i + 1];
    out[s * width + i] = encode(soft(gate, gate_cap) * sigmoid(gate) * soft(up, up_cap) * routes[s]);
}

__global__ void inkling2_combine(const float* x, float* out, int width, int top_k) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= width) return;
    float result = 0;
    for (int s = 0; s < top_k; ++s) result += x[s * width + i];
    out[i] = bf(result);
}

unsigned grid(int d) { return (static_cast<unsigned>(d) + threads - 1) / threads; }

__global__ void inkling2_finish_linear(float* x, int n, float cap) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n) x[i] = cap ? soft(x[i], cap) : bf(x[i]);
}

__global__ void inkling2_groups(std::uint32_t* rows, std::int32_t* tokens, int top, bool broadcast) {
    const int i = threadIdx.x;
    if (i < top) {
        rows[i] = 1;
        tokens[i * kernel::kExl3W16A16RowTile] = broadcast ? 0 : i;
    }
    if (i == top) rows[top] = top;
}

__global__ void inkling2_gather(const bf16_t* x, float* y, int n) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n) y[blockIdx.y * n + i] = value(x[blockIdx.y * kernel::kExl3W16A16RowTile * n + i]);
}

}

hipError_t exl_experts(const bf16_t* x, ExpertPlanes w, const int* ids, std::uint32_t* rows,
                       std::int32_t* tokens, bf16_t* grouped, float* out, int top,
                       bool broadcast, hipStream_t s) {
    inkling2_groups<<<1, threads, 0, s>>>(rows, tokens, top, broadcast);
    if (auto err = hipGetLastError(); err != hipSuccess) return err;
    kernel::Exl3GemmArgs args{};
    args.trellis = w.trellis; args.suh = w.suh; args.svh = w.svh;
    args.k = args.input_row_stride = w.k;
    args.out_features = args.output_row_stride = w.n;
    args.input = x; args.output = grouped; args.ka = 4;
    args.group_rows = rows; args.group_count = rows + top;
    args.group_expert = reinterpret_cast<const std::uint32_t*>(ids);
    args.row_token = tokens;
    args.trellis_batch_stride = static_cast<std::uint64_t>(w.k) * w.n / 2;
    args.suh_batch_stride = 2 * w.k; args.svh_batch_stride = 2 * w.n;
    auto err = kernel::launch_exl3_mul24_grouped(args, 1, w.n / kernel::kExl3W16A16OutBlock, top, s);
    if (err != hipSuccess) return err;
    inkling2_gather<<<dim3(grid(w.n), top), threads, 0, s>>>(grouped, out, w.n);
    return hipGetLastError();
}

void finish_linear(float* x, int n, float cap, hipStream_t s) {
    inkling2_finish_linear<<<grid(n), threads, 0, s>>>(x, n, cap);
}

void rms(const float* x, const bf16_t* norm, float* out, int d, float eps, hipStream_t s) {
    inkling2_rms<<<1, threads, 0, s>>>(x, norm, out, nullptr, d, eps);
}

void rms(const float* x, const bf16_t* norm, bf16_t* out, int d, float eps, hipStream_t s) {
    inkling2_rms<<<1, threads, 0, s>>>(x, norm, nullptr, out, d, eps);
}

void mix(const float* stack, int n, const float* addend, const float* query,
         float* mixed, const bf16_t* norm, bf16_t* out, int d, bool normalize, float eps, hipStream_t s) {
    inkling2_mix<<<1, threads, 0, s>>>(stack, n, addend, query, mixed, norm, out, d, normalize, eps);
}

void blend(float* dest, const float* message, Controller w, bf16_t* pair, float* rank,
           bf16_t* out, int d, float eps, hipStream_t s) {
    inkling2_pair<<<2, threads, 0, s>>>(dest, message, pair, d);
    linear(pair, w.down, rank, Config::gate_rank, 2 * d, true, 0, s);
    inkling2_blend<<<1, threads, 0, s>>>(dest, message, w, rank, out, d, eps);
}

void linear(const bf16_t* x, const bf16_t* w, float* out, int rows, int cols, bool round,
            float softcap, hipStream_t s) {
    inkling2_linear<<<rows, threads, 0, s>>>(x, w, out, cols, round, softcap);
}

void embed(const bf16_t* table, int token, float* out, int d, hipStream_t s) {
    inkling2_embed<<<grid(d), threads, 0, s>>>(table, token, out, d);
}

void conv(const float* x, Conv w, int pos, const float* addend, const float* residual,
          float* out, hipStream_t s) {
    inkling2_conv<<<grid(w.width), threads, 0, s>>>(x, w, pos, addend, residual, out);
}

void clip(float* x, const bf16_t* scale, int heads, int d, float threshold,
          float tau, hipStream_t s) {
    inkling2_clip<<<heads, threads, 0, s>>>(x, scale, d, threshold, tau);
}

void cache(const float* x, bf16_t* dst, int heads, int dim, float threshold, float eps, hipStream_t s) {
    inkling2_cache<<<heads, threads, 0, s>>>(x, dst, dim, threshold, eps);
}

void attend(Attention a, bf16_t* out, hipStream_t s) {
    inkling2_attention<<<a.q_heads, threads, 0, s>>>(a, out);
}

void route(const float* logits, const float* bias, int* ids, float* weights,
           int experts, int top_k, float scale, hipStream_t s) {
    inkling2_route<<<1, 1, 0, s>>>(logits, bias, ids, weights, experts, top_k, scale);
}

void packed_linear(const bf16_t* x, Packed w, const int* ids, float* out, int top_k,
                    bool broadcast, hipStream_t s, bool fast) {
    const dim3 grid(w.rows, top_k);
    if (!fast) inkling2_packed_linear<<<grid, threads, 0, s>>>(x, w, ids, out, broadcast);
    else if (w.amax) inkling2_packed_linear_fast<true><<<grid, threads, 0, s>>>(x, w, ids, out, broadcast);
    else inkling2_packed_linear_fast<false><<<grid, threads, 0, s>>>(x, w, ids, out, broadcast);
}

void unpack_row(Packed w, int expert, int row, bf16_t* out, hipStream_t s) {
    inkling2_unpack<<<grid(w.cols), threads, 0, s>>>(w, expert, row, out);
}

void swiglu(const float* x, const float* routes, bf16_t* out, int d, int top_k,
            float gate_cap, float up_cap, hipStream_t s) {
    inkling2_swiglu<<<dim3(grid(d), top_k), threads, 0, s>>>(x, routes, out, d, gate_cap, up_cap);
}

void combine(const float* x, float* out, int d, int top_k, hipStream_t s) {
    inkling2_combine<<<grid(d), threads, 0, s>>>(x, out, d, top_k);
}

}
