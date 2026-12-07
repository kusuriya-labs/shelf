#include <shelf/models/inkling2/dspark.h>
#include <shelf/core/gpu/staged_upload.h>
#include <shelf/io/safetensors_reader.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

namespace shelf::inkling2 {
namespace {

constexpr int threads = 256;
constexpr int hidden = DSpark::hidden, block = DSpark::block, rank = DSpark::rank, head_dim = DSpark::head_dim;
constexpr int q_width = DSpark::q_heads * head_dim, kv_width = DSpark::kv_heads * head_dim;
constexpr int qkv_width = q_width + 2 * kv_width, intermediate = 9216, ctx_width = 2 * kv_width;
constexpr float eps = 1e-6f, rope_theta = 1e6f;
constexpr int window = 1024, vocab_blocks_per = 64;

Status invalid(const char* message) {
    return Status::invalid_argument(message, __FILE__, __LINE__);
}

Status hip_status(hipError_t result, const char* operation) {
    return result == hipSuccess ? Status::make_ok()
                                : Status::hip_error(operation, hipGetErrorString(result), __FILE__, __LINE__);
}

__device__ float value(bf16_t x) { return __uint_as_float(static_cast<unsigned>(x.data) << 16); }

__device__ bf16_t encode(float x) {
    const unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return {0x7fc0u};
    return {static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16)};
}

__device__ float rd(float x) { return value(encode(x)); }

__device__ float block_sum(float x, float* scratch) {
    #pragma unroll
    for (int step = 16; step; step >>= 1) x += __shfl_xor(x, step, 32);
    __syncthreads();
    if (!(threadIdx.x & 31)) scratch[threadIdx.x / 32] = x;
    __syncthreads();
    float total = 0.f;
    for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w) total += scratch[w];
    return total;
}

// x: BF16 rows (embedding of the anchor, then the mask embedding); the first row goes through the target's embed norm.
__global__ void dspark_embed(const bf16_t* embedding, const bf16_t* embed_norm, const bf16_t* mask, bf16_t* x) {
    __shared__ float scratch[threads / 32];
    const int row = blockIdx.x;
    if (row) {
        for (int i = threadIdx.x; i < hidden; i += threads) x[row * hidden + i] = mask[i];
        return;
    }
    float squares = 0.f;
    for (int i = threadIdx.x; i < hidden; i += threads) squares += value(embedding[i]) * value(embedding[i]);
    const float scale = rsqrtf(block_sum(squares, scratch) / hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += threads) x[i] = encode(value(embedding[i]) * scale * value(embed_norm[i]));
}

__global__ void dspark_embed_int8_w32(const std::int8_t* codes, const fp16_t* scales,
                                      const bf16_t* embed_norm, const bf16_t* mask, bf16_t* x) {
    __shared__ float scratch[threads / 32];
    const int row = blockIdx.x;
    if (row) {
        for (int i = threadIdx.x; i < hidden; i += threads) x[row * hidden + i] = mask[i];
        return;
    }
    float squares = 0.f;
    for (int i = threadIdx.x; i < hidden; i += threads) {
        const float v = static_cast<float>(codes[i]) * static_cast<float>(scales[i >> 5].value);
        squares += v * v;
    }
    const float scale = rsqrtf(block_sum(squares, scratch) / hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += threads) {
        const float v = static_cast<float>(codes[i]) * static_cast<float>(scales[i >> 5].value);
        x[i] = encode(v * scale * value(embed_norm[i]));
    }
}

// First layer: residual = x, h = rms(x). Later layers: s = x + residual, residual = bf16(s), h = rms(s).
template <bool first>
__global__ void dspark_add_rms(const float* x_f, const bf16_t* x_b, bf16_t* residual, const float* weight, bf16_t* h) {
    __shared__ float scratch[threads / 32];
    const int row = blockIdx.x;
    float squares = 0.f, s[hidden / threads];
    #pragma unroll
    for (int k = 0; k < hidden / threads; ++k) {
        const int i = threadIdx.x + k * threads, at = row * hidden + i;
        s[k] = first ? value(x_b[at]) : x_f[at] + value(residual[at]);
        squares += s[k] * s[k];
    }
    const float scale = rsqrtf(block_sum(squares, scratch) / hidden + eps);
    #pragma unroll
    for (int k = 0; k < hidden / threads; ++k) {
        const int i = threadIdx.x + k * threads, at = row * hidden + i;
        if (first) residual[at] = x_b[at]; else residual[at] = encode(s[k]);
        h[at] = encode(s[k] * scale * weight[i]);
    }
}

__device__ float rope_pair(float self, float partner, bool low, float angle) {
    return low ? self * cosf(angle) - partner * sinf(angle) : self * cosf(angle) + partner * sinf(angle);
}

// Heads 0..23: q, 24..31: k (norm, RoPE), 32..39: v. Block rows live at key / value rows [T, T + 8).
__global__ void dspark_qk(const float* qkv, const float* q_norm, const float* k_norm, const float* inv_freq, int c,
                          int T, bf16_t* query, bf16_t* key, bf16_t* value_out) {
    __shared__ float scratch[head_dim / 32], rotated[head_dim];
    const int head = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const float x = qkv[row * qkv_width + head * head_dim + i];
    if (head >= DSpark::q_heads + DSpark::kv_heads) {
        value_out[(T + row) * kv_width + (head - DSpark::q_heads - DSpark::kv_heads) * head_dim + i] = encode(x);
        return;
    }
    const bool is_q = head < DSpark::q_heads;
    const float scale = rsqrtf(block_sum(x * x, scratch) / head_dim + eps);
    const float y = rd(x * scale * (is_q ? q_norm : k_norm)[i]);
    rotated[i] = y;
    __syncthreads();
    const bool low = i < head_dim / 2;
    const float angle = static_cast<float>(c + row) * inv_freq[i % (head_dim / 2)];
    const float out = rope_pair(y, rotated[low ? i + head_dim / 2 : i - head_dim / 2], low, angle);
    if (is_q) query[(row * DSpark::q_heads + head) * head_dim + i] = encode(out);
    else key[(T + row) * kv_width + (head - DSpark::q_heads) * head_dim + i] = encode(out);
}

__global__ __launch_bounds__(128) void dspark_attention(const bf16_t* query, const bf16_t* key, const bf16_t* value_in,
                                                       int c, int T, int window_size, bf16_t* out) {
    __shared__ float maxima[4], sums[4], partial[4][head_dim];
    const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int kv = head / (DSpark::q_heads / DSpark::kv_heads);
    const int low = window_size ? max(0, c - window_size) : 0, context = c - low, keys = context + block;
    float q[4], accumulator[4] = {0.f, 0.f, 0.f, 0.f}, maximum = -INFINITY, denominator = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) q[j] = value(query[(row * DSpark::q_heads + head) * head_dim + lane * 4 + j]);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    for (int id = wave; id < keys; id += 4) {
        const int position = id < context ? low + id : T + (id - context);
        const bf16_t* k = key + position * kv_width + kv * head_dim + lane * 4;
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dot += q[j] * value(k[j]);
        #pragma unroll
        for (int step = 16; step; step >>= 1) dot += __shfl_xor(dot, step, 32);
        const float score = dot * scale, next = fmaxf(maximum, score);
        const float previous = maximum == -INFINITY ? 0.f : expf(maximum - next), weight = expf(score - next);
        const bf16_t* v = value_in + position * kv_width + kv * head_dim + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) accumulator[j] = accumulator[j] * previous + weight * value(v[j]);
        denominator = denominator * previous + weight;
        maximum = next;
    }
    if (!lane) {
        maxima[wave] = maximum;
        sums[wave] = denominator;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) partial[wave][lane * 4 + j] = accumulator[j];
    __syncthreads();
    const int i = threadIdx.x;
    const float global = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    float total = 0.f, result = 0.f;
    for (int w = 0; w < 4; ++w) {
        const float weight = maxima[w] == -INFINITY ? 0.f : expf(maxima[w] - global);
        total += weight * sums[w];
        result += weight * partial[w][i];
    }
    out[(row * DSpark::q_heads + head) * head_dim + i] = encode(result / total);
}

__global__ void dspark_swiglu(const float* gate_up, bf16_t* act) {
    const int i = blockIdx.x * threads + threadIdx.x, row = blockIdx.y;
    if (i >= intermediate) return;
    const float g = gate_up[row * 2 * intermediate + i], u = gate_up[row * 2 * intermediate + intermediate + i];
    act[row * intermediate + i] = encode(g / (1.f + expf(-g)) * u);
}

// taps [rows][4][hidden] BF16 -> u = rms(sum_j alpha[j] * tap_j) * weight, BF16.
__global__ void dspark_mix(const bf16_t* taps, const float* alpha, const float* weight, bf16_t* u) {
    __shared__ float scratch[threads / 32];
    const int row = blockIdx.x;
    float squares = 0.f, m[hidden / threads];
    #pragma unroll
    for (int k = 0; k < hidden / threads; ++k) {
        const int i = threadIdx.x + k * threads;
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < DSpark::taps; ++j) sum += value(taps[(row * DSpark::taps + j) * hidden + i]) * alpha[j];
        m[k] = sum;
        squares += sum * sum;
    }
    const float scale = rsqrtf(block_sum(squares, scratch) / hidden + eps);
    #pragma unroll
    for (int k = 0; k < hidden / threads; ++k) {
        const int i = threadIdx.x + k * threads;
        u[row * hidden + i] = encode(m[k] * scale * weight[i]);
    }
}

// Context K/V: kv [rows][2048] (k then v). Position `first + row` indexes the cache directly.
__global__ void dspark_ctx_kv(const float* kv, const float* k_norm, const float* inv_freq, int first, bf16_t* key,
                              bf16_t* value_out) {
    __shared__ float scratch[head_dim / 32], rotated[head_dim];
    const int head = blockIdx.x, row = blockIdx.y, i = threadIdx.x, position = first + row;
    const float x = kv[row * ctx_width + head * head_dim + i];
    if (head >= DSpark::kv_heads) {
        value_out[position * kv_width + (head - DSpark::kv_heads) * head_dim + i] = encode(x);
        return;
    }
    const float scale = rsqrtf(block_sum(x * x, scratch) / head_dim + eps);
    const float y = rd(x * scale * k_norm[i]);
    rotated[i] = y;
    __syncthreads();
    const bool low = i < head_dim / 2;
    const float angle = static_cast<float>(position) * inv_freq[i % (head_dim / 2)];
    key[position * kv_width + head * head_dim + i] =
        encode(rope_pair(y, rotated[low ? i + head_dim / 2 : i - head_dim / 2], low, angle));
}

// context[i] = [hid_i, f] @ w_ctx + bias for the 7 mask rows. hid: [8][hidden] BF16 (row 0 unused).
__global__ void dspark_markov_context(const bf16_t* hid, const bf16_t* feature, const float* w_ctx, const float* bias,
                                      float* context) {
    __shared__ float input[2 * hidden];
    __shared__ float parts[4][64];
    const int row = blockIdx.x, column = blockIdx.y * 64 + threadIdx.x % 64, slice = threadIdx.x / 64;
    for (int k = threadIdx.x; k < hidden; k += threads) {
        input[k] = value(hid[(row + 1) * hidden + k]);
        input[hidden + k] = value(feature[k]);
    }
    __syncthreads();
    float sum = 0.f;
    for (int k = slice; k < 2 * hidden; k += 4) sum += input[k] * w_ctx[k * 3 * rank + column];
    parts[slice][threadIdx.x % 64] = sum;
    __syncthreads();
    if (slice == 0) context[row * 3 * rank + column] = ((parts[0][threadIdx.x] + parts[1][threadIdx.x]) + (parts[2][threadIdx.x] + parts[3][threadIdx.x])) + bias[column];
}

// One Markov step: state / latent update. tokens[step] is the previous token.
__global__ void dspark_gate(const float* context, const bf16_t* w1, const std::uint32_t* tokens, const float* w_rec,
                            bf16_t* state, bf16_t* latent) {
    __shared__ float joined[2 * rank];
    const int t = threadIdx.x;
    joined[t] = value(state[t]);
    joined[rank + t] = value(w1[static_cast<std::size_t>(tokens[0]) * rank + t]);
    __syncthreads();
    float raw[3] = {context[t], context[rank + t], context[2 * rank + t]};
    for (int k = 0; k < 2 * rank; ++k) {
        const float x = joined[k];
        #pragma unroll
        for (int g = 0; g < 3; ++g) raw[g] += x * w_rec[k * 3 * rank + g * rank + t];
    }
    float gate = rd(raw[0]);
    gate = rd(1.f / (1.f + expf(-gate)));
    const float candidate = rd(tanhf(rd(raw[1])));
    const float previous = joined[t];
    state[t] = encode(rd(gate * previous) + rd(rd(1.f - gate) * candidate));
    latent[t] = encode(tanhf(rd(raw[2])));
}

// Per 64-row chunk of the vocabulary: lg = bf16(cap tanh(bf16(base + bf16(latent . fold_w + fold_b))) / cap)),
// keeps (max, lowest index, sum of exp(lg - max)).
__global__ __launch_bounds__(threads) void dspark_bias(const float* base, const bf16_t* latent, const bf16_t* fold_w,
                                                      const bf16_t* fold_b, int vocab, float cap, float* partial) {
    __shared__ float vector[rank], best[threads / 32], best_index[threads / 32], sum[threads / 32];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    vector[threadIdx.x] = value(latent[threadIdx.x]);
    __syncthreads();
    float maximum = -INFINITY, denominator = 0.f;
    int index = 0;
    for (int r = wave; r < vocab_blocks_per; r += threads / 32) {
        const int v = blockIdx.x * vocab_blocks_per + r;
        float lg = -INFINITY;
        if (v < vocab) {
            const uint4 packed = *reinterpret_cast<const uint4*>(fold_w + static_cast<std::size_t>(v) * rank + lane * 8);
            const unsigned words[4] = {packed.x, packed.y, packed.z, packed.w};
            float dot = 0.f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                dot += __uint_as_float(words[w] << 16) * vector[lane * 8 + 2 * w];
                dot += __uint_as_float(words[w] & 0xffff0000u) * vector[lane * 8 + 2 * w + 1];
            }
            #pragma unroll
            for (int step = 16; step; step >>= 1) dot += __shfl_xor(dot, step, 32);
            const float bias = rd(dot + value(fold_b[v]));
            const float z = rd(base[v] + bias);
            lg = rd(cap * tanhf(z / cap));
        }
        if (lg > maximum) {
            denominator = denominator * (maximum == -INFINITY ? 0.f : expf(maximum - lg)) + 1.f;
            maximum = lg;
            index = v;
        } else if (lg != -INFINITY) {
            denominator += expf(lg - maximum);
        }
    }
    if (!lane) {
        best[wave] = maximum;
        best_index[wave] = static_cast<float>(index);
        sum[wave] = denominator;
    }
    __syncthreads();
    if (threadIdx.x) return;
    float m = -INFINITY, d = 0.f;
    int at = 0;
    for (int w = 0; w < threads / 32; ++w) {
        const int candidate = static_cast<int>(best_index[w]);
        if (best[w] > m || (best[w] == m && candidate < at)) {
            d = d * (m == -INFINITY ? 0.f : expf(m - best[w])) + sum[w];
            m = best[w];
            at = candidate;
        } else if (best[w] != -INFINITY) {
            d += sum[w] * expf(best[w] - m);
        }
    }
    partial[blockIdx.x * 3] = m;
    partial[blockIdx.x * 3 + 1] = static_cast<float>(at);
    partial[blockIdx.x * 3 + 2] = d;
}

__global__ void dspark_pick(const float* partial, int blocks, std::uint32_t* tokens, float* confidence) {
    __shared__ float maxima[threads], indices[threads], sums[threads];
    float m = -INFINITY, d = 0.f;
    int at = 0;
    for (int b = threadIdx.x; b < blocks; b += threads) {
        const float value_m = partial[b * 3];
        const int candidate = static_cast<int>(partial[b * 3 + 1]);
        if (value_m > m || (value_m == m && candidate < at)) {
            d = d * (m == -INFINITY ? 0.f : expf(m - value_m)) + partial[b * 3 + 2];
            m = value_m;
            at = candidate;
        } else if (value_m != -INFINITY) {
            d += partial[b * 3 + 2] * expf(value_m - m);
        }
    }
    maxima[threadIdx.x] = m;
    indices[threadIdx.x] = static_cast<float>(at);
    sums[threadIdx.x] = d;
    __syncthreads();
    if (threadIdx.x) return;
    float best = -INFINITY, denominator = 0.f;
    int index = 0;
    for (int t = 0; t < threads; ++t) {
        const int candidate = static_cast<int>(indices[t]);
        if (maxima[t] > best || (maxima[t] == best && candidate < index)) {
            denominator = denominator * (best == -INFINITY ? 0.f : expf(best - maxima[t])) + sums[t];
            best = maxima[t];
            index = candidate;
        } else if (maxima[t] != -INFINITY) {
            denominator += sums[t] * expf(maxima[t] - best);
        }
    }
    tokens[1] = static_cast<std::uint32_t>(index);
    confidence[0] = 1.f / denominator;
}

__global__ void dspark_fold(const float* product, bf16_t* fold, int vocab, int first, int count) {
    const int v = blockIdx.x * threads + threadIdx.x;
    if (v < vocab)
        for (int k = 0; k < count; ++k) fold[static_cast<std::size_t>(v) * rank + first + k] = encode(product[k * vocab + v]);
}

__global__ void dspark_fold_bias(const float* product, bf16_t* bias, int vocab) {
    const int v = blockIdx.x * threads + threadIdx.x;
    if (v < vocab) bias[v] = encode(product[v]);
}

float bf16_value(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16;
    float x;
    std::memcpy(&x, &word, sizeof(x));
    return x;
}

std::uint16_t round_bf16(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

}

Result<DSpark> DSpark::load(const std::string& dir, const ModelWeights& target, gpu::GpuArena& arena,
                            std::size_t max_positions, hipStream_t stream) {
    const auto& c = target.config();
    if (c.exl3 || c.hidden != hidden || target.lm_head().bf16.data<bf16_t>() == nullptr)
        return Status::unsupported("inkling2: DSpark needs the BF16 target head", __FILE__, __LINE__);
    auto file = io::SafetensorsReader::open((std::filesystem::path(dir) / "mtp.safetensors").string());
    if (!file.ok()) return file.status();
    auto device = gpu::ScopedDevice::create(arena.device());
    if (!device.ok()) return device.status();
    DSpark out;
    out.target_ = &target;
    out.stream_ = stream;
    out.positions_ = static_cast<int>(max_positions);
    out.vocab_ = static_cast<int>(c.unpadded_vocab);
    out.cap_ = c.logit_softcap;
    const int rows_cap = static_cast<int>(std::min<std::size_t>(max_positions, 2048));
    auto bytes_of = [&](const std::string& name, std::size_t expect) -> Result<std::span<const std::byte>> {
        std::size_t size = 0;
        auto data = file.value().tensor_data(name, size);
        if (!data.ok()) return data.status().with_context(name);
        if (expect && size != expect) return invalid("inkling2: unexpected DSpark tensor size").with_context(name);
        return std::span(static_cast<const std::byte*>(data.value()), size);
    };
    auto allocate = [&](std::size_t bytes) -> Result<void*> {
        auto view = arena.allocate_aligned(bytes, 64);
        if (!view.ok()) return view.status();
        return view.value().data();
    };
    // Concatenates BF16 tensors row-wise into one device matrix.
    gpu::ScopedStagedH2DUploader upload_scope;
    auto matrix = [&](std::initializer_list<std::pair<std::string, std::size_t>> parts) -> Result<const bf16_t*> {
        std::size_t total = 0;
        for (const auto& [name, bytes] : parts) total += bytes;
        auto memory = allocate(total);
        if (!memory.ok()) return memory.status();
        std::size_t offset = 0;
        for (const auto& [name, bytes] : parts) {
            auto data = bytes_of(name, bytes);
            if (!data.ok()) return data.status();
            auto status = gpu::staged_upload_h2d(
                static_cast<std::byte*>(memory.value()) + offset, data.value().data(), bytes,
                stream).with_context("inkling2 DSpark upload");
            if (!status.ok()) return status;
            offset += bytes;
        }
        return static_cast<const bf16_t*>(memory.value());
    };
    auto floats = [&](const std::string& name, std::size_t count, bool transposed_from = false,
                      std::size_t rows = 0, std::size_t first_column = 0, std::size_t columns = 0) -> Result<const float*> {
        auto data = bytes_of(name, 0);
        if (!data.ok()) return data.status();
        const auto* bits = reinterpret_cast<const std::uint16_t*>(data.value().data());
        std::vector<float> host(count);
        if (!transposed_from) {
            if (data.value().size() != count * 2) return invalid("inkling2: unexpected DSpark vector").with_context(name);
            for (std::size_t i = 0; i < count; ++i) host[i] = bf16_value(bits[i]);
        } else {
            const std::size_t width = data.value().size() / 2 / rows;
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t k = 0; k < columns; ++k) host[k * rows + r] = bf16_value(bits[r * width + first_column + k]);
        }
        auto memory = allocate(count * sizeof(float));
        if (!memory.ok()) return memory.status();
        auto status = hip_status(hipMemcpy(memory.value(), host.data(), count * sizeof(float), hipMemcpyHostToDevice),
                                 "inkling2 DSpark upload");
        if (!status.ok()) return status;
        return static_cast<const float*>(memory.value());
    };
    constexpr std::size_t H2 = 2, hh = hidden;
    for (int l = 0; l < layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& layer = out.layer_[l];
        auto qkv = matrix({{p + "self_attn.q_proj.weight", q_width * hh * H2}, {p + "self_attn.k_proj.weight", kv_width * hh * H2},
                           {p + "self_attn.v_proj.weight", kv_width * hh * H2}});
        auto kv = matrix({{p + "self_attn.k_proj_ctx.weight", kv_width * hh * H2}, {p + "self_attn.v_proj_ctx.weight", kv_width * hh * H2}});
        auto o = matrix({{p + "self_attn.o_proj.weight", hh * q_width * H2}});
        auto gate_up = matrix({{p + "mlp.gate_proj.weight", intermediate * hh * H2}, {p + "mlp.up_proj.weight", intermediate * hh * H2}});
        auto down = matrix({{p + "mlp.down_proj.weight", hh * intermediate * H2}});
        for (const auto* status : {&qkv, &kv, &o, &gate_up, &down})
            if (!status->ok()) return status->status();
        layer.qkv = qkv.value(); layer.kv_ctx = kv.value(); layer.o = o.value();
        layer.gate_up = gate_up.value(); layer.down = down.value();
        const std::array<std::pair<const float**, std::string>, 6> norms{{
            {&layer.in_ln, "input_layernorm.weight"}, {&layer.post_ln, "post_attention_layernorm.weight"},
            {&layer.dflare, "dflare_norm.weight"}, {&layer.q_norm, "self_attn.q_norm.weight"},
            {&layer.k_norm, "self_attn.k_norm.weight"}, {&layer.k_norm_ctx, "self_attn.k_norm_ctx.weight"}}};
        for (const auto& [slot, name] : norms) {
            auto vector = floats(p + name, name.starts_with("self_attn") ? head_dim : hidden);
            if (!vector.ok()) return vector.status();
            *slot = vector.value();
        }
        auto cache = allocate((max_positions + block) * kv_width * sizeof(bf16_t) * 2);
        if (!cache.ok()) return cache.status();
        layer.key = static_cast<bf16_t*>(cache.value());
        layer.value = layer.key + (max_positions + block) * kv_width;
    }
    auto norm = floats("norm.weight", hidden);
    auto m_norm = floats("markov_head.dflare_norm.weight", hidden);
    auto rnn_b = floats("markov_head.rnn_proj.bias", 3 * rank);
    auto w_rec = floats("markov_head.rnn_proj.weight", 2 * rank * 3 * rank, true, 3 * rank, 0, 2 * rank);
    auto w_ctx = floats("markov_head.rnn_proj.weight", 2 * hidden * 3 * rank, true, 3 * rank, 2 * rank, 2 * hidden);
    auto mask = matrix({{"mask_embed", hidden * H2}});
    auto w1 = matrix({{"markov_head.markov_w1.weight", std::size_t{201024} * rank * 2}});
    for (const auto* status : {&norm, &m_norm, &rnn_b, &w_rec, &w_ctx})
        if (!status->ok()) return status->status();
    if (!mask.ok()) return mask.status();
    if (!w1.ok()) return w1.status();
    out.norm_ = norm.value(); out.m_norm_ = m_norm.value(); out.rnn_b_ = rnn_b.value();
    out.w_rec_ = w_rec.value(); out.w_ctx_ = w_ctx.value(); out.mask_embed_ = mask.value(); out.w1_ = w1.value();
    // alpha = bf16(softmax(fuse_weight, -1)) [4][4]; inverse frequencies of the draft's RoPE.
    {
        auto data = bytes_of("fuse_weight", 16 * 2);
        if (!data.ok()) return data.status();
        const auto* bits = reinterpret_cast<const std::uint16_t*>(data.value().data());
        std::array<float, 16> alpha{};
        for (int r = 0; r < 4; ++r) {
            float maximum = -INFINITY, total = 0;
            for (int j = 0; j < 4; ++j) maximum = std::max(maximum, bf16_value(bits[r * 4 + j]));
            for (int j = 0; j < 4; ++j) total += std::exp(bf16_value(bits[r * 4 + j]) - maximum);
            for (int j = 0; j < 4; ++j)
                alpha[r * 4 + j] = bf16_value(round_bf16(std::exp(bf16_value(bits[r * 4 + j]) - maximum) / total));
        }
        auto memory = allocate(sizeof(alpha) + 64 * sizeof(float));
        if (!memory.ok()) return memory.status();
        std::array<float, 16 + 64> host{};
        std::copy(alpha.begin(), alpha.end(), host.begin());
        for (int i = 0; i < 64; ++i) host[16 + i] = static_cast<float>(1.0 / std::pow(static_cast<double>(rope_theta), 2.0 * i / head_dim));
        auto status = hip_status(hipMemcpy(memory.value(), host.data(), sizeof(host), hipMemcpyHostToDevice), "inkling2 DSpark upload");
        if (!status.ok()) return status;
        out.alpha_ = static_cast<const float*>(memory.value());
        out.inv_freq_ = out.alpha_ + 16;
    }
    // fold = target head x hidden_out, BF16: logits bias = fold_w . latent + fold_b.
    {
        auto data = bytes_of("markov_head.hidden_out.weight", hidden * rank * 2);
        auto bias_data = bytes_of("markov_head.hidden_out.bias", hidden * 2);
        if (!data.ok()) return data.status();
        if (!bias_data.ok()) return bias_data.status();
        const auto* weight = reinterpret_cast<const std::uint16_t*>(data.value().data());
        std::vector<std::uint16_t> transposed(rank * hidden);
        for (int d = 0; d < hidden; ++d)
            for (int k = 0; k < rank; ++k) transposed[k * hidden + d] = weight[d * rank + k];
        auto columns = allocate(transposed.size() * 2 + hidden * 2);
        auto fold_w = allocate(static_cast<std::size_t>(out.vocab_) * rank * 2);
        auto fold_b = allocate(static_cast<std::size_t>(out.vocab_) * 2);
        auto product = allocate(std::size_t{32} * out.vocab_ * sizeof(float));
        for (const auto* status : {&columns, &fold_w, &fold_b, &product})
            if (!status->ok()) return status->status();
        auto status = gpu::staged_upload_h2d_blocking(
            columns.value(), transposed.data(), transposed.size() * 2, stream)
            .with_context("inkling2 DSpark fold");
        if (status.ok()) {
            status = gpu::staged_upload_h2d_blocking(
                static_cast<std::byte*>(columns.value()) + transposed.size() * 2,
                bias_data.value().data(), hidden * 2, stream)
                .with_context("inkling2 DSpark fold");
        }
        if (!status.ok()) return status;
        const auto* head = target.lm_head().bf16.data<bf16_t>();
        const auto* xs = static_cast<const bf16_t*>(columns.value());
        for (int k = 0; k < rank; k += 32) {
            status = hip_status(gpu_ops::linear(xs + static_cast<std::size_t>(k) * hidden, head, static_cast<float*>(product.value()),
                                                out.vocab_, hidden, true, 0.f, stream, 32), "inkling2 DSpark fold");
            if (!status.ok()) return status;
            dspark_fold<<<(out.vocab_ + threads - 1) / threads, threads, 0, stream>>>(
                static_cast<const float*>(product.value()), static_cast<bf16_t*>(fold_w.value()), out.vocab_, k, 32);
        }
        status = hip_status(gpu_ops::linear(xs + static_cast<std::size_t>(rank) * hidden, head, static_cast<float*>(product.value()),
                                            out.vocab_, hidden, true, 0.f, stream, 1), "inkling2 DSpark fold bias");
        if (!status.ok()) return status;
        dspark_fold_bias<<<(out.vocab_ + threads - 1) / threads, threads, 0, stream>>>(
            static_cast<const float*>(product.value()), static_cast<bf16_t*>(fold_b.value()), out.vocab_);
        out.fold_w_ = static_cast<const bf16_t*>(fold_w.value());
        out.fold_b_ = static_cast<const bf16_t*>(fold_b.value());
    }
    // work buffers
    auto& w = out.work_;
    const std::size_t rows = rows_cap;
    const std::size_t vocab_blocks = (out.vocab_ + vocab_blocks_per - 1) / vocab_blocks_per;
    std::size_t total = 0;
    std::vector<std::pair<void**, std::size_t>> slots;
    auto reserve = [&](auto*& pointer, std::size_t count) {
        slots.emplace_back(reinterpret_cast<void**>(&pointer), count * sizeof(*pointer));
    };
    reserve(w.x, block * hidden); reserve(w.h, std::max<std::size_t>(rows, block) * hidden); reserve(w.residual, block * hidden);
    reserve(w.attn, block * q_width); reserve(w.act, block * intermediate); reserve(w.query, block * q_width);
    reserve(w.feature, hidden); reserve(w.qkv, block * qkv_width); reserve(w.proj, block * hidden);
    reserve(w.gate_up, std::max<std::size_t>(block * 2 * intermediate, rows * ctx_width));
    reserve(w.context, drafts * 3 * rank); reserve(w.base, static_cast<std::size_t>(drafts) * out.vocab_);
    reserve(w.partial, vocab_blocks * 3); reserve(w.state, rank); reserve(w.latent, rank); reserve(w.token, block);
    reserve(w.confidence, block);
    for (const auto& slot : slots) total += (slot.second + 63) & ~std::size_t{63};
    auto memory = allocate(total);
    if (!memory.ok()) return memory.status();
    std::size_t offset = 0;
    for (const auto& slot : slots) {
        *slot.first = static_cast<std::byte*>(memory.value()) + offset;
        offset += (slot.second + 63) & ~std::size_t{63};
    }
    auto status = upload_scope.shutdown();
    if (!status.ok()) return status;
    status = hip_status(hipStreamSynchronize(stream), "inkling2 DSpark load");
    if (!status.ok()) return status;
    return out;
}

Status DSpark::append(const bf16_t* features, int rows, int first) {
    if (rows <= 0 || first < 0 || first + rows > positions_) return invalid("inkling2: DSpark append range");
    auto device = gpu::ScopedDevice::create(target_->device());
    if (!device.ok()) return device.status();
    const int chunk = static_cast<int>(std::min<std::size_t>(positions_, 2048));
    for (int base = 0; base < rows; base += chunk) {
        const int count = std::min(chunk, rows - base);
        for (int l = 0; l < layers; ++l) {
            const auto& layer = layer_[l];
            dspark_mix<<<count, threads, 0, stream_>>>(features + static_cast<std::size_t>(base) * taps * hidden,
                                                       alpha_ + l * taps, layer.dflare, work_.h);
            auto status = hip_status(gpu_ops::linear(work_.h, layer.kv_ctx, work_.gate_up, ctx_width, hidden, true, 0.f,
                                                     stream_, count), "inkling2 DSpark context projection");
            if (!status.ok()) return status;
            dspark_ctx_kv<<<dim3(2 * kv_heads, count), head_dim, 0, stream_>>>(work_.gate_up, layer.k_norm_ctx, inv_freq_,
                                                                               first + base, layer.key, layer.value);
        }
    }
    return hip_status(hipGetLastError(), "inkling2 DSpark append");
}

Status DSpark::propose(std::uint32_t anchor, int c, const bf16_t* previous, std::array<std::uint32_t, drafts>& tokens,
                       std::array<float, drafts>& confidence) {
    if (c < 1 || c + block > positions_ || anchor >= static_cast<std::uint32_t>(vocab_))
        return invalid("inkling2: DSpark propose position");
    auto device = gpu::ScopedDevice::create(target_->device());
    if (!device.ok()) return device.status();
    auto& w = work_;
    const int T = positions_;
    if (target_->embedding().encoding == weights::MatrixEncoding::Int8W32) {
        const std::size_t blocks = static_cast<std::size_t>(hidden >> 5);
        dspark_embed_int8_w32<<<block, threads, 0, stream_>>>(
            target_->embedding().codes.data<std::int8_t>() + static_cast<std::size_t>(anchor) * hidden,
            target_->embedding().scales.data<fp16_t>() + static_cast<std::size_t>(anchor) * blocks,
            target_->embed_norm(), mask_embed_, w.x);
    } else {
        dspark_embed<<<block, threads, 0, stream_>>>(target_->embedding().bf16.data<bf16_t>() + static_cast<std::size_t>(anchor) * hidden,
                                                     target_->embed_norm(), mask_embed_, w.x);
    }
    dspark_mix<<<1, threads, 0, stream_>>>(previous, alpha_ + layers * taps, m_norm_, w.feature);
    for (int l = 0; l < layers; ++l) {
        const auto& layer = layer_[l];
        if (!l) dspark_add_rms<true><<<block, threads, 0, stream_>>>(nullptr, w.x, w.residual, layer.in_ln, w.h);
        else dspark_add_rms<false><<<block, threads, 0, stream_>>>(w.proj, nullptr, w.residual, layer.in_ln, w.h);
        auto status = hip_status(gpu_ops::linear(w.h, layer.qkv, w.qkv, qkv_width, hidden, true, 0.f, stream_, block),
                                 "inkling2 DSpark qkv");
        if (!status.ok()) return status;
        dspark_qk<<<dim3(q_heads + 2 * kv_heads, block), head_dim, 0, stream_>>>(w.qkv, layer.q_norm, layer.k_norm, inv_freq_, c, T,
                                                                          w.query, layer.key, layer.value);
        dspark_attention<<<dim3(q_heads, block), 128, 0, stream_>>>(w.query, layer.key, layer.value, c, T,
                                                                    l == 0 || l == 2 ? window : 0, w.attn);
        status = hip_status(gpu_ops::linear(w.attn, layer.o, w.proj, hidden, q_width, true, 0.f, stream_, block),
                            "inkling2 DSpark o projection");
        if (!status.ok()) return status;
        dspark_add_rms<false><<<block, threads, 0, stream_>>>(w.proj, nullptr, w.residual, layer.post_ln, w.h);
        status = hip_status(gpu_ops::linear(w.h, layer.gate_up, w.gate_up, 2 * intermediate, hidden, true, 0.f, stream_, block),
                            "inkling2 DSpark gate up");
        if (!status.ok()) return status;
        dspark_swiglu<<<dim3((intermediate + threads - 1) / threads, block), threads, 0, stream_>>>(w.gate_up, w.act);
        status = hip_status(gpu_ops::linear(w.act, layer.down, w.proj, hidden, intermediate, true, 0.f, stream_, block),
                            "inkling2 DSpark down");
        if (!status.ok()) return status;
    }
    dspark_add_rms<false><<<block, threads, 0, stream_>>>(w.proj, nullptr, w.residual, norm_, w.h);
    dspark_markov_context<<<dim3(drafts, 3 * rank / 64), threads, 0, stream_>>>(w.h, w.feature, w_ctx_, rnn_b_, w.context);
    auto status = hip_status(gpu_ops::linear(w.h + hidden, target_->lm_head().bf16.data<bf16_t>(), w.base, vocab_, hidden,
                                             true, 0.f, stream_, drafts), "inkling2 DSpark base logits");
    if (!status.ok()) return status;
    status = hip_status(hipMemsetAsync(w.state, 0, rank * sizeof(bf16_t), stream_), "inkling2 DSpark state");
    if (!status.ok()) return status;
    status = hip_status(hipMemcpyAsync(w.token, &anchor, sizeof(anchor), hipMemcpyHostToDevice, stream_), "inkling2 DSpark anchor");
    if (!status.ok()) return status;
    const int blocks = (vocab_ + vocab_blocks_per - 1) / vocab_blocks_per;
    for (int i = 0; i < drafts; ++i) {
        dspark_gate<<<1, rank, 0, stream_>>>(w.context + i * 3 * rank, w1_, w.token + i, w_rec_, w.state, w.latent);
        dspark_bias<<<blocks, threads, 0, stream_>>>(w.base + static_cast<std::size_t>(i) * vocab_, w.latent, fold_w_, fold_b_,
                                                      vocab_, cap_, w.partial);
        dspark_pick<<<1, threads, 0, stream_>>>(w.partial, blocks, w.token + i, w.confidence + i);
    }
    status = hip_status(hipGetLastError(), "inkling2 DSpark propose");
    if (!status.ok()) return status;
    std::array<std::uint32_t, block> host_tokens{};
    status = hip_status(hipMemcpyAsync(host_tokens.data(), w.token, sizeof(host_tokens), hipMemcpyDeviceToHost, stream_), "inkling2 DSpark tokens");
    if (!status.ok()) return status;
    status = hip_status(hipMemcpyAsync(confidence.data(), w.confidence, sizeof(float) * drafts, hipMemcpyDeviceToHost, stream_),
                        "inkling2 DSpark confidence");
    if (!status.ok()) return status;
    status = hip_status(hipStreamSynchronize(stream_), "inkling2 DSpark propose");
    if (!status.ok()) return status;
    for (int i = 0; i < drafts; ++i) tokens[i] = host_tokens[i + 1];
    return Status::make_ok();
}

int DSpark::length(const std::array<float, drafts>& confidence, float theta) {
    float product = 1.f;
    int k = 0;
    for (; k < drafts; ++k) {
        product *= confidence[k];
        if (product < theta) break;
    }
    return std::max(1, k);
}

}
