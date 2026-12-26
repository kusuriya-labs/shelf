#include <shelf/models/muse_glimmer/qsa_sidecar.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace shelf::muse_glimmer {
namespace {

constexpr std::uint32_t kPageTokens = 16u;

struct SfqsaHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t num_global_layers;
    std::uint32_t hidden_size;
    std::uint32_t q_heads;
    std::uint32_t k_heads;
    std::uint32_t head_dim;
    std::uint32_t compress_ratio;
    std::uint32_t sink_blocks;
    std::uint32_t local_blocks;
    std::uint32_t budget_blocks;
    std::uint32_t reserved[4];
};
static_assert(sizeof(SfqsaHeader) == 64u);

float bf16_to_f32_host(bf16_t v) noexcept {
    std::uint32_t u = static_cast<std::uint32_t>(v.data) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void quantize_bf16_rows_i8(
    const bf16_t* src,
    std::size_t rows,
    std::size_t cols,
    std::int8_t* dst_i8,
    float* dst_scale) {
    for (std::size_t r = 0u; r < rows; ++r) {
        const bf16_t* row = src + r * cols;
        float amax = 0.0f;
        for (std::size_t c = 0u; c < cols; ++c) {
            amax = std::max(amax, std::fabs(bf16_to_f32_host(row[c])));
        }
        const float sc = std::max(amax / 127.0f, 1e-8f);
        const float inv = 1.0f / sc;
        dst_scale[r] = sc;
        std::int8_t* out = dst_i8 + r * cols;
        for (std::size_t c = 0u; c < cols; ++c) {
            const float qf = std::max(-127.0f, std::min(127.0f, std::rintf(bf16_to_f32_host(row[c]) * inv)));
            out[c] = static_cast<std::int8_t>(static_cast<int>(qf));
        }
    }
}

__device__ __forceinline__ float bf16_to_f32_qsa(bf16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v.data));
}

__global__ __launch_bounds__(256u)
void muse_qsa_prefill_hbar_kernel(
    const bf16_t* token_hidden,
    const bf16_t* input_layernorm,
    std::uint32_t hidden_size,
    float eps,
    std::uint32_t rows,
    bf16_t* out_norm_h) {
    const std::uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const std::uint32_t tid = threadIdx.x;
    const bf16_t* src = token_hidden + static_cast<std::size_t>(r) * hidden_size;
    bf16_t* dst = out_norm_h + static_cast<std::size_t>(r) * hidden_size;
    __shared__ float s_red[256];

    float acc = 0.0f;
    for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
        const float v = bf16_to_f32_qsa(src[d]);
        acc += v * v;
    }
    s_red[tid] = acc;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(hidden_size) + eps);
    for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
        const float v = bf16_to_f32_qsa(src[d]) * inv_rms * (1.0f + bf16_to_f32_qsa(input_layernorm[d]));
        dst[d] = bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
    }
}

__device__ __forceinline__ bool qsa_is_full_aligned_start(
    const std::uint32_t* row_slots,
    const std::uint32_t* row_positions,
    std::uint32_t rows,
    std::uint32_t r0,
    std::uint32_t max_sequences) {
    if (r0 + 3u >= rows) return false;
    const std::uint32_t slot = row_slots[r0];
    const std::uint32_t pos0 = row_positions[r0];
    return (slot < max_sequences) &&
           ((pos0 & 3u) == 0u) &&
           (row_slots[r0 + 1u] == slot) && (row_slots[r0 + 2u] == slot) && (row_slots[r0 + 3u] == slot) &&
           (row_positions[r0 + 1u] == pos0 + 1u) && (row_positions[r0 + 2u] == pos0 + 2u) &&
           (row_positions[r0 + 3u] == pos0 + 3u);
}

__global__ __launch_bounds__(256u)
void muse_qsa_prefill_k_blocks_i8_kernel(
    const bf16_t* norm_h,
    const std::int8_t* w_k_i8_layer,
    const float* w_k_sc_layer,
    const float* k_ln_layer,
    const std::uint32_t* row_slots,
    const std::uint32_t* row_positions,
    std::uint32_t rows,
    std::uint32_t global_layer_idx,
    std::uint32_t max_sequences,
    std::uint32_t max_blocks,
    std::int8_t* k_cache_i8,
    float* k_cache_scale) {
    const std::uint32_t b_idx = blockIdx.x;
    const std::uint32_t win_begin = b_idx * kMuseQsaCompressRatio;
    if (win_begin >= rows) return;
    const std::uint32_t win_end = min(rows, win_begin + kMuseQsaCompressRatio);
    std::uint32_t r0 = rows;
    for (std::uint32_t r = win_begin; r < win_end; ++r) {
        if (qsa_is_full_aligned_start(row_slots, row_positions, rows, r, max_sequences)) {
            r0 = r;
            break;
        }
    }
    if (r0 >= rows) return;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t slot = row_slots[r0];
    const std::uint32_t pos0 = row_positions[r0];
    const std::uint32_t blk = pos0 >> 2u;
    if (blk >= max_blocks) return;

    __shared__ alignas(16) std::int8_t s_hi8[kMuseQsaHiddenSize];
    __shared__ float s_wmax[8];
    __shared__ float s_val[128];
    __shared__ float s_red[128];

    const bf16_t* h0 = norm_h + static_cast<std::size_t>(r0 + 0u) * kMuseQsaHiddenSize;
    const bf16_t* h1 = norm_h + static_cast<std::size_t>(r0 + 1u) * kMuseQsaHiddenSize;
    const bf16_t* h2 = norm_h + static_cast<std::size_t>(r0 + 2u) * kMuseQsaHiddenSize;
    const bf16_t* h3 = norm_h + static_cast<std::size_t>(r0 + 3u) * kMuseQsaHiddenSize;

    float lmax = 0.0f;
    for (std::uint32_t k = tid; k < kMuseQsaHiddenSize; k += 256u) {
        const float hv = 0.25f * (bf16_to_f32_qsa(h0[k]) + bf16_to_f32_qsa(h1[k]) +
                                  bf16_to_f32_qsa(h2[k]) + bf16_to_f32_qsa(h3[k]));
        lmax = fmaxf(lmax, fabsf(hv));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) s_wmax[wave] = lmax;
    __syncthreads();
    float amax = 0.0f;
    #pragma unroll
    for (std::uint32_t wi = 0u; wi < 8u; ++wi) amax = fmaxf(amax, s_wmax[wi]);
    const float h_sc = fmaxf(amax / 127.0f, 1e-8f);
    const float inv_hsc = 1.0f / h_sc;
    for (std::uint32_t k = tid; k < kMuseQsaHiddenSize; k += 256u) {
        const float hv = 0.25f * (bf16_to_f32_qsa(h0[k]) + bf16_to_f32_qsa(h1[k]) +
                                  bf16_to_f32_qsa(h2[k]) + bf16_to_f32_qsa(h3[k]));
        s_hi8[k] = static_cast<std::int8_t>(static_cast<int>(
            rintf(fmaxf(-127.0f, fminf(127.0f, hv * inv_hsc)))));
    }
    __syncthreads();

    for (std::uint32_t d = wave; d < kMuseQsaHeadDim; d += 8u) {
        const std::int8_t* wk_row = w_k_i8_layer + static_cast<std::size_t>(d) * kMuseQsaHiddenSize;
        std::int32_t acc = 0;
        for (std::uint32_t k8 = lane; k8 < kMuseQsaHiddenSize / 8u; k8 += 32u) {
            const uint2 h8 = *reinterpret_cast<const uint2*>(s_hi8 + k8 * 8u);
            const uint2 w8 = *reinterpret_cast<const uint2*>(wk_row + k8 * 8u);
            acc = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h8.x), true, static_cast<std::int32_t>(w8.x), acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h8.y), true, static_cast<std::int32_t>(w8.y), acc, false);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
        if (lane == 0u) s_val[d] = static_cast<float>(acc) * (h_sc * w_k_sc_layer[d]);
    }
    __syncthreads();
    if (tid < 128u) s_red[tid] = s_val[tid] * s_val[tid];
    __syncthreads();
    for (std::uint32_t off = 64u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] * (1.0f / 128.0f) + 1e-5f);
    if (tid < 128u) {
        const float kn = s_val[tid] * inv_rms * k_ln_layer[tid];
        s_val[tid] = kn;
        s_red[tid] = fabsf(kn);
    }
    __syncthreads();
    for (std::uint32_t off = 64u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    if (tid < 128u) {
        const float sc = fmaxf(s_red[0] / 127.0f, 1e-8f);
        const std::size_t base_blk =
            (static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers + global_layer_idx) * max_blocks + blk;
        if (tid == 0u) k_cache_scale[base_blk] = sc;
        k_cache_i8[base_blk * kMuseQsaHeadDim + tid] = static_cast<std::int8_t>(static_cast<int>(
            rintf(fmaxf(-127.0f, fminf(127.0f, s_val[tid] / sc)))));
    }
}

__global__ __launch_bounds__(256u)
void muse_qsa_prefill_k_unaligned_i8_kernel(
    const bf16_t* norm_h,
    const std::int8_t* w_k_i8_layer,
    const float* w_k_sc_layer,
    const float* k_ln_layer,
    const std::uint32_t* row_slots,
    const std::uint32_t* row_positions,
    std::uint32_t rows,
    std::uint32_t global_layer_idx,
    std::uint32_t max_sequences,
    std::uint32_t max_blocks,
    std::int8_t* k_cache_i8,
    float* k_cache_scale,
    float* k_partial) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    __shared__ alignas(16) std::int8_t s_hi8[kMuseQsaHiddenSize];
    __shared__ float s_wmax[8];
    __shared__ float s_val[128];
    __shared__ float s_red[128];

    for (std::uint32_t r = 0u; r < rows; ++r) {
        const std::uint32_t sl = row_slots[r];
        const std::uint32_t pos = row_positions[r];
        if (sl >= max_sequences) continue;
        const std::uint32_t sub = pos & 3u;
        if (r >= sub && qsa_is_full_aligned_start(row_slots, row_positions, rows, r - sub, max_sequences)) {
            continue;
        }
        const bf16_t* hr = norm_h + static_cast<std::size_t>(r) * kMuseQsaHiddenSize;
        float lmax = 0.0f;
        for (std::uint32_t k = tid; k < kMuseQsaHiddenSize; k += 256u) {
            lmax = fmaxf(lmax, fabsf(bf16_to_f32_qsa(hr[k])));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
        if (lane == 0u) s_wmax[wave] = lmax;
        __syncthreads();
        float amax = 0.0f;
        #pragma unroll
        for (std::uint32_t wi = 0u; wi < 8u; ++wi) amax = fmaxf(amax, s_wmax[wi]);
        const float h_sc = fmaxf(amax / 127.0f, 1e-8f);
        const float inv_hsc = 1.0f / h_sc;
        for (std::uint32_t k = tid; k < kMuseQsaHiddenSize; k += 256u) {
            s_hi8[k] = static_cast<std::int8_t>(static_cast<int>(
                rintf(fmaxf(-127.0f, fminf(127.0f, bf16_to_f32_qsa(hr[k]) * inv_hsc)))));
        }
        __syncthreads();
        for (std::uint32_t d = wave; d < kMuseQsaHeadDim; d += 8u) {
            const std::int8_t* wk_row = w_k_i8_layer + static_cast<std::size_t>(d) * kMuseQsaHiddenSize;
            std::int32_t acc = 0;
            for (std::uint32_t k8 = lane; k8 < kMuseQsaHiddenSize / 8u; k8 += 32u) {
                const uint2 h8 = *reinterpret_cast<const uint2*>(s_hi8 + k8 * 8u);
                const uint2 w8 = *reinterpret_cast<const uint2*>(wk_row + k8 * 8u);
                acc = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h8.x), true, static_cast<std::int32_t>(w8.x), acc, false);
                acc = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h8.y), true, static_cast<std::int32_t>(w8.y), acc, false);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
            if (lane == 0u) s_val[d] = static_cast<float>(acc) * (h_sc * w_k_sc_layer[d]);
        }
        __syncthreads();
        float* part = k_partial +
            (static_cast<std::size_t>(sl) * kMuseQsaGlobalLayers + global_layer_idx) * kMuseQsaHeadDim;
        if (tid < 128u) {
            const float a = (sub == 0u) ? s_val[tid] : (part[tid] + s_val[tid]);
            part[tid] = a;
            s_val[tid] = a * 0.25f;
        }
        __syncthreads();
        if (sub == 3u) {
            const std::uint32_t blk = pos >> 2u;
            if (blk < max_blocks) {
                if (tid < 128u) s_red[tid] = s_val[tid] * s_val[tid];
                __syncthreads();
                for (std::uint32_t off = 64u; off > 0u; off >>= 1u) {
                    if (tid < off) s_red[tid] += s_red[tid + off];
                    __syncthreads();
                }
                const float inv_rms = rsqrtf(s_red[0] * (1.0f / 128.0f) + 1e-5f);
                if (tid < 128u) {
                    const float kn = s_val[tid] * inv_rms * k_ln_layer[tid];
                    s_val[tid] = kn;
                    s_red[tid] = fabsf(kn);
                }
                __syncthreads();
                for (std::uint32_t off = 64u; off > 0u; off >>= 1u) {
                    if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
                    __syncthreads();
                }
                if (tid < 128u) {
                    const float sc = fmaxf(s_red[0] / 127.0f, 1e-8f);
                    const std::size_t base_blk =
                        (static_cast<std::size_t>(sl) * kMuseQsaGlobalLayers + global_layer_idx) * max_blocks + blk;
                    if (tid == 0u) k_cache_scale[base_blk] = sc;
                    k_cache_i8[base_blk * kMuseQsaHeadDim + tid] = static_cast<std::int8_t>(static_cast<int>(
                        rintf(fmaxf(-127.0f, fminf(127.0f, s_val[tid] / sc)))));
                }
                __syncthreads();
            }
        }
    }
}

__global__ __launch_bounds__(256u)
void muse_qsa_prefill_tile_q_kernel(
    const bf16_t* norm_h,
    const std::int8_t* w_q_i8_layer,
    const float* w_q_sc_layer,
    const float* q_ln_layer,
    std::uint32_t rows,
    std::uint32_t num_tiles,
    float* out_tile_q) {
    const std::uint32_t tile = blockIdx.x;
    const std::uint32_t qh = blockIdx.y;
    if (tile >= num_tiles || qh >= kMuseQsaQHeads) return;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t r0 = tile * kMuseQsaPrefillTileRows;
    const std::uint32_t r1 = min(rows, r0 + kMuseQsaPrefillTileRows);
    const float inv_n = 1.0f / static_cast<float>(max(1u, r1 - r0));

    __shared__ alignas(16) std::int8_t s_hi8[kMuseQsaHiddenSize];
    __shared__ float s_wmax[8];
    __shared__ float s_q[128];
    __shared__ float s_red[128];

    float lmax = 0.0f;
    for (std::uint32_t k = tid; k < kMuseQsaHiddenSize; k += 256u) {
        float sum = 0.0f;
        for (std::uint32_t r = r0; r < r1; ++r) {
            sum += bf16_to_f32_qsa(norm_h[static_cast<std::size_t>(r) * kMuseQsaHiddenSize + k]);
        }
        lmax = fmaxf(lmax, fabsf(sum * inv_n));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    if (lane == 0u) s_wmax[wave] = lmax;
    __syncthreads();
    float amax = 0.0f;
    #pragma unroll
    for (std::uint32_t wi = 0u; wi < 8u; ++wi) amax = fmaxf(amax, s_wmax[wi]);
    const float h_sc = fmaxf(amax / 127.0f, 1e-8f);
    const float inv_hsc = 1.0f / h_sc;
    for (std::uint32_t k = tid; k < kMuseQsaHiddenSize; k += 256u) {
        float sum = 0.0f;
        for (std::uint32_t r = r0; r < r1; ++r) {
            sum += bf16_to_f32_qsa(norm_h[static_cast<std::size_t>(r) * kMuseQsaHiddenSize + k]);
        }
        const float hv = sum * inv_n;
        s_hi8[k] = static_cast<std::int8_t>(static_cast<int>(
            rintf(fmaxf(-127.0f, fminf(127.0f, hv * inv_hsc)))));
    }
    __syncthreads();

    for (std::uint32_t d = wave; d < kMuseQsaHeadDim; d += 8u) {
        const std::size_t r_idx = static_cast<std::size_t>(qh) * kMuseQsaHeadDim + d;
        const std::int8_t* wq_row = w_q_i8_layer + r_idx * kMuseQsaHiddenSize;
        std::int32_t acc = 0;
        for (std::uint32_t k8 = lane; k8 < kMuseQsaHiddenSize / 8u; k8 += 32u) {
            const uint2 h8 = *reinterpret_cast<const uint2*>(s_hi8 + k8 * 8u);
            const uint2 w8 = *reinterpret_cast<const uint2*>(wq_row + k8 * 8u);
            acc = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h8.x), true, static_cast<std::int32_t>(w8.x), acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h8.y), true, static_cast<std::int32_t>(w8.y), acc, false);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
        if (lane == 0u) s_q[d] = static_cast<float>(acc) * (h_sc * w_q_sc_layer[r_idx]);
    }
    __syncthreads();
    if (tid < 128u) s_red[tid] = s_q[tid] * s_q[tid];
    __syncthreads();
    for (std::uint32_t off = 64u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] * (1.0f / 128.0f) + 1e-5f);
    if (tid < 128u) {
        out_tile_q[(static_cast<std::size_t>(tile) * kMuseQsaQHeads + qh) * kMuseQsaHeadDim + tid] =
            s_q[tid] * inv_rms * q_ln_layer[tid];
    }
}

__global__ __launch_bounds__(256u)
void muse_qsa_prefill_tile_score_kernel(
    const float* tile_q,
    const std::int8_t* k_cache_i8,
    const float* k_cache_scale,
    const float* head_scale,
    const float* head_bias,
    const std::uint32_t* row_slots,
    std::uint32_t global_layer_idx,
    std::uint32_t max_sequences,
    std::uint32_t max_blocks,
    std::uint32_t num_tiles,
    std::uint32_t sink_pages,
    std::uint32_t local_begin_chunk,
    std::uint32_t score_stride,
    float* tile_scores) {
    const std::uint32_t tile = blockIdx.x;
    const std::uint32_t pg_grp = blockIdx.y;
    if (tile >= num_tiles) return;
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t lp = sink_pages + pg_grp * 8u + warp;
    if (lp >= local_begin_chunk) return;

    const std::uint32_t slot = row_slots[0];
    if (slot >= max_sequences) return;
    const std::uint32_t d0 = lane * 4u;
    const float* tq = tile_q + static_cast<std::size_t>(tile) * (kMuseQsaQHeads * kMuseQsaHeadDim);
    float q0[4], q1[4], q2[4], q3[4];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        q0[e] = tq[0u * 128u + d0 + e];
        q1[e] = tq[1u * 128u + d0 + e];
        q2[e] = tq[2u * 128u + d0 + e];
        q3[e] = tq[3u * 128u + d0 + e];
    }
    const float hs0 = head_scale[0], hs1 = head_scale[1], hs2 = head_scale[2], hs3 = head_scale[3];
    const float hb0 = head_bias[0], hb1 = head_bias[1], hb2 = head_bias[2], hb3 = head_bias[3];
    const std::size_t layer_base =
        (static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers + global_layer_idx) * max_blocks;
    const std::int8_t* k_base = k_cache_i8 + layer_base * kMuseQsaHeadDim;
    const float* sc_base = k_cache_scale + layer_base;

    constexpr float kInvSqrt128Q = 0.08838834764831845f;
    float best_pg = 0.0f;
    const std::uint32_t b0 = lp * 4u;
    for (std::uint32_t sb = 0u; sb < 4u; ++sb) {
        const std::uint32_t b = b0 + sb;
        if (b >= max_blocks) break;
        const float ksc = sc_base[b];
        const std::uint32_t kpack = *reinterpret_cast<const std::uint32_t*>(
            k_base + static_cast<std::size_t>(b) * kMuseQsaHeadDim + d0);
        const float k0 = static_cast<float>(static_cast<std::int8_t>(kpack & 0xFFu)) * ksc;
        const float k1 = static_cast<float>(static_cast<std::int8_t>((kpack >> 8u) & 0xFFu)) * ksc;
        const float k2 = static_cast<float>(static_cast<std::int8_t>((kpack >> 16u) & 0xFFu)) * ksc;
        const float k3 = static_cast<float>(static_cast<std::int8_t>((kpack >> 24u) & 0xFFu)) * ksc;
        const float d0v = kernel::device::wave32_sum(q0[0]*k0 + q0[1]*k1 + q0[2]*k2 + q0[3]*k3) * kInvSqrt128Q;
        const float d1v = kernel::device::wave32_sum(q1[0]*k0 + q1[1]*k1 + q1[2]*k2 + q1[3]*k3) * kInvSqrt128Q;
        const float d2v = kernel::device::wave32_sum(q2[0]*k0 + q2[1]*k1 + q2[2]*k2 + q2[3]*k3) * kInvSqrt128Q;
        const float d3v = kernel::device::wave32_sum(q3[0]*k0 + q3[1]*k1 + q3[2]*k2 + q3[3]*k3) * kInvSqrt128Q;
        const float sc =
            fmaxf(d0v - hb0, 0.0f) * hs0 +
            fmaxf(d1v - hb1, 0.0f) * hs1 +
            fmaxf(d2v - hb2, 0.0f) * hs2 +
            fmaxf(d3v - hb3, 0.0f) * hs3;
        best_pg = fmaxf(best_pg, sc);
    }
    if (lane == 0u) {
        tile_scores[static_cast<std::size_t>(tile) * score_stride + lp] = best_pg;
    }
}

__global__ __launch_bounds__(256u)
void muse_qsa_prefill_select_chunk_kernel(
    const float* tile_scores,
    std::uint32_t score_stride,
    std::uint32_t num_tiles,
    std::uint32_t total_vis_pages,
    std::uint32_t sink_pages,
    std::uint32_t local_begin_chunk,
    std::uint32_t chunk_topk_pages,
    float fallback_mass_th,
    float* chunk_scores,
    std::uint32_t* chunk_selected_pages,
    std::uint32_t* d_chunk_active_k) {
    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ std::uint32_t s_cnt[256];
    __shared__ float s_thresh;
    __shared__ std::uint32_t s_strict_cnt;
    __shared__ std::uint32_t s_fallback;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t far_pages =
        (local_begin_chunk > sink_pages) ? (local_begin_chunk - sink_pages) : 0u;
    const bool keep_all = (far_pages <= chunk_topk_pages);
    if (tid == 0u) s_fallback = 0u;
    __syncthreads();

    float lmin = FLT_MAX;
    float lmax = -FLT_MAX;
    if (!keep_all) {
        for (std::uint32_t lp = sink_pages + tid; lp < local_begin_chunk; lp += 256u) {
            float mx = 0.0f;
            for (std::uint32_t t = 0u; t < num_tiles; ++t) {
                mx = fmaxf(mx, tile_scores[static_cast<std::size_t>(t) * score_stride + lp]);
            }
            chunk_scores[lp] = mx;
            lmin = fminf(lmin, mx);
            lmax = fmaxf(lmax, mx);
        }
        s_min[tid] = lmin;
        s_max[tid] = lmax;
        __syncthreads();
        for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
            if (tid < step) {
                s_min[tid] = fminf(s_min[tid], s_min[tid + step]);
                s_max[tid] = fmaxf(s_max[tid], s_max[tid + step]);
            }
            __syncthreads();
        }
        const float max_sc = s_max[0];
        float lo = s_min[0];
        float hi = max_sc;
        for (std::uint32_t it = 0u; it < 16u; ++it) {
            const float mid = 0.5f * (lo + hi);
            std::uint32_t c = 0u;
            for (std::uint32_t lp = sink_pages + tid; lp < local_begin_chunk; lp += 256u) {
                if (chunk_scores[lp] >= mid) ++c;
            }
            s_cnt[tid] = c;
            __syncthreads();
            for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
                if (tid < step) s_cnt[tid] += s_cnt[tid + step];
                __syncthreads();
            }
            if (s_cnt[0] >= chunk_topk_pages) lo = mid;
            else hi = mid;
            __syncthreads();
        }
        if (tid == 0u) s_thresh = lo;
        __syncthreads();
        std::uint32_t sc_cnt = 0u;
        for (std::uint32_t lp = sink_pages + tid; lp < local_begin_chunk; lp += 256u) {
            if (chunk_scores[lp] > s_thresh) ++sc_cnt;
        }
        s_cnt[tid] = sc_cnt;
        __syncthreads();
        for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
            if (tid < step) s_cnt[tid] += s_cnt[tid + step];
            __syncthreads();
        }
        if (tid == 0u) s_strict_cnt = s_cnt[0];
        __syncthreads();

        if (fallback_mass_th > 0.0f) {
            if (max_sc <= 1e-6f) {
                if (tid == 0u) s_fallback = 1u;
                __syncthreads();
            } else {
                constexpr float kInvTauLog2E = 2.8853900817779268f;
                const float th = s_thresh;
                float l_tot = 0.0f;
                float l_sel = 0.0f;
                std::uint32_t l_eq = 0u;
                for (std::uint32_t lp = sink_pages + tid; lp < local_begin_chunk; lp += 256u) {
                    const float sc = chunk_scores[lp];
                    if (sc > 0.0f) {
                        const float wp = exp2f((sc - max_sc) * kInvTauLog2E);
                        l_tot += wp;
                        if (sc > th) {
                            l_sel += wp;
                        } else if (sc == th) {
                            ++l_eq;
                        }
                    }
                }
                s_min[tid] = l_tot;
                s_max[tid] = l_sel;
                s_cnt[tid] = l_eq;
                __syncthreads();
                for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
                    if (tid < step) {
                        s_min[tid] += s_min[tid + step];
                        s_max[tid] += s_max[tid + step];
                        s_cnt[tid] += s_cnt[tid + step];
                    }
                    __syncthreads();
                }
                if (tid == 0u) {
                    const float tot_prob = s_min[0];
                    float sel_prob = s_max[0];
                    if (th > 0.0f && s_cnt[0] > 0u && chunk_topk_pages > s_strict_cnt) {
                        const std::uint32_t take_eq = min(s_cnt[0], chunk_topk_pages - s_strict_cnt);
                        sel_prob += static_cast<float>(take_eq) * exp2f((th - max_sc) * kInvTauLog2E);
                    }
                    const float mass_ratio = sel_prob / fmaxf(tot_prob, 1e-8f);
                    float eff_th = fallback_mass_th;
                    if (eff_th < 1.0f && chunk_topk_pages > 0u) {
                        const float ratio =
                            static_cast<float>(far_pages) / static_cast<float>(chunk_topk_pages);
                        if (ratio > kMuseQsaFallbackRefRatio) {
                            const float noise_ratio =
                                ((1.0f - eff_th) / eff_th) *
                                ((ratio - 1.0f) / (kMuseQsaFallbackRefRatio - 1.0f));
                            eff_th = 1.0f / (1.0f + noise_ratio);
                        }
                    }
                    if (tot_prob <= 1e-6f || mass_ratio < eff_th) {
                        s_fallback = 1u;
                    }
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0u) {
        d_chunk_active_k[1] = s_fallback;
        if (s_fallback != 0u) {
            d_chunk_active_k[0] = 0u;
            return;
        }
        std::uint32_t out_k = 0u;
        for (std::uint32_t lp = 0u; lp < sink_pages && lp < total_vis_pages; ++lp) {
            chunk_selected_pages[out_k++] = lp;
        }
        if (keep_all) {
            for (std::uint32_t lp = sink_pages; lp < local_begin_chunk; ++lp) {
                chunk_selected_pages[out_k++] = lp;
            }
        } else {
            const float th = s_thresh;
            std::uint32_t eq_budget = (chunk_topk_pages > s_strict_cnt) ? (chunk_topk_pages - s_strict_cnt) : 0u;
            for (std::uint32_t lp = sink_pages; lp < local_begin_chunk; ++lp) {
                const float sc = chunk_scores[lp];
                if (sc > th) {
                    chunk_selected_pages[out_k++] = lp;
                } else if (sc == th && eq_budget > 0u) {
                    chunk_selected_pages[out_k++] = lp;
                    --eq_budget;
                }
            }
        }
        for (std::uint32_t lp = local_begin_chunk; lp < total_vis_pages; ++lp) {
            chunk_selected_pages[out_k++] = lp;
        }
        d_chunk_active_k[0] = out_k;
    }
}

__global__ __launch_bounds__(256u)
void muse_qsa_prefill_tile_bits_kernel(
    const float* tile_scores,
    std::uint32_t score_stride,
    const std::uint32_t* row_positions,
    std::uint32_t rows,
    const std::uint32_t* chunk_selected_pages,
    const std::uint32_t* d_chunk_active_k,
    std::uint32_t sink_pages,
    std::uint32_t local_begin_chunk,
    std::uint32_t tile_topk_pages,
    std::uint32_t compact_words,
    std::uint32_t* tile_compact_bits) {
    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ std::uint32_t s_cnt[256];
    __shared__ float s_thresh;
    __shared__ std::uint32_t s_far_count;
    __shared__ std::uint32_t s_strict_cnt;

    const std::uint32_t tile = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t row0 = tile * kMuseQsaPrefillTileRows;
    if (row0 >= rows) return;

    const std::uint32_t active_k = *d_chunk_active_k;
    const std::uint32_t tile_rows = min(rows - row0, kMuseQsaPrefillTileRows);
    const std::uint32_t tile_vis_pages = (row_positions[row0 + tile_rows - 1u] + kPageTokens) / kPageTokens;
    const std::uint32_t tile_local_begin = local_begin_chunk;

    std::uint32_t* out_bits = tile_compact_bits + static_cast<std::size_t>(tile) * compact_words;
    for (std::uint32_t w = tid; w < compact_words; w += 256u) out_bits[w] = 0u;
    __syncthreads();

    float lmin = FLT_MAX;
    float lmax = -FLT_MAX;
    std::uint32_t lfar = 0u;
    for (std::uint32_t c = tid; c < active_k; c += 256u) {
        const std::uint32_t lp = chunk_selected_pages[c];
        if (lp >= sink_pages && lp < tile_local_begin && lp < tile_vis_pages) {
            const float sc = tile_scores[static_cast<std::size_t>(tile) * score_stride + lp];
            lmin = fminf(lmin, sc);
            lmax = fmaxf(lmax, sc);
            ++lfar;
        }
    }
    s_min[tid] = lmin;
    s_max[tid] = lmax;
    s_cnt[tid] = lfar;
    __syncthreads();
    for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + step]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + step]);
            s_cnt[tid] += s_cnt[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0u) s_far_count = s_cnt[0];
    __syncthreads();

    const bool keep_all_far = (s_far_count <= tile_topk_pages);
    if (!keep_all_far) {
        float lo = s_min[0];
        float hi = s_max[0];
        for (std::uint32_t it = 0u; it < 16u; ++it) {
            const float mid = 0.5f * (lo + hi);
            std::uint32_t cnt = 0u;
            for (std::uint32_t c = tid; c < active_k; c += 256u) {
                const std::uint32_t lp = chunk_selected_pages[c];
                if (lp >= sink_pages && lp < tile_local_begin && lp < tile_vis_pages) {
                    if (tile_scores[static_cast<std::size_t>(tile) * score_stride + lp] >= mid) ++cnt;
                }
            }
            s_cnt[tid] = cnt;
            __syncthreads();
            for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
                if (tid < step) s_cnt[tid] += s_cnt[tid + step];
                __syncthreads();
            }
            if (s_cnt[0] >= tile_topk_pages) lo = mid;
            else hi = mid;
            __syncthreads();
        }
        if (tid == 0u) s_thresh = lo;
        __syncthreads();
        std::uint32_t strict_c = 0u;
        for (std::uint32_t c = tid; c < active_k; c += 256u) {
            const std::uint32_t lp = chunk_selected_pages[c];
            if (lp >= sink_pages && lp < tile_local_begin && lp < tile_vis_pages) {
                if (tile_scores[static_cast<std::size_t>(tile) * score_stride + lp] > s_thresh) ++strict_c;
            }
        }
        s_cnt[tid] = strict_c;
        __syncthreads();
        for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
            if (tid < step) s_cnt[tid] += s_cnt[tid + step];
            __syncthreads();
        }
        if (tid == 0u) s_strict_cnt = s_cnt[0];
        __syncthreads();
    }

    const float thresh = keep_all_far ? -FLT_MAX : s_thresh;
    const bool allow_eq = keep_all_far || (s_strict_cnt < tile_topk_pages);
    for (std::uint32_t w = tid; w < compact_words; w += 256u) {
        std::uint32_t mask = 0u;
        const std::uint32_t base = w * 32u;
        for (std::uint32_t b = 0u; b < 32u; ++b) {
            const std::uint32_t c = base + b;
            if (c >= active_k) break;
            const std::uint32_t lp = chunk_selected_pages[c];
            if (lp >= tile_vis_pages) continue;
            if (lp < sink_pages || lp >= tile_local_begin || keep_all_far) {
                mask |= (1u << b);
            } else {
                const float sc = tile_scores[static_cast<std::size_t>(tile) * score_stride + lp];
                if (sc > thresh || (allow_eq && sc == thresh)) {
                    mask |= (1u << b);
                }
            }
        }
        out_bits[w] = mask;
    }
}

}

MuseQsaSidecarRuntime::~MuseQsaSidecarRuntime() {
    (void)shutdown();
}

void MuseQsaSidecarRuntime::update_flags_locked() {
    const bool loaded = !host_w_q_i8_.empty() && !host_w_k_i8_.empty();
    loaded_flag_.store(loaded, std::memory_order_release);
    active_flag_.store(loaded && cfg_.enabled, std::memory_order_release);
}

Status MuseQsaSidecarRuntime::load_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("qsa_sidecar: cannot open .sfqsa file", __FILE__, __LINE__);
    }
    SfqsaHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const bool is_v1 = (std::memcmp(hdr.magic, "SFQSA001", 8u) == 0 && hdr.version == 1u);
    const bool is_v2 = (std::memcmp(hdr.magic, "SFQSA002", 8u) == 0 && hdr.version == 2u);
    if (!ifs || (!is_v1 && !is_v2) ||
        hdr.num_global_layers != kMuseQsaGlobalLayers ||
        hdr.hidden_size != kMuseQsaHiddenSize ||
        hdr.q_heads != kMuseQsaQHeads ||
        hdr.k_heads != 1u ||
        hdr.head_dim != kMuseQsaHeadDim ||
        hdr.compress_ratio != kMuseQsaCompressRatio) {
        return Status::invalid_argument("qsa_sidecar: invalid .sfqsa header", __FILE__, __LINE__);
    }

    const std::size_t wq_rows = static_cast<std::size_t>(kMuseQsaQHeads) * kMuseQsaHeadDim;
    const std::size_t wk_rows = static_cast<std::size_t>(kMuseQsaHeadDim);
    const std::size_t wq_layer = wq_rows * kMuseQsaHiddenSize;
    const std::size_t wk_layer = wk_rows * kMuseQsaHiddenSize;

    std::vector<std::int8_t> wq_i8(kMuseQsaGlobalLayers * wq_layer);
    std::vector<float> wq_sc(kMuseQsaGlobalLayers * wq_rows);
    std::vector<std::int8_t> wk_i8(kMuseQsaGlobalLayers * wk_layer);
    std::vector<float> wk_sc(kMuseQsaGlobalLayers * wk_rows);
    std::vector<float> qln(kMuseQsaGlobalLayers * kMuseQsaHeadDim);
    std::vector<float> kln(kMuseQsaGlobalLayers * kMuseQsaHeadDim);
    std::vector<float> hsc(kMuseQsaGlobalLayers * kMuseQsaQHeads);
    std::vector<float> hbi(kMuseQsaGlobalLayers * kMuseQsaQHeads);

    std::vector<bf16_t> tmp_wq;
    std::vector<bf16_t> tmp_wk;
    if (is_v1) {
        tmp_wq.resize(wq_layer);
        tmp_wk.resize(wk_layer);
    }

    for (std::uint32_t g = 0u; g < kMuseQsaGlobalLayers; ++g) {
        if (is_v1) {
            ifs.read(reinterpret_cast<char*>(tmp_wq.data()), static_cast<std::streamsize>(wq_layer * sizeof(bf16_t)));
            ifs.read(reinterpret_cast<char*>(tmp_wk.data()), static_cast<std::streamsize>(wk_layer * sizeof(bf16_t)));
            quantize_bf16_rows_i8(tmp_wq.data(), wq_rows, kMuseQsaHiddenSize,
                                  wq_i8.data() + g * wq_layer, wq_sc.data() + g * wq_rows);
            quantize_bf16_rows_i8(tmp_wk.data(), wk_rows, kMuseQsaHiddenSize,
                                  wk_i8.data() + g * wk_layer, wk_sc.data() + g * wk_rows);
        } else {
            ifs.read(reinterpret_cast<char*>(wq_i8.data() + g * wq_layer), static_cast<std::streamsize>(wq_layer));
            ifs.read(reinterpret_cast<char*>(wq_sc.data() + g * wq_rows), static_cast<std::streamsize>(wq_rows * sizeof(float)));
            ifs.read(reinterpret_cast<char*>(wk_i8.data() + g * wk_layer), static_cast<std::streamsize>(wk_layer));
            ifs.read(reinterpret_cast<char*>(wk_sc.data() + g * wk_rows), static_cast<std::streamsize>(wk_rows * sizeof(float)));
        }
        ifs.read(reinterpret_cast<char*>(qln.data() + g * kMuseQsaHeadDim), static_cast<std::streamsize>(kMuseQsaHeadDim * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(kln.data() + g * kMuseQsaHeadDim), static_cast<std::streamsize>(kMuseQsaHeadDim * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(hsc.data() + g * kMuseQsaQHeads), static_cast<std::streamsize>(kMuseQsaQHeads * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(hbi.data() + g * kMuseQsaQHeads), static_cast<std::streamsize>(kMuseQsaQHeads * sizeof(float)));
        if (!ifs) {
            return Status::invalid_argument("qsa_sidecar: truncated .sfqsa body", __FILE__, __LINE__);
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    host_w_q_i8_ = std::move(wq_i8);
    host_w_q_scale_ = std::move(wq_sc);
    host_w_k_i8_ = std::move(wk_i8);
    host_w_k_scale_ = std::move(wk_sc);
    host_q_ln_ = std::move(qln);
    host_k_ln_ = std::move(kln);
    host_head_scale_ = std::move(hsc);
    host_head_bias_ = std::move(hbi);
    loaded_path_ = path;
    cfg_.sink_blocks = hdr.sink_blocks;
    cfg_.local_blocks = hdr.local_blocks;
    cfg_.budget_blocks = hdr.budget_blocks;
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& ds = devs_[d];
        if (ds.d_w_q != nullptr) {
            auto dev_guard = gpu::ScopedDevice::create(static_cast<int>(d));
            if (dev_guard.ok()) {
                (void)hipMemcpy(ds.d_w_q, host_w_q_i8_.data(), host_w_q_i8_.size(), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_w_q_scale, host_w_q_scale_.data(), host_w_q_scale_.size() * sizeof(float), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_w_k, host_w_k_i8_.data(), host_w_k_i8_.size(), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_w_k_scale, host_w_k_scale_.data(), host_w_k_scale_.size() * sizeof(float), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_q_ln, host_q_ln_.data(), host_q_ln_.size() * sizeof(float), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_k_ln, host_k_ln_.data(), host_k_ln_.size() * sizeof(float), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_head_scale, host_head_scale_.data(), host_head_scale_.size() * sizeof(float), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_head_bias, host_head_bias_.data(), host_head_bias_.size() * sizeof(float), hipMemcpyHostToDevice);
            }
        }
    }
    update_flags_locked();
    return Status::make_ok();
}

void MuseQsaSidecarRuntime::set_config(const MuseQsaConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    cfg_.sink_blocks = std::max(1u, std::min(cfg_.sink_blocks, 64u));
    cfg_.local_blocks = std::max(16u, std::min(cfg_.local_blocks, 3072u));
    cfg_.budget_blocks = std::max(32u, std::min(cfg_.budget_blocks, 2048u));
    cfg_.fallback_mass_th = std::max(0.0f, std::min(cfg_.fallback_mass_th, 1.0f));
    update_flags_locked();
}

MuseQsaConfig MuseQsaSidecarRuntime::config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_;
}

void MuseQsaSidecarRuntime::free_device_state_locked(int dev_id, DeviceState& ds) noexcept {
    if (dev_id >= 0) {
        auto g = gpu::ScopedDevice::create(dev_id);
        (void)g;
        auto fp = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        auto fph = [](auto*& p, bool pinned) {
            if (p) {
                (void)(pinned ? hipHostFree(p) : hipFree(p));
                p = nullptr;
            }
        };
        fp(ds.d_w_q); fp(ds.d_w_q_scale); fp(ds.d_w_k); fp(ds.d_w_k_scale);
        fp(ds.d_q_ln); fp(ds.d_k_ln); fp(ds.d_head_scale); fp(ds.d_head_bias);
        fph(ds.d_k_cache_i8, ds.k_cache_host_pinned);
        fph(ds.d_k_cache_scale, ds.k_cache_host_pinned);
        fp(ds.d_k_partial);
        fp(ds.d_q_scratch); fp(ds.d_score_scratch); fp(ds.d_cta_sum_scratch);
        fp(ds.d_sel_pages); fp(ds.d_sel_page_counts); fp(ds.d_fallback_flags); fp(ds.d_stats);
        fph(ds.d_prefill_norm, ds.prefill_norm_host_pinned);
        fp(ds.d_pf_tile_q); fp(ds.d_pf_tile_scores);
        fp(ds.d_pf_chunk_scores); fp(ds.d_pf_chunk_pages); fp(ds.d_pf_active_k); fp(ds.d_pf_tile_bits);
        if (ds.h_pf_fallback) {
            (void)hipHostFree(ds.h_pf_fallback);
            ds.h_pf_fallback = nullptr;
        }
    }
    ds.k_cache_host_pinned = false;
    ds.prefill_norm_host_pinned = false;
    ds.alloc_max_seq = 0u;
    ds.alloc_max_blocks = 0u;
    ds.alloc_prefill_rows = 0u;
    ds.alloc_pf_tiles = 0u;
    ds.alloc_pf_pages = 0u;
}

Status MuseQsaSidecarRuntime::ensure_device_ready(
    int device_id,
    std::uint32_t max_sequences,
    std::uint32_t max_seq_len,
    std::uint32_t max_prefill_rows) {
    std::lock_guard<std::mutex> lk(mu_);
    if (host_w_q_i8_.empty()) {
        return Status::invalid_state("qsa_sidecar: weights not loaded", __FILE__, __LINE__);
    }
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return Status::invalid_argument("qsa_sidecar: invalid device_id", __FILE__, __LINE__);
    }
    auto& ds = devs_[static_cast<std::size_t>(device_id)];
    const std::uint32_t req_blocks = std::min(
        kMuseQsaMaxScoreBlocks,
        std::max<std::uint32_t>(1024u, (max_seq_len + kMuseQsaCompressRatio - 1u) / kMuseQsaCompressRatio));
    const std::uint32_t req_seq = std::max<std::uint32_t>(1u, max_sequences);
    const std::uint32_t req_pf_rows = std::max<std::uint32_t>(max_prefill_rows, 2048u);
    const std::uint32_t req_pages = std::max<std::uint32_t>(
        (max_seq_len + kPageTokens - 1u) / kPageTokens, 4096u);
    const std::uint32_t req_tiles = std::max<std::uint32_t>(
        (req_pf_rows + kMuseQsaPrefillTileRows - 1u) / kMuseQsaPrefillTileRows, 64u);
    const bool core_ready =
        ds.d_w_q != nullptr && ds.alloc_max_seq >= req_seq && ds.alloc_max_blocks >= req_blocks;
    const bool pf_norm_ready =
        ds.d_prefill_norm != nullptr && ds.alloc_prefill_rows >= req_pf_rows;
    const bool pf_sparse_ready =
        !cfg_.sparse_prefill ||
        (ds.d_pf_tile_q != nullptr && ds.alloc_pf_tiles >= req_tiles && ds.alloc_pf_pages >= req_pages);
    if (core_ready && pf_norm_ready && pf_sparse_ready) {
        return Status::make_ok();
    }

    auto dev_guard = gpu::ScopedDevice::create(device_id);
    if (!dev_guard.ok()) return dev_guard.status();

    if (!core_ready) {
        if (ds.d_w_q != nullptr) {
            (void)hipDeviceSynchronize();
        }
        free_device_state_locked(device_id, ds);
        auto alloc_ok = [&](void** ptr, std::size_t bytes) -> bool {
            return hipMalloc(ptr, bytes) == hipSuccess;
        };
        const std::size_t k_blocks_total = static_cast<std::size_t>(req_seq) * kMuseQsaGlobalLayers * req_blocks;
        const std::size_t k_cache_i8_bytes = k_blocks_total * kMuseQsaHeadDim;
        const std::size_t k_cache_scale_bytes = k_blocks_total * sizeof(float);
        const std::size_t k_cache_total_bytes = k_cache_i8_bytes + k_cache_scale_bytes;

        const bool core_ok =
            alloc_ok(reinterpret_cast<void**>(&ds.d_w_q), host_w_q_i8_.size()) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_w_q_scale), host_w_q_scale_.size() * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_w_k), host_w_k_i8_.size()) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_w_k_scale), host_w_k_scale_.size() * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_q_ln), host_q_ln_.size() * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_k_ln), host_k_ln_.size() * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_head_scale), host_head_scale_.size() * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_head_bias), host_head_bias_.size() * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_k_partial), static_cast<std::size_t>(req_seq) * kMuseQsaGlobalLayers * kMuseQsaHeadDim * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_q_scratch), static_cast<std::size_t>(kMuseQsaQHeads + 1u) * kMuseQsaHeadDim * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_score_scratch), static_cast<std::size_t>(req_blocks) * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_cta_sum_scratch), static_cast<std::size_t>(kMuseQsaMaxCtas * 2u) * sizeof(float)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_sel_pages), static_cast<std::size_t>(kMuseQsaGlobalLayers) * kMuseQsaMaxSelPages * sizeof(std::uint32_t)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_sel_page_counts), kMuseQsaGlobalLayers * sizeof(std::uint32_t)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_fallback_flags), kMuseQsaGlobalLayers * sizeof(std::uint32_t)) &&
            alloc_ok(reinterpret_cast<void**>(&ds.d_stats), 4u * sizeof(std::uint64_t));

        if (!core_ok) {
            const hipError_t err = hipGetLastError();
            free_device_state_locked(device_id, ds);
            return Status::hip_error("qsa_sidecar: device alloc failed", hipGetErrorString(err), __FILE__, __LINE__);
        }

        std::size_t free_vram = 0u;
        std::size_t total_vram = 0u;
        const std::size_t kHeadroomBytes = static_cast<std::size_t>(64u) * 1024u * 1024u;
        bool try_vram_kcache = false;
        if (hipMemGetInfo(&free_vram, &total_vram) == hipSuccess) {
            try_vram_kcache = (free_vram > k_cache_total_bytes + kHeadroomBytes);
        }

        bool kcache_ok = false;
        if (try_vram_kcache) {
            kcache_ok =
                alloc_ok(reinterpret_cast<void**>(&ds.d_k_cache_i8), k_cache_i8_bytes) &&
                alloc_ok(reinterpret_cast<void**>(&ds.d_k_cache_scale), k_cache_scale_bytes);
            if (!kcache_ok) {
                (void)hipGetLastError();
                if (ds.d_k_cache_i8) { (void)hipFree(ds.d_k_cache_i8); ds.d_k_cache_i8 = nullptr; }
                if (ds.d_k_cache_scale) { (void)hipFree(ds.d_k_cache_scale); ds.d_k_cache_scale = nullptr; }
            } else {
                ds.k_cache_host_pinned = false;
            }
        }
        if (!kcache_ok) {
            kcache_ok =
                (hipHostMalloc(reinterpret_cast<void**>(&ds.d_k_cache_i8), k_cache_i8_bytes, hipHostMallocMapped) == hipSuccess) &&
                (hipHostMalloc(reinterpret_cast<void**>(&ds.d_k_cache_scale), k_cache_scale_bytes, hipHostMallocMapped) == hipSuccess);
            ds.k_cache_host_pinned = true;
        }

        if (!kcache_ok) {
            const hipError_t err = hipGetLastError();
            free_device_state_locked(device_id, ds);
            return Status::hip_error("qsa_sidecar: device alloc failed", hipGetErrorString(err), __FILE__, __LINE__);
        }

        const bool cp_ok =
            hipMemcpy(ds.d_w_q, host_w_q_i8_.data(), host_w_q_i8_.size(), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(ds.d_w_q_scale, host_w_q_scale_.data(), host_w_q_scale_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(ds.d_w_k, host_w_k_i8_.data(), host_w_k_i8_.size(), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(ds.d_w_k_scale, host_w_k_scale_.data(), host_w_k_scale_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(ds.d_q_ln, host_q_ln_.data(), host_q_ln_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(ds.d_k_ln, host_k_ln_.data(), host_k_ln_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(ds.d_head_scale, host_head_scale_.data(), host_head_scale_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(ds.d_head_bias, host_head_bias_.data(), host_head_bias_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemset(ds.d_k_partial, 0, static_cast<std::size_t>(req_seq) * kMuseQsaGlobalLayers * kMuseQsaHeadDim * sizeof(float)) == hipSuccess &&
            hipMemset(ds.d_sel_page_counts, 0, kMuseQsaGlobalLayers * sizeof(std::uint32_t)) == hipSuccess &&
            hipMemset(ds.d_fallback_flags, 0, kMuseQsaGlobalLayers * sizeof(std::uint32_t)) == hipSuccess &&
            hipMemset(ds.d_stats, 0, 4u * sizeof(std::uint64_t)) == hipSuccess;

        if (!cp_ok) {
            const hipError_t err = hipGetLastError();
            free_device_state_locked(device_id, ds);
            return Status::hip_error("qsa_sidecar: device upload failed", hipGetErrorString(err), __FILE__, __LINE__);
        }

        ds.alloc_max_seq = req_seq;
        ds.alloc_max_blocks = req_blocks;
        ds.alloc_prefill_rows = 0u;
    }

    if (ds.d_prefill_norm == nullptr || ds.alloc_prefill_rows < req_pf_rows) {
        if (ds.d_prefill_norm != nullptr) {
            (void)hipDeviceSynchronize();
            (void)(ds.prefill_norm_host_pinned ? hipHostFree(ds.d_prefill_norm) : hipFree(ds.d_prefill_norm));
            ds.d_prefill_norm = nullptr;
            ds.prefill_norm_host_pinned = false;
            ds.alloc_prefill_rows = 0u;
        }
        const std::size_t norm_bytes = static_cast<std::size_t>(req_pf_rows) * kMuseQsaHiddenSize * sizeof(bf16_t);
        std::size_t free_vram = 0u;
        std::size_t total_vram = 0u;
        const std::size_t kHeadroomBytes = static_cast<std::size_t>(64u) * 1024u * 1024u;
        bool norm_ok = false;
        if (hipMemGetInfo(&free_vram, &total_vram) == hipSuccess && free_vram > norm_bytes + kHeadroomBytes) {
            norm_ok = (hipMalloc(&ds.d_prefill_norm, norm_bytes) == hipSuccess);
            if (!norm_ok) {
                (void)hipGetLastError();
                ds.d_prefill_norm = nullptr;
            }
        }
        if (!norm_ok) {
            norm_ok = (hipHostMalloc(reinterpret_cast<void**>(&ds.d_prefill_norm), norm_bytes, hipHostMallocMapped) == hipSuccess);
            if (norm_ok) {
                ds.prefill_norm_host_pinned = true;
            } else {
                (void)hipGetLastError();
                ds.d_prefill_norm = nullptr;
            }
        }
        if (norm_ok) {
            ds.alloc_prefill_rows = req_pf_rows;
        }
    }

    if (cfg_.sparse_prefill &&
        (ds.d_pf_tile_q == nullptr || ds.alloc_pf_tiles < req_tiles || ds.alloc_pf_pages < req_pages)) {
        if (ds.d_pf_tile_q != nullptr) {
            (void)hipDeviceSynchronize();
        }
        auto fp = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        fp(ds.d_pf_tile_q); fp(ds.d_pf_tile_scores); fp(ds.d_pf_chunk_scores);
        fp(ds.d_pf_chunk_pages); fp(ds.d_pf_active_k); fp(ds.d_pf_tile_bits);
        if (ds.h_pf_fallback) {
            (void)hipHostFree(ds.h_pf_fallback);
            ds.h_pf_fallback = nullptr;
        }
        ds.alloc_pf_tiles = 0u;
        ds.alloc_pf_pages = 0u;
        const std::uint32_t max_words = (req_pages + 31u) / 32u;
        const std::size_t pf_total_bytes =
            static_cast<std::size_t>(req_tiles) * kMuseQsaQHeads * kMuseQsaHeadDim * sizeof(float) +
            static_cast<std::size_t>(req_tiles) * req_pages * sizeof(float) +
            static_cast<std::size_t>(req_pages) * sizeof(float) +
            static_cast<std::size_t>(req_pages) * sizeof(std::uint32_t) +
            2u * sizeof(std::uint32_t) +
            static_cast<std::size_t>(req_tiles) * max_words * sizeof(std::uint32_t);
        std::size_t free_vram = 0u;
        std::size_t total_vram = 0u;
        const std::size_t kHeadroomBytes = static_cast<std::size_t>(64u) * 1024u * 1024u;
        if (hipMemGetInfo(&free_vram, &total_vram) == hipSuccess && free_vram > pf_total_bytes + kHeadroomBytes) {
            const bool aok =
                hipMalloc(&ds.d_pf_tile_q, static_cast<std::size_t>(req_tiles) * kMuseQsaQHeads * kMuseQsaHeadDim * sizeof(float)) == hipSuccess &&
                hipMalloc(&ds.d_pf_tile_scores, static_cast<std::size_t>(req_tiles) * req_pages * sizeof(float)) == hipSuccess &&
                hipMalloc(&ds.d_pf_chunk_scores, static_cast<std::size_t>(req_pages) * sizeof(float)) == hipSuccess &&
                hipMalloc(&ds.d_pf_chunk_pages, static_cast<std::size_t>(req_pages) * sizeof(std::uint32_t)) == hipSuccess &&
                hipMalloc(&ds.d_pf_active_k, 2u * sizeof(std::uint32_t)) == hipSuccess &&
                hipMalloc(&ds.d_pf_tile_bits, static_cast<std::size_t>(req_tiles) * max_words * sizeof(std::uint32_t)) == hipSuccess &&
                hipHostMalloc(reinterpret_cast<void**>(&ds.h_pf_fallback), sizeof(std::uint32_t), hipHostMallocDefault) == hipSuccess;
            if (!aok) {
                (void)hipGetLastError();
                fp(ds.d_pf_tile_q); fp(ds.d_pf_tile_scores); fp(ds.d_pf_chunk_scores);
                fp(ds.d_pf_chunk_pages); fp(ds.d_pf_active_k); fp(ds.d_pf_tile_bits);
                if (ds.h_pf_fallback) {
                    (void)hipHostFree(ds.h_pf_fallback);
                    ds.h_pf_fallback = nullptr;
                }
            } else {
                *ds.h_pf_fallback = 0u;
                ds.alloc_pf_tiles = req_tiles;
                ds.alloc_pf_pages = req_pages;
            }
        }
    }
    return Status::make_ok();
}

MuseQsaDeviceView MuseQsaSidecarRuntime::device_view(int device_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    MuseQsaDeviceView v{};
    if (!active_flag_.load(std::memory_order_acquire)) return v;
    const DeviceState* dsp = nullptr;
    if (device_id >= 0 && static_cast<std::size_t>(device_id) < kMaxDevices) {
        if (devs_[static_cast<std::size_t>(device_id)].d_w_q != nullptr) {
            dsp = &devs_[static_cast<std::size_t>(device_id)];
        }
    } else {
        for (std::size_t d = 0u; d < kMaxDevices; ++d) {
            if (devs_[d].d_w_q != nullptr) {
                dsp = &devs_[d];
                break;
            }
        }
    }
    if (dsp == nullptr) return v;
    const auto& ds = *dsp;
    v.w_q = ds.d_w_q;
    v.w_q_scale = ds.d_w_q_scale;
    v.w_k = ds.d_w_k;
    v.w_k_scale = ds.d_w_k_scale;
    v.q_ln = ds.d_q_ln;
    v.k_ln = ds.d_k_ln;
    v.head_scale = ds.d_head_scale;
    v.head_bias = ds.d_head_bias;
    v.k_cache_i8 = ds.d_k_cache_i8;
    v.k_cache_scale = ds.d_k_cache_scale;
    v.k_partial = ds.d_k_partial;
    v.q_scratch = ds.d_q_scratch;
    v.score_scratch = ds.d_score_scratch;
    v.cta_sum_scratch = ds.d_cta_sum_scratch;
    v.sel_pages = ds.d_sel_pages;
    v.sel_page_counts = ds.d_sel_page_counts;
    v.fallback_flags = ds.d_fallback_flags;
    v.stats = ds.d_stats;
    v.max_sequences = ds.alloc_max_seq;
    v.max_blocks = ds.alloc_max_blocks;
    v.sink_blocks = cfg_.sink_blocks;
    v.local_blocks = cfg_.local_blocks;
    v.budget_blocks = cfg_.budget_blocks;
    v.min_sparse_tokens = cfg_.min_sparse_tokens;
    v.fallback_mass_th = cfg_.fallback_mass_th;
    v.force_full_ga = cfg_.force_full_ga ? 1u : 0u;
    return v;
}

Status MuseQsaSidecarRuntime::reset_sequence(std::uint32_t slot, hipStream_t stream) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::size_t off = static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers * kMuseQsaHeadDim;
    if (stream != nullptr) {
        int dev_id = 0;
        (void)hipGetDevice(&dev_id);
        if (dev_id < 0 || static_cast<std::size_t>(dev_id) >= kMaxDevices) return Status::make_ok();
        auto& ds = devs_[static_cast<std::size_t>(dev_id)];
        if (ds.d_k_partial == nullptr || slot >= ds.alloc_max_seq) return Status::make_ok();
        const hipError_t err = hipMemsetAsync(
            ds.d_k_partial + off, 0, kMuseQsaGlobalLayers * kMuseQsaHeadDim * sizeof(float), stream);
        if (err != hipSuccess) {
            return Status::hip_error("qsa_sidecar reset_sequence", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& ds = devs_[d];
        if (ds.d_k_partial == nullptr || slot >= ds.alloc_max_seq) continue;
        auto g = gpu::ScopedDevice::create(static_cast<int>(d));
        if (!g.ok()) return g.status();
        const hipError_t err = hipMemset(
            ds.d_k_partial + off, 0, kMuseQsaGlobalLayers * kMuseQsaHeadDim * sizeof(float));
        if (err != hipSuccess) {
            return Status::hip_error("qsa_sidecar reset_sequence", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status MuseQsaSidecarRuntime::reset_stats(hipStream_t stream) {
    std::lock_guard<std::mutex> lk(mu_);
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& ds = devs_[d];
        if (ds.d_stats == nullptr) continue;
        auto g = gpu::ScopedDevice::create(static_cast<int>(d));
        if (!g.ok()) return g.status();
        const hipError_t err = (stream != nullptr)
            ? hipMemsetAsync(ds.d_stats, 0, 4u * sizeof(std::uint64_t), stream)
            : hipMemset(ds.d_stats, 0, 4u * sizeof(std::uint64_t));
        if (err != hipSuccess) {
            return Status::hip_error("qsa_sidecar reset_stats", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Result<MuseQsaStats> MuseQsaSidecarRuntime::read_stats(hipStream_t stream) const {
    std::lock_guard<std::mutex> lk(mu_);
    MuseQsaStats out{};
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        const auto& ds = devs_[d];
        if (ds.d_stats == nullptr) continue;
        auto g = gpu::ScopedDevice::create(static_cast<int>(d));
        if (!g.ok()) return g.status();
        std::uint64_t h[4]{};
        hipError_t err = (stream != nullptr)
            ? hipMemcpyAsync(h, ds.d_stats, sizeof(h), hipMemcpyDeviceToHost, stream)
            : hipMemcpy(h, ds.d_stats, sizeof(h), hipMemcpyDeviceToHost);
        if (err == hipSuccess && stream != nullptr) err = hipStreamSynchronize(stream);
        if (err != hipSuccess) {
            return Status::hip_error("qsa_sidecar read_stats", hipGetErrorString(err), __FILE__, __LINE__);
        }
        out.layer_evals = h[0];
        out.sparse_hits = h[1];
        out.ga_rollbacks = h[2];
        out.selected_pages_sum = h[3];
        break;
    }
    return out;
}

Status MuseQsaSidecarRuntime::update_prefill_k_cache(
    std::uint32_t global_layer_idx,
    const bf16_t* token_hidden,
    const bf16_t* input_layernorm,
    float rms_norm_eps,
    const ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream) {
    if (!fast_active() || global_layer_idx >= kMuseQsaGlobalLayers || ctx.actual_rows == 0u ||
        ctx.capturing_graph) {
        return Status::make_ok();
    }
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (stream != nullptr && hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
        cap_st != hipStreamCaptureStatusNone) {
        return Status::make_ok();
    }
    int dev_id = 0;
    (void)hipGetDevice(&dev_id);
    if (dev_id < 0 || static_cast<std::size_t>(dev_id) >= kMaxDevices) return Status::make_ok();
    MuseQsaDeviceView v = device_view(dev_id);
    if (v.w_k == nullptr || v.w_k_scale == nullptr ||
        ctx.row_sequence_slots == nullptr || ctx.row_positions == nullptr) {
        return Status::make_ok();
    }
    const std::uint32_t rows = ctx.actual_rows;
    bf16_t* d_norm = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto& ds = devs_[static_cast<std::size_t>(dev_id)];
        if (ds.d_prefill_norm == nullptr || rows > ds.alloc_prefill_rows) {
            return Status::make_ok();
        }
        d_norm = ds.d_prefill_norm;
    }
    muse_qsa_prefill_hbar_kernel<<<dim3(rows), dim3(256u), 0u, stream>>>(
        token_hidden, input_layernorm, kMuseQsaHiddenSize, rms_norm_eps, rows, d_norm);
    const std::uint32_t nblk = (rows + kMuseQsaCompressRatio - 1u) / kMuseQsaCompressRatio;
    const std::size_t wk_row_off = static_cast<std::size_t>(global_layer_idx) * kMuseQsaHeadDim;
    muse_qsa_prefill_k_blocks_i8_kernel<<<dim3(nblk), dim3(256u), 0u, stream>>>(
        d_norm,
        v.w_k + wk_row_off * kMuseQsaHiddenSize,
        v.w_k_scale + wk_row_off,
        v.k_ln + wk_row_off,
        ctx.row_sequence_slots, ctx.row_positions, rows, global_layer_idx,
        v.max_sequences, v.max_blocks, v.k_cache_i8, v.k_cache_scale);
    muse_qsa_prefill_k_unaligned_i8_kernel<<<dim3(1u), dim3(256u), 0u, stream>>>(
        d_norm,
        v.w_k + wk_row_off * kMuseQsaHiddenSize,
        v.w_k_scale + wk_row_off,
        v.k_ln + wk_row_off,
        ctx.row_sequence_slots, ctx.row_positions, rows, global_layer_idx,
        v.max_sequences, v.max_blocks, v.k_cache_i8, v.k_cache_scale, v.k_partial);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("qsa_sidecar prefill k_cache", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status MuseQsaSidecarRuntime::try_sparse_prefill(
    std::uint32_t kv_layer_idx,
    std::uint32_t global_layer_idx,
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float* output,
    std::uint32_t output_row_stride,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float scale,
    const ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed) {
    executed = false;
    if (!fast_active() || global_layer_idx >= kMuseQsaGlobalLayers || ctx.capturing_graph) return Status::make_ok();
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (stream != nullptr && hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
        cap_st != hipStreamCaptureStatusNone) {
        return Status::make_ok();
    }
    const MuseQsaConfig cfg = config();
    if (!cfg.enabled || !cfg.sparse_prefill || cfg.force_full_ga) return Status::make_ok();
    if (head_dim != kMuseQsaHeadDim || ctx.actual_rows < kMuseQsaPrefillTileRows ||
        ctx.staged_request_count != 1u || ctx.num_prefill_requests != 1u ||
        ctx.spec.tree_anc_offsets != nullptr) {
        return Status::make_ok();
    }
    const auto& req = ctx.staged_requests[0];
    if (req.row_begin != 0u || req.row_count < ctx.actual_rows ||
        ctx.actual_outputs > 0u || req.compute_logits != 0u) {
        return Status::make_ok();
    }
    const std::uint32_t visible_max = ctx.spec.max_visible_tokens;
    const std::uint32_t min_vis =
        (ctx.spec.min_visible_tokens > 0u) ? ctx.spec.min_visible_tokens : 1u;
    if (visible_max <= std::max(cfg.min_sparse_tokens, kMuseQsaMinSparsePrefillTokens)) return Status::make_ok();

    const std::uint32_t dtype_raw = ctx.model_state.kv_dtype;
    const bool is_rotg4 = (dtype_raw == static_cast<std::uint32_t>(kernel::KVCacheDType::ROTG4));
    const bool is_bf16 = (dtype_raw == static_cast<std::uint32_t>(kernel::KVCacheDType::BF16));
    if (!is_rotg4 && !is_bf16) return Status::make_ok();

    const std::uint32_t total_vis_pages = (visible_max + kPageTokens - 1u) / kPageTokens;
    const std::uint32_t num_tiles = (ctx.actual_rows + kMuseQsaPrefillTileRows - 1u) / kMuseQsaPrefillTileRows;
    const std::uint32_t sink_pages = std::min<std::uint32_t>((cfg.sink_blocks + 3u) >> 2u, total_vis_pages);
    const std::uint32_t local_pages = std::max<std::uint32_t>(32u, (cfg.local_blocks + 3u) >> 2u);
    const std::uint32_t chunk_first_page = (min_vis - 1u) / kPageTokens;
    const std::uint32_t local_begin_chunk =
        (chunk_first_page > local_pages) ? (chunk_first_page - local_pages) : 0u;
    const std::uint32_t far_pages =
        (local_begin_chunk > sink_pages) ? (local_begin_chunk - sink_pages) : 0u;
    const std::uint32_t chunk_topk = muse_qsa_prefill_chunk_topk(cfg.budget_blocks);
    const std::uint32_t tile_topk = muse_qsa_prefill_tile_topk(cfg.budget_blocks);
    if (far_pages <= chunk_topk) return Status::make_ok();

    const std::uint32_t protected_pages =
        sink_pages + ((total_vis_pages > local_begin_chunk) ? (total_vis_pages - local_begin_chunk) : 0u);
    const std::uint32_t max_selected_pages =
        std::min(total_vis_pages, protected_pages + std::min(far_pages, chunk_topk));
    const std::uint32_t compact_words = (max_selected_pages + 31u) / 32u;

    int dev_id = 0;
    (void)hipGetDevice(&dev_id);
    if (dev_id < 0 || static_cast<std::size_t>(dev_id) >= kMaxDevices) return Status::make_ok();
    MuseQsaDeviceView v = device_view(dev_id);
    if (v.w_q == nullptr || v.k_cache_i8 == nullptr) return Status::make_ok();

    bf16_t* d_norm = nullptr;
    float* d_tq = nullptr;
    float* d_ts = nullptr;
    float* d_cs = nullptr;
    std::uint32_t* d_cp = nullptr;
    std::uint32_t* d_ak = nullptr;
    std::uint32_t* h_fb = nullptr;
    std::uint32_t* d_tb = nullptr;
    std::uint32_t pf_pages_stride = 0u;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto& ds = devs_[static_cast<std::size_t>(dev_id)];
        if (ds.d_prefill_norm == nullptr || ds.alloc_prefill_rows < ctx.actual_rows ||
            ds.d_pf_tile_q == nullptr || ds.h_pf_fallback == nullptr ||
            ds.alloc_pf_tiles < num_tiles ||
            ds.alloc_pf_pages < total_vis_pages) {
            return Status::make_ok();
        }
        d_norm = ds.d_prefill_norm;
        d_tq = ds.d_pf_tile_q;
        d_ts = ds.d_pf_tile_scores;
        d_cs = ds.d_pf_chunk_scores;
        d_cp = ds.d_pf_chunk_pages;
        d_ak = ds.d_pf_active_k;
        h_fb = ds.h_pf_fallback;
        d_tb = ds.d_pf_tile_bits;
        pf_pages_stride = ds.alloc_pf_pages;
    }

    const std::size_t wq_row_off = static_cast<std::size_t>(global_layer_idx) * (kMuseQsaQHeads * kMuseQsaHeadDim);
    muse_qsa_prefill_tile_q_kernel<<<dim3(num_tiles, kMuseQsaQHeads), dim3(256u), 0u, stream>>>(
        d_norm,
        v.w_q + wq_row_off * kMuseQsaHiddenSize,
        v.w_q_scale + wq_row_off,
        v.q_ln + static_cast<std::size_t>(global_layer_idx) * kMuseQsaHeadDim,
        ctx.actual_rows, num_tiles, d_tq);

    const std::uint32_t pg_groups = (far_pages + 7u) / 8u;
    muse_qsa_prefill_tile_score_kernel<<<dim3(num_tiles, pg_groups), dim3(256u), 0u, stream>>>(
        d_tq, v.k_cache_i8, v.k_cache_scale,
        v.head_scale + static_cast<std::size_t>(global_layer_idx) * kMuseQsaQHeads,
        v.head_bias + static_cast<std::size_t>(global_layer_idx) * kMuseQsaQHeads,
        ctx.row_sequence_slots, global_layer_idx, v.max_sequences, v.max_blocks,
        num_tiles, sink_pages, local_begin_chunk, pf_pages_stride, d_ts);

    muse_qsa_prefill_select_chunk_kernel<<<dim3(1u), dim3(256u), 0u, stream>>>(
        d_ts, pf_pages_stride, num_tiles, total_vis_pages,
        sink_pages, local_begin_chunk, chunk_topk, cfg.fallback_mass_th, d_cs, d_cp, d_ak);

    if (cfg.fallback_mass_th > 0.0f) {
        const hipError_t fb_cp = hipMemcpyAsync(
            h_fb, d_ak + 1u, sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream);
        if (fb_cp != hipSuccess) {
            return Status::hip_error("qsa_sidecar prefill fallback d2h", hipGetErrorString(fb_cp), __FILE__, __LINE__);
        }
        const hipError_t fb_sync = hipStreamSynchronize(stream);
        if (fb_sync != hipSuccess) {
            return Status::hip_error("qsa_sidecar prefill fallback sync", hipGetErrorString(fb_sync), __FILE__, __LINE__);
        }
        if (*h_fb != 0u) {
            executed = false;
            return Status::make_ok();
        }
    }

    muse_qsa_prefill_tile_bits_kernel<<<dim3(num_tiles), dim3(256u), 0u, stream>>>(
        d_ts, pf_pages_stride, ctx.row_positions, ctx.actual_rows,
        d_cp, d_ak, sink_pages, local_begin_chunk, tile_topk, compact_words, d_tb);

    kernel::PagedAttentionCommonArgs common{};
    common.q = q_ready;
    common.output = output;
    common.output_dtype = kernel::PagedAttentionOutputDType::F32;
    common.q_row_stride = q_row_stride;
    common.output_row_stride = output_row_stride;
    common.row_sequence_slots = ctx.row_sequence_slots;
    common.row_positions = ctx.row_positions;
    common.block_tables = ctx.model_state.block_table.block_tables;
    common.block_table_stride = ctx.model_state.block_table.block_table_stride;
    common.max_sequences = ctx.model_state.block_table.max_sequences;
    common.rows = ctx.actual_rows;
    common.layer = kv_layer_idx;
    common.page_tokens = kPageTokens;
    common.q_heads = q_heads;
    common.kv_heads = kv_heads;
    common.head_dim = head_dim;
    common.scale = scale;
    common.sliding_window = 0u;

    hipError_t herr = hipSuccess;
    if (is_rotg4) {
        const auto& kv = ctx.model_state.kv_rotg4;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr || ctx.decode_attn_partials == nullptr) {
            return Status::make_ok();
        }
        const std::uint64_t need_scratch = kernel::rotg4_prefill_splitkv_scratch_bytes(
            ctx.actual_rows, q_heads, kv_heads, head_dim);
        if (static_cast<std::uint64_t>(ctx.decode_attn_partial_bytes) < need_scratch) {
            return Status::make_ok();
        }
        common.num_pages = kv.num_pages;
        common.num_attention_layers = kv.num_attention_layers;
        common.elems_per_token = kv.kv_heads * kv.head_dim;
        common.elems_per_page = kv.page_tokens * common.elems_per_token;
        common.elems_per_layer = kv.num_pages * common.elems_per_page;

        herr = kernel::launch_attention_paged_prefill_rotg4_sparse_d128(
            common,
            kv.k_pool, kv.v_pool,
            kv.k_sink_pool, kv.v_sink_pool,
            kv.page_sink_ids, kv.sink_slots, kv.sink_slot_tokens,
            kv.format,
            d_cp, d_ak, d_tb,
            compact_words, max_selected_pages,
            ctx.decode_attn_partials, ctx.decode_attn_partial_bytes,
            stream,
            kv.k_host_pool, kv.v_host_pool,
            kv.vram_num_pages != 0u ? kv.vram_num_pages : kv.num_pages,
            kv.host_num_pages);
    } else {
        const auto& kv = ctx.model_state.kv_bf16;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr) return Status::make_ok();
        common.num_pages = kv.num_pages;
        common.num_attention_layers = kv.num_attention_layers;
        common.elems_per_token = kv.elems_per_token;
        common.elems_per_page = kv.elems_per_page;
        common.elems_per_layer = kv.elems_per_layer;

        herr = kernel::launch_attention_paged_prefill_bf16_sparse_d128(
            common, kv.k_pool, kv.v_pool, d_cp, d_ak, d_tb, compact_words, stream);
    }
    if (herr != hipSuccess) {
        return Status::hip_error("qsa_sidecar sparse prefill attn", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    execution::record_physical_launch(5u);
    execution::record_optimized_op();
    executed = true;
    return Status::make_ok();
}

Status MuseQsaSidecarRuntime::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        free_device_state_locked(static_cast<int>(d), devs_[d]);
    }
    active_flag_.store(false, std::memory_order_release);
    return Status::make_ok();
}

MuseQsaSidecarRuntime& global_muse_qsa_sidecar() {
    static MuseQsaSidecarRuntime instance;
    return instance;
}

}
