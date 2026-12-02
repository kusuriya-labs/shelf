#include <shelf/kernels/fused/looped_qwen.h>
#include <shelf/core/memory/types.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel {
namespace {

constexpr uint32_t kThreads256 = 256u;
constexpr uint32_t kProjTileRows = 8u;
constexpr uint32_t kOutTileRows = 8u;
constexpr uint32_t kOutWarps = 8u;
constexpr uint32_t kMaxRankSupported = 128u;

__device__ __forceinline__ float bf16_f32(const shelf::bf16_t* p) {
    return __uint_as_float(static_cast<uint32_t>(p->data) << 16);
}

__device__ __forceinline__ shelf::bf16_t f32_bf16(float value) {
    return shelf::bf16_t{static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16(value)))};
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* shared_warps) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        val += __shfl_down(val, off, 32);
    }
    if (lane == 0u) shared_warps[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? shared_warps[lane] : 0.0f;
        #pragma unroll
        for (uint32_t off = 4u; off > 0u; off >>= 1u) {
            w += __shfl_down(w, off, 8);
        }
        if (lane == 0u) shared_warps[0] = w;
    }
    __syncthreads();
    return shared_warps[0];
}

__global__ void __launch_bounds__(kThreads256) looped_ws_entry_stats_kernel(
    const shelf::bf16_t* __restrict__ m_prev,
    const shelf::bf16_t* __restrict__ anchor,
    const float* __restrict__ norm_s,
    float* __restrict__ stats_out,
    uint32_t hidden,
    uint32_t m_prev_stride,
    uint32_t anchor_stride) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const shelf::bf16_t* mp = m_prev + static_cast<uint64_t>(row) * m_prev_stride;
    const shelf::bf16_t* an = anchor + static_cast<uint64_t>(row) * anchor_stride;

    float sum_m2 = 0.0f;
    float sum_a2 = 0.0f;
    for (uint32_t i = tid; i < hidden; i += kThreads256) {
        const float mv = bf16_f32(mp + i);
        const float av = bf16_f32(an + i);
        sum_m2 += mv * mv;
        sum_a2 += av * av;
    }
    __shared__ float s_red[8];
    const float tot_m2 = block_reduce_sum_256(sum_m2, s_red);
    __syncthreads();
    const float tot_a2 = block_reduce_sum_256(sum_a2, s_red);

    const float inv_h = 1.0f / static_cast<float>(hidden);
    const float inv_s = rsqrtf(tot_m2 * inv_h + 1.0e-5f);
    const float inv_a = rsqrtf(tot_a2 * inv_h + 1.0e-5f);

    float sum_ns2 = 0.0f;
    for (uint32_t i = tid; i < hidden; i += kThreads256) {
        const float ns = bf16_f32(mp + i) * inv_s * norm_s[i];
        sum_ns2 += ns * ns;
    }
    __syncthreads();
    const float tot_ns2 = block_reduce_sum_256(sum_ns2, s_red);
    if (tid == 0u) {
        const float rms_a = sqrtf(tot_a2 * inv_h + 1.0e-6f);
        const float rms_ns = sqrtf(tot_ns2 * inv_h + 1.0e-6f);
        stats_out[static_cast<uint64_t>(row) * 3u + 0u] = inv_s;
        stats_out[static_cast<uint64_t>(row) * 3u + 1u] = inv_a;
        stats_out[static_cast<uint64_t>(row) * 3u + 2u] = rms_a / rms_ns;
    }
}

__global__ void __launch_bounds__(kThreads256) looped_ws_entry_proj_a_kernel(
    const shelf::bf16_t* __restrict__ m_prev,
    const shelf::bf16_t* __restrict__ anchor,
    const float* __restrict__ norm_s,
    const float* __restrict__ norm_a,
    const shelf::bf16_t* __restrict__ entry_a,
    const float* __restrict__ stats,
    float* __restrict__ latent_out,
    uint32_t rows,
    uint32_t hidden,
    uint32_t rank,
    uint32_t m_prev_stride,
    uint32_t anchor_stride) {
    const uint32_t r = blockIdx.x;
    const uint32_t row_base = blockIdx.y * kProjTileRows;
    if (r >= rank || row_base >= rows) return;
    const uint32_t tile_rows = (rows - row_base) < kProjTileRows ? (rows - row_base) : kProjTileRows;
    const uint32_t tid = threadIdx.x;

    __shared__ float s_inv_s[kProjTileRows];
    __shared__ float s_inv_a[kProjTileRows];
    if (tid < tile_rows) {
        s_inv_s[tid] = stats[static_cast<uint64_t>(row_base + tid) * 3u + 0u];
        s_inv_a[tid] = stats[static_cast<uint64_t>(row_base + tid) * 3u + 1u];
    }
    __syncthreads();

    const shelf::bf16_t* ea_s = entry_a + static_cast<uint64_t>(r) * (2u * hidden);
    const shelf::bf16_t* ea_a = ea_s + hidden;

    float acc[kProjTileRows];
    #pragma unroll
    for (uint32_t j = 0u; j < kProjTileRows; ++j) acc[j] = 0.0f;

    for (uint32_t k = tid; k < hidden; k += kThreads256) {
        const float ws = norm_s[k] * bf16_f32(ea_s + k);
        const float wa = norm_a[k] * bf16_f32(ea_a + k);
        #pragma unroll
        for (uint32_t j = 0u; j < kProjTileRows; ++j) {
            if (j < tile_rows) {
                const uint64_t ridx = row_base + j;
                const float mpv = bf16_f32(m_prev + ridx * m_prev_stride + k) * s_inv_s[j];
                const float anv = bf16_f32(anchor + ridx * anchor_stride + k) * s_inv_a[j];
                acc[j] += mpv * ws + anv * wa;
            }
        }
    }

    __shared__ float s_warp[kProjTileRows][8];
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    #pragma unroll
    for (uint32_t j = 0u; j < kProjTileRows; ++j) {
        if (j < tile_rows) {
            float v = acc[j];
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                v += __shfl_down(v, off, 32);
            }
            if (lane == 0u) s_warp[j][warp] = v;
        }
    }
    __syncthreads();

    if (tid < tile_rows) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[tid][w];
        latent_out[static_cast<uint64_t>(row_base + tid) * rank + r] = tot;
    }
}

__global__ void __launch_bounds__(kThreads256) looped_ws_entry_out_kernel(
    const shelf::bf16_t* __restrict__ m_prev,
    const shelf::bf16_t* __restrict__ anchor,
    const float* __restrict__ norm_s,
    const shelf::bf16_t* __restrict__ entry_b,
    const float* __restrict__ gs_eff,
    const float* __restrict__ gm_eff,
    const float* __restrict__ stats,
    const float* __restrict__ latent,
    shelf::bf16_t* __restrict__ output,
    uint32_t rows,
    uint32_t hidden,
    uint32_t rank,
    uint32_t m_prev_stride,
    uint32_t anchor_stride,
    uint32_t output_stride) {
    const uint32_t col_base = blockIdx.x * kOutWarps;
    const uint32_t row_base = blockIdx.y * kOutTileRows;
    if (col_base >= hidden || row_base >= rows) return;
    const uint32_t tile_rows = (rows - row_base) < kOutTileRows ? (rows - row_base) : kOutTileRows;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col = col_base + warp;

    __shared__ float s_latent[kOutTileRows][kMaxRankSupported];
    __shared__ float s_inv_s[kOutTileRows];
    __shared__ float s_match[kOutTileRows];

    if (tid < tile_rows) {
        s_inv_s[tid] = stats[static_cast<uint64_t>(row_base + tid) * 3u + 0u];
        s_match[tid] = stats[static_cast<uint64_t>(row_base + tid) * 3u + 2u];
    }
    const uint32_t total_lat = tile_rows * rank;
    for (uint32_t idx = tid; idx < total_lat; idx += kThreads256) {
        const uint32_t r = idx / rank;
        const uint32_t k = idx % rank;
        s_latent[r][k] = latent[static_cast<uint64_t>(row_base + r) * rank + k];
    }
    __syncthreads();

    if (col >= hidden) return;
    const shelf::bf16_t* eb_row = entry_b + static_cast<uint64_t>(col) * rank;

    float dot[kOutTileRows];
    #pragma unroll
    for (uint32_t j = 0u; j < kOutTileRows; ++j) dot[j] = 0.0f;

    for (uint32_t k = lane; k < rank; k += 32u) {
        const float w = bf16_f32(eb_row + k);
        #pragma unroll
        for (uint32_t j = 0u; j < kOutTileRows; ++j) {
            if (j < tile_rows) dot[j] += w * s_latent[j][k];
        }
    }
    #pragma unroll
    for (uint32_t j = 0u; j < kOutTileRows; ++j) {
        if (j < tile_rows) {
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                dot[j] += __shfl_down(dot[j], off, 32);
            }
        }
    }

    if (lane == 0u) {
        const float gs = gs_eff[col];
        const float gm = gm_eff[col];
        const float nw = norm_s[col];
        for (uint32_t j = 0u; j < tile_rows; ++j) {
            const uint64_t ridx = row_base + j;
            const float mp = bf16_f32(m_prev + ridx * m_prev_stride + col);
            const float an = bf16_f32(anchor + ridx * anchor_stride + col);
            const float s_hat = mp * s_inv_s[j] * nw * s_match[j];
            const float out_v = an + gs * (s_hat - an) + gm * dot[j];
            output[ridx * output_stride + col] = f32_bf16(out_v);
        }
    }
}

__global__ void __launch_bounds__(kThreads256) looped_mixer_stats_kernel(
    const shelf::bf16_t* __restrict__ m_prev,
    float* __restrict__ inv_rms_out,
    uint32_t hidden,
    uint32_t m_prev_stride) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const shelf::bf16_t* mp = m_prev + static_cast<uint64_t>(row) * m_prev_stride;
    float sum2 = 0.0f;
    for (uint32_t i = tid; i < hidden; i += kThreads256) {
        const float v = bf16_f32(mp + i);
        sum2 += v * v;
    }
    __shared__ float s_red[8];
    const float tot = block_reduce_sum_256(sum2, s_red);
    if (tid == 0u) {
        inv_rms_out[row] = rsqrtf(tot / static_cast<float>(hidden) + 1.0e-5f);
    }
}

__global__ void __launch_bounds__(kThreads256) looped_mixer_proj_a_kernel(
    const shelf::bf16_t* __restrict__ m_prev,
    const float* __restrict__ norm_w,
    const shelf::bf16_t* __restrict__ mix_a,
    const float* __restrict__ inv_rms,
    float* __restrict__ latent_out,
    uint32_t rows,
    uint32_t hidden,
    uint32_t rank,
    uint32_t m_prev_stride) {
    const uint32_t r = blockIdx.x;
    const uint32_t row_base = blockIdx.y * kProjTileRows;
    if (r >= rank || row_base >= rows) return;
    const uint32_t tile_rows = (rows - row_base) < kProjTileRows ? (rows - row_base) : kProjTileRows;
    const uint32_t tid = threadIdx.x;

    __shared__ float s_inv[kProjTileRows];
    if (tid < tile_rows) {
        s_inv[tid] = inv_rms[row_base + tid];
    }
    __syncthreads();

    const shelf::bf16_t* ma = mix_a + static_cast<uint64_t>(r) * hidden;
    float acc[kProjTileRows];
    #pragma unroll
    for (uint32_t j = 0u; j < kProjTileRows; ++j) acc[j] = 0.0f;

    for (uint32_t k = tid; k < hidden; k += kThreads256) {
        const float w = norm_w[k] * bf16_f32(ma + k);
        #pragma unroll
        for (uint32_t j = 0u; j < kProjTileRows; ++j) {
            if (j < tile_rows) {
                const float v = bf16_f32(
                    m_prev + static_cast<uint64_t>(row_base + j) * m_prev_stride + k);
                acc[j] += (v * s_inv[j]) * w;
            }
        }
    }

    __shared__ float s_warp[kProjTileRows][8];
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    #pragma unroll
    for (uint32_t j = 0u; j < kProjTileRows; ++j) {
        if (j < tile_rows) {
            float v = acc[j];
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                v += __shfl_down(v, off, 32);
            }
            if (lane == 0u) s_warp[j][warp] = v;
        }
    }
    __syncthreads();

    if (tid < tile_rows) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[tid][w];
        latent_out[static_cast<uint64_t>(row_base + tid) * rank + r] = tot;
    }
}

__global__ void __launch_bounds__(kThreads256) looped_mixer_out_kernel(
    const shelf::bf16_t* __restrict__ x,
    const shelf::bf16_t* __restrict__ mix_b,
    const float* __restrict__ g_eff,
    const float* __restrict__ dk_eff,
    const float* __restrict__ latent,
    shelf::bf16_t* __restrict__ output,
    uint32_t rows,
    uint32_t hidden,
    uint32_t rank,
    uint32_t x_stride,
    uint32_t output_stride) {
    const uint32_t col_base = blockIdx.x * kOutWarps;
    const uint32_t row_base = blockIdx.y * kOutTileRows;
    if (col_base >= hidden || row_base >= rows) return;
    const uint32_t tile_rows = (rows - row_base) < kOutTileRows ? (rows - row_base) : kOutTileRows;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col = col_base + warp;

    __shared__ float s_latent[kOutTileRows][kMaxRankSupported];
    const uint32_t total_lat = tile_rows * rank;
    for (uint32_t idx = tid; idx < total_lat; idx += kThreads256) {
        const uint32_t r = idx / rank;
        const uint32_t k = idx % rank;
        s_latent[r][k] = latent[static_cast<uint64_t>(row_base + r) * rank + k];
    }
    __syncthreads();

    if (col >= hidden) return;
    const shelf::bf16_t* mb = mix_b + static_cast<uint64_t>(col) * rank;

    float dot[kOutTileRows];
    #pragma unroll
    for (uint32_t j = 0u; j < kOutTileRows; ++j) dot[j] = 0.0f;

    for (uint32_t k = lane; k < rank; k += 32u) {
        const float w = bf16_f32(mb + k);
        #pragma unroll
        for (uint32_t j = 0u; j < kOutTileRows; ++j) {
            if (j < tile_rows) dot[j] += w * s_latent[j][k];
        }
    }
    #pragma unroll
    for (uint32_t j = 0u; j < kOutTileRows; ++j) {
        if (j < tile_rows) {
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                dot[j] += __shfl_down(dot[j], off, 32);
            }
        }
    }

    if (lane == 0u) {
        const float g = g_eff[col];
        const float one_dk = 1.0f + dk_eff[col];
        for (uint32_t j = 0u; j < tile_rows; ++j) {
            const uint64_t ridx = row_base + j;
            const float xv = bf16_f32(x + ridx * x_stride + col);
            output[ridx * output_stride + col] = f32_bf16(xv * one_dk + g * dot[j]);
        }
    }
}

__global__ void __launch_bounds__(kThreads256) looped_lora_proj_a_kernel(
    const shelf::bf16_t* __restrict__ x,
    const shelf::bf16_t* __restrict__ lora_a,
    float* __restrict__ latent_out,
    uint32_t rows,
    uint32_t in_features,
    uint32_t rank,
    uint32_t x_stride) {
    const uint32_t r = blockIdx.x;
    const uint32_t row_base = blockIdx.y * kProjTileRows;
    if (r >= rank || row_base >= rows) return;
    const uint32_t tile_rows = (rows - row_base) < kProjTileRows ? (rows - row_base) : kProjTileRows;
    const uint32_t tid = threadIdx.x;
    const shelf::bf16_t* la = lora_a + static_cast<uint64_t>(r) * in_features;

    float acc[kProjTileRows];
    #pragma unroll
    for (uint32_t j = 0u; j < kProjTileRows; ++j) acc[j] = 0.0f;

    for (uint32_t k = tid; k < in_features; k += kThreads256) {
        const float aw = bf16_f32(la + k);
        #pragma unroll
        for (uint32_t j = 0u; j < kProjTileRows; ++j) {
            if (j < tile_rows) {
                const float xv = bf16_f32(
                    x + static_cast<uint64_t>(row_base + j) * x_stride + k);
                acc[j] += xv * aw;
            }
        }
    }

    __shared__ float s_warp[kProjTileRows][8];
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    #pragma unroll
    for (uint32_t j = 0u; j < kProjTileRows; ++j) {
        if (j < tile_rows) {
            float v = acc[j];
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                v += __shfl_down(v, off, 32);
            }
            if (lane == 0u) s_warp[j][warp] = v;
        }
    }
    __syncthreads();

    if (tid < tile_rows) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[tid][w];
        latent_out[static_cast<uint64_t>(row_base + tid) * rank + r] = tot;
    }
}

__global__ void __launch_bounds__(kThreads256) looped_lora_add_b_kernel(
    const void* __restrict__ y_base,
    const shelf::bf16_t* __restrict__ lora_b,
    const float* __restrict__ gate_eff,
    float uniform_scale,
    const float* __restrict__ latent,
    void* __restrict__ output,
    uint32_t rows,
    uint32_t out_features,
    uint32_t rank,
    uint32_t y_base_stride,
    uint32_t output_stride,
    uint32_t y_base_is_f32,
    uint32_t output_is_f32) {
    const uint32_t col_base = blockIdx.x * kOutWarps;
    const uint32_t row_base = blockIdx.y * kOutTileRows;
    if (col_base >= out_features || row_base >= rows) return;
    const uint32_t tile_rows = (rows - row_base) < kOutTileRows ? (rows - row_base) : kOutTileRows;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col = col_base + warp;

    __shared__ float s_latent[kOutTileRows][kMaxRankSupported];
    const uint32_t total_lat = tile_rows * rank;
    for (uint32_t idx = tid; idx < total_lat; idx += kThreads256) {
        const uint32_t r = idx / rank;
        const uint32_t k = idx % rank;
        const float g = gate_eff != nullptr ? gate_eff[k] : uniform_scale;
        s_latent[r][k] = latent[static_cast<uint64_t>(row_base + r) * rank + k] * g;
    }
    __syncthreads();

    if (col >= out_features) return;
    const shelf::bf16_t* lb = lora_b + static_cast<uint64_t>(col) * rank;

    float dot[kOutTileRows];
    #pragma unroll
    for (uint32_t j = 0u; j < kOutTileRows; ++j) dot[j] = 0.0f;

    for (uint32_t k = lane; k < rank; k += 32u) {
        const float w = bf16_f32(lb + k);
        #pragma unroll
        for (uint32_t j = 0u; j < kOutTileRows; ++j) {
            if (j < tile_rows) dot[j] += w * s_latent[j][k];
        }
    }
    #pragma unroll
    for (uint32_t j = 0u; j < kOutTileRows; ++j) {
        if (j < tile_rows) {
            #pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                dot[j] += __shfl_down(dot[j], off, 32);
            }
        }
    }

    if (lane == 0u) {
        for (uint32_t j = 0u; j < tile_rows; ++j) {
            const uint64_t ridx = row_base + j;
            const float yv = y_base_is_f32 != 0u
                ? static_cast<const float*>(y_base)[ridx * y_base_stride + col]
                : bf16_f32(static_cast<const shelf::bf16_t*>(y_base) + ridx * y_base_stride + col);
            const float res = yv + dot[j];
            if (output_is_f32 != 0u) {
                static_cast<float*>(output)[ridx * output_stride + col] = res;
            } else {
                static_cast<shelf::bf16_t*>(output)[ridx * output_stride + col] = f32_bf16(res);
            }
        }
    }
}

__device__ __forceinline__ uint32_t step_think(
    uint32_t s,
    int32_t tok,
    int32_t start_id,
    int32_t end_id) {
    if (tok == start_id) return 1u;
    if (tok == end_id) return 0u;
    return s;
}

__global__ void __launch_bounds__(kThreads256) looped_think_mask_kernel(
    uint32_t* __restrict__ think_state,
    uint32_t* __restrict__ think_mask,
    const ::shelf::runtime::DeviceBatchContext* __restrict__ batch_ctx,
    const int32_t* __restrict__ tree_row_parent,
    int32_t start_id,
    int32_t end_id,
    uint32_t rows,
    uint32_t state_cap,
    uint32_t mask_cap) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n = rows < mask_cap ? rows : mask_cap;

    if (batch_ctx == nullptr || batch_ctx->token_ids == nullptr) {
        if (tid == 0u) {
            uint32_t s = (think_state != nullptr && state_cap > 0u) ? (think_state[0] != 0u ? 1u : 0u) : 0u;
            for (uint32_t r = 0u; r < n; ++r) think_mask[r] = s;
        }
        return;
    }

    if (batch_ctx->requests == nullptr || batch_ctx->num_requests == 0u) {
        if (tid == 0u) {
            uint32_t s = (think_state != nullptr && state_cap > 0u) ? (think_state[0] != 0u ? 1u : 0u) : 0u;
            for (uint32_t r = 0u; r < n; ++r) {
                s = step_think(s, batch_ctx->token_ids[r], start_id, end_id);
                think_mask[r] = s;
            }
            if (think_state != nullptr && state_cap > 0u) think_state[0] = s;
        }
        return;
    }

    for (uint32_t req_idx = tid; req_idx < batch_ctx->num_requests; req_idx += kThreads256) {
        const auto& req = batch_ctx->requests[req_idx];
        const uint32_t slot = req.request_handle.slot;
        const uint32_t initial = (req.prefix_length != 0u && think_state != nullptr && slot < state_cap)
            ? (think_state[slot] != 0u ? 1u : 0u) : 0u;
        uint32_t s = initial;
        const bool tree = tree_row_parent != nullptr &&
            req.execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY;
        const uint32_t begin = req.row_begin;
        const uint32_t end = (begin + req.row_count) < n ? (begin + req.row_count) : n;
        for (uint32_t r = begin; r < end; ++r) {
            if (tree) {
                const uint32_t parent = static_cast<uint32_t>(tree_row_parent[r]);
                s = parent >= begin && parent < r ? think_mask[parent] : initial;
            }
            s = step_think(s, batch_ctx->token_ids[r], start_id, end_id);
            think_mask[r] = s;
        }
        if (think_state != nullptr && slot < state_cap &&
            req.execution_class != ::shelf::runtime::ExecutionClass::SPEC_VERIFY &&
            end > begin) {
            think_state[slot] = s;
        }
    }
}

__global__ void __launch_bounds__(kThreads256) looped_cd_hidden_kernel(
    const shelf::bf16_t* __restrict__ m_last,
    const shelf::bf16_t* __restrict__ m_prev,
    const uint32_t* __restrict__ think_mask,
    shelf::bf16_t* __restrict__ output,
    float alpha,
    uint32_t hidden,
    uint32_t m_last_stride,
    uint32_t m_prev_stride,
    uint32_t output_stride,
    uint32_t mask_cap) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const shelf::bf16_t* ml = m_last + static_cast<uint64_t>(row) * m_last_stride;
    shelf::bf16_t* out = output + static_cast<uint64_t>(row) * output_stride;

    const bool active = alpha != 0.0f && (think_mask == nullptr || (row < mask_cap && think_mask[row] != 0u));
    if (!active) {
        for (uint32_t i = tid; i < hidden; i += kThreads256) {
            out[i] = ml[i];
        }
        return;
    }

    const shelf::bf16_t* mp = m_prev + static_cast<uint64_t>(row) * m_prev_stride;
    float sum_a2 = 0.0f;
    float sum_h2 = 0.0f;
    for (uint32_t i = tid; i < hidden; i += kThreads256) {
        const float a = bf16_f32(ml + i);
        const float b = bf16_f32(mp + i);
        const float h = a + alpha * (a - b);
        sum_a2 += a * a;
        sum_h2 += h * h;
    }

    __shared__ float s_red[8];
    const float tot_a2 = block_reduce_sum_256(sum_a2, s_red);
    __syncthreads();
    const float tot_h2 = block_reduce_sum_256(sum_h2, s_red);

    const float inv_h = 1.0f / static_cast<float>(hidden);
    const float rms_a = sqrtf(tot_a2 * inv_h);
    const float rms_h = sqrtf(tot_h2 * inv_h);
    if (!isfinite(rms_a) || !isfinite(rms_h) || rms_h == 0.0f) {
        for (uint32_t i = tid; i < hidden; i += kThreads256) out[i] = ml[i];
        return;
    }
    const float scale = rms_a / (rms_h + 1.0e-6f);

    for (uint32_t i = tid; i < hidden; i += kThreads256) {
        const float a = bf16_f32(ml + i);
        const float b = bf16_f32(mp + i);
        const float h = (a + alpha * (a - b)) * scale;
        out[i] = f32_bf16(h);
    }
}

__global__ void __launch_bounds__(1) looped_think_commit_from_mask_kernel(
    uint32_t* think_state,
    uint32_t slot,
    const uint32_t* think_mask,
    uint32_t winning_row) {
    if (think_state != nullptr && think_mask != nullptr) {
        think_state[slot] = think_mask[winning_row] != 0u ? 1u : 0u;
    }
}

__global__ void __launch_bounds__(1) looped_think_state_set_kernel(
    uint32_t* think_state,
    uint32_t slot,
    uint32_t value) {
    if (think_state != nullptr) {
        think_state[slot] = value != 0u ? 1u : 0u;
    }
}

uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

}

hipError_t launch_looped_workspace_entry(
    const LoopedWorkspaceEntryArgs& args,
    hipStream_t stream) {
    if (args.rows == 0u || args.hidden == 0u || args.rank == 0u ||
        args.rank > kMaxRankSupported) {
        return hipErrorInvalidValue;
    }
    const uint64_t stats_floats = static_cast<uint64_t>(args.rows) * 3u;
    const uint64_t stats_aligned = (stats_floats + 63ull) & ~63ull;
    const uint64_t needed = stats_aligned + static_cast<uint64_t>(args.rows) * args.rank;
    if (args.scratch == nullptr || args.scratch_floats < needed) {
        return hipErrorInvalidValue;
    }
    float* latent = args.scratch + stats_aligned;
    looped_ws_entry_stats_kernel<<<args.rows, kThreads256, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(args.m_prev),
        static_cast<const shelf::bf16_t*>(args.anchor),
        args.norm_s, args.scratch, args.hidden, args.m_prev_stride, args.anchor_stride);
    const dim3 proj_grid(args.rank, ceil_div_u32(args.rows, kProjTileRows));
    looped_ws_entry_proj_a_kernel<<<proj_grid, kThreads256, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(args.m_prev),
        static_cast<const shelf::bf16_t*>(args.anchor),
        args.norm_s, args.norm_a,
        static_cast<const shelf::bf16_t*>(args.entry_a),
        args.scratch, latent,
        args.rows, args.hidden, args.rank, args.m_prev_stride, args.anchor_stride);
    const dim3 out_grid(ceil_div_u32(args.hidden, kOutWarps), ceil_div_u32(args.rows, kOutTileRows));
    looped_ws_entry_out_kernel<<<out_grid, kThreads256, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(args.m_prev),
        static_cast<const shelf::bf16_t*>(args.anchor),
        args.norm_s,
        static_cast<const shelf::bf16_t*>(args.entry_b),
        args.gs_eff, args.gm_eff, args.scratch, latent,
        static_cast<shelf::bf16_t*>(args.output),
        args.rows, args.hidden, args.rank,
        args.m_prev_stride, args.anchor_stride, args.output_stride);
    return hipGetLastError();
}

hipError_t launch_looped_cross_pass_mixer(
    const LoopedCrossPassMixerArgs& args,
    hipStream_t stream) {
    if (args.rows == 0u || args.hidden == 0u || args.rank == 0u ||
        args.rank > kMaxRankSupported) {
        return hipErrorInvalidValue;
    }
    const uint64_t stats_aligned = (static_cast<uint64_t>(args.rows) + 63ull) & ~63ull;
    const uint64_t needed = stats_aligned + static_cast<uint64_t>(args.rows) * args.rank;
    if (args.scratch == nullptr || args.scratch_floats < needed) {
        return hipErrorInvalidValue;
    }
    float* latent = args.scratch + stats_aligned;
    looped_mixer_stats_kernel<<<args.rows, kThreads256, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(args.m_prev),
        args.scratch, args.hidden, args.m_prev_stride);
    const dim3 proj_grid(args.rank, ceil_div_u32(args.rows, kProjTileRows));
    looped_mixer_proj_a_kernel<<<proj_grid, kThreads256, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(args.m_prev),
        args.norm_w,
        static_cast<const shelf::bf16_t*>(args.mix_a),
        args.scratch, latent,
        args.rows, args.hidden, args.rank, args.m_prev_stride);
    const dim3 out_grid(ceil_div_u32(args.hidden, kOutWarps), ceil_div_u32(args.rows, kOutTileRows));
    looped_mixer_out_kernel<<<out_grid, kThreads256, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(args.x),
        static_cast<const shelf::bf16_t*>(args.mix_b),
        args.g_eff, args.dk_eff, latent,
        static_cast<shelf::bf16_t*>(args.output),
        args.rows, args.hidden, args.rank, args.x_stride, args.output_stride);
    return hipGetLastError();
}

hipError_t launch_looped_lora_add(
    const LoopedLoraAddArgs& args,
    hipStream_t stream) {
    if (args.rows == 0u || args.in_features == 0u || args.out_features == 0u ||
        args.rank == 0u || args.rank > kMaxRankSupported) {
        return hipErrorInvalidValue;
    }
    const uint64_t needed = static_cast<uint64_t>(args.rows) * args.rank;
    if (args.scratch == nullptr || args.scratch_floats < needed) {
        return hipErrorInvalidValue;
    }
    const dim3 proj_grid(args.rank, ceil_div_u32(args.rows, kProjTileRows));
    looped_lora_proj_a_kernel<<<proj_grid, kThreads256, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(args.x),
        static_cast<const shelf::bf16_t*>(args.lora_a),
        args.scratch, args.rows, args.in_features, args.rank, args.x_stride);
    const dim3 out_grid(ceil_div_u32(args.out_features, kOutWarps),
                        ceil_div_u32(args.rows, kOutTileRows));
    looped_lora_add_b_kernel<<<out_grid, kThreads256, 0, stream>>>(
        args.y_base,
        static_cast<const shelf::bf16_t*>(args.lora_b),
        args.gate_eff, args.uniform_scale, args.scratch, args.output,
        args.rows, args.out_features, args.rank,
        args.y_base_stride, args.output_stride,
        args.y_base_is_f32, args.output_is_f32);
    return hipGetLastError();
}

hipError_t launch_looped_cd_hidden(
    const LoopedCdHiddenArgs& args,
    hipStream_t stream) {
    if (args.rows == 0u || args.hidden == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.alpha != 0.0f && args.gate_mode == 1u) {
        if (args.think_mask == nullptr || args.think_mask_capacity < args.rows) return hipErrorInvalidValue;
        looped_think_mask_kernel<<<1u, kThreads256, 0, stream>>>(
            args.think_state, args.think_mask, args.batch_ctx, args.tree_row_parent,
            args.think_start_id, args.think_end_id,
            args.rows, args.think_state_capacity, args.think_mask_capacity);
    }
    looped_cd_hidden_kernel<<<args.rows, kThreads256, 0, stream>>>(
        static_cast<const shelf::bf16_t*>(args.m_last),
        static_cast<const shelf::bf16_t*>(args.m_prev),
        args.gate_mode == 1u ? args.think_mask : nullptr,
        static_cast<shelf::bf16_t*>(args.output),
        args.gate_mode == 0u ? 0.0f : args.alpha, args.hidden,
        args.m_last_stride, args.m_prev_stride, args.output_stride,
        args.think_mask_capacity);
    return hipGetLastError();
}

hipError_t launch_looped_think_commit_from_mask(
    uint32_t* think_state,
    uint32_t slot,
    const uint32_t* think_mask,
    uint32_t winning_row,
    hipStream_t stream) {
    if (think_state == nullptr || think_mask == nullptr) return hipSuccess;
    looped_think_commit_from_mask_kernel<<<1u, 1u, 0, stream>>>(
        think_state, slot, think_mask, winning_row);
    return hipGetLastError();
}

hipError_t launch_looped_think_state_set(
    uint32_t* think_state,
    uint32_t slot,
    uint32_t value,
    hipStream_t stream) {
    if (think_state == nullptr) return hipSuccess;
    looped_think_state_set_kernel<<<1u, 1u, 0, stream>>>(think_state, slot, value);
    return hipGetLastError();
}

}
