#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdlib>

namespace shelf::execution {
namespace {
using namespace ::shelf::runtime;
using bf16 = __hip_bfloat16;

__global__ void attn_q_preprocess(const bf16* input, const bf16* weight, bf16* gate,
                                  bf16* output, const uint32_t* positions,
                                  const double* freq, uint32_t input_stride,
                                  uint32_t gate_stride, uint32_t output_stride,
                                  uint32_t q_heads, float eps, float factor) {
    const uint32_t row = blockIdx.x / q_heads;
    const uint32_t head = blockIdx.x % q_heads;
    const uint32_t tid = threadIdx.x;
    const bf16* src = input + size_t(row) * input_stride + head * 512u;
    bf16* g = gate + size_t(row) * gate_stride + head * 256u;
    bf16* dst = output + size_t(row) * output_stride + head * 256u;
    float x[4];
    float s0 = 0.0f, s1 = 0.0f;
    for (uint32_t j = 0; j < 4; ++j) x[j] = __bfloat162float(src[tid * 4u + j]);
    s0 += x[0] * x[0]; s1 += x[1] * x[1];
    s0 += x[2] * x[2]; s1 += x[3] * x[3];
    float sum = s0 + s1;
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_down(sum, offset, 32);
    __shared__ float sums[2];
    __shared__ float normalized[256];
    if ((tid & 31u) == 0) sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32u) {
        float v = tid < 2u ? sums[tid] : 0.f;
        for (int offset = 16; offset; offset >>= 1) v += __shfl_down(v, offset, 32);
        if (tid == 0u) sums[0] = rsqrtf(v / 256.f + eps);
    }
    __syncthreads();
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t col = tid * 4u + j;
        normalized[col] = (x[j] * sums[0]) * (1.f + __bfloat162float(weight[col]));
        g[col] = src[256u + col];
    }
    __syncthreads();
    if (tid < 32u) {
        const uint32_t pos = positions ? positions[row] : row;
        double sn, cs;
        sincos(static_cast<double>(pos) * freq[tid], &sn, &cs);
        const float c = static_cast<float>(cs) * factor;
        const float s = static_cast<float>(sn) * factor;
        const float a = normalized[tid], b = normalized[tid + 32u];
        dst[tid] = __float2bfloat16(__fmaf_rn(a, c, -__fmul_rn(b, s)));
        dst[tid + 32u] = __float2bfloat16(__fmaf_rn(b, c, __fmul_rn(a, s)));
    }
    for (uint32_t col = 64u + tid; col < 256u; col += 64u)
        dst[col] = __float2bfloat16(normalized[col]);
}


__global__ void attn_kv_preprocess(const bf16* input, const bf16* weight,
                                   const double* freq, const uint32_t* positions,
                                   ::shelf::kernel::KvAppendCommonArgs a,
                                   bf16* kp, bf16* vp, uint32_t input_stride,
                                   float eps, float factor) {
    const uint32_t row = blockIdx.x / 4u, head = blockIdx.x % 4u;
    const uint32_t tid = threadIdx.x;
    const bf16* src = input + size_t(row) * input_stride + head * 256u;
    float x[4];
    float s0 = 0.f, s1 = 0.f;
    for (uint32_t j = 0; j < 4; ++j) x[j] = __bfloat162float(src[tid * 4u + j]);
    s0 += x[0] * x[0]; s1 += x[1] * x[1];
    s0 += x[2] * x[2]; s1 += x[3] * x[3];
    float sum = s0 + s1;
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_down(sum, offset, 32);
    __shared__ float sums[2];
    __shared__ float normalized[256];
    if ((tid & 31u) == 0u) sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32u) {
        float v = tid < 2u ? sums[tid] : 0.f;
        for (int offset = 16; offset; offset >>= 1) v += __shfl_down(v, offset, 32);
        if (tid == 0u) sums[0] = rsqrtf(v / 256.f + eps);
    }
    __syncthreads();
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t col = tid * 4u + j;
        normalized[col] = (x[j] * sums[0]) * (1.f + __bfloat162float(weight[col]));
    }
    __syncthreads();
    const uint32_t slot = a.row_sequence_slots[row];
    if (slot >= a.max_sequences) return;
    const uint32_t pos = a.row_positions[row];
    const uint32_t logical = pos / a.page_tokens;
    if (logical >= a.block_table_stride) return;
    const uint32_t page = a.block_tables[size_t(slot) * a.block_table_stride + logical];
    if (page >= a.num_pages) return;
    const uint64_t base = uint64_t(a.layer) * a.elems_per_layer +
        uint64_t(page) * a.elems_per_page + uint64_t(pos % a.page_tokens) * a.elems_per_token + head * 256u;
    const bf16* vsrc = reinterpret_cast<const bf16*>(a.v_input) + size_t(row) * a.v_row_stride + head * 256u;
    for (uint32_t j = 0; j < 4; ++j) vp[base + tid * 4u + j] = vsrc[tid * 4u + j];
    if (tid < 32u) {
        const uint32_t rope_pos = positions ? positions[row] : row;
        double sn, cs;
        sincos(static_cast<double>(rope_pos) * freq[tid], &sn, &cs);
        const float c = static_cast<float>(cs) * factor;
        const float s = static_cast<float>(sn) * factor;
        const float x0 = normalized[tid], x1 = normalized[tid + 32u];
        kp[base + tid] = __float2bfloat16(__fmaf_rn(x0, c, -__fmul_rn(x1, s)));
        kp[base + tid + 32u] = __float2bfloat16(__fmaf_rn(x1, c, __fmul_rn(x0, s)));
    }
    for (uint32_t col = 64u + tid; col < 256u; col += 64u)
        kp[base + col] = __float2bfloat16(normalized[col]);
}

}

hipError_t launch_attn_q_preprocess_direct(
    const ::shelf::bf16_t* input, const ::shelf::bf16_t* weight,
    ::shelf::bf16_t* gate, ::shelf::bf16_t* output,
    const uint32_t* positions, const double* inv_freq,
    uint32_t rows, uint32_t input_stride, uint32_t gate_stride,
    uint32_t output_stride, uint32_t q_heads, float eps, float attention_factor,
    hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    attn_q_preprocess<<<rows * q_heads, 64, 0, stream>>>(
        reinterpret_cast<const bf16*>(input), reinterpret_cast<const bf16*>(weight),
        reinterpret_cast<bf16*>(gate), reinterpret_cast<bf16*>(output),
        positions, inv_freq, input_stride, gate_stride, output_stride,
        q_heads, eps, attention_factor);
    return hipGetLastError();
}

hipError_t launch_attn_kv_preprocess_direct(
    const ::shelf::bf16_t* input, const ::shelf::bf16_t* weight,
    const double* inv_freq, const uint32_t* positions,
    const ::shelf::kernel::KvAppendCommonArgs& args,
    ::shelf::bf16_t* k_pool, ::shelf::bf16_t* v_pool,
    uint32_t rows, uint32_t input_stride, float eps, float attention_factor,
    hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    attn_kv_preprocess<<<rows * 4u, 64, 0, stream>>>(
        reinterpret_cast<const bf16*>(input), reinterpret_cast<const bf16*>(weight),
        inv_freq, positions, args,
        reinterpret_cast<bf16*>(k_pool), reinterpret_cast<bf16*>(v_pool),
        input_stride, eps, attention_factor);
    return hipGetLastError();
}

}
