#include <shelf/kernels/dflash2/attention.h>
#include <shelf/kernels/optimized/detail/vector_io.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel {

using namespace ::shelf::kernel::detail;

constexpr uint32_t kAttentionThreads = 128u;
constexpr uint32_t kAttentionSharedBytesLimit = 32u * 1024u;

constexpr uint32_t kAttentionGqaGroup = 4u;
constexpr uint32_t kAttentionGqaWaves = 8u;
constexpr uint32_t kAttentionGqaThreads = kAttentionGqaWaves * 32u;
constexpr uint32_t kAttentionGqaHeadDim = 128u;
static_assert(kAttentionGqaHeadDim == 32u * kVec);

namespace {

struct RingAttentionView {
    const bf16* k_ring;
    const bf16* v_ring;
    uint32_t ring_capacity;
    uint32_t ring_row_stride;
    uint32_t context_rows;
    uint32_t context_start_position;
    uint32_t block_position_start;
    uint32_t block_rows;
};

__device__ float block_reduce_max(float value, float* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t step = blockDim.x / 2u; step > 0u; step >>= 1u) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + step]);
        }
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}

__device__ float block_reduce_sum(float value, float* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t step = blockDim.x / 2u; step > 0u; step >>= 1u) {
        if (threadIdx.x < step) {
            scratch[threadIdx.x] += scratch[threadIdx.x + step];
        }
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ bool attention_in_window(
    int64_t key_position,
    int64_t query_position,
    uint32_t sliding_window,
    bool is_causal) {
    const int64_t distance = key_position - query_position;
    if (is_causal) {
        return distance <= 0 && -distance < static_cast<int64_t>(sliding_window);
    }
    const int64_t abs_distance = distance < 0 ? -distance : distance;
    return abs_distance < static_cast<int64_t>(sliding_window);
}

__global__ void dflash2_attention_kernel(
    const bf16* q,
    uint32_t q_row_stride,
    const bf16* k_ctx,
    const bf16* v_ctx,
    uint32_t context_rows,
    uint32_t context_row_stride,
    const bf16* k_noise,
    const bf16* v_noise,
    uint32_t block_rows,
    uint32_t noise_row_stride,
    bf16* output,
    uint32_t output_row_stride,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t context_position_start,
    uint32_t block_position_start,
    uint32_t sliding_window,
    float scale,
    bool is_causal) {
    extern __shared__ float smem[];
    float* sq = smem;
    float* scores = sq + head_dim;
    float* scratch = scores + context_rows + block_rows;

    const uint32_t row = blockIdx.y;
    const uint32_t head = blockIdx.x;
    if (row >= block_rows || head >= q_heads) return;

    const uint32_t keys = context_rows + block_rows;
    const uint32_t group = q_heads / kv_heads;
    const uint32_t kv_head = head / group;
    const int64_t query_position = static_cast<int64_t>(block_position_start) + row;

    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        sq[d] = bf16_to_f32(q[static_cast<std::size_t>(row) * q_row_stride +
                              static_cast<std::size_t>(head) * head_dim + d]);
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (uint32_t k = threadIdx.x; k < keys; k += blockDim.x) {
        const bool is_context = k < context_rows;
        const uint32_t index = is_context ? k : (k - context_rows);
        const int64_t key_position = is_context
                                         ? static_cast<int64_t>(context_position_start) + index
                                         : static_cast<int64_t>(block_position_start) + index;
        float score = -INFINITY;
        if (attention_in_window(key_position, query_position, sliding_window, is_causal)) {
            const bf16* k_row = is_context
                                    ? k_ctx + static_cast<std::size_t>(index) * context_row_stride
                                    : k_noise + static_cast<std::size_t>(index) * noise_row_stride;
            const bf16* k_base = k_row + static_cast<std::size_t>(kv_head) * head_dim;
            float acc = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) {
                acc += sq[d] * bf16_to_f32(k_base[d]);
            }
            score = acc * scale;
        }
        scores[k] = score;
        local_max = fmaxf(local_max, score);
    }
    const float max_score = block_reduce_max(local_max, scratch);

    float local_sum = 0.0f;
    for (uint32_t k = threadIdx.x; k < keys; k += blockDim.x) {
        const float e = expf(scores[k] - max_score);
        scores[k] = e;
        local_sum += e;
    }
    const float sum_score = block_reduce_sum(local_sum, scratch);
    const float inv_sum = sum_score > 0.0f ? 1.0f / sum_score : 0.0f;

    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < keys; ++k) {
            const float weight = scores[k];
            if (weight == 0.0f) continue;
            const bool is_context = k < context_rows;
            const uint32_t index = is_context ? k : (k - context_rows);
            const bf16* v_row = is_context
                                    ? v_ctx + static_cast<std::size_t>(index) * context_row_stride
                                    : v_noise + static_cast<std::size_t>(index) * noise_row_stride;
            acc += weight * bf16_to_f32(v_row[static_cast<std::size_t>(kv_head) * head_dim + d]);
        }
        output[static_cast<std::size_t>(row) * output_row_stride +
               static_cast<std::size_t>(head) * head_dim + d] = f32_to_bf16(acc * inv_sum);
    }
}

__device__ __forceinline__ uint32_t ring_slot(uint32_t start, uint32_t key, uint32_t capacity) {
    const uint32_t until_wrap = capacity - start;
    return key < until_wrap ? start + key : key - until_wrap;
}

__device__ __forceinline__ void attention_ring_body(
    float* smem,
    const RingAttentionView& view,
    uint32_t keys_alloc,
    uint32_t row,
    uint32_t head,
    uint32_t noise_row_stride,
    uint32_t sliding_window,
    const bf16* q_row,
    const bf16* k_noise,
    const bf16* v_noise,
    bf16* out_row,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    float scale,
    bool is_causal) {
    float* sq = smem;
    float* scores = sq + head_dim;
    float* scratch = scores + keys_alloc;

    const uint32_t keys = view.context_rows + view.block_rows;
    const uint32_t group = q_heads / kv_heads;
    const uint32_t kv_head = head / group;
    const int64_t query_position = static_cast<int64_t>(view.block_position_start) + row;
    const uint32_t start_slot = view.context_start_position % view.ring_capacity;

    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        sq[d] = bf16_to_f32(q_row[static_cast<std::size_t>(head) * head_dim + d]);
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (uint32_t k = threadIdx.x; k < keys; k += blockDim.x) {
        const bool is_context = k < view.context_rows;
        const uint32_t index = is_context ? k : (k - view.context_rows);
        const int64_t key_position =
            is_context ? static_cast<int64_t>(view.context_start_position) + index
                       : static_cast<int64_t>(view.block_position_start) + index;
        float score = -INFINITY;
        if (attention_in_window(key_position, query_position, sliding_window, is_causal)) {
            const bf16* k_row;
            if (is_context) {
                const uint32_t slot = ring_slot(start_slot, index, view.ring_capacity);
                k_row = view.k_ring + static_cast<std::size_t>(slot) * view.ring_row_stride;
            } else {
                k_row = k_noise + static_cast<std::size_t>(index) * noise_row_stride;
            }
            const bf16* k_base = k_row + static_cast<std::size_t>(kv_head) * head_dim;
            float acc = 0.0f;
            #pragma unroll 8
            for (uint32_t d = 0; d < head_dim; ++d) {
                acc += sq[d] * bf16_to_f32(k_base[d]);
            }
            score = acc * scale;
        }
        scores[k] = score;
        local_max = fmaxf(local_max, score);
    }
    const float max_score = block_reduce_max(local_max, scratch);

    float local_sum = 0.0f;
    for (uint32_t k = threadIdx.x; k < keys; k += blockDim.x) {
        const float e = expf(scores[k] - max_score);
        scores[k] = e;
        local_sum += e;
    }
    const float sum_score = block_reduce_sum(local_sum, scratch);
    const float inv_sum = sum_score > 0.0f ? 1.0f / sum_score : 0.0f;

    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t k = 0; k < keys; ++k) {
            const float weight = scores[k];
            if (weight == 0.0f) continue;
            const bool is_context = k < view.context_rows;
            const uint32_t index = is_context ? k : (k - view.context_rows);
            const bf16* v_row;
            if (is_context) {
                const uint32_t slot = ring_slot(start_slot, index, view.ring_capacity);
                v_row = view.v_ring + static_cast<std::size_t>(slot) * view.ring_row_stride;
            } else {
                v_row = v_noise + static_cast<std::size_t>(index) * noise_row_stride;
            }
            acc += weight * bf16_to_f32(v_row[static_cast<std::size_t>(kv_head) * head_dim + d]);
        }
        out_row[static_cast<std::size_t>(head) * head_dim + d] = f32_to_bf16(acc * inv_sum);
    }
}

__global__ void dflash2_attention_ring_kernel(
    const bf16* q,
    uint32_t q_row_stride,
    const bf16* k_ring,
    const bf16* v_ring,
    uint32_t ring_capacity,
    uint32_t context_rows,
    uint32_t context_start_position,
    uint32_t context_row_stride,
    const bf16* k_noise,
    const bf16* v_noise,
    uint32_t block_rows,
    uint32_t noise_row_stride,
    bf16* output,
    uint32_t output_row_stride,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t block_position_start,
    uint32_t sliding_window,
    float scale,
    bool is_causal) {
    extern __shared__ float smem[];
    const uint32_t row = blockIdx.y;
    const uint32_t head = blockIdx.x;
    if (row >= block_rows || head >= q_heads) return;
    RingAttentionView view;
    view.k_ring = k_ring;
    view.v_ring = v_ring;
    view.ring_capacity = ring_capacity;
    view.ring_row_stride = context_row_stride;
    view.context_rows = context_rows;
    view.context_start_position = context_start_position;
    view.block_position_start = block_position_start;
    view.block_rows = block_rows;
    attention_ring_body(
        smem, view, context_rows + block_rows, row, head, noise_row_stride, sliding_window,
        q + static_cast<std::size_t>(row) * q_row_stride, k_noise, v_noise,
        output + static_cast<std::size_t>(row) * output_row_stride, q_heads, kv_heads, head_dim,
        scale, is_causal);
}

__global__ void dflash2_attention_ring_requests_kernel(
    const bf16* q,
    uint32_t q_row_stride,
    const DFlash2RequestDescriptor* requests,
    uint64_t ring_layer_offset,
    uint32_t ring_capacity,
    const bf16* k_noise,
    const bf16* v_noise,
    uint32_t noise_row_stride,
    bf16* output,
    uint32_t output_row_stride,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t sliding_window,
    float scale,
    uint32_t keys_alloc,
    bool is_causal) {
    extern __shared__ float smem[];
    const DFlash2RequestDescriptor& request = requests[blockIdx.z];
    const uint32_t row = blockIdx.y;
    if (row >= request.block_rows) return;
    RingAttentionView view;
    view.k_ring = reinterpret_cast<const bf16*>(request.ring_k) + ring_layer_offset;
    view.v_ring = reinterpret_cast<const bf16*>(request.ring_v) + ring_layer_offset;
    view.ring_capacity = ring_capacity;
    view.ring_row_stride = noise_row_stride;
    view.context_rows = request.context_rows;
    view.context_start_position = request.context_start_position;
    view.block_position_start = request.block_position_start;
    view.block_rows = request.block_rows;
    attention_ring_body(
        smem, view, keys_alloc, row, blockIdx.x, noise_row_stride, sliding_window,
        q + static_cast<std::size_t>(request.row_begin + row) * q_row_stride,
        k_noise + static_cast<std::size_t>(request.row_begin) * noise_row_stride,
        v_noise + static_cast<std::size_t>(request.row_begin) * noise_row_stride,
        output + static_cast<std::size_t>(request.row_begin + row) * output_row_stride, q_heads,
        kv_heads, head_dim, scale, is_causal);
}

__device__ __forceinline__ F4 load_ring_kv(const bf16* ptr) {
    if (aligned8(ptr)) return load_bf16x4(ptr);
    return F4{{bf16_to_f32(ptr[0]), bf16_to_f32(ptr[1]),
               bf16_to_f32(ptr[2]), bf16_to_f32(ptr[3])}};
}

__device__ __forceinline__ void gqa_attention_body(
    const RingAttentionView& view,
    uint32_t row,
    uint32_t kv_head,
    uint32_t head0,
    uint32_t noise_row_stride,
    uint32_t sliding_window,
    const bf16* q_row,
    const bf16* k_noise,
    const bf16* v_noise,
    bf16* out_row,
    float scale,
    bool is_causal) {
    constexpr uint32_t kGroup = kAttentionGqaGroup;
    constexpr uint32_t kWaves = kAttentionGqaWaves;
    constexpr uint32_t kHeadDim = kAttentionGqaHeadDim;

    __shared__ float smem_m[kGroup][kWaves];
    __shared__ float smem_l[kGroup][kWaves];
    __shared__ float smem_o[kGroup][kWaves][kHeadDim];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t d0 = lane * kVec;

    F4 q[kGroup];
    F4 o[kGroup];
    float m[kGroup];
    float l[kGroup];
    #pragma unroll
    for (uint32_t h = 0u; h < kGroup; ++h) {
        F4 qv = load_bf16x4(q_row + static_cast<std::size_t>(head0 + h) * kHeadDim + d0);
        qv.v[0] *= scale;
        qv.v[1] *= scale;
        qv.v[2] *= scale;
        qv.v[3] *= scale;
        q[h] = qv;
        o[h] = F4{{0.0f, 0.0f, 0.0f, 0.0f}};
        m[h] = -INFINITY;
        l[h] = 0.0f;
    }

    const uint32_t keys = view.context_rows + view.block_rows;
    const int64_t query_position = static_cast<int64_t>(view.block_position_start) + row;
    const uint32_t start_slot = view.context_start_position % view.ring_capacity;
    const std::size_t kv_head_off = static_cast<std::size_t>(kv_head) * kHeadDim + d0;

    for (uint32_t key = wave; key < keys; key += kWaves) {
        const bool is_ctx = key < view.context_rows;
        const int64_t key_position = is_ctx
            ? static_cast<int64_t>(view.context_start_position) + key
            : static_cast<int64_t>(view.block_position_start) +
                  static_cast<int64_t>(key - view.context_rows);
        if (!attention_in_window(key_position, query_position, sliding_window, is_causal)) {
            continue;
        }
        const bf16* k_ptr;
        const bf16* v_ptr;
        if (is_ctx) {
            const uint32_t slot = ring_slot(start_slot, key, view.ring_capacity);
            const std::size_t off =
                static_cast<std::size_t>(slot) * view.ring_row_stride + kv_head_off;
            k_ptr = view.k_ring + off;
            v_ptr = view.v_ring + off;
        } else {
            const uint32_t idx = key - view.context_rows;
            const std::size_t off =
                static_cast<std::size_t>(idx) * noise_row_stride + kv_head_off;
            k_ptr = k_noise + off;
            v_ptr = v_noise + off;
        }
        const F4 kf = load_ring_kv(k_ptr);
        const F4 vf = load_ring_kv(v_ptr);

        #pragma unroll
        for (uint32_t h = 0u; h < kGroup; ++h) {
            float dot = q[h].v[0] * kf.v[0] + q[h].v[1] * kf.v[1] +
                        q[h].v[2] * kf.v[2] + q[h].v[3] * kf.v[3];
            dot += __shfl_xor(dot, 16, 32);
            dot += __shfl_xor(dot, 8, 32);
            dot += __shfl_xor(dot, 4, 32);
            dot += __shfl_xor(dot, 2, 32);
            dot += __shfl_xor(dot, 1, 32);
            const float prev_m = m[h];
            const float new_m = fmaxf(prev_m, dot);
            const float alpha = (prev_m == -INFINITY) ? 0.0f : expf(prev_m - new_m);
            const float p = dot == -INFINITY ? 0.0f : expf(dot - new_m);
            l[h] = l[h] * alpha + p;
            o[h].v[0] = o[h].v[0] * alpha + p * vf.v[0];
            o[h].v[1] = o[h].v[1] * alpha + p * vf.v[1];
            o[h].v[2] = o[h].v[2] * alpha + p * vf.v[2];
            o[h].v[3] = o[h].v[3] * alpha + p * vf.v[3];
            m[h] = new_m;
        }
    }

    #pragma unroll
    for (uint32_t h = 0u; h < kGroup; ++h) {
        if (lane == 0u) {
            smem_m[h][wave] = m[h];
            smem_l[h][wave] = l[h];
        }
        smem_o[h][wave][d0 + 0u] = o[h].v[0];
        smem_o[h][wave][d0 + 1u] = o[h].v[1];
        smem_o[h][wave][d0 + 2u] = o[h].v[2];
        smem_o[h][wave][d0 + 3u] = o[h].v[3];
    }
    __syncthreads();

    if (wave < kGroup) {
        const uint32_t h = wave;
        float global_m = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0u; w < kWaves; ++w) {
            global_m = fmaxf(global_m, smem_m[h][w]);
        }
        float global_l = 0.0f;
        F4 global_o{{0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (uint32_t w = 0u; w < kWaves; ++w) {
            const float lw = smem_l[h][w];
            if (lw != 0.0f) {
                const float sw = expf(smem_m[h][w] - global_m);
                global_l += lw * sw;
                global_o.v[0] += smem_o[h][w][d0 + 0u] * sw;
                global_o.v[1] += smem_o[h][w][d0 + 1u] * sw;
                global_o.v[2] += smem_o[h][w][d0 + 2u] * sw;
                global_o.v[3] += smem_o[h][w][d0 + 3u] * sw;
            }
        }
        const float inv_l = global_l > 0.0f ? (1.0f / global_l) : 0.0f;
        global_o.v[0] *= inv_l;
        global_o.v[1] *= inv_l;
        global_o.v[2] *= inv_l;
        global_o.v[3] *= inv_l;
        store_bf16x4(out_row + static_cast<std::size_t>(head0 + h) * kHeadDim + d0, global_o);
    }
}

__global__ __launch_bounds__(kAttentionGqaThreads) void dflash2_attention_ring_gqa_kernel(
    const bf16* q,
    uint32_t q_row_stride,
    const bf16* k_ring,
    const bf16* v_ring,
    uint32_t ring_capacity,
    uint32_t context_rows,
    uint32_t context_start_position,
    uint32_t context_row_stride,
    const bf16* k_noise,
    const bf16* v_noise,
    uint32_t block_rows,
    uint32_t noise_row_stride,
    bf16* output,
    uint32_t output_row_stride,
    uint32_t sub_groups,
    uint32_t block_position_start,
    uint32_t sliding_window,
    float scale,
    bool is_causal) {
    const uint32_t row = blockIdx.y;
    const uint32_t kv_head = blockIdx.x / sub_groups;
    const uint32_t head0 = blockIdx.x * kAttentionGqaGroup;
    RingAttentionView view;
    view.k_ring = k_ring;
    view.v_ring = v_ring;
    view.ring_capacity = ring_capacity;
    view.ring_row_stride = context_row_stride;
    view.context_rows = context_rows;
    view.context_start_position = context_start_position;
    view.block_position_start = block_position_start;
    view.block_rows = block_rows;
    gqa_attention_body(
        view, row, kv_head, head0, noise_row_stride, sliding_window,
        q + static_cast<std::size_t>(row) * q_row_stride, k_noise, v_noise,
        output + static_cast<std::size_t>(row) * output_row_stride, scale, is_causal);
}

__global__ __launch_bounds__(kAttentionGqaThreads) void dflash2_attention_ring_gqa_requests_kernel(
    const bf16* q,
    uint32_t q_row_stride,
    const DFlash2RequestDescriptor* requests,
    uint64_t ring_layer_offset,
    uint32_t ring_capacity,
    const bf16* k_noise,
    const bf16* v_noise,
    uint32_t noise_row_stride,
    bf16* output,
    uint32_t output_row_stride,
    uint32_t sub_groups,
    uint32_t sliding_window,
    float scale,
    bool is_causal) {
    const DFlash2RequestDescriptor& request = requests[blockIdx.z];
    const uint32_t row = blockIdx.y;
    if (row >= request.block_rows) return;
    const uint32_t kv_head = blockIdx.x / sub_groups;
    const uint32_t head0 = blockIdx.x * kAttentionGqaGroup;
    RingAttentionView view;
    view.k_ring = reinterpret_cast<const bf16*>(request.ring_k) + ring_layer_offset;
    view.v_ring = reinterpret_cast<const bf16*>(request.ring_v) + ring_layer_offset;
    view.ring_capacity = ring_capacity;
    view.ring_row_stride = noise_row_stride;
    view.context_rows = request.context_rows;
    view.context_start_position = request.context_start_position;
    view.block_position_start = request.block_position_start;
    view.block_rows = request.block_rows;
    gqa_attention_body(
        view, row, kv_head, head0, noise_row_stride, sliding_window,
        q + static_cast<std::size_t>(request.row_begin + row) * q_row_stride,
        k_noise + static_cast<std::size_t>(request.row_begin) * noise_row_stride,
        v_noise + static_cast<std::size_t>(request.row_begin) * noise_row_stride,
        output + static_cast<std::size_t>(request.row_begin + row) * output_row_stride,
        scale, is_causal);
}

}  // namespace

hipError_t launch_dflash2_attention_bf16(
    const bf16_t* q,
    uint32_t q_row_stride,
    const bf16_t* k_ctx,
    const bf16_t* v_ctx,
    uint32_t context_rows,
    uint32_t context_row_stride,
    const bf16_t* k_noise,
    const bf16_t* v_noise,
    uint32_t block_rows,
    uint32_t noise_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t context_position_start,
    uint32_t block_position_start,
    uint32_t sliding_window,
    float scale,
    hipStream_t stream,
    bool is_causal) {
    if (q == nullptr || k_ctx == nullptr || v_ctx == nullptr || k_noise == nullptr ||
        v_noise == nullptr || output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || q_heads % kv_heads != 0u) {
        return hipErrorInvalidValue;
    }
    if (block_rows == 0u || context_rows == 0u || sliding_window == 0u) {
        return hipErrorInvalidValue;
    }
    if (q_row_stride < q_heads * head_dim || output_row_stride < q_heads * head_dim ||
        context_row_stride < kv_heads * head_dim || noise_row_stride < kv_heads * head_dim) {
        return hipErrorInvalidValue;
    }
    if (head_dim > kAttentionThreads) {
        return hipErrorInvalidValue;
    }
    const uint32_t keys = context_rows + block_rows;
    const std::size_t shared_bytes =
        (static_cast<std::size_t>(head_dim) + keys + kAttentionThreads) * sizeof(float);
    if (shared_bytes > kAttentionSharedBytesLimit) {
        return hipErrorInvalidValue;
    }
    dim3 grid(q_heads, block_rows);
    dflash2_attention_kernel<<<grid, kAttentionThreads,
                               static_cast<std::size_t>(shared_bytes), stream>>>(
        reinterpret_cast<const bf16*>(q), q_row_stride,
        reinterpret_cast<const bf16*>(k_ctx), reinterpret_cast<const bf16*>(v_ctx),
        context_rows, context_row_stride,
        reinterpret_cast<const bf16*>(k_noise), reinterpret_cast<const bf16*>(v_noise),
        block_rows, noise_row_stride,
        reinterpret_cast<bf16*>(output), output_row_stride,
        q_heads, kv_heads, head_dim, context_position_start, block_position_start,
        sliding_window, scale, is_causal);
    return hipGetLastError();
}

hipError_t launch_dflash2_attention_ring_bf16(
    const bf16_t* q,
    uint32_t q_row_stride,
    const bf16_t* k_ring,
    const bf16_t* v_ring,
    uint32_t ring_capacity,
    uint32_t context_rows,
    uint32_t context_start_position,
    uint32_t context_row_stride,
    const bf16_t* k_noise,
    const bf16_t* v_noise,
    uint32_t block_rows,
    uint32_t noise_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t block_position_start,
    uint32_t sliding_window,
    float scale,
    hipStream_t stream,
    bool is_causal) {
    if (q == nullptr || k_ring == nullptr || v_ring == nullptr || k_noise == nullptr ||
        v_noise == nullptr || output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || q_heads % kv_heads != 0u) {
        return hipErrorInvalidValue;
    }
    if (block_rows == 0u || context_rows == 0u || sliding_window == 0u ||
        ring_capacity == 0u) {
        return hipErrorInvalidValue;
    }
    if (context_rows > ring_capacity) {
        return hipErrorInvalidValue;
    }
    const uint64_t q_width = static_cast<uint64_t>(q_heads) * head_dim;
    const uint64_t kv_width = static_cast<uint64_t>(kv_heads) * head_dim;
    if (q_row_stride < q_width || output_row_stride < q_width ||
        context_row_stride < kv_width || noise_row_stride < kv_width) {
        return hipErrorInvalidValue;
    }
    if (head_dim > kAttentionThreads) {
        return hipErrorInvalidValue;
    }
    const std::size_t keys = static_cast<std::size_t>(context_rows) + block_rows;
    const std::size_t shared_bytes =
        (static_cast<std::size_t>(head_dim) + keys + kAttentionThreads) * sizeof(float);
    if (shared_bytes > kAttentionSharedBytesLimit) {
        return hipErrorNotSupported;
    }
    dim3 grid(q_heads, block_rows);
    dflash2_attention_ring_kernel<<<grid, kAttentionThreads,
                                    static_cast<std::size_t>(shared_bytes), stream>>>(
        reinterpret_cast<const bf16*>(q), q_row_stride,
        reinterpret_cast<const bf16*>(k_ring), reinterpret_cast<const bf16*>(v_ring),
        ring_capacity, context_rows, context_start_position, context_row_stride,
        reinterpret_cast<const bf16*>(k_noise), reinterpret_cast<const bf16*>(v_noise),
        block_rows, noise_row_stride,
        reinterpret_cast<bf16*>(output), output_row_stride,
        q_heads, kv_heads, head_dim, block_position_start, sliding_window, scale, is_causal);
    return hipGetLastError();
}

hipError_t launch_dflash2_attention_ring_gqa_bf16(
    const bf16_t* q,
    uint32_t q_row_stride,
    const bf16_t* k_ring,
    const bf16_t* v_ring,
    uint32_t ring_capacity,
    uint32_t context_rows,
    uint32_t context_start_position,
    uint32_t context_row_stride,
    const bf16_t* k_noise,
    const bf16_t* v_noise,
    uint32_t block_rows,
    uint32_t noise_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t block_position_start,
    uint32_t sliding_window,
    float scale,
    hipStream_t stream,
    bool is_causal) {
    if (q == nullptr || k_ring == nullptr || v_ring == nullptr || k_noise == nullptr ||
        v_noise == nullptr || output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || q_heads % kv_heads != 0u) {
        return hipErrorInvalidValue;
    }
    if (block_rows == 0u || context_rows == 0u || sliding_window == 0u || ring_capacity == 0u) {
        return hipErrorInvalidValue;
    }
    if (context_rows > ring_capacity ||
        static_cast<uint64_t>(context_rows) + block_rows > UINT32_MAX - (kAttentionGqaWaves - 1u)) {
        return hipErrorInvalidValue;
    }
    const uint32_t group = q_heads / kv_heads;
    if ((group % kAttentionGqaGroup) != 0u || head_dim != kAttentionGqaHeadDim) {
        return hipErrorNotSupported;
    }
    const uint32_t sub_groups = group / kAttentionGqaGroup;
    const uint64_t q_width = static_cast<uint64_t>(q_heads) * head_dim;
    const uint64_t kv_width = static_cast<uint64_t>(kv_heads) * head_dim;
    if (q_row_stride < q_width || output_row_stride < q_width ||
        context_row_stride < kv_width || noise_row_stride < kv_width) {
        return hipErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(output) |
          reinterpret_cast<uintptr_t>(k_ring) | reinterpret_cast<uintptr_t>(v_ring) |
          reinterpret_cast<uintptr_t>(k_noise) | reinterpret_cast<uintptr_t>(v_noise)) & 7u) != 0u)
        return hipErrorNotSupported;
    if ((context_row_stride & 3u) != 0u || (noise_row_stride & 3u) != 0u ||
        (q_row_stride & 3u) != 0u || (output_row_stride & 3u) != 0u) {
        return hipErrorNotSupported;
    }
    dim3 grid(q_heads / kAttentionGqaGroup, block_rows);
    dflash2_attention_ring_gqa_kernel<<<grid, kAttentionGqaThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(q), q_row_stride,
        reinterpret_cast<const bf16*>(k_ring), reinterpret_cast<const bf16*>(v_ring),
        ring_capacity, context_rows, context_start_position, context_row_stride,
        reinterpret_cast<const bf16*>(k_noise), reinterpret_cast<const bf16*>(v_noise),
        block_rows, noise_row_stride,
        reinterpret_cast<bf16*>(output), output_row_stride,
        sub_groups, block_position_start, sliding_window, scale, is_causal);
    return hipGetLastError();
}

hipError_t launch_dflash2_attention_ring_requests_bf16(
    const bf16_t* q,
    uint32_t q_row_stride,
    const DFlash2RequestDescriptor* requests,
    uint32_t request_count,
    uint32_t max_block_rows,
    uint32_t max_keys,
    uint32_t ring_capacity,
    uint64_t ring_layer_offset,
    const bf16_t* k_noise,
    const bf16_t* v_noise,
    uint32_t kv_features,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t sliding_window,
    float scale,
    hipStream_t stream,
    bool is_causal) {
    if (q == nullptr || requests == nullptr || k_noise == nullptr || v_noise == nullptr ||
        output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || q_heads % kv_heads != 0u) {
        return hipErrorInvalidValue;
    }
    if (request_count == 0u || max_block_rows == 0u || max_keys == 0u ||
        ring_capacity == 0u || sliding_window == 0u) {
        return hipErrorInvalidValue;
    }
    if (q_row_stride < q_heads * head_dim || output_row_stride < q_heads * head_dim ||
        kv_features < kv_heads * head_dim) {
        return hipErrorInvalidValue;
    }
    if (head_dim > kAttentionThreads) {
        return hipErrorInvalidValue;
    }
    const std::size_t shared_bytes =
        (static_cast<std::size_t>(head_dim) + max_keys + kAttentionThreads) * sizeof(float);
    if (shared_bytes > kAttentionSharedBytesLimit) {
        return hipErrorInvalidValue;
    }
    dim3 grid(q_heads, max_block_rows, request_count);
    dflash2_attention_ring_requests_kernel<<<grid, kAttentionThreads, shared_bytes, stream>>>(
        reinterpret_cast<const bf16*>(q), q_row_stride, requests, ring_layer_offset,
        ring_capacity, reinterpret_cast<const bf16*>(k_noise),
        reinterpret_cast<const bf16*>(v_noise), kv_features,
        reinterpret_cast<bf16*>(output), output_row_stride, q_heads, kv_heads, head_dim,
        sliding_window, scale, max_keys, is_causal);
    return hipGetLastError();
}

hipError_t launch_dflash2_attention_ring_gqa_requests_bf16(
    const bf16_t* q,
    uint32_t q_row_stride,
    const DFlash2RequestDescriptor* requests,
    uint32_t request_count,
    uint32_t max_block_rows,
    uint32_t max_keys,
    uint32_t ring_capacity,
    uint64_t ring_layer_offset,
    const bf16_t* k_noise,
    const bf16_t* v_noise,
    uint32_t kv_features,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t sliding_window,
    float scale,
    hipStream_t stream,
    bool is_causal) {
    if (q == nullptr || requests == nullptr || k_noise == nullptr || v_noise == nullptr ||
        output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || q_heads % kv_heads != 0u) {
        return hipErrorInvalidValue;
    }
    if (request_count == 0u || max_block_rows == 0u || max_keys == 0u || ring_capacity == 0u ||
        max_keys > UINT32_MAX - (kAttentionGqaWaves - 1u) || sliding_window == 0u ||
        reinterpret_cast<uintptr_t>(requests) % alignof(DFlash2RequestDescriptor) != 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t group = q_heads / kv_heads;
    if ((group % kAttentionGqaGroup) != 0u || head_dim != kAttentionGqaHeadDim) {
        return hipErrorNotSupported;
    }
    const uint32_t sub_groups = group / kAttentionGqaGroup;
    const uint64_t q_width = static_cast<uint64_t>(q_heads) * head_dim;
    if (q_row_stride < q_width || output_row_stride < q_width ||
        kv_features < static_cast<uint64_t>(kv_heads) * head_dim) {
        return hipErrorInvalidValue;
    }
    if ((ring_layer_offset & 3u) != 0u ||
        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(output) |
          reinterpret_cast<uintptr_t>(k_noise) | reinterpret_cast<uintptr_t>(v_noise)) & 7u) != 0u)
        return hipErrorNotSupported;
    if ((kv_features & 3u) != 0u || (q_row_stride & 3u) != 0u ||
        (output_row_stride & 3u) != 0u) {
        return hipErrorNotSupported;
    }
    dim3 grid(q_heads / kAttentionGqaGroup, max_block_rows, request_count);
    dflash2_attention_ring_gqa_requests_kernel<<<grid, kAttentionGqaThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(q), q_row_stride, requests, ring_layer_offset,
        ring_capacity, reinterpret_cast<const bf16*>(k_noise),
        reinterpret_cast<const bf16*>(v_noise), kv_features,
        reinterpret_cast<bf16*>(output), output_row_stride, sub_groups, sliding_window, scale,
        is_causal);
    return hipGetLastError();
}

}
