#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/detail/attention_paged_common.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/kernels/kv_types.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>

#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cmath>
#include <cfloat>

namespace shelf::kernel {

namespace { namespace v_decode_bf16 {

using bf16 = __hip_bfloat16;

constexpr uint32_t kWaves = 8u;
constexpr uint32_t kThreads = kWaves * 32u;
constexpr uint32_t kHeadLimit = kPagedAttentionHeadLimit;
static_assert(kThreads == kPagedAttentionBlock);
constexpr uint32_t kElemsPerLane = kHeadLimit / 32u;

__device__ __forceinline__ float warp_sum_all(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ float warp_max_all(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

template <bool kFullHead>
__device__ __forceinline__ void attention_paged_bf16_body(
    const PagedAttentionCommonArgs& a,
    const bf16* k_pool,
    const bf16* v_pool,
    void* out_base) {
    const uint32_t head_dim = a.head_dim;
    const uint32_t q_heads = a.q_heads;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t page_tokens = a.page_tokens;
    const uint32_t q_per_kv = q_heads / kv_heads;
    const float scale = a.scale;

    const uint32_t task = blockIdx.x;
    const uint32_t row = task / q_heads;
    const uint32_t q_head = task % q_heads;
    const uint32_t kv_head = q_head / q_per_kv;

    if (row >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    __shared__ float merge_max_shared[kWaves];
    __shared__ float merge_sum_shared[kWaves];
    __shared__ float acc_shared[kWaves * kHeadLimit];
    __shared__ uint32_t row_valid_shared;
    __shared__ uint32_t visible_shared;
    __shared__ uint32_t invalid_shared;
    __shared__ const uint32_t* block_table_shared;
    __shared__ uint32_t anc_base_shared;
    __shared__ uint32_t anc_count_shared;
    __shared__ uint32_t page_bits[1024];

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        uint32_t valid = 1u;
        uint32_t visible = 0u;
        anc_base_shared = 0u;
        anc_count_shared = 0u;
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else if (a.tree_anc_offsets != nullptr) {
            anc_base_shared = a.tree_anc_offsets[row];
            uint32_t anc_count = a.tree_anc_offsets[row + 1u] - anc_base_shared;
            const uint32_t committed_end = a.tree_committed_end_rows != nullptr
                                               ? a.tree_committed_end_rows[row]
                                               : a.tree_committed_end;
            bool contiguous = true;
            for (uint32_t i = 0u; i < anc_count; ++i) {
                if (a.tree_anc_positions[anc_base_shared + i] != committed_end + i) {
                    contiguous = false;
                    break;
                }
            }
            const uint64_t v64 = contiguous
                                     ? static_cast<uint64_t>(committed_end) + anc_count
                                     : static_cast<uint64_t>(committed_end);
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * page_tokens;
            if (v64 > cap) valid = 0u;
            else {
                visible = static_cast<uint32_t>(v64);
                anc_count_shared = contiguous ? 0u : anc_count;
            }
        } else {
            const uint64_t v64 = static_cast<uint64_t>(a.row_positions[row]) + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * page_tokens;
            if (v64 > cap) valid = 0u;
            else visible = static_cast<uint32_t>(v64);
        }
        row_valid_shared = valid;
        visible_shared = visible;
        invalid_shared = 0u;
        block_table_shared = a.block_tables
            + static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const uint32_t visible = visible_shared;
    const uint32_t anc_base = anc_base_shared;
    const uint32_t anc_count = anc_count_shared;
    const uint32_t* block_table = block_table_shared;
    const uint32_t q_pos = a.row_positions[row];
    const uint32_t min_pos =
        (a.sliding_window != 0u && q_pos + 1u > a.sliding_window)
            ? (q_pos + 1u - a.sliding_window)
            : 0u;
    const uint32_t min_page = min_pos / page_tokens;

    const bf16* q_row = reinterpret_cast<const bf16*>(a.q)
        + static_cast<size_t>(row) * a.q_row_stride
        + static_cast<size_t>(q_head) * head_dim;

    float q_reg[kElemsPerLane];
    #pragma unroll
    for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
        const uint32_t d = lane + 32u * j;
        q_reg[j] = (kFullHead || d < head_dim) ? __bfloat162float(q_row[d]) : 0.0f;
    }

    const uint64_t head_off = static_cast<uint64_t>(kv_head) * head_dim;
    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;
    const uint32_t page_count = (visible + page_tokens - 1u) / page_tokens;
    const uint32_t page_words = (page_count + 31u) / 32u;
    const bool page_filter = a.block_mask != nullptr && page_words <= 1024u;
    if (page_filter) {
        paged_build_page_bits(a.block_mask, a.mask_stride, a.mask_block_shift, row, 1u,
                              visible, page_tokens, page_count, 1024u, page_bits);
    }

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    float acc[kElemsPerLane] = {};
    uint32_t bad = 0u;

    uint32_t scan_word = page_filter ? wave : min_page;
    uint32_t scan_bits = (page_filter && scan_word < page_words)
                             ? page_bits[scan_word]
                             : 0u;
    for (;;) {
        uint32_t page_index;
        if (!page_filter) {
            if (scan_word >= page_count) break;
            page_index = scan_word++;
        } else {
            while (scan_bits == 0u) {
                scan_word += kWaves;
                if (scan_word >= page_words) break;
                scan_bits = page_bits[scan_word];
            }
            if (scan_word >= page_words) break;
            page_index = scan_word * 32u + static_cast<uint32_t>(__ffs(scan_bits) - 1);
            scan_bits &= scan_bits - 1u;
            if (page_index >= page_count) break;
        }
        const uint32_t page = block_table[page_index];
        if (page >= a.num_pages) {
            bad = 1u;
            break;
        }
        const uint64_t page_base =
            layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        const uint32_t page_start = page_index * page_tokens;
        const uint32_t tokens_here =
            (visible - page_start < page_tokens) ? (visible - page_start) : page_tokens;
        const uint32_t off_begin = page_filter ? 0u : wave;
        const uint32_t off_step = page_filter ? 1u : kWaves;
        for (uint32_t off = off_begin; off < tokens_here; off += off_step) {
            if (page_start + off < min_pos ||
                !paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift, row,
                                     page_start + off))
                continue;
            const uint64_t elem =
                page_base + static_cast<uint64_t>(off) * a.elems_per_token;
            const bf16* k_head = k_pool + elem + head_off;
            const bf16* v_head = v_pool + elem + head_off;
            bf16 k_reg[kElemsPerLane];
            bf16 v_reg[kElemsPerLane];
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                const uint32_t d = lane + 32u * j;
                if (kFullHead || d < head_dim) {
                    k_reg[j] = k_head[d];
                    v_reg[j] = v_head[d];
                } else {
                    k_reg[j] = __float2bfloat16(0.0f);
                    v_reg[j] = __float2bfloat16(0.0f);
                }
            }
            float partial = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                partial += q_reg[j] * __bfloat162float(k_reg[j]);
            const float score = warp_sum_all(partial) * scale;
            const float next_max = fmaxf(run_max, score);
            const float alpha = __expf(run_max - next_max);
            const float weight = __expf(score - next_max);
            run_sum = run_sum * alpha + weight;
            run_max = next_max;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                acc[j] = acc[j] * alpha + weight * __bfloat162float(v_reg[j]);
        }
    }

    if (a.tree_anc_offsets != nullptr) {
        for (uint32_t ai = wave; ai < anc_count; ai += kWaves) {
            const uint32_t pos = a.tree_anc_positions[anc_base + ai];
            if (pos < min_pos ||
                !paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks,
                                     a.mask_block_shift, row, pos))
                continue;
            const uint32_t anc_page_index = pos / page_tokens;
            const uint32_t anc_off = pos % page_tokens;
            const uint32_t page = block_table[anc_page_index];
            if (page >= a.num_pages) {
                bad = 1u;
                break;
            }
            const uint64_t elem =
                layer_base + static_cast<uint64_t>(page) * a.elems_per_page +
                static_cast<uint64_t>(anc_off) * a.elems_per_token;
            const bf16* k_head = k_pool + elem + head_off;
            const bf16* v_head = v_pool + elem + head_off;
            bf16 k_reg[kElemsPerLane];
            bf16 v_reg[kElemsPerLane];
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                const uint32_t d = lane + 32u * j;
                if (kFullHead || d < head_dim) {
                    k_reg[j] = k_head[d];
                    v_reg[j] = v_head[d];
                } else {
                    k_reg[j] = __float2bfloat16(0.0f);
                    v_reg[j] = __float2bfloat16(0.0f);
                }
            }
            float partial = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                partial += q_reg[j] * __bfloat162float(k_reg[j]);
            const float score = warp_sum_all(partial) * scale;
            const float next_max = fmaxf(run_max, score);
            const float alpha = __expf(run_max - next_max);
            const float weight = __expf(score - next_max);
            run_sum = run_sum * alpha + weight;
            run_max = next_max;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                acc[j] = acc[j] * alpha + weight * __bfloat162float(v_reg[j]);
        }
    }

    if (lane == 0u) {
        merge_max_shared[wave] = run_max;
        merge_sum_shared[wave] = run_sum;
        if (bad != 0u) invalid_shared = 1u;
    }
    #pragma unroll
    for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
        const uint32_t d = lane + 32u * j;
        if (d < head_dim) acc_shared[wave * kHeadLimit + d] = acc[j];
    }
    detail::lds_barrier();
    if (invalid_shared != 0u) return;

    const float global_max =
        warp_max_all((lane < kWaves) ? merge_max_shared[lane] : -FLT_MAX);

    float weight_shared[kWaves];
    float sum_total = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kWaves; ++w) {
        weight_shared[w] = __expf(merge_max_shared[w] - global_max);
        sum_total += merge_sum_shared[w] * weight_shared[w];
    }

    if (tid < head_dim && sum_total > 0.0f) {
        float total = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < kWaves; ++w)
            total += acc_shared[w * kHeadLimit + tid] * weight_shared[w];
        const float result = total / sum_total;
        if (a.output_dtype == PagedAttentionOutputDType::F32) {
            reinterpret_cast<float*>(out_base)
                [static_cast<size_t>(row) * a.output_row_stride + static_cast<size_t>(q_head) * head_dim + tid] = result;
        } else {
            reinterpret_cast<bf16*>(out_base)
                [static_cast<size_t>(row) * a.output_row_stride + static_cast<size_t>(q_head) * head_dim + tid] = __float2bfloat16(result);
        }
    }
}

template <bool kFullHead>
__global__ __launch_bounds__(kThreads)
void attention_paged_bf16_impl(
    const PagedAttentionCommonArgs a,
    const bf16* k_pool,
    const bf16* v_pool,
    void* out_base) {
    attention_paged_bf16_body<kFullHead>(a, k_pool, v_pool, out_base);
}

} }  // namespace v_decode_bf16

extern "C" __global__ __launch_bounds__(kPagedAttentionBlock)
void shelf_attention_paged_bf16(
    ::shelf::kernel::PagedAttentionBf16Args args) {
    v_decode_bf16::attention_paged_bf16_body<true>(
        args.common, reinterpret_cast<const bf16*>(args.k_pool),
        reinterpret_cast<const bf16*>(args.v_pool), args.common.output);
}

namespace { namespace v_decode_bf16 {
__global__ __launch_bounds__(128) void attention_paged_bf16_gqa4_d128_kernel(
    PagedAttentionCommonArgs a,
    const bf16* __restrict__ k_pool,
    const bf16* __restrict__ v_pool,
    void* __restrict__ out_base) {
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t row = blockIdx.x / kv_heads;
    const uint32_t kv_head = blockIdx.x % kv_heads;
    if (row >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t q_head = kv_head * 4u + wave;

    __shared__ uint32_t row_valid_shared;
    __shared__ uint32_t visible_shared;
    __shared__ const uint32_t* block_table_shared;
    __shared__ __align__(16) uint16_t s_k[16][128];
    __shared__ __align__(16) uint16_t s_v[16][128];

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        uint32_t valid = 1u;
        uint32_t visible = 0u;
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else {
            const uint64_t v64 = static_cast<uint64_t>(a.row_positions[row]) + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * 16u;
            if (v64 > cap) valid = 0u;
            else visible = static_cast<uint32_t>(v64);
        }
        row_valid_shared = valid;
        visible_shared = visible;
        block_table_shared = a.block_tables
            + static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const uint32_t visible = visible_shared;
    const uint32_t* block_table = block_table_shared;
    const bf16* q_ptr = reinterpret_cast<const bf16*>(a.q)
        + static_cast<size_t>(row) * a.q_row_stride
        + static_cast<size_t>(q_head) * 128u + lane * 4u;
    float q0, q1, q2, q3;
    if ((reinterpret_cast<uintptr_t>(q_ptr) & 7u) == 0u) {
        const uint2 qr = *reinterpret_cast<const uint2*>(q_ptr);
        q0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.x & 0xFFFFu)));
        q1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.x >> 16u)));
        q2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.y & 0xFFFFu)));
        q3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.y >> 16u)));
    } else {
        q0 = __bfloat162float(q_ptr[0]);
        q1 = __bfloat162float(q_ptr[1]);
        q2 = __bfloat162float(q_ptr[2]);
        q3 = __bfloat162float(q_ptr[3]);
    }

    const uint64_t head_off = static_cast<uint64_t>(kv_head) * 128u;
    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer + head_off;
    const uint32_t page_count = (visible + 15u) >> 4u;
    const uint32_t tok_g = tid >> 4u;
    const uint32_t vec_d = (tid & 15u) * 8u;
    const float scale = a.scale;

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    bool bad = false;

    for (uint32_t page_index = 0u; page_index < page_count; ++page_index) {
        const uint32_t page = block_table[page_index];
        if (page >= a.num_pages) {
            bad = true;
            break;
        }
        const uint64_t page_base = layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        const uint32_t page_start = page_index * 16u;
        const uint32_t tokens_here = (visible - page_start < 16u) ? (visible - page_start) : 16u;

        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t tok = tok_g + p * 8u;
            if (tok < tokens_here) {
                const uint64_t elem = page_base + static_cast<uint64_t>(tok) * a.elems_per_token + vec_d;
                *reinterpret_cast<uint4*>(&s_k[tok][vec_d]) = *reinterpret_cast<const uint4*>(k_pool + elem);
                *reinterpret_cast<uint4*>(&s_v[tok][vec_d]) = *reinterpret_cast<const uint4*>(v_pool + elem);
            }
        }
        detail::lds_barrier();

        for (uint32_t tok = 0u; tok < tokens_here; ++tok) {
            const uint2 kr = *reinterpret_cast<const uint2*>(&s_k[tok][lane * 4u]);
            const float k0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(kr.x & 0xFFFFu)));
            const float k1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(kr.x >> 16u)));
            const float k2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(kr.y & 0xFFFFu)));
            const float k3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(kr.y >> 16u)));
            const float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
            const float score = warp_sum_all(dot) * scale;
            const float next_max = fmaxf(run_max, score);
            const float alpha = __expf(run_max - next_max);
            const float weight = __expf(score - next_max);
            run_sum = run_sum * alpha + weight;
            run_max = next_max;
            const uint2 vr = *reinterpret_cast<const uint2*>(&s_v[tok][lane * 4u]);
            acc0 = acc0 * alpha + weight * __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(vr.x & 0xFFFFu)));
            acc1 = acc1 * alpha + weight * __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(vr.x >> 16u)));
            acc2 = acc2 * alpha + weight * __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(vr.y & 0xFFFFu)));
            acc3 = acc3 * alpha + weight * __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(vr.y >> 16u)));
        }
        detail::lds_barrier();
    }

    if (!bad && run_sum > 0.0f) {
        const float inv = 1.0f / run_sum;
        const float r0 = acc0 * inv, r1 = acc1 * inv, r2 = acc2 * inv, r3 = acc3 * inv;
        const size_t out_off = static_cast<size_t>(row) * a.output_row_stride
                             + static_cast<size_t>(q_head) * 128u + lane * 4u;
        if (a.output_dtype == PagedAttentionOutputDType::F32) {
            float* dst = reinterpret_cast<float*>(out_base) + out_off;
            if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                *reinterpret_cast<float4*>(dst) = make_float4(r0, r1, r2, r3);
            } else {
                dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
            }
        } else {
            bf16* dst = reinterpret_cast<bf16*>(out_base) + out_off;
            const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16(r0));
            const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16(r1));
            const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16(r2));
            const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16(r3));
            if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                *reinterpret_cast<uint2*>(dst) = make_uint2(
                    static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
                    static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
            } else {
                dst[0] = __ushort_as_bfloat16(b0);
                dst[1] = __ushort_as_bfloat16(b1);
                dst[2] = __ushort_as_bfloat16(b2);
                dst[3] = __ushort_as_bfloat16(b3);
            }
        }
    }
}
} }  // namespace v_decode_bf16

hipError_t launch_attention_paged_bf16(
    const PagedAttentionCommonArgs& common,
    const bf16_t* k_pool,
    const bf16_t* v_pool,
    hipStream_t stream) {
    using namespace v_decode_bf16;
    if (common.rows == 0u || common.head_dim == 0u || common.head_dim > kHeadLimit)
        return hipErrorInvalidValue;
    if (common.q_heads == 0u || common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u)
        return hipErrorInvalidValue;
    if (common.page_tokens == 0u || common.block_table_stride == 0u || common.num_pages == 0u)
        return hipErrorInvalidValue;
    if (common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr)
        return hipErrorInvalidValue;
    const uint64_t grid_x = static_cast<uint64_t>(common.rows) * common.q_heads;
    if (grid_x == 0u) return hipErrorInvalidValue;

    const PagedAttentionCommonArgs a = common;
    if (common.head_dim == 128u && common.q_heads == common.kv_heads * 4u &&
        common.page_tokens == 16u && common.tree_anc_offsets == nullptr &&
        common.block_mask == nullptr && common.sliding_window == 0u &&
        common.rows >= 4u &&
        // 小バッチでは Q ヘッド単位の並列度を保つ。
        uint64_t(common.rows) * common.kv_heads >= 128u &&
        (common.elems_per_page % 8u) == 0u && (common.elems_per_layer % 8u) == 0u &&
        (common.elems_per_token % 8u) == 0u &&
        (reinterpret_cast<uintptr_t>(k_pool) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(v_pool) & 15u) == 0u) {
        const dim3 gqa_grid(common.rows * common.kv_heads);
        attention_paged_bf16_gqa4_d128_kernel<<<gqa_grid, 128u, 0, stream>>>(
            a, reinterpret_cast<const bf16*>(k_pool), reinterpret_cast<const bf16*>(v_pool), common.output);
        return hipGetLastError();
    }
    const dim3 grid(static_cast<uint32_t>(grid_x));
    if (common.head_dim == kHeadLimit) {
        PagedAttentionBf16Args args{};
        args.common = a;
        args.k_pool = k_pool;
        args.v_pool = v_pool;
        shelf_attention_paged_bf16<<<grid, kThreads, 0, stream>>>(args);
    } else {
        attention_paged_bf16_impl<false><<<grid, kThreads, 0, stream>>>(
            a, reinterpret_cast<const bf16*>(k_pool), reinterpret_cast<const bf16*>(v_pool), common.output);
    }
    return hipGetLastError();
}

namespace { namespace v_decode_bf16_split {
using namespace v_decode_bf16;

constexpr uint32_t kSplitWaves = 4u;
constexpr uint32_t kSplitThreads = kSplitWaves * 32u;
static_assert(kSplitThreads == kPagedAttentionSplitBlock);
constexpr uint32_t kSplitMaxSplits = 16u;

template <uint32_t kQPerKV, bool kFullHead>
__device__ __forceinline__ void attention_paged_split_bf16_body(
    const PagedAttentionCommonArgs& a,
    const bf16* k_pool,
    const bf16* v_pool,
    float* partials,
    uint32_t splits) {
    const uint32_t head_dim = a.head_dim;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t page_tokens = a.page_tokens;
    const float scale = a.scale;

    const uint32_t task = blockIdx.x;
    const uint32_t split = task % splits;
    const uint32_t rest = task / splits;
    const uint32_t kv_head = rest % kv_heads;
    const uint32_t row = rest / kv_heads;

    if (row >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    __shared__ float q_lds[kQPerKV * kHeadLimit];
    __shared__ float acc_lds[kSplitWaves * kQPerKV * kHeadLimit];
    __shared__ float m_lds[kSplitWaves * kQPerKV];
    __shared__ float s_lds[kSplitWaves * kQPerKV];
    __shared__ uint32_t row_valid_shared;
    __shared__ uint32_t visible_shared;
    __shared__ uint32_t page_begin_shared;
    __shared__ uint32_t page_end_shared;
    __shared__ const uint32_t* block_table_shared;

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        uint32_t valid = 1u;
        uint32_t visible = 0u;
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else {
            const uint64_t v64 = static_cast<uint64_t>(a.row_positions[row]) + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * page_tokens;
            if (v64 > cap) valid = 0u;
            else visible = static_cast<uint32_t>(v64);
        }
        const uint32_t page_count = (visible + page_tokens - 1u) / page_tokens;
        const uint32_t min_pos_s =
            (a.sliding_window != 0u && visible > a.sliding_window)
                ? (visible - a.sliding_window)
                : 0u;
        const uint32_t min_page_s = min_pos_s / page_tokens;
        const uint32_t active_pages =
            (page_count > min_page_s) ? (page_count - min_page_s) : 0u;
        const uint32_t per = (active_pages + splits - 1u) / splits;
        row_valid_shared = valid;
        visible_shared = visible;
        page_begin_shared = min_page_s + split * per;
        page_end_shared = (page_count < page_begin_shared + per) ? page_count : page_begin_shared + per;
        block_table_shared = a.block_tables
            + static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const uint32_t visible = visible_shared;
    const uint32_t* block_table = block_table_shared;
    const uint32_t page_begin = page_begin_shared;
    const uint32_t page_end = page_end_shared;

    float* partial_base = partials
        + static_cast<size_t>((static_cast<size_t>(row) * kv_heads + kv_head) * splits + split)
          * (kQPerKV * (2u + kHeadLimit));

    const bf16* q_base = reinterpret_cast<const bf16*>(a.q)
        + static_cast<size_t>(row) * a.q_row_stride
        + static_cast<size_t>(kv_head * kQPerKV) * head_dim;

    for (uint32_t e = tid; e < kQPerKV * kHeadLimit; e += kSplitThreads) {
        const uint32_t qh = e / kHeadLimit;
        const uint32_t d = e % kHeadLimit;
        q_lds[e] = (kFullHead || d < head_dim)
            ? __bfloat162float(q_base[static_cast<size_t>(qh) * head_dim + d])
            : 0.0f;
    }
    detail::lds_barrier();

    const uint64_t head_off = static_cast<uint64_t>(kv_head) * head_dim;
    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;

    float run_max[kQPerKV];
    float run_sum[kQPerKV];
    float acc[kQPerKV][kElemsPerLane];
    #pragma unroll
    for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
        run_max[qh] = -FLT_MAX;
        run_sum[qh] = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < kElemsPerLane; ++j)
            acc[qh][j] = 0.0f;
    }
    uint32_t bad = 0u;

    for (uint32_t page_index = page_begin; page_index < page_end; ++page_index) {
        const uint32_t page = block_table[page_index];
        if (page >= a.num_pages) {
            bad = 1u;
            break;
        }
        const uint64_t page_base =
            layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        const uint32_t page_start = page_index * page_tokens;
        const uint32_t tokens_here =
            (visible - page_start < page_tokens) ? (visible - page_start) : page_tokens;
        const uint32_t min_pos =
            (a.sliding_window != 0u && visible > a.sliding_window)
                ? (visible - a.sliding_window)
                : 0u;
        for (uint32_t off = wave; off < tokens_here; off += kSplitWaves) {
            if (page_start + off < min_pos ||
                !paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift, row,
                                     page_start + off))
                continue;
            const uint64_t elem =
                page_base + static_cast<uint64_t>(off) * a.elems_per_token;
            const bf16* k_head = k_pool + elem + head_off;
            const bf16* v_head = v_pool + elem + head_off;
            float kf[kElemsPerLane];
            float vf[kElemsPerLane];
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                const uint32_t d = lane + 32u * j;
                if (kFullHead || d < head_dim) {
                    kf[j] = __bfloat162float(k_head[d]);
                    vf[j] = __bfloat162float(v_head[d]);
                } else {
                    kf[j] = 0.0f;
                    vf[j] = 0.0f;
                }
            }
            #pragma unroll
            for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
                float partial = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                    partial += q_lds[qh * kHeadLimit + lane + 32u * j] * kf[j];
                const float score = warp_sum_all(partial) * scale;
                const float next_max = fmaxf(run_max[qh], score);
                const float alpha = __expf(run_max[qh] - next_max);
                const float weight = __expf(score - next_max);
                run_sum[qh] = run_sum[qh] * alpha + weight;
                run_max[qh] = next_max;
                #pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                    acc[qh][j] = acc[qh][j] * alpha + weight * vf[j];
            }
        }
    }

    if (bad != 0u) {
        #pragma unroll
        for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
            run_max[qh] = -FLT_MAX;
            run_sum[qh] = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                acc[qh][j] = 0.0f;
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
            m_lds[wave * kQPerKV + qh] = run_max[qh];
            s_lds[wave * kQPerKV + qh] = run_sum[qh];
        }
    }
    #pragma unroll
    for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
        #pragma unroll
        for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
            const uint32_t d = lane + 32u * j;
            if (kFullHead || d < head_dim)
                acc_lds[(wave * kQPerKV + qh) * kHeadLimit + d] = acc[qh][j];
        }
    }
    detail::lds_barrier();

    #pragma unroll
    for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
        float m[kSplitWaves];
        #pragma unroll
        for (uint32_t w = 0u; w < kSplitWaves; ++w)
            m[w] = m_lds[w * kQPerKV + qh];
        const float g = fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3]));
        float wgt[kSplitWaves];
        float p_total = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < kSplitWaves; ++w) {
            wgt[w] = __expf(m[w] - g);
            p_total += s_lds[w * kQPerKV + qh] * wgt[w];
        }
        if (tid == 0u) {
            partial_base[qh] = g;
            partial_base[kQPerKV + qh] = p_total;
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t d = tid + r * 128u;
            if (kFullHead || d < head_dim) {
                float total = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < kSplitWaves; ++w)
                    total += acc_lds[(w * kQPerKV + qh) * kHeadLimit + d] * wgt[w];
                partial_base[2u * kQPerKV + qh * kHeadLimit + d] = total;
            }
        }
    }
}

template <uint32_t kQPerKV, bool kFullHead>
__device__ __forceinline__ void attention_paged_split_reduce_bf16_body(
    const PagedAttentionCommonArgs& a,
    const float* partials,
    uint32_t splits,
    void* out_base) {
    const uint32_t head_dim = a.head_dim;
    const uint32_t kv_heads = a.kv_heads;

    const uint32_t task = blockIdx.x;
    const uint32_t row = task / kv_heads;
    const uint32_t kv_head = task % kv_heads;
    const uint32_t tid = threadIdx.x;

    if (row >= a.rows) return;

    __shared__ float g_lds[kQPerKV];
    __shared__ float sum_lds[kQPerKV];
    __shared__ float wgt_lds[kQPerKV * kSplitMaxSplits];
    __shared__ uint32_t row_valid_shared;

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        row_valid_shared = (slot < a.max_sequences) ? 1u : 0u;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const float* base = partials
        + static_cast<size_t>((static_cast<size_t>(row) * kv_heads + kv_head) * splits)
          * kQPerKV * (2u + kHeadLimit);

    const uint64_t a_stride = kQPerKV * (2u + kHeadLimit);
    for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
        if (tid == qh) {
            float g = -FLT_MAX;
            for (uint32_t s = 0u; s < splits; ++s)
                g = fmaxf(g, base[static_cast<uint64_t>(s) * a_stride + qh]);
            g_lds[qh] = g;
        }
    }
    detail::lds_barrier();
    for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
        if (tid == qh) {
            const float g = g_lds[qh];
            float sum_total = 0.0f;
            for (uint32_t s = 0u; s < splits; ++s) {
                const float m_s = base[static_cast<uint64_t>(s) * a_stride + qh];
                const float w_s = __expf(m_s - g);
                wgt_lds[qh * kSplitMaxSplits + s] = w_s;
                sum_total += w_s * base[static_cast<uint64_t>(s) * a_stride + kQPerKV + qh];
            }
            sum_lds[qh] = sum_total;
        }
    }
    detail::lds_barrier();

    const uint32_t q_head0 = kv_head * kQPerKV;
    #pragma unroll
    for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
        const float sum_total = sum_lds[qh];
        if (sum_total <= 0.0f) continue;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t d = tid + r * 128u;
            if (kFullHead || d < head_dim) {
                float total = 0.0f;
                for (uint32_t s = 0u; s < splits; ++s)
                    total += wgt_lds[qh * kSplitMaxSplits + s]
                        * base[static_cast<uint64_t>(s) * a_stride + 2u * kQPerKV + qh * kHeadLimit + d];
                const float result = total / sum_total;
                const uint64_t out_off =
                    static_cast<uint64_t>(row) * a.output_row_stride
                    + static_cast<uint64_t>(q_head0 + qh) * head_dim + d;
                if (a.output_dtype == PagedAttentionOutputDType::F32) {
                    reinterpret_cast<float*>(out_base)[out_off] = result;
                } else {
                    reinterpret_cast<bf16*>(out_base)[out_off] = __float2bfloat16(result);
                }
            }
        }
    }
}


template <uint32_t kQPerKV, bool kFullHead>
__global__ __launch_bounds__(kSplitThreads)
void attention_paged_split_bf16_impl(
    const PagedAttentionCommonArgs a,
    const bf16* k_pool,
    const bf16* v_pool,
    float* partials,
    const uint32_t splits) {
    attention_paged_split_bf16_body<kQPerKV, kFullHead>(a, k_pool, v_pool,
                                                       partials, splits);
}

template <uint32_t kQPerKV, bool kFullHead>
__global__ __launch_bounds__(kSplitThreads)
void attention_paged_split_reduce_bf16_impl(
    const PagedAttentionCommonArgs a,
    const float* partials,
    const uint32_t splits,
    void* out_base) {
    attention_paged_split_reduce_bf16_body<kQPerKV, kFullHead>(a, partials,
                                                              splits, out_base);
}

} }  // namespace v_decode_bf16_split

namespace { namespace v_decode_bf16_split_qh {

using bf16 = __hip_bfloat16;

constexpr uint32_t kSplitWaves = 4u;
constexpr uint32_t kSplitThreads = kSplitWaves * 32u;
constexpr uint32_t kHeadLimit = kPagedAttentionHeadLimit;
constexpr uint32_t kSplitMaxSplits = 16u;

template <uint32_t kQPerKV, bool kFullHead, uint32_t kQhPerWg>
__device__ __forceinline__ void attention_paged_split_reduce_qh_bf16_body(
    const PagedAttentionCommonArgs& a,
    const float* partials,
    uint32_t splits,
    void* out_base) {
    constexpr uint32_t kTiles = kQPerKV / kQhPerWg;
    const uint32_t head_dim = a.head_dim;
    const uint32_t kv_heads = a.kv_heads;

    const uint32_t task = blockIdx.x;
    const uint32_t kv_head = task % kv_heads;
    const uint32_t rest = task / kv_heads;
    const uint32_t row = rest / kTiles;
    const uint32_t qh0 = (rest % kTiles) * kQhPerWg;
    const uint32_t tid = threadIdx.x;

    if (row >= a.rows) return;

    __shared__ float g_lds[kQhPerWg];
    __shared__ float sum_lds[kQhPerWg];
    __shared__ float wgt_lds[kQhPerWg * kSplitMaxSplits];
    __shared__ uint32_t row_valid_shared;

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        row_valid_shared = (slot < a.max_sequences) ? 1u : 0u;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const float* base = partials
        + static_cast<size_t>((static_cast<size_t>(row) * kv_heads + kv_head) * splits)
          * kQPerKV * (2u + kHeadLimit);

    const uint64_t a_stride = kQPerKV * (2u + kHeadLimit);
    for (uint32_t q = 0u; q < kQhPerWg; ++q) {
        if (tid == q) {
            float g = -FLT_MAX;
            for (uint32_t s = 0u; s < splits; ++s)
                g = fmaxf(g, base[static_cast<uint64_t>(s) * a_stride + qh0 + q]);
            g_lds[q] = g;
        }
    }
    detail::lds_barrier();
    for (uint32_t q = 0u; q < kQhPerWg; ++q) {
        if (tid == q) {
            const float g = g_lds[q];
            float sum_total = 0.0f;
            for (uint32_t s = 0u; s < splits; ++s) {
                const float m_s = base[static_cast<uint64_t>(s) * a_stride + qh0 + q];
                const float w_s = __expf(m_s - g);
                wgt_lds[q * kSplitMaxSplits + s] = w_s;
                sum_total += w_s * base[static_cast<uint64_t>(s) * a_stride + kQPerKV + qh0 + q];
            }
            sum_lds[q] = sum_total;
        }
    }
    detail::lds_barrier();

    const uint32_t q_head0 = kv_head * kQPerKV + qh0;
    #pragma unroll
    for (uint32_t q = 0u; q < kQhPerWg; ++q) {
        const float sum_total = sum_lds[q];
        if (sum_total <= 0.0f) continue;
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t d = tid + r * 128u;
            if (kFullHead || d < head_dim) {
                float total = 0.0f;
                for (uint32_t s = 0u; s < splits; ++s)
                    total += wgt_lds[q * kSplitMaxSplits + s]
                        * base[static_cast<uint64_t>(s) * a_stride + 2u * kQPerKV
                               + (qh0 + q) * kHeadLimit + d];
                const float result = total / sum_total;
                const uint64_t out_off =
                    static_cast<uint64_t>(row) * a.output_row_stride
                    + static_cast<uint64_t>(q_head0 + q) * head_dim + d;
                if (a.output_dtype == PagedAttentionOutputDType::F32) {
                    reinterpret_cast<float*>(out_base)[out_off] = result;
                } else {
                    reinterpret_cast<bf16*>(out_base)[out_off] = __float2bfloat16(result);
                }
            }
        }
    }
}

template <uint32_t kQPerKV, bool kFullHead, uint32_t kQhPerWg>
__global__ __launch_bounds__(kSplitThreads)
void attention_paged_split_reduce_qh_bf16_impl(
    const PagedAttentionCommonArgs a,
    const float* partials,
    const uint32_t splits,
    void* out_base) {
    attention_paged_split_reduce_qh_bf16_body<kQPerKV, kFullHead, kQhPerWg>(
        a, partials, splits, out_base);
}

template <uint32_t kQPerKV, bool kFullHead>
hipError_t launch_split_reduce_qh(const PagedAttentionCommonArgs& a,
                                  const float* partials,
                                  uint32_t splits,
                                  void* out_base,
                                  uint32_t qh_per_wg,
                                  hipStream_t stream) {
    const uint32_t tiles = kQPerKV / qh_per_wg;
    if (tiles == 0u || kQPerKV % qh_per_wg != 0u) return hipErrorInvalidValue;
    const uint64_t grid_x = static_cast<uint64_t>(a.rows) * a.kv_heads * tiles;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const dim3 grid(static_cast<uint32_t>(grid_x));
    switch (qh_per_wg) {
        case 1u:
            attention_paged_split_reduce_qh_bf16_impl<kQPerKV, kFullHead, 1u>
                <<<grid, kSplitThreads, 0, stream>>>(a, partials, splits, out_base);
            break;
        case 2u:
            attention_paged_split_reduce_qh_bf16_impl<kQPerKV, kFullHead, 2u>
                <<<grid, kSplitThreads, 0, stream>>>(a, partials, splits, out_base);
            break;
        case 3u:
            attention_paged_split_reduce_qh_bf16_impl<kQPerKV, kFullHead, 3u>
                <<<grid, kSplitThreads, 0, stream>>>(a, partials, splits, out_base);
            break;
        case 4u:
            attention_paged_split_reduce_qh_bf16_impl<kQPerKV, kFullHead, 4u>
                <<<grid, kSplitThreads, 0, stream>>>(a, partials, splits, out_base);
            break;
        default:
            return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

} }  // namespace v_decode_bf16_split_qh

namespace {

uint32_t attention_split_reduce_qh_per_wg() { return 1u; }

}  // namespace

uint32_t paged_attention_split_reduce_qh_per_wg() {
    return attention_split_reduce_qh_per_wg();
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_bf16_split_q4_full(
    ::shelf::kernel::PagedAttentionSplitArgs args) {
    v_decode_bf16_split::attention_paged_split_bf16_body<4u, true>(
        args.common, reinterpret_cast<const bf16*>(args.k_pool),
        reinterpret_cast<const bf16*>(args.v_pool), args.partials, args.splits);
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_bf16_reduce_q4_full_qh1(
    ::shelf::kernel::PagedAttentionSplitReduceArgs args) {
    v_decode_bf16_split_qh::attention_paged_split_reduce_qh_bf16_body<4u, true, 1u>(
        args.common, args.partials, args.splits, args.common.output);
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_bf16_reduce_q4_full_qh2(
    ::shelf::kernel::PagedAttentionSplitReduceArgs args) {
    v_decode_bf16_split_qh::attention_paged_split_reduce_qh_bf16_body<4u, true, 2u>(
        args.common, args.partials, args.splits, args.common.output);
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_bf16_reduce_q4_full_base(
    ::shelf::kernel::PagedAttentionSplitReduceArgs args) {
    v_decode_bf16_split::attention_paged_split_reduce_bf16_body<4u, true>(
        args.common, args.partials, args.splits, args.common.output);
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_bf16_split_other(
    ::shelf::kernel::PagedAttentionSplitArgs args) {
    v_decode_bf16_split::attention_paged_split_bf16_body<6u, true>(
        args.common, reinterpret_cast<const bf16*>(args.k_pool),
        reinterpret_cast<const bf16*>(args.v_pool), args.partials, args.splits);
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_bf16_reduce_other(
    ::shelf::kernel::PagedAttentionSplitReduceArgs args) {
    v_decode_bf16_split::attention_paged_split_reduce_bf16_body<6u, true>(
        args.common, args.partials, args.splits, args.common.output);
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_bf16_split_q8_full(
    ::shelf::kernel::PagedAttentionSplitArgs args) {
    v_decode_bf16_split::attention_paged_split_bf16_body<8u, true>(
        args.common, reinterpret_cast<const bf16*>(args.k_pool),
        reinterpret_cast<const bf16*>(args.v_pool), args.partials, args.splits);
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_bf16_reduce_q8_full(
    ::shelf::kernel::PagedAttentionSplitReduceArgs args) {
    v_decode_bf16_split::attention_paged_split_reduce_bf16_body<8u, true>(
        args.common, args.partials, args.splits, args.common.output);
}


namespace { namespace v_decode_d128_q16 {

using bf16 = __hip_bfloat16;
using fp8 = ::shelf::kernel::fp8e4m3_storage_t;

constexpr uint32_t kSplitWaves = 4u;
constexpr uint32_t kSplitThreads = kSplitWaves * 32u;
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kQPerKV = 16u;
constexpr uint32_t kMaxSplits = 128u;
constexpr uint32_t kPartialStride = kQPerKV * (2u + kHeadDim);
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

using Bf16Frag = short __attribute__((ext_vector_type(8)));
using F32Acc = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void wave_lds_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

__device__ __forceinline__ float fast_exp2(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ short pack_bf16(float value) {
    return __bfloat16_as_short(__float2bfloat16(value));
}

__device__ __forceinline__ F32Acc wmma_bf16_16x16x16(Bf16Frag a, Bf16Frag b, F32Acc c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ uint32_t fp8_pack4_to_bf16_pair_lo(uint32_t w) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using float2_t = float __attribute__((ext_vector_type(2)));
    const float2_t lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), false);
    const uint32_t u0 = __float_as_uint(lo[0]);
    const uint32_t u1 = __float_as_uint(lo[1]);
    return (u0 >> 16u) | (u1 & 0xFFFF0000u);
#else
    const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16(
        ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>(w & 0xFFu))));
    const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16(
        ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 8u) & 0xFFu))));
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u);
#endif
}

__device__ __forceinline__ uint32_t fp8_pack4_to_bf16_pair_hi(uint32_t w) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using float2_t = float __attribute__((ext_vector_type(2)));
    const float2_t hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), true);
    const uint32_t u2 = __float_as_uint(hi[0]);
    const uint32_t u3 = __float_as_uint(hi[1]);
    return (u2 >> 16u) | (u3 & 0xFFFF0000u);
#else
    const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16(
        ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 16u) & 0xFFu))));
    const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16(
        ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>(w >> 24u))));
    return static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u);
#endif
}

__global__ __launch_bounds__(kSplitThreads)
void attention_paged_split_bf16_d128_q16_kernel(
    const PagedAttentionCommonArgs a,
    const bf16* __restrict__ k_pool,
    const bf16* __restrict__ v_pool,
    float* __restrict__ partials,
    const uint32_t splits) {
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t page_tokens = a.page_tokens;

    const uint32_t task = blockIdx.x;
    const uint32_t split = task % splits;
    const uint32_t rest = task / splits;
    const uint32_t kv_head = rest % kv_heads;
    const uint32_t row = rest / kv_heads;
    if (row >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    __shared__ union {
        short q_lds[kQPerKV][kHeadDim];
        short v_lds[kSplitWaves][64][20];
        float merge[kSplitWaves][kQPerKV][16];
    } s;
    __shared__ float s_m[kSplitWaves][kQPerKV];
    __shared__ float s_l[kSplitWaves][kQPerKV];
    __shared__ uint32_t s_bad[kSplitWaves];
    __shared__ uint32_t row_valid_shared;
    __shared__ uint32_t visible_shared;
    __shared__ uint32_t page_begin_shared;
    __shared__ uint32_t page_end_shared;
    __shared__ const uint32_t* block_table_shared;

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        uint32_t valid = 1u;
        uint32_t visible = 0u;
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else {
            const uint64_t v64 = static_cast<uint64_t>(a.row_positions[row]) + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * page_tokens;
            if (v64 > cap) valid = 0u;
            else visible = static_cast<uint32_t>(v64);
        }
        const uint32_t page_count = (visible + page_tokens - 1u) / page_tokens;
        const uint32_t min_pos_s =
            (a.sliding_window != 0u && visible > a.sliding_window)
                ? (visible - a.sliding_window)
                : 0u;
        const uint32_t min_page_s = min_pos_s / page_tokens;
        const uint32_t active_pages =
            (page_count > min_page_s) ? (page_count - min_page_s) : 0u;
        const uint32_t per = (active_pages + splits - 1u) / splits;
        row_valid_shared = valid;
        visible_shared = visible;
        page_begin_shared = min_page_s + split * per;
        page_end_shared = (page_count < page_begin_shared + per) ? page_count : page_begin_shared + per;
        block_table_shared = a.block_tables +
            static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const uint32_t visible = visible_shared;
    const uint32_t* block_table = block_table_shared;
    const uint32_t page_begin = page_begin_shared;
    const uint32_t page_end = page_end_shared;

    float* partial_base = partials +
        static_cast<size_t>((static_cast<size_t>(row) * kv_heads + kv_head) * splits + split) *
            kPartialStride;

    const short* q_base = reinterpret_cast<const short*>(a.q) +
        static_cast<size_t>(row) * a.q_row_stride +
        static_cast<size_t>(kv_head * kQPerKV) * kHeadDim;
    for (uint32_t e = tid; e < (kQPerKV * kHeadDim) / 4u; e += kSplitThreads) {
        const uint32_t qh = (e * 4u) / kHeadDim;
        const uint32_t d = (e * 4u) % kHeadDim;
        *reinterpret_cast<uint2*>(&s.q_lds[qh][d]) =
            *reinterpret_cast<const uint2*>(q_base + static_cast<size_t>(qh) * kHeadDim + d);
    }
    detail::lds_barrier();

    Bf16Frag q_frag[8];
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const short* qr = &s.q_lds[lo][ks * 16u + hi * 4u];
        const uint2 qa = *reinterpret_cast<const uint2*>(qr);
        const uint2 qb = *reinterpret_cast<const uint2*>(qr + 8u);
        q_frag[ks] = __builtin_bit_cast(Bf16Frag, make_uint4(qa.x, qa.y, qb.x, qb.y));
    }
    detail::lds_barrier();

    const uint64_t head_off = static_cast<uint64_t>(kv_head) * kHeadDim;
    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer + head_off;
    const uint32_t min_pos =
        (a.sliding_window != 0u && visible > a.sliding_window)
            ? (visible - a.sliding_window)
            : 0u;
    const float scale_log2e = a.scale * kLog2E;

    F32Acc o_acc[8]{};
    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    uint32_t bad = 0u;

    for (uint32_t page_index = page_begin + wave; page_index < page_end; page_index += kSplitWaves) {
        const uint32_t page = block_table[page_index];
        if (page >= a.num_pages) {
            bad = 1u;
            break;
        }
        const uint32_t page_start = page_index * page_tokens;
        const uint64_t page_base = layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        for (uint32_t tok_base_in_page = 0u; tok_base_in_page < page_tokens; tok_base_in_page += 16u) {
            const uint32_t tok_in_page = tok_base_in_page + lo;
            const uint32_t pos = page_start + tok_in_page;
            bool tvis = (tok_in_page < page_tokens) && (pos >= min_pos) && (pos < visible);
            if (tvis && a.block_mask != nullptr &&
                !paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift,
                                     row, pos)) {
                tvis = false;
            }
            const uint32_t vis_mask = static_cast<uint32_t>(__ballot(tvis)) & 0xFFFFu;
            if (vis_mask == 0u) continue;
            const uint32_t safe_tok =
                tvis ? tok_in_page : (tok_base_in_page + static_cast<uint32_t>(__ffs(vis_mask) - 1));

            const uint64_t tok_base = page_base + static_cast<uint64_t>(safe_tok) * a.elems_per_token;
            const short* k_tok = reinterpret_cast<const short*>(k_pool + tok_base);
            const short* v_tok = reinterpret_cast<const short*>(v_pool + tok_base);

            F32Acc scores{};
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const short* kp = k_tok + ks * 16u + hi * 4u;
                const uint2 ka = *reinterpret_cast<const uint2*>(kp);
                const uint2 kb = *reinterpret_cast<const uint2*>(kp + 8u);
                const Bf16Frag kf = __builtin_bit_cast(Bf16Frag, make_uint4(ka.x, ka.y, kb.x, kb.y));
                scores = wmma_bf16_16x16x16(kf, q_frag[ks], scores);
            }

            float m_tile = -FLT_MAX;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = hi * 8u + e;
                const bool tok_ok = ((vis_mask >> t) & 1u) != 0u;
                scores[e] = tok_ok ? (scores[e] * scale_log2e) : -FLT_MAX;
                m_tile = fmaxf(m_tile, scores[e]);
            }
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

            const float m_new = fmaxf(m_run, m_tile);
            const float alpha = (m_run == m_new) ? 1.0f : fast_exp2(m_run - m_new);
            float l_sub = 0.0f;
            short ph_arr[8], pl_arr[8];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float p = (scores[e] == -FLT_MAX) ? 0.0f : fast_exp2(scores[e] - m_new);
                l_sub += p;
                ph_arr[e] = pack_bf16(p);
                pl_arr[e] = pack_bf16(p - __bfloat162float(__short_as_bfloat16(ph_arr[e])));
            }
            l_run = l_run * alpha + (l_sub + __shfl_xor(l_sub, 16, 32));
            m_run = m_new;
#pragma unroll
            for (uint32_t ns = 0u; ns < 8u; ++ns) o_acc[ns] *= alpha;

            Bf16Frag ph, pl;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const int oh = __shfl_xor(static_cast<int>(hi != 0u ? ph_arr[e] : ph_arr[e + 4u]), 16, 32);
                const int ol = __shfl_xor(static_cast<int>(hi != 0u ? pl_arr[e] : pl_arr[e + 4u]), 16, 32);
                ph[e] = static_cast<short>(hi != 0u ? oh : ph_arr[e]);
                ph[4u + e] = static_cast<short>(hi != 0u ? ph_arr[e + 4u] : oh);
                pl[e] = static_cast<short>(hi != 0u ? ol : pl_arr[e]);
                pl[4u + e] = static_cast<short>(hi != 0u ? pl_arr[e + 4u] : ol);
            }

#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const short* vp = v_tok + h * 64u + hi * 32u;
#pragma unroll
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const uint2 v4 = *reinterpret_cast<const uint2*>(vp + g * 4u);
                    s.v_lds[wave][hi * 32u + g * 4u + 0u][lo] = static_cast<short>(v4.x & 0xFFFFu);
                    s.v_lds[wave][hi * 32u + g * 4u + 1u][lo] = static_cast<short>(v4.x >> 16u);
                    s.v_lds[wave][hi * 32u + g * 4u + 2u][lo] = static_cast<short>(v4.y & 0xFFFFu);
                    s.v_lds[wave][hi * 32u + g * 4u + 3u][lo] = static_cast<short>(v4.y >> 16u);
                }
                wave_lds_fence();
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const short* vrow = &s.v_lds[wave][ns * 16u + lo][0];
                    const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                    const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                    const Bf16Frag vf = __builtin_bit_cast(Bf16Frag, make_uint4(va.x, va.y, vb.x, vb.y));
                    o_acc[h * 4u + ns] = wmma_bf16_16x16x16(vf, ph, o_acc[h * 4u + ns]);
                    o_acc[h * 4u + ns] = wmma_bf16_16x16x16(vf, pl, o_acc[h * 4u + ns]);
                }
                wave_lds_fence();
            }
        }
    }

    if (bad != 0u) {
        m_run = -FLT_MAX;
        l_run = 0.0f;
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) o_acc[ns] = F32Acc{};
    }

    const float m_nat = (l_run > 0.0f && m_run > -1e30f) ? (m_run * kLn2) : -FLT_MAX;
    if (hi == 0u) {
        s_m[wave][lo] = m_nat;
        s_l[wave][lo] = l_run;
        if (lo == 0u) s_bad[wave] = bad;
    }
    detail::lds_barrier();

    const bool any_bad = (s_bad[0] | s_bad[1] | s_bad[2] | s_bad[3]) != 0u;
    float m_g = -FLT_MAX;
    if (!any_bad) {
#pragma unroll
        for (uint32_t w = 0u; w < kSplitWaves; ++w) {
            if (s_l[w][lo] > 0.0f) m_g = fmaxf(m_g, s_m[w][lo]);
        }
    }
    const float w_self = (!any_bad && l_run > 0.0f && m_g > -1e30f)
        ? fast_exp2((m_nat - m_g) * kLog2E)
        : 0.0f;

    if (wave == 0u && hi == 0u) {
        float l_g = 0.0f;
        if (!any_bad) {
#pragma unroll
            for (uint32_t w = 0u; w < kSplitWaves; ++w) {
                if (s_l[w][lo] > 0.0f) {
                    l_g += s_l[w][lo] * fast_exp2((s_m[w][lo] - m_g) * kLog2E);
                }
            }
        }
        partial_base[lo] = (l_g > 0.0f) ? m_g : -FLT_MAX;
        partial_base[kQPerKV + lo] = l_g;
    }

#pragma unroll
    for (uint32_t ns = 0u; ns < 8u; ++ns) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            s.merge[wave][lo][hi * 8u + e] = o_acc[ns][e] * w_self;
        }
        detail::lds_barrier();
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t idx = tid + pass * 128u;
            const uint32_t qh = idx >> 4u;
            const uint32_t d_in_16 = idx & 15u;
            const float total = s.merge[0][qh][d_in_16] +
                                s.merge[1][qh][d_in_16] +
                                s.merge[2][qh][d_in_16] +
                                s.merge[3][qh][d_in_16];
            partial_base[2u * kQPerKV + qh * kHeadDim + ns * 16u + d_in_16] = total;
        }
        detail::lds_barrier();
    }
}

__global__ __launch_bounds__(kSplitThreads)
void attention_paged_split_fp8_d128_q16_kernel(
    const PagedAttentionCommonArgs a,
    const fp8* __restrict__ k_pool,
    const fp8* __restrict__ v_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    float* __restrict__ partials,
    const uint32_t splits) {
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t page_tokens = a.page_tokens;

    const uint32_t task = blockIdx.x;
    const uint32_t split = task % splits;
    const uint32_t rest = task / splits;
    const uint32_t kv_head = rest % kv_heads;
    const uint32_t row = rest / kv_heads;
    if (row >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    __shared__ union {
        short q_lds[kQPerKV][kHeadDim];
        short v_lds[kSplitWaves][64][20];
        float merge[kSplitWaves][kQPerKV][16];
    } s;
    __shared__ float s_m[kSplitWaves][kQPerKV];
    __shared__ float s_l[kSplitWaves][kQPerKV];
    __shared__ uint32_t s_bad[kSplitWaves];
    __shared__ uint32_t row_valid_shared;
    __shared__ uint32_t visible_shared;
    __shared__ uint32_t page_begin_shared;
    __shared__ uint32_t page_end_shared;
    __shared__ const uint32_t* block_table_shared;

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        uint32_t valid = 1u;
        uint32_t visible = 0u;
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else {
            const uint64_t v64 = static_cast<uint64_t>(a.row_positions[row]) + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * page_tokens;
            if (v64 > cap) valid = 0u;
            else visible = static_cast<uint32_t>(v64);
        }
        const uint32_t page_count = (visible + page_tokens - 1u) / page_tokens;
        const uint32_t min_pos_s =
            (a.sliding_window != 0u && visible > a.sliding_window)
                ? (visible - a.sliding_window)
                : 0u;
        const uint32_t min_page_s = min_pos_s / page_tokens;
        const uint32_t active_pages =
            (page_count > min_page_s) ? (page_count - min_page_s) : 0u;
        const uint32_t per = (active_pages + splits - 1u) / splits;
        row_valid_shared = valid;
        visible_shared = visible;
        page_begin_shared = min_page_s + split * per;
        page_end_shared = (page_count < page_begin_shared + per) ? page_count : page_begin_shared + per;
        block_table_shared = a.block_tables +
            static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const uint32_t visible = visible_shared;
    const uint32_t* block_table = block_table_shared;
    const uint32_t page_begin = page_begin_shared;
    const uint32_t page_end = page_end_shared;

    float* partial_base = partials +
        static_cast<size_t>((static_cast<size_t>(row) * kv_heads + kv_head) * splits + split) *
            kPartialStride;

    const short* q_base = reinterpret_cast<const short*>(a.q) +
        static_cast<size_t>(row) * a.q_row_stride +
        static_cast<size_t>(kv_head * kQPerKV) * kHeadDim;
    for (uint32_t e = tid; e < (kQPerKV * kHeadDim) / 4u; e += kSplitThreads) {
        const uint32_t qh = (e * 4u) / kHeadDim;
        const uint32_t d = (e * 4u) % kHeadDim;
        *reinterpret_cast<uint2*>(&s.q_lds[qh][d]) =
            *reinterpret_cast<const uint2*>(q_base + static_cast<size_t>(qh) * kHeadDim + d);
    }
    detail::lds_barrier();

    Bf16Frag q_frag[8];
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const short* qr = &s.q_lds[lo][ks * 16u + hi * 4u];
        const uint2 qa = *reinterpret_cast<const uint2*>(qr);
        const uint2 qb = *reinterpret_cast<const uint2*>(qr + 8u);
        q_frag[ks] = __builtin_bit_cast(Bf16Frag, make_uint4(qa.x, qa.y, qb.x, qb.y));
    }
    detail::lds_barrier();

    const uint64_t head_off = static_cast<uint64_t>(kv_head) * kHeadDim;
    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer + head_off;
    const size_t scale_layer_base =
        static_cast<size_t>(a.layer) * a.num_pages * page_tokens * kv_heads;
    const uint32_t min_pos =
        (a.sliding_window != 0u && visible > a.sliding_window)
            ? (visible - a.sliding_window)
            : 0u;
    const float scale_log2e = a.scale * kLog2E;

    F32Acc o_acc[8]{};
    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    uint32_t bad = 0u;

    for (uint32_t page_index = page_begin + wave; page_index < page_end; page_index += kSplitWaves) {
        const uint32_t page = block_table[page_index];
        if (page >= a.num_pages) {
            bad = 1u;
            break;
        }
        const uint32_t page_start = page_index * page_tokens;
        const uint64_t page_base = layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        for (uint32_t tok_base_in_page = 0u; tok_base_in_page < page_tokens; tok_base_in_page += 16u) {
            const uint32_t tok_in_page = tok_base_in_page + lo;
            const uint32_t pos = page_start + tok_in_page;
            bool tvis = (tok_in_page < page_tokens) && (pos >= min_pos) && (pos < visible);
            if (tvis && a.block_mask != nullptr &&
                !paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift,
                                     row, pos)) {
                tvis = false;
            }
            const uint32_t vis_mask = static_cast<uint32_t>(__ballot(tvis)) & 0xFFFFu;
            if (vis_mask == 0u) continue;
            const uint32_t safe_tok =
                tvis ? tok_in_page : (tok_base_in_page + static_cast<uint32_t>(__ffs(vis_mask) - 1));

            const uint64_t tok_base = page_base + static_cast<uint64_t>(safe_tok) * a.elems_per_token;
            const size_t si = scale_layer_base +
                (static_cast<size_t>(page) * page_tokens + safe_tok) * kv_heads + kv_head;
            const float k_scale_lo = tvis ? (k_scale_pool[si] * scale_log2e) : 0.0f;
            const float v_scale_lo = tvis ? v_scale_pool[si] : 0.0f;

            const uint32_t* k_tok = reinterpret_cast<const uint32_t*>(k_pool + tok_base);
            const uint32_t* v_tok = reinterpret_cast<const uint32_t*>(v_pool + tok_base);

            F32Acc scores{};
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t ka = k_tok[ks * 4u + hi];
                const uint32_t kb = k_tok[ks * 4u + 2u + hi];
                const uint4 kpack = make_uint4(
                    fp8_pack4_to_bf16_pair_lo(ka),
                    fp8_pack4_to_bf16_pair_hi(ka),
                    fp8_pack4_to_bf16_pair_lo(kb),
                    fp8_pack4_to_bf16_pair_hi(kb));
                const Bf16Frag kf = __builtin_bit_cast(Bf16Frag, kpack);
                scores = wmma_bf16_16x16x16(kf, q_frag[ks], scores);
            }

            float vs_t[8];
            float m_tile = -FLT_MAX;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = hi * 8u + e;
                const float ks_t = __shfl(k_scale_lo, static_cast<int>(t), 32);
                vs_t[e] = __shfl(v_scale_lo, static_cast<int>(t), 32);
                const bool tok_ok = ((vis_mask >> t) & 1u) != 0u;
                scores[e] = tok_ok ? (scores[e] * ks_t) : -FLT_MAX;
                m_tile = fmaxf(m_tile, scores[e]);
            }
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

            const float m_new = fmaxf(m_run, m_tile);
            const float alpha = (m_run == m_new) ? 1.0f : fast_exp2(m_run - m_new);
            float l_sub = 0.0f;
            short ph_arr[8], pl_arr[8];
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float p = (scores[e] == -FLT_MAX) ? 0.0f : fast_exp2(scores[e] - m_new);
                l_sub += p;
                const float pv = p * vs_t[e];
                ph_arr[e] = pack_bf16(pv);
                pl_arr[e] = pack_bf16(pv - __bfloat162float(__short_as_bfloat16(ph_arr[e])));
            }
            l_run = l_run * alpha + (l_sub + __shfl_xor(l_sub, 16, 32));
            m_run = m_new;
#pragma unroll
            for (uint32_t ns = 0u; ns < 8u; ++ns) o_acc[ns] *= alpha;

            Bf16Frag ph, pl;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const int oh = __shfl_xor(static_cast<int>(hi != 0u ? ph_arr[e] : ph_arr[e + 4u]), 16, 32);
                const int ol = __shfl_xor(static_cast<int>(hi != 0u ? pl_arr[e] : pl_arr[e + 4u]), 16, 32);
                ph[e] = static_cast<short>(hi != 0u ? oh : ph_arr[e]);
                ph[4u + e] = static_cast<short>(hi != 0u ? ph_arr[e + 4u] : oh);
                pl[e] = static_cast<short>(hi != 0u ? ol : pl_arr[e]);
                pl[4u + e] = static_cast<short>(hi != 0u ? pl_arr[e + 4u] : ol);
            }

#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t* vp = v_tok + h * 16u + hi * 8u;
#pragma unroll
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const uint32_t vpack = vp[g];
                    const uint32_t p01 = fp8_pack4_to_bf16_pair_lo(vpack);
                    const uint32_t p23 = fp8_pack4_to_bf16_pair_hi(vpack);
                    s.v_lds[wave][hi * 32u + g * 4u + 0u][lo] = static_cast<short>(p01 & 0xFFFFu);
                    s.v_lds[wave][hi * 32u + g * 4u + 1u][lo] = static_cast<short>(p01 >> 16u);
                    s.v_lds[wave][hi * 32u + g * 4u + 2u][lo] = static_cast<short>(p23 & 0xFFFFu);
                    s.v_lds[wave][hi * 32u + g * 4u + 3u][lo] = static_cast<short>(p23 >> 16u);
                }
                wave_lds_fence();
#pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    const short* vrow = &s.v_lds[wave][ns * 16u + lo][0];
                    const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                    const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                    const Bf16Frag vf = __builtin_bit_cast(Bf16Frag, make_uint4(va.x, va.y, vb.x, vb.y));
                    o_acc[h * 4u + ns] = wmma_bf16_16x16x16(vf, ph, o_acc[h * 4u + ns]);
                    o_acc[h * 4u + ns] = wmma_bf16_16x16x16(vf, pl, o_acc[h * 4u + ns]);
                }
                wave_lds_fence();
            }
        }
    }

    if (bad != 0u) {
        m_run = -FLT_MAX;
        l_run = 0.0f;
#pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) o_acc[ns] = F32Acc{};
    }

    const float m_nat = (l_run > 0.0f && m_run > -1e30f) ? (m_run * kLn2) : -FLT_MAX;
    if (hi == 0u) {
        s_m[wave][lo] = m_nat;
        s_l[wave][lo] = l_run;
        if (lo == 0u) s_bad[wave] = bad;
    }
    detail::lds_barrier();

    const bool any_bad = (s_bad[0] | s_bad[1] | s_bad[2] | s_bad[3]) != 0u;
    float m_g = -FLT_MAX;
    if (!any_bad) {
#pragma unroll
        for (uint32_t w = 0u; w < kSplitWaves; ++w) {
            if (s_l[w][lo] > 0.0f) m_g = fmaxf(m_g, s_m[w][lo]);
        }
    }
    const float w_self = (!any_bad && l_run > 0.0f && m_g > -1e30f)
        ? fast_exp2((m_nat - m_g) * kLog2E)
        : 0.0f;

    if (wave == 0u && hi == 0u) {
        float l_g = 0.0f;
        if (!any_bad) {
#pragma unroll
            for (uint32_t w = 0u; w < kSplitWaves; ++w) {
                if (s_l[w][lo] > 0.0f) {
                    l_g += s_l[w][lo] * fast_exp2((s_m[w][lo] - m_g) * kLog2E);
                }
            }
        }
        partial_base[lo] = (l_g > 0.0f) ? m_g : -FLT_MAX;
        partial_base[kQPerKV + lo] = l_g;
    }

#pragma unroll
    for (uint32_t ns = 0u; ns < 8u; ++ns) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            s.merge[wave][lo][hi * 8u + e] = o_acc[ns][e] * w_self;
        }
        detail::lds_barrier();
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t idx = tid + pass * 128u;
            const uint32_t qh = idx >> 4u;
            const uint32_t d_in_16 = idx & 15u;
            const float total = s.merge[0][qh][d_in_16] +
                                s.merge[1][qh][d_in_16] +
                                s.merge[2][qh][d_in_16] +
                                s.merge[3][qh][d_in_16];
            partial_base[2u * kQPerKV + qh * kHeadDim + ns * 16u + d_in_16] = total;
        }
        detail::lds_barrier();
    }
}

__global__ __launch_bounds__(kSplitThreads)
void attention_paged_split_reduce_d128_q16_kernel(
    const PagedAttentionCommonArgs a,
    const float* __restrict__ partials,
    const uint32_t splits,
    void* __restrict__ out_base) {
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t q_heads = a.q_heads;
    const uint32_t task = blockIdx.x;
    const uint32_t row = task / q_heads;
    const uint32_t q_head = task % q_heads;
    if (row >= a.rows) return;

    const uint32_t kv_head = q_head / kQPerKV;
    const uint32_t qh = q_head % kQPerKV;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float wgt_lds[kMaxSplits];
    __shared__ float w_max[4];
    __shared__ float w_sum[4];
    __shared__ float sum_total_lds;
    __shared__ uint32_t row_valid_shared;

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        row_valid_shared = (slot < a.max_sequences) ? 1u : 0u;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const float* base = partials +
        static_cast<size_t>((static_cast<size_t>(row) * kv_heads + kv_head) * splits) *
            kPartialStride;

    float m_s = -FLT_MAX;
    float l_s = 0.0f;
    if (tid < splits) {
        const uint64_t off = static_cast<uint64_t>(tid) * kPartialStride;
        m_s = base[off + qh];
        l_s = base[off + kQPerKV + qh];
    }
    float local_m = (l_s > 0.0f && m_s > -1e30f) ? m_s : -FLT_MAX;
    local_m = fmaxf(local_m, __shfl_xor(local_m, 16, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 8, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 4, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 2, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 1, 32));
    if (lane == 0u) w_max[wave] = local_m;
    detail::lds_barrier();

    const float g = fmaxf(fmaxf(w_max[0], w_max[1]), fmaxf(w_max[2], w_max[3]));
    const float w_s = (tid < splits && l_s > 0.0f && m_s > -1e30f && g > -1e30f)
        ? fast_exp2((m_s - g) * kLog2E)
        : 0.0f;
    if (tid < splits) wgt_lds[tid] = w_s;
    float l_part = l_s * w_s;
    l_part += __shfl_xor(l_part, 16, 32);
    l_part += __shfl_xor(l_part, 8, 32);
    l_part += __shfl_xor(l_part, 4, 32);
    l_part += __shfl_xor(l_part, 2, 32);
    l_part += __shfl_xor(l_part, 1, 32);
    if (lane == 0u) w_sum[wave] = l_part;
    detail::lds_barrier();
    if (tid == 0u) {
        sum_total_lds = w_sum[0] + w_sum[1] + w_sum[2] + w_sum[3];
    }
    detail::lds_barrier();

    const float sum_total = sum_total_lds;
    float result = 0.0f;
    if (sum_total > 0.0f) {
        float total = 0.0f;
        const float* o_base = base + 2u * kQPerKV + qh * kHeadDim + tid;
        for (uint32_t s_idx = 0u; s_idx < splits; ++s_idx) {
            const float w = wgt_lds[s_idx];
            if (w != 0.0f) {
                total = fmaf(o_base[static_cast<uint64_t>(s_idx) * kPartialStride], w, total);
            }
        }
        result = total / sum_total;
    }
    const uint64_t out_off =
        static_cast<uint64_t>(row) * a.output_row_stride +
        static_cast<uint64_t>(q_head) * kHeadDim + tid;
    if (a.output_dtype == PagedAttentionOutputDType::F32) {
        reinterpret_cast<float*>(out_base)[out_off] = result;
    } else {
        reinterpret_cast<bf16*>(out_base)[out_off] = __float2bfloat16(result);
    }
}

} }

hipError_t launch_attention_paged_bf16_split(
    const PagedAttentionCommonArgs& common,
    const bf16_t* k_pool,
    const bf16_t* v_pool,
    float* partials,
    uint32_t splits,
    hipStream_t stream) {
    using namespace v_decode_bf16_split;
    if (common.rows == 0u || common.head_dim == 0u || common.head_dim > kHeadLimit)
        return hipErrorInvalidValue;
    if (common.q_heads == 0u || common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u)
        return hipErrorInvalidValue;
    const uint32_t q_per_kv = common.q_heads / common.kv_heads;
    if (!paged_attention_bf16_split_supports(q_per_kv, common.head_dim))
        return hipErrorInvalidValue;
    if (common.page_tokens == 0u || common.block_table_stride == 0u || common.num_pages == 0u)
        return hipErrorInvalidValue;
    const bool d128_q16 = common.head_dim == 128u && q_per_kv == 16u;
    if (partials == nullptr || (splits != 2u && splits != 4u && splits != 8u && splits != 16u &&
        !(d128_q16 && (splits == 32u || splits == 64u || splits == 128u))))
        return hipErrorInvalidValue;
    if (common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr)
        return hipErrorInvalidValue;
    const uint64_t grid_x =
        static_cast<uint64_t>(common.rows) * common.kv_heads * splits;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const PagedAttentionCommonArgs a = common;
    const dim3 grid(static_cast<uint32_t>(grid_x));
    if (d128_q16) {
        v_decode_d128_q16::attention_paged_split_bf16_d128_q16_kernel
            <<<grid, kSplitThreads, 0, stream>>>(
                a, reinterpret_cast<const bf16*>(k_pool),
                reinterpret_cast<const bf16*>(v_pool), partials, splits);
        return hipGetLastError();
    }
    const bool full_head = common.head_dim == kHeadLimit;
    if (full_head) {
        PagedAttentionSplitArgs args{};
        args.common = a;
        args.k_pool = k_pool;
        args.v_pool = v_pool;
        args.partials = partials;
        args.splits = splits;
        if (q_per_kv == 4u) {
            shelf_attention_paged_bf16_split_q4_full
                <<<grid, kSplitThreads, 0, stream>>>(args);
            return hipGetLastError();
        }
        if (q_per_kv == 6u) {
            shelf_attention_paged_bf16_split_other
                <<<grid, kSplitThreads, 0, stream>>>(args);
            return hipGetLastError();
        }
        if (q_per_kv == 8u) {
            shelf_attention_paged_bf16_split_q8_full
                <<<grid, kSplitThreads, 0, stream>>>(args);
            return hipGetLastError();
        }
    } else {
        if (q_per_kv == 4u) {
            attention_paged_split_bf16_impl<4u, false><<<grid, kSplitThreads, 0, stream>>>(
                a, reinterpret_cast<const bf16*>(k_pool),
                reinterpret_cast<const bf16*>(v_pool), partials, splits);
            return hipGetLastError();
        }
        if (q_per_kv == 6u) {
            attention_paged_split_bf16_impl<6u, false><<<grid, kSplitThreads, 0, stream>>>(
                a, reinterpret_cast<const bf16*>(k_pool),
                reinterpret_cast<const bf16*>(v_pool), partials, splits);
            return hipGetLastError();
        }
        if (q_per_kv == 8u) {
            attention_paged_split_bf16_impl<8u, false><<<grid, kSplitThreads, 0, stream>>>(
                a, reinterpret_cast<const bf16*>(k_pool),
                reinterpret_cast<const bf16*>(v_pool), partials, splits);
            return hipGetLastError();
        }
    }
    return hipErrorInvalidValue;
}

hipError_t launch_attention_paged_bf16_split_reduce(
    const PagedAttentionCommonArgs& common,
    const float* partials,
    uint32_t splits,
    hipStream_t stream) {
    using namespace v_decode_bf16_split;
    if (common.rows == 0u || common.head_dim == 0u || common.head_dim > kHeadLimit)
        return hipErrorInvalidValue;
    if (common.q_heads == 0u || common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u)
        return hipErrorInvalidValue;
    const uint32_t q_per_kv = common.q_heads / common.kv_heads;
    if (!paged_attention_bf16_split_supports(q_per_kv, common.head_dim))
        return hipErrorInvalidValue;
    const bool d128_q16 = common.head_dim == 128u && q_per_kv == 16u;
    if (partials == nullptr || (splits != 2u && splits != 4u && splits != 8u && splits != 16u &&
        !(d128_q16 && (splits == 32u || splits == 64u || splits == 128u))))
        return hipErrorInvalidValue;
    if (common.output == nullptr || common.row_sequence_slots == nullptr ||
        common.row_positions == nullptr)
        return hipErrorInvalidValue;
    const PagedAttentionCommonArgs a = common;
    if (d128_q16) {
        const uint64_t grid_x = static_cast<uint64_t>(common.rows) * common.q_heads;
        if (grid_x == 0u) return hipErrorInvalidValue;
        v_decode_d128_q16::attention_paged_split_reduce_d128_q16_kernel
            <<<dim3(static_cast<uint32_t>(grid_x)), kSplitThreads, 0, stream>>>(
                a, partials, splits, common.output);
        return hipGetLastError();
    }
    const bool full_head = common.head_dim == kHeadLimit;
    {
        using namespace v_decode_bf16_split_qh;
        const uint32_t qh_per_wg = attention_split_reduce_qh_per_wg();
        if (qh_per_wg < q_per_kv && q_per_kv % qh_per_wg == 0u) {
            if (q_per_kv == 4u && full_head && (qh_per_wg == 1u || qh_per_wg == 2u)) {
                PagedAttentionSplitReduceArgs stable{};
                stable.common = a;
                stable.partials = partials;
                stable.splits = splits;
                const uint64_t qh_grid = static_cast<uint64_t>(a.rows) *
                                         a.kv_heads *
                                         (q_per_kv / qh_per_wg);
                const dim3 qhg(static_cast<uint32_t>(qh_grid));
                if (qh_per_wg == 1u) {
                    shelf_attention_paged_bf16_reduce_q4_full_qh1
                        <<<qhg, kPagedAttentionSplitBlock, 0, stream>>>(stable);
                } else {
                    shelf_attention_paged_bf16_reduce_q4_full_qh2
                        <<<qhg, kPagedAttentionSplitBlock, 0, stream>>>(stable);
                }
                return hipGetLastError();
            }
            switch (q_per_kv) {
                case 4u:
                    return full_head
                        ? launch_split_reduce_qh<4u, true>(a, partials, splits, common.output,
                                                           qh_per_wg, stream)
                        : launch_split_reduce_qh<4u, false>(a, partials, splits, common.output,
                                                            qh_per_wg, stream);
                case 6u:
                    return full_head
                        ? launch_split_reduce_qh<6u, true>(a, partials, splits, common.output,
                                                           qh_per_wg, stream)
                        : launch_split_reduce_qh<6u, false>(a, partials, splits, common.output,
                                                            qh_per_wg, stream);
                case 8u:
                    return full_head
                        ? launch_split_reduce_qh<8u, true>(a, partials, splits, common.output,
                                                           qh_per_wg, stream)
                        : launch_split_reduce_qh<8u, false>(a, partials, splits, common.output,
                                                            qh_per_wg, stream);
                default:
                    return hipErrorInvalidValue;
            }
        }
    }
    const uint64_t grid_x = static_cast<uint64_t>(common.rows) * common.kv_heads;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const dim3 grid(static_cast<uint32_t>(grid_x));
    if (full_head) {
        PagedAttentionSplitReduceArgs stable{};
        stable.common = a;
        stable.partials = partials;
        stable.splits = splits;
        if (q_per_kv == 4u) {
            shelf_attention_paged_bf16_reduce_q4_full_base
                <<<grid, kSplitThreads, 0, stream>>>(stable);
            return hipGetLastError();
        }
        if (q_per_kv == 6u) {
            shelf_attention_paged_bf16_reduce_other
                <<<grid, kSplitThreads, 0, stream>>>(stable);
            return hipGetLastError();
        }
        if (q_per_kv == 8u) {
            shelf_attention_paged_bf16_reduce_q8_full
                <<<grid, kSplitThreads, 0, stream>>>(stable);
            return hipGetLastError();
        }
    } else {
        if (q_per_kv == 4u) {
            attention_paged_split_reduce_bf16_impl<4u, false><<<grid, kSplitThreads, 0, stream>>>(
                a, partials, splits, common.output);
            return hipGetLastError();
        }
        if (q_per_kv == 6u) {
            attention_paged_split_reduce_bf16_impl<6u, false><<<grid, kSplitThreads, 0, stream>>>(
                a, partials, splits, common.output);
            return hipGetLastError();
        }
        if (q_per_kv == 8u) {
            attention_paged_split_reduce_bf16_impl<8u, false><<<grid, kSplitThreads, 0, stream>>>(
                a, partials, splits, common.output);
            return hipGetLastError();
        }
    }
    return hipErrorInvalidValue;
}

namespace { namespace v_decode_fp8 {

using bf16 = __hip_bfloat16;
using fp8 = ::shelf::kernel::fp8e4m3_storage_t;
using ::shelf::quantization::codec::device::e4m3_decode_f32;
using float2_t = float __attribute__((ext_vector_type(2)));

constexpr uint32_t kWaves = 8u;
constexpr uint32_t kThreads = kWaves * 32u;
constexpr uint32_t kHeadLimit = 256u;
constexpr uint32_t kElemsPerLane = kHeadLimit / 32u;
constexpr uint32_t kPageBitmapWords = 1024u;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float fp8_fast_exp2(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float warp_sum_all(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ float warp_max_all(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

__device__ __forceinline__ float fp8_decode_one(fp8 code) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_cvt_f32_fp8(static_cast<int>(code), 0);
#else
    return e4m3_decode_f32(code);
#endif
}

__device__ __forceinline__ float4 fp8_decode_x4(uint32_t w) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const float2_t lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), false);
    const float2_t hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), true);
    return make_float4(lo[0], lo[1], hi[0], hi[1]);
#else
    return make_float4(
        e4m3_decode_f32(static_cast<uint8_t>(w & 0xFFu)),
        e4m3_decode_f32(static_cast<uint8_t>((w >> 8u) & 0xFFu)),
        e4m3_decode_f32(static_cast<uint8_t>((w >> 16u) & 0xFFu)),
        e4m3_decode_f32(static_cast<uint8_t>(w >> 24u)));
#endif
}

template <bool kFullHead>
__global__ __launch_bounds__(kThreads)
void attention_paged_fp8_impl(
    const PagedAttentionCommonArgs a,
    const fp8* k_pool,
    const fp8* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    void* out_base) {
    const uint32_t head_dim = a.head_dim;
    const uint32_t q_heads = a.q_heads;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t page_tokens = a.page_tokens;
    const uint32_t q_per_kv = q_heads / kv_heads;
    const float scale = a.scale;

    const uint32_t task = blockIdx.x;
    const uint32_t row = task / q_heads;
    const uint32_t q_head = task % q_heads;
    const uint32_t kv_head = q_head / q_per_kv;

    if (row >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    __shared__ float merge_max_shared[kWaves];
    __shared__ float merge_sum_shared[kWaves];
    __shared__ float acc_shared[kWaves * kHeadLimit];
    __shared__ uint32_t row_valid_shared;
    __shared__ uint32_t visible_shared;
    __shared__ uint32_t invalid_shared;
    __shared__ const uint32_t* block_table_shared;
    __shared__ uint32_t anc_base_shared;
    __shared__ uint32_t anc_count_shared;
    __shared__ uint32_t page_bits[1024];

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        uint32_t valid = 1u;
        uint32_t visible = 0u;
        anc_base_shared = 0u;
        anc_count_shared = 0u;
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else if (a.tree_anc_offsets != nullptr) {
            anc_base_shared = a.tree_anc_offsets[row];
            uint32_t anc_count = a.tree_anc_offsets[row + 1u] - anc_base_shared;
            const uint32_t committed_end = a.tree_committed_end_rows != nullptr
                                               ? a.tree_committed_end_rows[row]
                                               : a.tree_committed_end;
            bool contiguous = true;
            for (uint32_t i = 0u; i < anc_count; ++i) {
                if (a.tree_anc_positions[anc_base_shared + i] != committed_end + i) {
                    contiguous = false;
                    break;
                }
            }
            const uint64_t v64 = contiguous
                                     ? static_cast<uint64_t>(committed_end) + anc_count
                                     : static_cast<uint64_t>(committed_end);
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * page_tokens;
            if (v64 > cap) valid = 0u;
            else {
                visible = static_cast<uint32_t>(v64);
                anc_count_shared = contiguous ? 0u : anc_count;
            }
        } else {
            const uint64_t v64 = static_cast<uint64_t>(a.row_positions[row]) + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * page_tokens;
            if (v64 > cap) valid = 0u;
            else visible = static_cast<uint32_t>(v64);
        }
        row_valid_shared = valid;
        visible_shared = visible;
        invalid_shared = 0u;
        block_table_shared = a.block_tables
            + static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const uint32_t visible = visible_shared;
    const uint32_t anc_base = anc_base_shared;
    const uint32_t anc_count = anc_count_shared;
    const uint32_t* block_table = block_table_shared;
    const uint32_t q_pos = a.row_positions[row];
    const uint32_t min_pos =
        (a.sliding_window != 0u && q_pos + 1u > a.sliding_window)
            ? (q_pos + 1u - a.sliding_window)
            : 0u;
    const uint32_t min_page = min_pos / page_tokens;

    const bf16* q_row = reinterpret_cast<const bf16*>(a.q)
        + static_cast<size_t>(row) * a.q_row_stride
        + static_cast<size_t>(q_head) * head_dim;

    float q_reg[kElemsPerLane];
    #pragma unroll
    for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
        const uint32_t d = lane + 32u * j;
        q_reg[j] = (kFullHead || d < head_dim) ? __bfloat162float(q_row[d]) : 0.0f;
    }

    const uint64_t head_off = static_cast<uint64_t>(kv_head) * head_dim;
    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;
    const size_t scale_layer_base =
        static_cast<size_t>(a.layer) * a.num_pages * a.page_tokens * a.kv_heads;
    const uint32_t page_count = (visible + page_tokens - 1u) / page_tokens;
    const uint32_t page_words = (page_count + 31u) / 32u;
    const bool sparse_pages =
        a.block_mask != nullptr && page_words <= kPageBitmapWords;

    if (sparse_pages) {
        for (uint32_t wi = tid; wi < page_words; wi += kThreads) page_bits[wi] = 0u;
        detail::lds_barrier();
        const uint32_t shift = a.mask_block_shift;
        const uint32_t visible_blocks = (visible + (1u << shift) - 1u) >> shift;
        const uint32_t mask_words = (visible_blocks + 31u) >> 5u;
        const uint8_t* row_mask = a.block_mask + static_cast<size_t>(row) * a.mask_stride;
        for (uint32_t wi = tid; wi < mask_words; wi += kThreads) {
            uint32_t bits = reinterpret_cast<const uint32_t*>(row_mask)[wi];
            while (bits != 0u) {
                const uint32_t block =
                    wi * 32u + static_cast<uint32_t>(__ffs(bits) - 1);
                const uint32_t page = (block << shift) / page_tokens;
                if (page < page_count)
                    atomicOr(&page_bits[page >> 5u], 1u << (page & 31u));
                bits &= bits - 1u;
            }
        }
        detail::lds_barrier();
    }

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    float acc[kElemsPerLane] = {};
    uint32_t bad = 0u;

    uint32_t scan_word = sparse_pages ? wave : min_page;
    uint32_t scan_bits = (sparse_pages && scan_word < page_words)
                             ? page_bits[scan_word]
                             : 0u;
    for (;;) {
        uint32_t page_index;
        if (!sparse_pages) {
            if (scan_word >= page_count) break;
            page_index = scan_word++;
        } else {
            while (scan_bits == 0u) {
                scan_word += kWaves;
                if (scan_word >= page_words) break;
                scan_bits = page_bits[scan_word];
            }
            if (scan_word >= page_words) break;
            page_index = scan_word * 32u + static_cast<uint32_t>(__ffs(scan_bits) - 1);
            scan_bits &= scan_bits - 1u;
            if (page_index >= page_count) break;
        }
        const uint32_t page = block_table[page_index];
        if (page >= a.num_pages) {
            bad = 1u;
            break;
        }
        const uint64_t page_base =
            layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        const size_t page_scale_base =
            scale_layer_base + static_cast<size_t>(page) * page_tokens * a.kv_heads;
        const uint32_t page_start = page_index * page_tokens;
        const uint32_t tokens_here =
            (visible - page_start < page_tokens) ? (visible - page_start) : page_tokens;
        const uint32_t off_begin = sparse_pages ? 0u : wave;
        const uint32_t off_step = sparse_pages ? 1u : kWaves;
        for (uint32_t off = off_begin; off < tokens_here; off += off_step) {
            if (page_start + off < min_pos ||
                !paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift, row,
                                     page_start + off))
                continue;
            const uint64_t elem =
                page_base + static_cast<uint64_t>(off) * a.elems_per_token;
            const size_t si = page_scale_base + static_cast<size_t>(off) * a.kv_heads + kv_head;
            const float k_scale = k_scale_pool[si];
            const float v_scale = v_scale_pool[si];
            const fp8* k_head = k_pool + elem + head_off;
            const fp8* v_head = v_pool + elem + head_off;
            fp8 k_reg[kElemsPerLane];
            fp8 v_reg[kElemsPerLane];
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                const uint32_t d = lane + 32u * j;
                if (kFullHead || d < head_dim) {
                    k_reg[j] = k_head[d];
                    v_reg[j] = v_head[d];
                } else {
                    k_reg[j] = static_cast<fp8>(0u);
                    v_reg[j] = static_cast<fp8>(0u);
                }
            }
            float partial = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                partial += q_reg[j] * fp8_decode_one(k_reg[j]);
            const float score = warp_sum_all(partial) * k_scale * scale;
            const float next_max = fmaxf(run_max, score);
            const float alpha = __expf(run_max - next_max);
            const float weight = __expf(score - next_max);
            const float v_weight = weight * v_scale;
            run_sum = run_sum * alpha + weight;
            run_max = next_max;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                acc[j] = acc[j] * alpha + v_weight * fp8_decode_one(v_reg[j]);
        }
    }

    if (a.tree_anc_offsets != nullptr) {
        for (uint32_t ai = wave; ai < anc_count; ai += kWaves) {
            const uint32_t pos = a.tree_anc_positions[anc_base + ai];
            if (pos < min_pos ||
                !paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks,
                                     a.mask_block_shift, row, pos))
                continue;
            const uint32_t anc_page_index = pos / page_tokens;
            const uint32_t anc_off = pos % page_tokens;
            const uint32_t page = block_table[anc_page_index];
            if (page >= a.num_pages) {
                bad = 1u;
                break;
            }
            const uint64_t elem =
                layer_base + static_cast<uint64_t>(page) * a.elems_per_page +
                static_cast<uint64_t>(anc_off) * a.elems_per_token;
            const size_t si =
                scale_layer_base +
                (static_cast<size_t>(page) * page_tokens + anc_off) * a.kv_heads + kv_head;
            const float k_scale = k_scale_pool[si];
            const float v_scale = v_scale_pool[si];
            const fp8* k_head = k_pool + elem + head_off;
            const fp8* v_head = v_pool + elem + head_off;
            fp8 k_reg[kElemsPerLane];
            fp8 v_reg[kElemsPerLane];
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                const uint32_t d = lane + 32u * j;
                if (kFullHead || d < head_dim) {
                    k_reg[j] = k_head[d];
                    v_reg[j] = v_head[d];
                } else {
                    k_reg[j] = static_cast<fp8>(0u);
                    v_reg[j] = static_cast<fp8>(0u);
                }
            }
            float partial = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                partial += q_reg[j] * fp8_decode_one(k_reg[j]);
            const float score = warp_sum_all(partial) * k_scale * scale;
            const float next_max = fmaxf(run_max, score);
            const float alpha = __expf(run_max - next_max);
            const float weight = __expf(score - next_max);
            const float v_weight = weight * v_scale;
            run_sum = run_sum * alpha + weight;
            run_max = next_max;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                acc[j] = acc[j] * alpha + v_weight * fp8_decode_one(v_reg[j]);
        }
    }

    if (lane == 0u) {
        merge_max_shared[wave] = run_max;
        merge_sum_shared[wave] = run_sum;
        if (bad != 0u) invalid_shared = 1u;
    }
    #pragma unroll
    for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
        const uint32_t d = lane + 32u * j;
        if (d < head_dim) acc_shared[wave * kHeadLimit + d] = acc[j];
    }
    detail::lds_barrier();
    if (invalid_shared != 0u) return;

    const float global_max =
        warp_max_all((lane < kWaves) ? merge_max_shared[lane] : -FLT_MAX);

    float weight_shared[kWaves];
    float sum_total = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kWaves; ++w) {
        weight_shared[w] = __expf(merge_max_shared[w] - global_max);
        sum_total += merge_sum_shared[w] * weight_shared[w];
    }

    if (tid < head_dim && sum_total > 0.0f) {
        float total = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < kWaves; ++w)
            total += acc_shared[w * kHeadLimit + tid] * weight_shared[w];
        const float result = total / sum_total;
        if (a.output_dtype == PagedAttentionOutputDType::F32) {
            reinterpret_cast<float*>(out_base)
                [static_cast<size_t>(row) * a.output_row_stride + static_cast<size_t>(q_head) * head_dim + tid] = result;
        } else {
            reinterpret_cast<bf16*>(out_base)
                [static_cast<size_t>(row) * a.output_row_stride + static_cast<size_t>(q_head) * head_dim + tid] = __float2bfloat16(result);
        }
    }
}

__global__ __launch_bounds__(256) void attention_paged_fp8_d128_kernel(
    PagedAttentionCommonArgs a,
    const fp8* __restrict__ k_pool,
    const fp8* __restrict__ v_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    void* __restrict__ out_base) {
    const uint32_t q_heads = a.q_heads;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t page_tokens = a.page_tokens;
    const uint32_t q_per_kv = q_heads / kv_heads;
    const uint32_t task = blockIdx.x;
    const uint32_t row = task / q_heads;
    const uint32_t q_head = task % q_heads;
    const uint32_t kv_head = q_head / q_per_kv;
    if (row >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ float merge_max_shared[kWaves];
    __shared__ float merge_sum_shared[kWaves];
    __shared__ alignas(16) float acc_shared[kWaves][128];
    __shared__ uint32_t row_valid_shared;
    __shared__ uint32_t visible_shared;
    __shared__ uint32_t invalid_shared;
    __shared__ const uint32_t* block_table_shared;

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        uint32_t valid = 1u;
        uint32_t visible = 0u;
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else {
            const uint64_t v64 = static_cast<uint64_t>(a.row_positions[row]) + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * page_tokens;
            if (v64 > cap) valid = 0u;
            else visible = static_cast<uint32_t>(v64);
        }
        row_valid_shared = valid;
        visible_shared = visible;
        invalid_shared = 0u;
        block_table_shared = a.block_tables
            + static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const uint32_t visible = visible_shared;
    const uint32_t* block_table = block_table_shared;
    const bf16* q_ptr = reinterpret_cast<const bf16*>(a.q)
        + static_cast<size_t>(row) * a.q_row_stride
        + static_cast<size_t>(q_head) * 128u + lane * 4u;
    float q0, q1, q2, q3;
    if ((reinterpret_cast<uintptr_t>(q_ptr) & 7u) == 0u) {
        const uint2 qr = *reinterpret_cast<const uint2*>(q_ptr);
        q0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.x & 0xFFFFu)));
        q1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.x >> 16u)));
        q2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.y & 0xFFFFu)));
        q3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.y >> 16u)));
    } else {
        q0 = __bfloat162float(q_ptr[0]);
        q1 = __bfloat162float(q_ptr[1]);
        q2 = __bfloat162float(q_ptr[2]);
        q3 = __bfloat162float(q_ptr[3]);
    }

    const uint64_t head_off = static_cast<uint64_t>(kv_head) * 128u + lane * 4u;
    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer + head_off;
    const size_t scale_layer_base =
        static_cast<size_t>(a.layer) * a.num_pages * page_tokens * kv_heads;
    const uint32_t page_count = (visible + page_tokens - 1u) / page_tokens;
    const float scale_log2e = a.scale * kLog2E;
    q0 *= scale_log2e;
    q1 *= scale_log2e;
    q2 *= scale_log2e;
    q3 *= scale_log2e;

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t bad = 0u;

    for (uint32_t page_index = 0u; page_index < page_count; ++page_index) {
        const uint32_t page = block_table[page_index];
        if (page >= a.num_pages) {
            bad = 1u;
            break;
        }
        const uint64_t page_base =
            layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        const size_t page_scale_base =
            scale_layer_base + static_cast<size_t>(page) * page_tokens * kv_heads;
        const uint32_t page_start = page_index * page_tokens;
        const uint32_t tokens_here =
            (visible - page_start < page_tokens) ? (visible - page_start) : page_tokens;
        for (uint32_t off = wave; off < tokens_here; off += kWaves) {
            const uint64_t elem = page_base + static_cast<uint64_t>(off) * a.elems_per_token;
            const size_t si = page_scale_base + static_cast<size_t>(off) * kv_heads + kv_head;
            const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_pool + elem);
            const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_pool + elem);
            const float k_scale = k_scale_pool[si];
            const float v_scale = v_scale_pool[si];
            const float4 kv = fp8_decode_x4(k4);
            const float4 vv = fp8_decode_x4(v4);
            const float dot = q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w;
            const float score = warp_sum_all(dot) * k_scale;
            const float next_max = fmaxf(run_max, score);
            const float alpha = fp8_fast_exp2(run_max - next_max);
            const float weight = fp8_fast_exp2(score - next_max);
            const float vw = weight * v_scale;
            run_sum = fmaf(run_sum, alpha, weight);
            run_max = next_max;
            acc0 = fmaf(vw, vv.x, acc0 * alpha);
            acc1 = fmaf(vw, vv.y, acc1 * alpha);
            acc2 = fmaf(vw, vv.z, acc2 * alpha);
            acc3 = fmaf(vw, vv.w, acc3 * alpha);
        }
    }

    if (lane == 0u) {
        merge_max_shared[wave] = run_max;
        merge_sum_shared[wave] = run_sum;
        if (bad != 0u) invalid_shared = 1u;
    }
    *reinterpret_cast<float4*>(&acc_shared[wave][lane * 4u]) = make_float4(acc0, acc1, acc2, acc3);
    detail::lds_barrier();
    if (invalid_shared != 0u) return;

    if (wave == 0u) {
        const float global_max =
            warp_max_all((lane < kWaves) ? merge_max_shared[lane] : -FLT_MAX);
        float sum_total = 0.0f;
        float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t w = 0u; w < kWaves; ++w) {
            const float wt = fp8_fast_exp2(merge_max_shared[w] - global_max);
            sum_total += merge_sum_shared[w] * wt;
            const float4 aw = *reinterpret_cast<const float4*>(&acc_shared[w][lane * 4u]);
            total.x = fmaf(aw.x, wt, total.x);
            total.y = fmaf(aw.y, wt, total.y);
            total.z = fmaf(aw.z, wt, total.z);
            total.w = fmaf(aw.w, wt, total.w);
        }
        if (sum_total > 0.0f) {
            const float inv = 1.0f / sum_total;
            const float r0 = total.x * inv, r1 = total.y * inv;
            const float r2 = total.z * inv, r3 = total.w * inv;
            const size_t out_off = static_cast<size_t>(row) * a.output_row_stride
                                 + static_cast<size_t>(q_head) * 128u + lane * 4u;
            if (a.output_dtype == PagedAttentionOutputDType::F32) {
                float* dst = reinterpret_cast<float*>(out_base) + out_off;
                if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                    *reinterpret_cast<float4*>(dst) = make_float4(r0, r1, r2, r3);
                } else {
                    dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
                }
            } else {
                bf16* dst = reinterpret_cast<bf16*>(out_base) + out_off;
                const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16(r0));
                const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16(r1));
                const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16(r2));
                const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16(r3));
                if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(
                        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
                        static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
                } else {
                    dst[0] = __ushort_as_bfloat16(b0);
                    dst[1] = __ushort_as_bfloat16(b1);
                    dst[2] = __ushort_as_bfloat16(b2);
                    dst[3] = __ushort_as_bfloat16(b3);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128) void attention_paged_fp8_gqa4_d128_kernel(
    PagedAttentionCommonArgs a,
    const fp8* __restrict__ k_pool,
    const fp8* __restrict__ v_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    void* __restrict__ out_base) {
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t row = blockIdx.x / kv_heads;
    const uint32_t kv_head = blockIdx.x % kv_heads;
    if (row >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t q_head = kv_head * 4u + wave;

    __shared__ uint32_t row_valid_shared;
    __shared__ uint32_t visible_shared;
    __shared__ const uint32_t* block_table_shared;
    __shared__ __align__(16) uint8_t s_k[2][16][128];
    __shared__ __align__(16) uint8_t s_v[2][16][128];
    __shared__ float s_ks[2][16];
    __shared__ float s_vs[2][16];

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        uint32_t valid = 1u;
        uint32_t visible = 0u;
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else {
            const uint64_t v64 = static_cast<uint64_t>(a.row_positions[row]) + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * 16u;
            if (v64 > cap) valid = 0u;
            else visible = static_cast<uint32_t>(v64);
        }
        row_valid_shared = valid;
        visible_shared = visible;
        block_table_shared = a.block_tables
            + static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const uint32_t visible = visible_shared;
    const uint32_t* block_table = block_table_shared;
    const bf16* q_ptr = reinterpret_cast<const bf16*>(a.q)
        + static_cast<size_t>(row) * a.q_row_stride
        + static_cast<size_t>(q_head) * 128u + lane * 4u;
    float q0, q1, q2, q3;
    if ((reinterpret_cast<uintptr_t>(q_ptr) & 7u) == 0u) {
        const uint2 qr = *reinterpret_cast<const uint2*>(q_ptr);
        q0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.x & 0xFFFFu)));
        q1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.x >> 16u)));
        q2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.y & 0xFFFFu)));
        q3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(qr.y >> 16u)));
    } else {
        q0 = __bfloat162float(q_ptr[0]);
        q1 = __bfloat162float(q_ptr[1]);
        q2 = __bfloat162float(q_ptr[2]);
        q3 = __bfloat162float(q_ptr[3]);
    }

    const uint64_t head_off = static_cast<uint64_t>(kv_head) * 128u;
    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer + head_off;
    const size_t scale_layer_base = static_cast<size_t>(a.layer) * a.num_pages * 16u * kv_heads;
    const uint32_t page_count = (visible + 15u) >> 4u;
    const uint32_t tok_ld = tid >> 3u;
    const uint32_t vec_d = (tid & 7u) * 16u;
    const float scale_log2e = a.scale * kLog2E;

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    bool bad = false;

    if (page_count > 0u) {
        const uint32_t page0 = block_table[0];
        if (page0 >= a.num_pages) {
            bad = true;
        } else {
            const uint32_t tokens0 = (visible < 16u) ? visible : 16u;
            const uint64_t page_base0 = layer_base + static_cast<uint64_t>(page0) * a.elems_per_page;
            if (tok_ld < tokens0) {
                const uint64_t elem = page_base0 + static_cast<uint64_t>(tok_ld) * a.elems_per_token + vec_d;
                *reinterpret_cast<uint4*>(&s_k[0][tok_ld][vec_d]) = *reinterpret_cast<const uint4*>(k_pool + elem);
                *reinterpret_cast<uint4*>(&s_v[0][tok_ld][vec_d]) = *reinterpret_cast<const uint4*>(v_pool + elem);
            }
            if (tid < tokens0) {
                const size_t si = scale_layer_base + (static_cast<size_t>(page0) * 16u + tid) * kv_heads + kv_head;
                s_ks[0][tid] = k_scale_pool[si] * scale_log2e;
                s_vs[0][tid] = v_scale_pool[si];
            }
            detail::lds_barrier();

            for (uint32_t page_index = 0u; page_index < page_count; ++page_index) {
                const uint32_t cur = page_index & 1u;
                const uint32_t nxt = cur ^ 1u;
                const uint32_t page_start = page_index * 16u;
                const uint32_t tokens_here = (visible - page_start < 16u) ? (visible - page_start) : 16u;

                const bool has_next = (page_index + 1u) < page_count;
                bool next_bad = false;
                uint4 next_k = make_uint4(0u, 0u, 0u, 0u);
                uint4 next_v = make_uint4(0u, 0u, 0u, 0u);
                float next_ks = 0.0f;
                float next_vs = 0.0f;
                uint32_t next_tokens = 0u;
                if (has_next) {
                    const uint32_t next_page = block_table[page_index + 1u];
                    if (next_page >= a.num_pages) {
                        next_bad = true;
                    } else {
                        const uint32_t next_start = (page_index + 1u) * 16u;
                        next_tokens = (visible - next_start < 16u) ? (visible - next_start) : 16u;
                        const uint64_t next_base = layer_base + static_cast<uint64_t>(next_page) * a.elems_per_page;
                        if (tok_ld < next_tokens) {
                            const uint64_t elem = next_base + static_cast<uint64_t>(tok_ld) * a.elems_per_token + vec_d;
                            next_k = *reinterpret_cast<const uint4*>(k_pool + elem);
                            next_v = *reinterpret_cast<const uint4*>(v_pool + elem);
                        }
                        if (tid < next_tokens) {
                            const size_t si = scale_layer_base + (static_cast<size_t>(next_page) * 16u + tid) * kv_heads + kv_head;
                            next_ks = k_scale_pool[si] * scale_log2e;
                            next_vs = v_scale_pool[si];
                        }
                    }
                }

                uint32_t tok = 0u;
                for (; tok + 1u < tokens_here; tok += 2u) {
                    const uint32_t k4a = *reinterpret_cast<const uint32_t*>(&s_k[cur][tok][lane * 4u]);
                    const uint32_t k4b = *reinterpret_cast<const uint32_t*>(&s_k[cur][tok + 1u][lane * 4u]);
                    const uint32_t v4a = *reinterpret_cast<const uint32_t*>(&s_v[cur][tok][lane * 4u]);
                    const uint32_t v4b = *reinterpret_cast<const uint32_t*>(&s_v[cur][tok + 1u][lane * 4u]);
                    const float4 ka = fp8_decode_x4(k4a);
                    const float4 kb = fp8_decode_x4(k4b);
                    const float dota = q0 * ka.x + q1 * ka.y + q2 * ka.z + q3 * ka.w;
                    const float dotb = q0 * kb.x + q1 * kb.y + q2 * kb.z + q3 * kb.w;
                    const float scorea = warp_sum_all(dota) * s_ks[cur][tok];
                    const float scoreb = warp_sum_all(dotb) * s_ks[cur][tok + 1u];
                    const float next_max = fmaxf(run_max, fmaxf(scorea, scoreb));
                    const float alpha = fp8_fast_exp2(run_max - next_max);
                    const float wa = fp8_fast_exp2(scorea - next_max);
                    const float wb = fp8_fast_exp2(scoreb - next_max);
                    const float vwa = wa * s_vs[cur][tok];
                    const float vwb = wb * s_vs[cur][tok + 1u];
                    run_sum = fmaf(run_sum, alpha, wa + wb);
                    run_max = next_max;
                    const float4 va = fp8_decode_x4(v4a);
                    const float4 vb = fp8_decode_x4(v4b);
                    acc0 = fmaf(vwb, vb.x, fmaf(vwa, va.x, acc0 * alpha));
                    acc1 = fmaf(vwb, vb.y, fmaf(vwa, va.y, acc1 * alpha));
                    acc2 = fmaf(vwb, vb.z, fmaf(vwa, va.z, acc2 * alpha));
                    acc3 = fmaf(vwb, vb.w, fmaf(vwa, va.w, acc3 * alpha));
                }
                if (tok < tokens_here) {
                    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(&s_k[cur][tok][lane * 4u]);
                    const uint32_t v4 = *reinterpret_cast<const uint32_t*>(&s_v[cur][tok][lane * 4u]);
                    const float4 kv = fp8_decode_x4(k4);
                    const float dot = q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w;
                    const float score = warp_sum_all(dot) * s_ks[cur][tok];
                    const float next_max = fmaxf(run_max, score);
                    const float alpha = fp8_fast_exp2(run_max - next_max);
                    const float weight = fp8_fast_exp2(score - next_max);
                    const float vw = weight * s_vs[cur][tok];
                    run_sum = fmaf(run_sum, alpha, weight);
                    run_max = next_max;
                    const float4 vv = fp8_decode_x4(v4);
                    acc0 = fmaf(vw, vv.x, acc0 * alpha);
                    acc1 = fmaf(vw, vv.y, acc1 * alpha);
                    acc2 = fmaf(vw, vv.z, acc2 * alpha);
                    acc3 = fmaf(vw, vv.w, acc3 * alpha);
                }

                if (has_next) {
                    if (next_bad) {
                        bad = true;
                        break;
                    }
                    if (tok_ld < next_tokens) {
                        *reinterpret_cast<uint4*>(&s_k[nxt][tok_ld][vec_d]) = next_k;
                        *reinterpret_cast<uint4*>(&s_v[nxt][tok_ld][vec_d]) = next_v;
                    }
                    if (tid < next_tokens) {
                        s_ks[nxt][tid] = next_ks;
                        s_vs[nxt][tid] = next_vs;
                    }
                    detail::lds_barrier();
                }
            }
        }
    }

    if (!bad && run_sum > 0.0f) {
        const float inv = 1.0f / run_sum;
        const float r0 = acc0 * inv, r1 = acc1 * inv, r2 = acc2 * inv, r3 = acc3 * inv;
        const size_t out_off = static_cast<size_t>(row) * a.output_row_stride
                             + static_cast<size_t>(q_head) * 128u + lane * 4u;
        if (a.output_dtype == PagedAttentionOutputDType::F32) {
            float* dst = reinterpret_cast<float*>(out_base) + out_off;
            if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                *reinterpret_cast<float4*>(dst) = make_float4(r0, r1, r2, r3);
            } else {
                dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
            }
        } else {
            bf16* dst = reinterpret_cast<bf16*>(out_base) + out_off;
            const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16(r0));
            const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16(r1));
            const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16(r2));
            const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16(r3));
            if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
                *reinterpret_cast<uint2*>(dst) = make_uint2(
                    static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
                    static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
            } else {
                dst[0] = __ushort_as_bfloat16(b0);
                dst[1] = __ushort_as_bfloat16(b1);
                dst[2] = __ushort_as_bfloat16(b2);
                dst[3] = __ushort_as_bfloat16(b3);
            }
        }
    }
}

} }  // namespace v_decode_fp8

hipError_t launch_attention_paged_fp8_e4m3(
    const PagedAttentionCommonArgs& common,
    const ::shelf::kernel::fp8e4m3_storage_t* k_pool,
    const ::shelf::kernel::fp8e4m3_storage_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    hipStream_t stream) {
    using namespace v_decode_fp8;
    if (common.rows == 0u || common.head_dim == 0u || common.head_dim > kHeadLimit)
        return hipErrorInvalidValue;
    if (common.q_heads == 0u || common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u)
        return hipErrorInvalidValue;
    if (common.page_tokens == 0u || common.block_table_stride == 0u || common.num_pages == 0u)
        return hipErrorInvalidValue;
    if (common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        k_scale_pool == nullptr || v_scale_pool == nullptr)
        return hipErrorInvalidValue;
    const uint64_t grid_x = static_cast<uint64_t>(common.rows) * common.q_heads;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const PagedAttentionCommonArgs a = common;
    if (common.head_dim == 128u && common.q_heads == common.kv_heads * 4u &&
        common.page_tokens == 16u && common.tree_anc_offsets == nullptr &&
        common.block_mask == nullptr && common.sliding_window == 0u &&
        common.rows >= 4u &&
        uint64_t(common.rows) * common.kv_heads >= 128u &&
        (common.elems_per_page % 16u) == 0u && (common.elems_per_layer % 16u) == 0u &&
        (common.elems_per_token % 16u) == 0u &&
        (reinterpret_cast<uintptr_t>(k_pool) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(v_pool) & 15u) == 0u) {
        const dim3 gqa_grid(common.rows * common.kv_heads);
        attention_paged_fp8_gqa4_d128_kernel<<<gqa_grid, 128u, 0, stream>>>(
            a, reinterpret_cast<const fp8*>(k_pool), reinterpret_cast<const fp8*>(v_pool),
            k_scale_pool, v_scale_pool, common.output);
        return hipGetLastError();
    }
    const dim3 grid(static_cast<uint32_t>(grid_x));
    if (common.head_dim == 128u && common.tree_anc_offsets == nullptr &&
        common.block_mask == nullptr && common.sliding_window == 0u &&
        (common.elems_per_page % 4u) == 0u && (common.elems_per_layer % 4u) == 0u &&
        (common.elems_per_token % 4u) == 0u &&
        (reinterpret_cast<uintptr_t>(k_pool) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(v_pool) & 3u) == 0u) {
        attention_paged_fp8_d128_kernel<<<grid, kThreads, 0, stream>>>(
            a, reinterpret_cast<const fp8*>(k_pool), reinterpret_cast<const fp8*>(v_pool),
            k_scale_pool, v_scale_pool, common.output);
        return hipGetLastError();
    }
    if (common.head_dim == kHeadLimit) {
        attention_paged_fp8_impl<true><<<grid, kThreads, 0, stream>>>(
            a, reinterpret_cast<const fp8*>(k_pool), reinterpret_cast<const fp8*>(v_pool),
            k_scale_pool, v_scale_pool, common.output);
    } else {
        attention_paged_fp8_impl<false><<<grid, kThreads, 0, stream>>>(
            a, reinterpret_cast<const fp8*>(k_pool), reinterpret_cast<const fp8*>(v_pool),
            k_scale_pool, v_scale_pool, common.output);
    }
    return hipGetLastError();
}


namespace { namespace v_decode_fp8_split {

using namespace v_decode_fp8;

constexpr uint32_t kSplitWaves = 4u;
constexpr uint32_t kSplitThreads = kSplitWaves * 32u;
static_assert(kSplitThreads == kPagedAttentionSplitBlock);

template <uint32_t kQPerKV, bool kFullHead>
__device__ __forceinline__ void attention_paged_split_fp8_body(
    const PagedAttentionCommonArgs& a,
    const fp8* k_pool,
    const fp8* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    float* partials,
    uint32_t splits) {
    const uint32_t head_dim = a.head_dim;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t page_tokens = a.page_tokens;
    const float scale = a.scale;

    const uint32_t task = blockIdx.x;
    const uint32_t split = task % splits;
    const uint32_t rest = task / splits;
    const uint32_t kv_head = rest % kv_heads;
    const uint32_t row = rest / kv_heads;

    if (row >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;

    __shared__ float q_lds[kQPerKV * kHeadLimit];
    __shared__ float acc_lds[kSplitWaves * kQPerKV * kHeadLimit];
    __shared__ float m_lds[kSplitWaves * kQPerKV];
    __shared__ float s_lds[kSplitWaves * kQPerKV];
    __shared__ uint32_t row_valid_shared;
    __shared__ uint32_t visible_shared;
    __shared__ uint32_t page_begin_shared;
    __shared__ uint32_t page_end_shared;
    __shared__ const uint32_t* block_table_shared;

    if (tid == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        uint32_t valid = 1u;
        uint32_t visible = 0u;
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else {
            const uint64_t v64 = static_cast<uint64_t>(a.row_positions[row]) + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * page_tokens;
            if (v64 > cap) valid = 0u;
            else visible = static_cast<uint32_t>(v64);
        }
        const uint32_t page_count = (visible + page_tokens - 1u) / page_tokens;
        const uint32_t min_pos_s =
            (a.sliding_window != 0u && visible > a.sliding_window)
                ? (visible - a.sliding_window)
                : 0u;
        const uint32_t min_page_s = min_pos_s / page_tokens;
        const uint32_t active_pages =
            (page_count > min_page_s) ? (page_count - min_page_s) : 0u;
        const uint32_t per = (active_pages + splits - 1u) / splits;
        row_valid_shared = valid;
        visible_shared = visible;
        page_begin_shared = min_page_s + split * per;
        page_end_shared = (page_count < page_begin_shared + per) ? page_count : page_begin_shared + per;
        block_table_shared = a.block_tables
            + static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (row_valid_shared == 0u) return;

    const uint32_t visible = visible_shared;
    const uint32_t* block_table = block_table_shared;
    const uint32_t page_begin = page_begin_shared;
    const uint32_t page_end = page_end_shared;

    float* partial_base = partials
        + static_cast<size_t>((static_cast<size_t>(row) * kv_heads + kv_head) * splits + split)
          * (kQPerKV * (2u + kHeadLimit));

    const bf16* q_base = reinterpret_cast<const bf16*>(a.q)
        + static_cast<size_t>(row) * a.q_row_stride
        + static_cast<size_t>(kv_head * kQPerKV) * head_dim;

    for (uint32_t e = tid; e < kQPerKV * kHeadLimit; e += kSplitThreads) {
        const uint32_t qh = e / kHeadLimit;
        const uint32_t d = e % kHeadLimit;
        q_lds[e] = (kFullHead || d < head_dim)
            ? __bfloat162float(q_base[static_cast<size_t>(qh) * head_dim + d])
            : 0.0f;
    }
    detail::lds_barrier();

    const uint64_t head_off = static_cast<uint64_t>(kv_head) * head_dim;
    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;
    const size_t scale_layer_base =
        static_cast<size_t>(a.layer) * a.num_pages * a.page_tokens * a.kv_heads;

    float run_max[kQPerKV];
    float run_sum[kQPerKV];
    float acc[kQPerKV][kElemsPerLane];
    #pragma unroll
    for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
        run_max[qh] = -FLT_MAX;
        run_sum[qh] = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < kElemsPerLane; ++j)
            acc[qh][j] = 0.0f;
    }
    uint32_t bad = 0u;

    for (uint32_t page_index = page_begin; page_index < page_end; ++page_index) {
        const uint32_t page = block_table[page_index];
        if (page >= a.num_pages) {
            bad = 1u;
            break;
        }
        const uint64_t page_base =
            layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        const size_t page_scale_base =
            scale_layer_base + static_cast<size_t>(page) * page_tokens * kv_heads;
        const uint32_t page_start = page_index * page_tokens;
        const uint32_t tokens_here =
            (visible - page_start < page_tokens) ? (visible - page_start) : page_tokens;
        const uint32_t min_pos =
            (a.sliding_window != 0u && visible > a.sliding_window)
                ? (visible - a.sliding_window)
                : 0u;
        for (uint32_t off = wave; off < tokens_here; off += kSplitWaves) {
            if (page_start + off < min_pos ||
                !paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift, row,
                                     page_start + off))
                continue;
            const uint64_t elem =
                page_base + static_cast<uint64_t>(off) * a.elems_per_token;
            const size_t si =
                page_scale_base + static_cast<size_t>(off) * kv_heads + kv_head;
            const float k_scale = k_scale_pool[si];
            const float v_scale = v_scale_pool[si];
            const fp8* k_head = k_pool + elem + head_off;
            const fp8* v_head = v_pool + elem + head_off;
            float kf[kElemsPerLane];
            float vf[kElemsPerLane];
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                const uint32_t d = lane + 32u * j;
                if (kFullHead || d < head_dim) {
                    kf[j] = fp8_decode_one(k_head[d]);
                    vf[j] = fp8_decode_one(v_head[d]);
                } else {
                    kf[j] = 0.0f;
                    vf[j] = 0.0f;
                }
            }
            #pragma unroll
            for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
                float partial = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                    partial += q_lds[qh * kHeadLimit + lane + 32u * j] * kf[j];
                const float score = warp_sum_all(partial) * k_scale * scale;
                const float next_max = fmaxf(run_max[qh], score);
                const float alpha = __expf(run_max[qh] - next_max);
                const float weight = __expf(score - next_max);
                run_sum[qh] = run_sum[qh] * alpha + weight;
                run_max[qh] = next_max;
                #pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                    acc[qh][j] = acc[qh][j] * alpha + weight * v_scale * vf[j];
            }
        }
    }

    if (bad != 0u) {
        #pragma unroll
        for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
            run_max[qh] = -FLT_MAX;
            run_sum[qh] = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j)
                acc[qh][j] = 0.0f;
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
            m_lds[wave * kQPerKV + qh] = run_max[qh];
            s_lds[wave * kQPerKV + qh] = run_sum[qh];
        }
    }
    #pragma unroll
    for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
        #pragma unroll
        for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
            const uint32_t d = lane + 32u * j;
            if (kFullHead || d < head_dim)
                acc_lds[(wave * kQPerKV + qh) * kHeadLimit + d] = acc[qh][j];
        }
    }
    detail::lds_barrier();

    #pragma unroll
    for (uint32_t qh = 0u; qh < kQPerKV; ++qh) {
        float m[kSplitWaves];
        #pragma unroll
        for (uint32_t w = 0u; w < kSplitWaves; ++w)
            m[w] = m_lds[w * kQPerKV + qh];
        const float g = fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3]));
        float wgt[kSplitWaves];
        float p_total = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < kSplitWaves; ++w) {
            wgt[w] = __expf(m[w] - g);
            p_total += s_lds[w * kQPerKV + qh] * wgt[w];
        }
        if (tid == 0u) {
            partial_base[qh] = g;
            partial_base[kQPerKV + qh] = p_total;
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            const uint32_t d = tid + r * 128u;
            if (kFullHead || d < head_dim) {
                float total = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < kSplitWaves; ++w)
                    total += acc_lds[(w * kQPerKV + qh) * kHeadLimit + d] * wgt[w];
                partial_base[2u * kQPerKV + qh * kHeadLimit + d] = total;
            }
        }
    }
}

template <uint32_t kQPerKV, bool kFullHead>
__global__ __launch_bounds__(kPagedAttentionSplitBlock)
void attention_paged_split_fp8_impl(
    const PagedAttentionCommonArgs a,
    const fp8* k_pool,
    const fp8* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    float* partials,
    const uint32_t splits) {
    attention_paged_split_fp8_body<kQPerKV, kFullHead>(
        a, k_pool, v_pool, k_scale_pool, v_scale_pool, partials, splits);
}

} }  // namespace v_decode_fp8_split

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_fp8_split_q4_full(
    ::shelf::kernel::PagedAttentionFp8SplitArgs args) {
    v_decode_fp8_split::attention_paged_split_fp8_body<4u, true>(
        args.common,
        reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(args.k_pool),
        reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(args.v_pool),
        args.k_scale_pool, args.v_scale_pool, args.partials, args.splits);
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_fp8_split_q8_full(
    ::shelf::kernel::PagedAttentionFp8SplitArgs args) {
    v_decode_fp8_split::attention_paged_split_fp8_body<8u, true>(
        args.common,
        reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(args.k_pool),
        reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(args.v_pool),
        args.k_scale_pool, args.v_scale_pool, args.partials, args.splits);
}

extern "C" __global__ __launch_bounds__(kPagedAttentionSplitBlock)
void shelf_attention_paged_fp8_split_other(
    ::shelf::kernel::PagedAttentionFp8SplitArgs args) {
    v_decode_fp8_split::attention_paged_split_fp8_body<6u, true>(
        args.common,
        reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(args.k_pool),
        reinterpret_cast<const ::shelf::kernel::fp8e4m3_storage_t*>(args.v_pool),
        args.k_scale_pool, args.v_scale_pool, args.partials, args.splits);
}

hipError_t launch_attention_paged_fp8_split(
    const PagedAttentionCommonArgs& common,
    const ::shelf::kernel::fp8e4m3_storage_t* k_pool,
    const ::shelf::kernel::fp8e4m3_storage_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    float* partials,
    uint32_t splits,
    hipStream_t stream) {
    using namespace v_decode_fp8_split;
    if (common.rows == 0u || common.head_dim == 0u || common.head_dim > kHeadLimit)
        return hipErrorInvalidValue;
    if (common.q_heads == 0u || common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u)
        return hipErrorInvalidValue;
    const uint32_t q_per_kv = common.q_heads / common.kv_heads;
    if (!paged_attention_fp8_split_supports(q_per_kv, common.head_dim))
        return hipErrorInvalidValue;
    if (common.page_tokens == 0u || common.block_table_stride == 0u || common.num_pages == 0u)
        return hipErrorInvalidValue;
    const bool d128_q16 = common.head_dim == 128u && q_per_kv == 16u;
    if (partials == nullptr || (splits != 2u && splits != 4u && splits != 8u && splits != 16u &&
        !(d128_q16 && (splits == 32u || splits == 64u || splits == 128u))))
        return hipErrorInvalidValue;
    if (common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        k_scale_pool == nullptr || v_scale_pool == nullptr)
        return hipErrorInvalidValue;
    const uint64_t grid_x =
        static_cast<uint64_t>(common.rows) * common.kv_heads * splits;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const PagedAttentionCommonArgs a = common;
    const dim3 grid(static_cast<uint32_t>(grid_x));
    if (d128_q16) {
        v_decode_d128_q16::attention_paged_split_fp8_d128_q16_kernel
            <<<grid, kSplitThreads, 0, stream>>>(
                a, reinterpret_cast<const fp8*>(k_pool), reinterpret_cast<const fp8*>(v_pool),
                k_scale_pool, v_scale_pool, partials, splits);
        return hipGetLastError();
    }
    const bool full_head = common.head_dim == kHeadLimit;
    if (q_per_kv == 4u && full_head) {
        PagedAttentionFp8SplitArgs args{};
        args.common = a;
        args.k_pool = k_pool;
        args.v_pool = v_pool;
        args.k_scale_pool = k_scale_pool;
        args.v_scale_pool = v_scale_pool;
        args.partials = partials;
        args.splits = splits;
        shelf_attention_paged_fp8_split_q4_full
            <<<grid, kSplitThreads, 0, stream>>>(args);
        return hipGetLastError();
    }
    if (q_per_kv == 4u) {
        attention_paged_split_fp8_impl<4u, false><<<grid, kSplitThreads, 0, stream>>>(
            a, reinterpret_cast<const fp8*>(k_pool), reinterpret_cast<const fp8*>(v_pool),
            k_scale_pool, v_scale_pool, partials, splits);
        return hipGetLastError();
    }
    if (q_per_kv == 8u && full_head) {
        PagedAttentionFp8SplitArgs args{};
        args.common = a;
        args.k_pool = k_pool;
        args.v_pool = v_pool;
        args.k_scale_pool = k_scale_pool;
        args.v_scale_pool = v_scale_pool;
        args.partials = partials;
        args.splits = splits;
        shelf_attention_paged_fp8_split_q8_full
            <<<grid, kSplitThreads, 0, stream>>>(args);
        return hipGetLastError();
    }
    if (q_per_kv == 8u) {
        attention_paged_split_fp8_impl<8u, false><<<grid, kSplitThreads, 0, stream>>>(
            a, reinterpret_cast<const fp8*>(k_pool), reinterpret_cast<const fp8*>(v_pool),
            k_scale_pool, v_scale_pool, partials, splits);
        return hipGetLastError();
    }
    if (full_head) {
        PagedAttentionFp8SplitArgs args{};
        args.common = a;
        args.k_pool = k_pool;
        args.v_pool = v_pool;
        args.k_scale_pool = k_scale_pool;
        args.v_scale_pool = v_scale_pool;
        args.partials = partials;
        args.splits = splits;
        shelf_attention_paged_fp8_split_other
            <<<grid, kSplitThreads, 0, stream>>>(args);
        return hipGetLastError();
    }
    attention_paged_split_fp8_impl<6u, false><<<grid, kSplitThreads, 0, stream>>>(
        a, reinterpret_cast<const fp8*>(k_pool), reinterpret_cast<const fp8*>(v_pool),
        k_scale_pool, v_scale_pool, partials, splits);
    return hipGetLastError();
}


}  // namespace shelf::kernel
