#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/detail/attention_paged_common.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

namespace shelf::kernel {
namespace {

using namespace detail::rotg4;

__global__ __launch_bounds__(256)
void rotg4_dequant_kernel(
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    bf16_t* k_scratch,
    bf16_t* v_scratch,
    RotG4KVCacheFormat format,
    uint32_t layer,
    uint32_t num_pages,
    uint32_t page_tokens,
    uint32_t kv_heads) {
    __shared__ float shared[256];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t vidx = static_cast<uint32_t>(blockIdx.x);
    const uint64_t vectors_per_layer =
        static_cast<uint64_t>(num_pages) * page_tokens * kv_heads;
    const uint64_t source_vector =
        static_cast<uint64_t>(layer) * vectors_per_layer + vidx;
    const uint64_t output = static_cast<uint64_t>(vidx) * 256u + tid;

    const uint32_t tok_total = vidx / kv_heads;
    const uint32_t kv_head = vidx % kv_heads;
    const uint32_t page = tok_total / page_tokens;
    const uint32_t tok_in_page = tok_total % page_tokens;
    const uint32_t sid =
        (page_sink_ids != nullptr && page < num_pages) ? page_sink_ids[page] : 0xFFFFFFFFu;
    const bool use_sink =
        format.sink_tokens > 0u && sink_slots > 0u &&
        sid < sink_slots && tok_in_page < sink_slot_tokens &&
        k_sink_pool != nullptr && v_sink_pool != nullptr;

    float k_value = 0.0f;
    float v_value = 0.0f;
    if (use_sink) {
        const uint64_t sink_elems_tok = static_cast<uint64_t>(kv_heads) * 256u;
        const uint64_t sink_elems_slot =
            static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
        const uint64_t sink_elems_layer =
            static_cast<uint64_t>(sink_slots) * sink_elems_slot;
        const uint64_t off =
            static_cast<uint64_t>(layer) * sink_elems_layer +
            static_cast<uint64_t>(sid) * sink_elems_slot +
            static_cast<uint64_t>(tok_in_page) * sink_elems_tok +
            static_cast<uint64_t>(kv_head) * 256u + tid;
        k_value = __half2float(__ushort_as_half(k_sink_pool[off]));
        v_value = __half2float(__ushort_as_half(v_sink_pool[off]));
    } else {
        const uint32_t k_slot_bytes = rotg4_k_slot_bytes(format);
        const uint32_t v_slot_bytes = rotg4_v_slot_bytes(format);
        k_value = decode_rotg4_rot_elem(
            k_pool + source_vector * k_slot_bytes, format.k_bits, tid);
        v_value = decode_rotg4_rot_elem(
            v_pool + source_vector * v_slot_bytes, format.v_bits, tid);
    }

    auto wht_256 = [&](float val) -> float {
        for (uint32_t half = 1u; half < 256u; half <<= 1u) {
            shared[tid] = val;
            __syncthreads();
            const float other = shared[tid ^ half];
            __syncthreads();
            val = (tid & half) != 0u ? (other - val) : (val + other);
        }
        return val * kInvSqrt256;
    };

    k_value = wht_256(k_value) * sign_of(tid, kSaltKQ);
    k_scratch[output] = bf16_t{__bfloat16_as_ushort(__float2bfloat16(k_value))};
    __syncthreads();
    v_value = wht_256(v_value) * sign_of(tid, kSaltVO);
    v_scratch[output] = bf16_t{__bfloat16_as_ushort(__float2bfloat16(v_value))};
}

__global__ __launch_bounds__(128)
void rotg4_dequant_128_kernel(
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    bf16_t* k_scratch,
    bf16_t* v_scratch,
    RotG4KVCacheFormat format,
    uint32_t layer,
    uint32_t num_pages,
    uint32_t page_tokens,
    uint32_t kv_heads) {
    __shared__ float shared[128];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t vidx = static_cast<uint32_t>(blockIdx.x);
    const uint64_t vectors_per_layer =
        static_cast<uint64_t>(num_pages) * page_tokens * kv_heads;
    const uint64_t source_vector =
        static_cast<uint64_t>(layer) * vectors_per_layer + vidx;
    const uint64_t output = static_cast<uint64_t>(vidx) * 128u + tid;

    const uint32_t tok_total = vidx / kv_heads;
    const uint32_t kv_head = vidx % kv_heads;
    const uint32_t page = tok_total / page_tokens;
    const uint32_t tok_in_page = tok_total % page_tokens;
    const uint32_t sid =
        (page_sink_ids != nullptr && page < num_pages) ? page_sink_ids[page] : 0xFFFFFFFFu;
    const bool use_sink =
        format.sink_tokens > 0u && sink_slots > 0u &&
        sid < sink_slots && tok_in_page < sink_slot_tokens &&
        k_sink_pool != nullptr && v_sink_pool != nullptr;

    float k_value = 0.0f;
    float v_value = 0.0f;
    if (use_sink) {
        const uint64_t sink_elems_tok = static_cast<uint64_t>(kv_heads) * 128u;
        const uint64_t sink_elems_slot =
            static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
        const uint64_t sink_elems_layer =
            static_cast<uint64_t>(sink_slots) * sink_elems_slot;
        const uint64_t off =
            static_cast<uint64_t>(layer) * sink_elems_layer +
            static_cast<uint64_t>(sid) * sink_elems_slot +
            static_cast<uint64_t>(tok_in_page) * sink_elems_tok +
            static_cast<uint64_t>(kv_head) * 128u + tid;
        k_value = __half2float(__ushort_as_half(k_sink_pool[off]));
        v_value = __half2float(__ushort_as_half(v_sink_pool[off]));
    } else {
        const uint32_t k_slot_bytes = rotg4_k_slot_bytes(format, 128u);
        const uint32_t v_slot_bytes = rotg4_v_slot_bytes(format, 128u);
        k_value = decode_rotg4_128_rot_elem(
            k_pool + source_vector * k_slot_bytes, format.k_bits, tid);
        v_value = decode_rotg4_128_rot_elem(
            v_pool + source_vector * v_slot_bytes, format.v_bits, tid);
    }

    auto wht_128 = [&](float val) -> float {
        for (uint32_t half = 1u; half < 128u; half <<= 1u) {
            shared[tid] = val;
            __syncthreads();
            const float other = shared[tid ^ half];
            __syncthreads();
            val = (tid & half) != 0u ? (other - val) : (val + other);
        }
        return val * kInvSqrt128;
    };

    k_value = wht_128(k_value) * sign_of(tid, kSaltKQ);
    k_scratch[output] = bf16_t{__bfloat16_as_ushort(__float2bfloat16(k_value))};
    __syncthreads();
    v_value = wht_128(v_value) * sign_of(tid, kSaltVO);
    v_scratch[output] = bf16_t{__bfloat16_as_ushort(__float2bfloat16(v_value))};
}

}  // namespace

hipError_t launch_rotg4_kv_dequant(
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    bf16_t* k_scratch,
    bf16_t* v_scratch,
    RotG4KVCacheFormat format,
    uint32_t layer,
    uint32_t num_pages,
    uint32_t page_tokens,
    uint32_t kv_heads,
    hipStream_t stream,
    uint32_t head_dim) {
    if (k_pool == nullptr || v_pool == nullptr ||
        k_scratch == nullptr || v_scratch == nullptr ||
        !rotg4_head_dim_supported(head_dim) ||
        !rotg4_format_valid(format) || num_pages == 0u ||
        page_tokens == 0u || kv_heads == 0u) {
        return hipErrorInvalidValue;
    }
    const uint64_t vectors = static_cast<uint64_t>(num_pages) * page_tokens * kv_heads;
    if (vectors > UINT32_MAX) return hipErrorInvalidValue;
    if (head_dim == 128u) {
        rotg4_dequant_128_kernel<<<static_cast<uint32_t>(vectors), 128u, 0u, stream>>>(
            k_pool, v_pool, k_sink_pool, v_sink_pool, page_sink_ids, sink_slots,
            sink_slot_tokens, k_scratch, v_scratch, format, layer, num_pages,
            page_tokens, kv_heads);
        return hipGetLastError();
    }
    rotg4_dequant_kernel<<<static_cast<uint32_t>(vectors), 256u, 0u, stream>>>(
        k_pool, v_pool, k_sink_pool, v_sink_pool, page_sink_ids, sink_slots,
        sink_slot_tokens, k_scratch, v_scratch, format, layer, num_pages,
        page_tokens, kv_heads);
    return hipGetLastError();
}

}  // namespace shelf::kernel
