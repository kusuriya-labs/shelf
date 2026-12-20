#include <shelf/kernels/fused/kv_append_rotg4.h>
#include <shelf/kernels/fused/detail/rotg4_far_lru_device.h>
#include <shelf/kernels/fused/detail/rotg4_encode.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

namespace shelf::kernel {
namespace {

using namespace detail::rotg4;

template <uint32_t kKBits>
__global__ __launch_bounds__(64)
void kv_append_rotg4_kernel(
    KvAppendCommonArgs common,
    uint8_t* k_pool,
    uint8_t* v_pool,
    uint16_t* k_sink_pool,
    uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    RotG4HostPoolView host_view) {
    const uint32_t task = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kv_head = task % common.kv_heads;
    const uint32_t row = task / common.kv_heads;
    if (row >= common.rows) return;

    const uint32_t slot = common.row_sequence_slots[row];
    if (slot >= common.max_sequences) return;
    const uint32_t pos = common.row_positions[row];
    const uint32_t page_idx = pos / common.page_tokens;
    if (page_idx >= common.block_table_stride) return;
    const uint32_t page = common.block_tables[
        static_cast<uint64_t>(slot) * common.block_table_stride + page_idx];
    if (page >= common.num_pages) return;
    const uint32_t vram_pages =
        host_view.vram_num_pages != 0u ? host_view.vram_num_pages : common.num_pages;
    const bool is_host = (page >= vram_pages);
    const uint32_t local_page = is_host ? (page - vram_pages) : page;
    const uint32_t stride_pages = is_host ? host_view.host_num_pages : vram_pages;
    if (is_host && local_page < host_view.host_num_pages && kv_head == 0u && threadIdx.x == 0u) {
        detail::rotg4_far_lru_invalidate_host_blk(host_view.far_lru, common.layer, local_page,
                                                  pos % common.page_tokens, common.page_tokens);
    }
    if (is_host && (host_view.k_host_pool == nullptr || host_view.v_host_pool == nullptr ||
                    local_page >= host_view.host_num_pages)) {
        return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool is_v = (warp == 1u);
    const uint32_t tok_in_page = pos % common.page_tokens;
    const uint32_t salt = is_v ? kSaltVO : kSaltKQ;

    const bf16_t* src_row = is_v
        ? (common.v_input + static_cast<uint64_t>(row) * common.v_row_stride)
        : (common.k_input + static_cast<uint64_t>(row) * common.k_row_stride);
    const bf16_t* src_vec = src_row + static_cast<uint64_t>(kv_head) * 256u + lane * 8u;

    float x[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const float raw = __bfloat162float(__ushort_as_bfloat16(src_vec[j].data));
        const float value = (src_vec[j].data & 0x7F80u) == 0x7F80u ? 0.0f :
            fminf(65504.0f, fmaxf(-65504.0f, raw));
        x[j] = value * sign_of(lane * 8u + j, salt);
    }
    wht32_warp(x, lane);
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
    }

    if (pos < format.sink_tokens && page_sink_ids != nullptr &&
        sink_slots > 0u && tok_in_page < sink_slot_tokens) {
        const uint32_t sid = page_sink_ids[page];
        if (sid < sink_slots) {
            uint16_t* sink_base = is_v ? v_sink_pool : k_sink_pool;
            if (sink_base != nullptr) {
                const uint64_t sink_elems_tok =
                    static_cast<uint64_t>(common.kv_heads) * 256u;
                const uint64_t sink_elems_slot =
                    static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
                const uint64_t sink_elems_layer =
                    static_cast<uint64_t>(sink_slots) * sink_elems_slot;
                uint16_t* dst = sink_base +
                    static_cast<uint64_t>(common.layer) * sink_elems_layer +
                    static_cast<uint64_t>(sid) * sink_elems_slot +
                    static_cast<uint64_t>(tok_in_page) * sink_elems_tok +
                    static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
                uint16_t hbuf[8];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    hbuf[j] = __half_as_ushort(__float2half(x[j]));
                }
                __builtin_memcpy(dst, hbuf, sizeof(hbuf));
            }
        }
    }

    const uint64_t vec_idx =
        ((static_cast<uint64_t>(local_page) * common.page_tokens + tok_in_page) *
         common.kv_heads) +
        kv_head;
    const uint64_t vecs_per_layer =
        static_cast<uint64_t>(stride_pages) * common.page_tokens * common.kv_heads;
    const uint64_t global_vec =
        static_cast<uint64_t>(common.layer) * vecs_per_layer + vec_idx;

    uint8_t* dst_k_pool = is_host ? host_view.k_host_pool : k_pool;
    uint8_t* dst_v_pool = is_host ? host_view.v_host_pool : v_pool;
    if (is_v) {
        uint8_t* v_slot = dst_v_pool + global_vec * 136ull;
        encode_rotg4_warp<4u>(x, lane, v_slot);
    } else {
        constexpr uint32_t kKSlotBytes = (kKBits == 5u) ? 168u : 136u;
        uint8_t* k_slot = dst_k_pool + global_vec * kKSlotBytes;
        encode_rotg4_warp<kKBits>(x, lane, k_slot);
    }
}

template <uint32_t kKBits>
__global__ __launch_bounds__(64)
void kv_append_rotg4_128_kernel(
    KvAppendCommonArgs common,
    uint8_t* k_pool,
    uint8_t* v_pool,
    uint16_t* k_sink_pool,
    uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    RotG4HostPoolView host_view) {
    const uint32_t task = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kv_head = task % common.kv_heads;
    const uint32_t row = task / common.kv_heads;
    if (row >= common.rows) return;

    const uint32_t slot = common.row_sequence_slots[row];
    if (slot >= common.max_sequences) return;
    const uint32_t pos = common.row_positions[row];
    const uint32_t page_idx = pos / common.page_tokens;
    if (page_idx >= common.block_table_stride) return;
    const uint32_t page = common.block_tables[
        static_cast<uint64_t>(slot) * common.block_table_stride + page_idx];
    if (page >= common.num_pages) return;
    const uint32_t vram_pages =
        host_view.vram_num_pages != 0u ? host_view.vram_num_pages : common.num_pages;
    const bool is_host = (page >= vram_pages);
    const uint32_t local_page = is_host ? (page - vram_pages) : page;
    const uint32_t stride_pages = is_host ? host_view.host_num_pages : vram_pages;
    if (is_host && local_page < host_view.host_num_pages && kv_head == 0u && threadIdx.x == 0u) {
        detail::rotg4_far_lru_invalidate_host_blk(host_view.far_lru, common.layer, local_page,
                                                  pos % common.page_tokens, common.page_tokens);
    }
    if (is_host && (host_view.k_host_pool == nullptr || host_view.v_host_pool == nullptr ||
                    local_page >= host_view.host_num_pages)) {
        return;
    }

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool is_v = (warp == 1u);
    const uint32_t tok_in_page = pos % common.page_tokens;
    const uint32_t salt = is_v ? kSaltVO : kSaltKQ;

    const bf16_t* src_row = is_v
        ? (common.v_input + static_cast<uint64_t>(row) * common.v_row_stride)
        : (common.k_input + static_cast<uint64_t>(row) * common.k_row_stride);
    const bf16_t* src_vec = src_row + static_cast<uint64_t>(kv_head) * 128u + lane * 4u;

    float x[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float raw = __bfloat162float(__ushort_as_bfloat16(src_vec[j].data));
        const float value = (src_vec[j].data & 0x7F80u) == 0x7F80u ? 0.0f :
            fminf(65504.0f, fmaxf(-65504.0f, raw));
        x[j] = value * sign_of(lane * 4u + j, salt);
    }
    wht128_warp(x, lane);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
    }

    if (pos < format.sink_tokens && page_sink_ids != nullptr &&
        sink_slots > 0u && tok_in_page < sink_slot_tokens) {
        const uint32_t sid = page_sink_ids[page];
        if (sid < sink_slots) {
            uint16_t* sink_base = is_v ? v_sink_pool : k_sink_pool;
            if (sink_base != nullptr) {
                const uint64_t sink_elems_tok =
                    static_cast<uint64_t>(common.kv_heads) * 128u;
                const uint64_t sink_elems_slot =
                    static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
                const uint64_t sink_elems_layer =
                    static_cast<uint64_t>(sink_slots) * sink_elems_slot;
                uint16_t* dst = sink_base +
                    static_cast<uint64_t>(common.layer) * sink_elems_layer +
                    static_cast<uint64_t>(sid) * sink_elems_slot +
                    static_cast<uint64_t>(tok_in_page) * sink_elems_tok +
                    static_cast<uint64_t>(kv_head) * 128u + lane * 4u;
                uint16_t hbuf[4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    hbuf[j] = __half_as_ushort(__float2half(x[j]));
                }
                __builtin_memcpy(dst, hbuf, sizeof(hbuf));
            }
        }
    }

    const uint64_t vec_idx =
        ((static_cast<uint64_t>(local_page) * common.page_tokens + tok_in_page) *
         common.kv_heads) +
        kv_head;
    const uint64_t vecs_per_layer =
        static_cast<uint64_t>(stride_pages) * common.page_tokens * common.kv_heads;
    const uint64_t global_vec =
        static_cast<uint64_t>(common.layer) * vecs_per_layer + vec_idx;

    uint8_t* dst_k_pool = is_host ? host_view.k_host_pool : k_pool;
    uint8_t* dst_v_pool = is_host ? host_view.v_host_pool : v_pool;
    if (is_v) {
        uint8_t* v_slot = dst_v_pool + global_vec * 72ull;
        encode_rotg4_128_warp<4u>(x, lane, v_slot);
    } else {
        constexpr uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
        uint8_t* k_slot = dst_k_pool + global_vec * kKSlotBytes;
        encode_rotg4_128_warp<kKBits>(x, lane, k_slot);
    }
}

__global__ __launch_bounds__(256)
void rotg4_evict_pages_to_host_kernel(
    const uint8_t* __restrict__ k_vram_pool,
    const uint8_t* __restrict__ v_vram_pool,
    uint8_t* __restrict__ k_host_pool,
    uint8_t* __restrict__ v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages,
    uint32_t k_page_bytes,
    uint32_t v_page_bytes,
    RotG4PageBatch<RotG4EvictPagePair> pairs,
    uint32_t pair_count) {
    const uint32_t pair_idx = blockIdx.x;
    const uint32_t layer = blockIdx.y;
    if (pair_idx >= pair_count) return;
    const RotG4EvictPagePair p = pairs.entries[pair_idx];
    if (p.src_vram_page >= vram_num_pages || p.dst_host_local_page >= host_num_pages) return;

    const uint64_t src_k_off =
        (static_cast<uint64_t>(layer) * vram_num_pages + p.src_vram_page) * k_page_bytes;
    const uint64_t dst_k_off =
        (static_cast<uint64_t>(layer) * host_num_pages + p.dst_host_local_page) * k_page_bytes;
    const uint64_t src_v_off =
        (static_cast<uint64_t>(layer) * vram_num_pages + p.src_vram_page) * v_page_bytes;
    const uint64_t dst_v_off =
        (static_cast<uint64_t>(layer) * host_num_pages + p.dst_host_local_page) * v_page_bytes;

    const uint32_t k_u4 = k_page_bytes >> 4u;
    const uint4* sk = reinterpret_cast<const uint4*>(k_vram_pool + src_k_off);
    uint4* dk = reinterpret_cast<uint4*>(k_host_pool + dst_k_off);
    for (uint32_t i = threadIdx.x; i < k_u4; i += blockDim.x) {
        dk[i] = sk[i];
    }
    const uint32_t v_u4 = v_page_bytes >> 4u;
    const uint4* sv = reinterpret_cast<const uint4*>(v_vram_pool + src_v_off);
    uint4* dv = reinterpret_cast<uint4*>(v_host_pool + dst_v_off);
    for (uint32_t i = threadIdx.x; i < v_u4; i += blockDim.x) {
        dv[i] = sv[i];
    }
}

__global__ __launch_bounds__(256)
void rotg4_update_host_epochs_kernel(
    uint32_t* __restrict__ d_host_page_epoch,
    uint32_t host_num_pages,
    RotG4PageBatch<RotG4HostEpochUpdate> updates,
    uint32_t update_count) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= update_count) return;
    const RotG4HostEpochUpdate u = updates.entries[idx];
    if (u.host_local_page < host_num_pages) {
        d_host_page_epoch[u.host_local_page] = u.epoch;
    }
}

}  // namespace

hipError_t launch_kv_append_rotg4(
    const KvAppendCommonArgs& common,
    uint8_t* k_pool,
    uint8_t* v_pool,
    uint16_t* k_sink_pool,
    uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    hipStream_t stream,
    RotG4HostPoolView host_view) {
    if (common.rows == 0u) return hipSuccess;
    if (k_pool == nullptr || v_pool == nullptr ||
        common.k_input == nullptr || common.v_input == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || common.block_table_stride == 0u ||
        common.page_tokens == 0u || common.num_pages == 0u ||
        common.num_attention_layers == 0u || common.layer >= common.num_attention_layers ||
        common.kv_heads == 0u || !rotg4_head_dim_supported(common.head_dim) ||
        !rotg4_format_valid(format)) {
        return hipErrorInvalidValue;
    }
    const uint64_t tasks = static_cast<uint64_t>(common.rows) * common.kv_heads;
    if (tasks > UINT32_MAX) return hipErrorInvalidValue;
    const dim3 grid(static_cast<uint32_t>(tasks));
    const dim3 block(64u);
    if (common.head_dim == 128u) {
        if (format.k_bits == 5u) {
            kv_append_rotg4_128_kernel<5u><<<grid, block, 0u, stream>>>(
                common, k_pool, v_pool, k_sink_pool, v_sink_pool, page_sink_ids,
                sink_slots, sink_slot_tokens, format, host_view);
        } else {
            kv_append_rotg4_128_kernel<4u><<<grid, block, 0u, stream>>>(
                common, k_pool, v_pool, k_sink_pool, v_sink_pool, page_sink_ids,
                sink_slots, sink_slot_tokens, format, host_view);
        }
        return hipGetLastError();
    }
    if (format.k_bits == 5u) {
        kv_append_rotg4_kernel<5u><<<grid, block, 0u, stream>>>(
            common, k_pool, v_pool, k_sink_pool, v_sink_pool, page_sink_ids,
            sink_slots, sink_slot_tokens, format, host_view);
    } else {
        kv_append_rotg4_kernel<4u><<<grid, block, 0u, stream>>>(
            common, k_pool, v_pool, k_sink_pool, v_sink_pool, page_sink_ids,
            sink_slots, sink_slot_tokens, format, host_view);
    }
    return hipGetLastError();
}

hipError_t launch_rotg4_evict_pages_to_host(
    const uint8_t* k_vram_pool,
    const uint8_t* v_vram_pool,
    uint8_t* k_host_pool,
    uint8_t* v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages,
    uint32_t num_attention_layers,
    uint32_t page_tokens,
    uint32_t kv_heads,
    RotG4KVCacheFormat format,
    const RotG4PageBatch<RotG4EvictPagePair>& pairs,
    uint32_t pair_count,
    hipStream_t stream,
    uint32_t head_dim) {
    if (pair_count == 0u) return hipSuccess;
    if (k_vram_pool == nullptr || v_vram_pool == nullptr ||
        k_host_pool == nullptr || v_host_pool == nullptr ||
        pair_count > kRotG4PageBatch || vram_num_pages == 0u || host_num_pages == 0u ||
        num_attention_layers == 0u || page_tokens == 0u || kv_heads == 0u ||
        !rotg4_head_dim_supported(head_dim) ||
        !rotg4_format_valid(format)) {
        return hipErrorInvalidValue;
    }
    const uint32_t k_page_bytes = page_tokens * kv_heads * rotg4_k_slot_bytes(format, head_dim);
    const uint32_t v_page_bytes = page_tokens * kv_heads * rotg4_v_slot_bytes(format, head_dim);
    const dim3 grid(pair_count, num_attention_layers);
    rotg4_evict_pages_to_host_kernel<<<grid, 256u, 0u, stream>>>(
        k_vram_pool, v_vram_pool, k_host_pool, v_host_pool,
        vram_num_pages, host_num_pages, k_page_bytes, v_page_bytes, pairs, pair_count);
    return hipGetLastError();
}

hipError_t launch_rotg4_update_host_epochs(
    uint32_t* d_host_page_epoch,
    uint32_t host_num_pages,
    const RotG4PageBatch<RotG4HostEpochUpdate>& updates,
    uint32_t update_count,
    hipStream_t stream) {
    if (update_count == 0u) return hipSuccess;
    if (d_host_page_epoch == nullptr || update_count > kRotG4PageBatch || host_num_pages == 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = (update_count + 255u) / 256u;
    rotg4_update_host_epochs_kernel<<<blocks, 256u, 0u, stream>>>(
        d_host_page_epoch, host_num_pages, updates, update_count);
    return hipGetLastError();
}

}  // namespace shelf::kernel
