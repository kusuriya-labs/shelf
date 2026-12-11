#include <shelf/kernels/fused/kv_append_rotg4.h>
#include <shelf/kernels/fused/detail/rotg4_far_lru_device.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

namespace shelf::kernel {
namespace {

using namespace detail::rotg4;

template <uint32_t kBits>
__device__ __forceinline__ void encode_rotg4_warp(
    const float (&x)[8],
    uint32_t lane,
    uint8_t* slot_ptr) {
    const uint32_t g = lane >> 2u;

    float sq = 0.0f;
    float amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sq += x[j] * x[j];
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const float rms_g = sqrtf(sub4_sum(sq) * (1.0f / 32.0f) + 1e-12f);
    const float amax_g = sub4_max(amax);

    uint32_t final_c[8];
    uint32_t final_rg = 0u;
    uint16_t final_h16 = 0u;
    uint32_t final_mode = 0u;

    constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};

    if constexpr (kBits == 5u) {
        float best_s = rms_g;
        float best_score = -1.0f;
        if (amax_g > 0.0f) {
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const float s0 = kGaussCands[ci] * rms_g;
                const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                float xc = 0.0f;
                float cc = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t code = nearest_g5(x[j] * inv_s);
                    const float q = kG5F32[code];
                    xc += x[j] * q;
                    cc += q * q;
                }
                xc = sub4_sum(xc);
                cc = sub4_sum(cc);
                const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                if (score > best_score) {
                    best_score = score;
                    best_s = s1;
                }
            }
        } else {
            best_s = 0.0f;
        }

        const float s_vec = groups_max(best_s);
        const __half h_vec = __float2half(fminf(s_vec, 65504.0f));
        const float s_vec_q = __half2float(h_vec);
        if (s_vec_q > 0.0f) {
            const int r = static_cast<int>(lrintf(63.0f * (best_s / s_vec_q)));
            final_rg = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
        }
        const float s_qg = s_vec_q * (static_cast<float>(final_rg) * kInv63);
        const float inv_sq = 1.0f / fmaxf(s_qg, 1e-12f);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            final_c[j] = nearest_g5(x[j] * inv_sq);
        }
        final_h16 = static_cast<uint16_t>(__half_as_ushort(h_vec) & 0x7FFFu);
        final_mode = 0u;
    } else {
        // モード 0: Gauss4（4 候補 + refit + 階層スケール後の再量子化 MSE）
        float best_s0 = rms_g;
        float best_score0 = -1.0f;
        if (amax_g > 0.0f) {
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const float s0 = kGaussCands[ci] * rms_g;
                const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                float xc = 0.0f;
                float cc = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t code = nearest_g4(x[j] * inv_s);
                    const float q = kG4F32[code];
                    xc += x[j] * q;
                    cc += q * q;
                }
                xc = sub4_sum(xc);
                cc = sub4_sum(cc);
                const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                if (score > best_score0) {
                    best_score0 = score;
                    best_s0 = s1;
                }
            }
        } else {
            best_s0 = 0.0f;
        }
        const float s_vec0 = groups_max(best_s0);
        const __half h_vec0 = __float2half(fminf(s_vec0, 65504.0f));
        const float s_vec0_q = __half2float(h_vec0);
        uint32_t rg0 = 0u;
        if (s_vec0_q > 0.0f) {
            const int r = static_cast<int>(lrintf(63.0f * (best_s0 / s_vec0_q)));
            rg0 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
        }
        const float s_qg0 = s_vec0_q * (static_cast<float>(rg0) * kInv63);
        const float inv_sq0 = 1.0f / fmaxf(s_qg0, 1e-12f);
        uint32_t c0[8];
        float mse0 = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t code = nearest_g4(x[j] * inv_sq0);
            c0[j] = code;
            const float diff = x[j] - s_qg0 * kG4F32[code];
            mse0 += diff * diff;
        }
        const float e0 = groups_sum(sub4_sum(mse0));

        // モード 1: MidRise16（2 候補 + refit + 階層スケール後の再量子化 MSE）
        constexpr float kMidCands[2] = {0.92f, 1.02f};
        float best_s1 = amax_g / kMidRiseMaxF32;
        float best_score1 = -1.0f;
        if (amax_g > 0.0f) {
#pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                const float sm0 = kMidCands[ci] * (amax_g / kMidRiseMaxF32);
                const float inv_odd = sm0 > 1e-12f ? (5.5f / sm0) : 0.0f;
                float xc = 0.0f;
                float cc = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t code = nearest_m4(x[j] * inv_odd);
                    const float odd = static_cast<float>(static_cast<int>(code) * 2 - 15);
                    xc += x[j] * odd;
                    cc += odd * odd;
                }
                xc = sub4_sum(xc);
                cc = sub4_sum(cc);
                const float sm1 = (cc > 0.0f && xc > 0.0f) ? ((xc * 5.5f) / cc) : sm0;
                const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                if (score > best_score1) {
                    best_score1 = score;
                    best_s1 = sm1;
                }
            }
        } else {
            best_s1 = 0.0f;
        }
        const float s_vec1 = groups_max(best_s1);
        const __half h_vec1 = __float2half(fminf(s_vec1, 65504.0f));
        const float s_vec1_q = __half2float(h_vec1);
        uint32_t rg1 = 0u;
        if (s_vec1_q > 0.0f) {
            const int r = static_cast<int>(lrintf(63.0f * (best_s1 / s_vec1_q)));
            rg1 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
        }
        const float s_qg1 = s_vec1_q * (static_cast<float>(rg1) * kInv63);
        const float inv_odd_q = s_qg1 > 1e-12f ? (5.5f / s_qg1) : 0.0f;
        uint32_t c1[8];
        float mse1 = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t code = nearest_m4(x[j] * inv_odd_q);
            c1[j] = code;
            const float odd = static_cast<float>(static_cast<int>(code) * 2 - 15);
            const float diff = x[j] - s_qg1 * (odd * kInv55);
            mse1 += diff * diff;
        }
        const float e1 = groups_sum(sub4_sum(mse1));

        const bool use_midrise = (e1 < e0);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            final_c[j] = use_midrise ? c1[j] : c0[j];
        }
        final_rg = use_midrise ? rg1 : rg0;
        final_h16 = static_cast<uint16_t>(
            __half_as_ushort(use_midrise ? h_vec1 : h_vec0) & 0x7FFFu);
        final_mode = use_midrise ? 1u : 0u;
    }

    // 4-bit 低位ニブル書き出し（32 dwords = 128B）
    uint32_t packed4 = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        packed4 |= (final_c[j] & 0xFu) << (j * 4u);
    }
    reinterpret_cast<uint32_t*>(slot_ptr)[lane] = packed4;

    if constexpr (kBits == 5u) {
        uint32_t msb8 = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            msb8 |= ((final_c[j] >> 4u) & 1u) << j;
        }
        const uint32_t sub = lane & 3u;
        uint32_t msb_word = msb8 << (sub * 8u);
        msb_word |= __shfl_xor(msb_word, 1, 32);
        msb_word |= __shfl_xor(msb_word, 2, 32);
        if (sub == 0u) {
            reinterpret_cast<uint32_t*>(slot_ptr + 128u)[g] = msb_word;
        }
    }

    // 8-byte ヘッダ（15b s_vec + 1b mode + 8×6b r_g）を集約して書き出し
    const uint64_t r_contrib =
        ((lane & 3u) == 0u) ? (static_cast<uint64_t>(final_rg & 0x3Full) << (g * 6u))
                            : 0ull;
    uint32_t r_lo = static_cast<uint32_t>(r_contrib & 0xFFFFFFFFull);
    uint32_t r_hi = static_cast<uint32_t>(r_contrib >> 32u);
    r_lo |= __shfl_xor(r_lo, 4, 32);
    r_lo |= __shfl_xor(r_lo, 8, 32);
    r_lo |= __shfl_xor(r_lo, 16, 32);
    r_hi |= __shfl_xor(r_hi, 4, 32);
    r_hi |= __shfl_xor(r_hi, 8, 32);
    r_hi |= __shfl_xor(r_hi, 16, 32);

    if (lane == 0u) {
        const uint64_t r_all =
            static_cast<uint64_t>(r_lo) | (static_cast<uint64_t>(r_hi) << 32u);
        const uint64_t hdr = static_cast<uint64_t>(final_h16) |
                             (static_cast<uint64_t>(final_mode & 1u) << 15u) |
                             (r_all << 16u);
        constexpr uint32_t kSlotBytes = (kBits == 5u) ? 168u : 136u;
        store_rotg4_hdr(slot_ptr, kSlotBytes, hdr);
    }
}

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
        common.kv_heads == 0u || common.head_dim != 256u ||
        !rotg4_format_valid(format)) {
        return hipErrorInvalidValue;
    }
    const uint64_t tasks = static_cast<uint64_t>(common.rows) * common.kv_heads;
    if (tasks > UINT32_MAX) return hipErrorInvalidValue;
    const dim3 grid(static_cast<uint32_t>(tasks));
    const dim3 block(64u);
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
    hipStream_t stream) {
    if (pair_count == 0u) return hipSuccess;
    if (k_vram_pool == nullptr || v_vram_pool == nullptr ||
        k_host_pool == nullptr || v_host_pool == nullptr ||
        pair_count > kRotG4PageBatch || vram_num_pages == 0u || host_num_pages == 0u ||
        num_attention_layers == 0u || page_tokens == 0u || kv_heads == 0u ||
        !rotg4_format_valid(format)) {
        return hipErrorInvalidValue;
    }
    const uint32_t k_page_bytes = page_tokens * kv_heads * rotg4_k_slot_bytes(format);
    const uint32_t v_page_bytes = page_tokens * kv_heads * rotg4_v_slot_bytes(format);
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
