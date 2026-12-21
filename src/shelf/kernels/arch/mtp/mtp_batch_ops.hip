#include <shelf/kernels/arch/mtp/mtp_batch_ops.h>
#include <shelf/components/tp/p2p_protocol_contract.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/kernels/arch/qsa/detail/qsa_common.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h>
#include <shelf/components/gpu_mcu/workers/moe_exl3_abi.h>
#endif

#include <cstddef>
#include <cstdint>

namespace shelf::kernel {
namespace {

__device__ __forceinline__ void copy_u16_vec(
    uint16_t* dst, const uint16_t* src, uint32_t elems, uint32_t tid, uint32_t stride) {
    const std::size_t bytes = static_cast<std::size_t>(elems) * sizeof(uint16_t);
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(dst) |
          reinterpret_cast<std::uintptr_t>(src)) & 15u) == 0u;
    if (aligned16) {
        const uint32_t vecs = static_cast<uint32_t>(bytes >> 4u);
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = tid; i < vecs; i += stride) {
            d4[i] = s4[i];
        }
        const uint32_t tail_begin = vecs << 3u;
        for (uint32_t i = tail_begin + tid; i < elems; i += stride) {
            dst[i] = src[i];
        }
        return;
    }
    for (uint32_t i = tid; i < elems; i += stride) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ void copy_bytes_vec(
    uint8_t* dst, const uint8_t* src, uint32_t bytes, uint32_t tid, uint32_t stride) {
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(dst) |
          reinterpret_cast<std::uintptr_t>(src)) & 15u) == 0u;
    if (aligned16) {
        const uint32_t vecs = bytes >> 4u;
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = tid; i < vecs; i += stride) {
            d4[i] = s4[i];
        }
        const uint32_t tail_begin = vecs << 4u;
        for (uint32_t i = tail_begin + tid; i < bytes; i += stride) {
            dst[i] = src[i];
        }
        return;
    }
    for (uint32_t i = tid; i < bytes; i += stride) {
        dst[i] = src[i];
    }
}

__launch_bounds__(256)
__global__ void shelf_mtp_restore_spec_state_batch_kernel(
    MtpRestoreSpecStateBatchArgs args) {
    const uint32_t entry = blockIdx.y;
    const uint32_t state_idx = blockIdx.x;
    if (entry >= args.count) return;
    const uint32_t slot = args.slots[entry];
    const uint32_t row = args.rows[entry];
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = blockDim.x;

    if (state_idx < args.qsa_num_states) {
        const uint32_t elems = args.qsa_partial_elems;
        const uint16_t* src_partial =
            args.qsa_hist_partial +
            static_cast<uint64_t>(state_idx) * args.qsa_hist_partial_state_stride +
            static_cast<uint64_t>(row) * elems;
        uint16_t* dst_partial =
            args.qsa_partial_base +
            static_cast<uint64_t>(slot) * args.qsa_partial_slot_stride +
            static_cast<uint64_t>(state_idx) * args.qsa_partial_layer_stride;
        copy_u16_vec(dst_partial, src_partial, elems, tid, stride);
        if (tid == 0u) {
            const uint32_t* src_counts =
                args.qsa_hist_counts +
                static_cast<uint64_t>(state_idx) * args.qsa_hist_count_state_stride +
                static_cast<uint64_t>(row) * 2u;
            const uint64_t count_off =
                static_cast<uint64_t>(slot) * args.qsa_count_slot_stride +
                static_cast<uint64_t>(state_idx) * args.qsa_count_layer_stride;
            args.qsa_pool_count_base[count_off] = src_counts[0];
            args.qsa_partial_count_base[count_off] = src_counts[1];
        }
        return;
    }

    const uint32_t ple_state = state_idx - args.qsa_num_states;
    if (ple_state < args.ple_num_states) {
        const uint32_t elems = args.ple_history_elems;
        const uint16_t* src =
            args.ple_hist_store +
            static_cast<uint64_t>(ple_state) * args.ple_hist_state_stride +
            static_cast<uint64_t>(row) * elems;
        uint16_t* dst =
            args.ple_base +
            static_cast<uint64_t>(slot) * args.ple_slot_stride +
            static_cast<uint64_t>(ple_state) * args.ple_layer_stride;
        copy_u16_vec(dst, src, elems, tid, stride);
    }
}

__launch_bounds__(256)
__global__ void shelf_mtp_depth_handoff_kernel(MtpDepthHandoffArgs args) {
    const uint32_t b = blockIdx.x;
    if (b >= args.count) return;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u && args.sampled_in != nullptr) {
        const int32_t tok = args.sampled_in[b];
        if (args.step_tokens_out != nullptr) args.step_tokens_out[b] = tok;
        if (args.proposals_out != nullptr) args.proposals_out[b] = tok;
    }
    if (args.row_bytes != 0u && args.hidden_src != nullptr && args.hidden_dst != nullptr) {
        const uint8_t* src =
            args.hidden_src + static_cast<uint64_t>(args.src_rows[b]) * args.row_bytes;
        uint8_t* dst =
            args.hidden_dst + static_cast<uint64_t>(b) * args.row_bytes;
        copy_bytes_vec(dst, src, args.row_bytes, tid, blockDim.x);
    }
}

__launch_bounds__(64)
__global__ void shelf_mtp_sharded_argmax_handoff_kernel(
    MtpShardedArgmaxHandoffArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t slot = ::shelf::runtime::mtp_sharded_argmax_slot(args.slot);
    const uint64_t generation = ::shelf::runtime::mtp_sharded_argmax_generation_hi(args.slot);
    auto pair_at = [&](uint32_t rank) {
        return args.shared_pairs +
            ((slot * kMtpMaxShardedRanks + rank) * kMtpShardedArgmaxMaxRows + tid) * 2u;
    };
    uint32_t bits = 0u;
    uint32_t id_bits = 0u;
    if (tid < args.count) {
        const int32_t local_id = args.local_sampled[tid];
        const uint32_t uid =
            (local_id >= 0 && static_cast<uint32_t>(local_id) < args.local_vocab)
                ? static_cast<uint32_t>(local_id)
                : 0u;
        const float val =
            args.local_logits[static_cast<uint64_t>(tid) * args.logits_row_stride + uid];
        bits = __float_as_uint(val);
        id_bits = args.local_offset + uid;
    }
    auto* self = pair_at(args.rank);
    __hip_atomic_store(self, generation | bits, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(self + 1, generation | id_bits, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    float best_val = 0.0f;
    int32_t best_id = 0;
    for (uint32_t r = 0u; r < args.num_ranks; ++r) {
        auto* pair = pair_at(r);
        uint64_t value, token;
        for (;;) {
            value = __hip_atomic_load(pair, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            token = __hip_atomic_load(pair + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            if (::shelf::runtime::mtp_sharded_argmax_pair_ready(value, token, generation)) break;
            if (args.aborted && __hip_atomic_load(
                    args.aborted, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) return;
            __builtin_amdgcn_s_sleep(2);
        }
        if (tid < args.count) {
            const float v = __uint_as_float(static_cast<uint32_t>(value));
            const int32_t id = static_cast<int32_t>(static_cast<uint32_t>(token));
            if (r == 0u) {
                best_val = v;
                best_id = id;
            } else {
                const bool best_nan = isnan(best_val);
                const bool cur_nan = isnan(v);
                if ((best_nan && (!cur_nan || id < best_id)) ||
                    (!cur_nan && (v > best_val || (v == best_val && id < best_id)))) {
                    best_val = v;
                    best_id = id;
                }
            }
        }
    }
    if (tid < args.count) {
        if (args.step_tokens_out != nullptr) args.step_tokens_out[tid] = best_id;
        if (args.proposals_out != nullptr) args.proposals_out[tid] = best_id;
    }
}

}

Status launch_mtp_restore_spec_state_batch(
    const MtpRestoreSpecStateBatchArgs& args,
    hipStream_t stream) {
    if (args.count == 0u) return Status::make_ok();
    if (args.count > kMtpBatchOpMaxEntries) {
        return Status::out_of_range(
            "launch_mtp_restore_spec_state_batch: count exceeds batch limit",
            __FILE__, __LINE__);
    }
    const uint32_t qsa_states =
        (args.qsa_partial_base != nullptr && args.qsa_hist_partial != nullptr &&
         args.qsa_pool_count_base != nullptr && args.qsa_partial_count_base != nullptr &&
         args.qsa_hist_counts != nullptr && args.qsa_partial_elems != 0u)
            ? args.qsa_num_states
            : 0u;
    const uint32_t ple_states =
        (args.ple_base != nullptr && args.ple_hist_store != nullptr &&
         args.ple_history_elems != 0u)
            ? args.ple_num_states
            : 0u;
    const uint32_t total_states = qsa_states + ple_states;
    if (total_states == 0u) return Status::make_ok();

    MtpRestoreSpecStateBatchArgs normalized = args;
    normalized.qsa_num_states = qsa_states;
    normalized.ple_num_states = ple_states;

    hipLaunchKernelGGL(
        shelf_mtp_restore_spec_state_batch_kernel,
        dim3(total_states, normalized.count),
        dim3(256u),
        0u,
        stream,
        normalized);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error(
            "shelf_mtp_restore_spec_state_batch_kernel",
            hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status launch_mtp_depth_handoff(
    const MtpDepthHandoffArgs& args,
    hipStream_t stream) {
    if (args.count == 0u) return Status::make_ok();
    if (args.count > kMtpBatchOpMaxEntries) {
        return Status::out_of_range(
            "launch_mtp_depth_handoff: count exceeds batch limit",
            __FILE__, __LINE__);
    }
    hipLaunchKernelGGL(
        shelf_mtp_depth_handoff_kernel,
        dim3(args.count),
        dim3(256u),
        0u,
        stream,
        args);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error(
            "shelf_mtp_depth_handoff_kernel",
            hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status launch_mtp_sharded_argmax_handoff(
    const MtpShardedArgmaxHandoffArgs& args,
    hipStream_t stream) {
    if (args.count == 0u) return Status::make_ok();
    if (args.count > kMtpShardedArgmaxMaxRows) {
        return Status::out_of_range(
            "launch_mtp_sharded_argmax_handoff: count exceeds batch limit",
            __FILE__, __LINE__);
    }
    if (args.num_ranks == 0u || args.num_ranks > kMtpMaxShardedRanks ||
        args.rank >= args.num_ranks) {
        return Status::out_of_range(
            "launch_mtp_sharded_argmax_handoff: rank out of range",
            __FILE__, __LINE__);
    }
    if (args.local_sampled == nullptr || args.local_logits == nullptr ||
        args.local_vocab == 0u ||
        static_cast<uint64_t>(args.local_offset) + args.local_vocab > uint64_t{INT32_MAX} + 1u ||
        args.logits_row_stride < args.local_vocab ||
        args.shared_pairs == nullptr) {
        return Status::invalid_argument(
            "launch_mtp_sharded_argmax_handoff: missing arguments",
            __FILE__, __LINE__);
    }
    hipLaunchKernelGGL(
        shelf_mtp_sharded_argmax_handoff_kernel,
        dim3(1u),
        dim3(kMtpShardedArgmaxMaxRows),
        0u,
        stream,
        args);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error(
            "shelf_mtp_sharded_argmax_handoff_kernel",
            hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

#if defined(SHELF_GPU_MCU_HSACO)
namespace {

__device__ __forceinline__ void mtp_kv_copy_token_layer(
    const ::shelf::runtime::gpu_mcu::McuMtpRollbackArgs* a,
    uint32_t layer_idx,
    uint32_t src_pos,
    uint32_t dst_pos,
    uint32_t tid) noexcept {
    if (a == nullptr || a->kv_block_table == nullptr || a->kv_k_pool == nullptr ||
        a->kv_v_pool == nullptr || a->kv_copy_page_tokens == 0u ||
        layer_idx >= a->kv_copy_num_layers || src_pos == dst_pos) {
        return;
    }
    const uint32_t pt = a->kv_copy_page_tokens;
    const uint32_t src_pg = src_pos / pt;
    const uint32_t src_tok = src_pos % pt;
    const uint32_t dst_pg = dst_pos / pt;
    const uint32_t dst_tok = dst_pos % pt;
    if (src_pg >= a->kv_block_table_stride || dst_pg >= a->kv_block_table_stride) return;
    const uint32_t* bt = a->kv_block_table + static_cast<size_t>(a->slot) * a->kv_block_table_stride;
    const uint32_t src_phys = bt[src_pg];
    const uint32_t dst_phys = bt[dst_pg];
    if (src_phys >= a->kv_copy_num_pages || dst_phys >= a->kv_copy_num_pages) return;
    const uint32_t kvh = a->kv_copy_kv_heads;
    const uint32_t num_pages = a->kv_copy_num_pages;
    if (a->kv_copy_dtype == 1u) {
        const size_t lbase = static_cast<size_t>(layer_idx) * num_pages;
        for (uint32_t h = 0u; h < kvh; ++h) {
            const size_t s_si = ((lbase + src_phys) * pt + src_tok) * kvh + h;
            const size_t d_si = ((lbase + dst_phys) * pt + dst_tok) * kvh + h;
            a->kv_k_pool[d_si * 256u + tid] = a->kv_k_pool[s_si * 256u + tid];
            a->kv_v_pool[d_si * 256u + tid] = a->kv_v_pool[s_si * 256u + tid];
            if (tid == 0u) {
                if (a->kv_k_scales != nullptr) a->kv_k_scales[d_si] = a->kv_k_scales[s_si];
                if (a->kv_v_scales != nullptr) a->kv_v_scales[d_si] = a->kv_v_scales[s_si];
            }
        }
    } else if (a->kv_copy_dtype == 0u) {
        auto* kp = reinterpret_cast<uint16_t*>(a->kv_k_pool);
        auto* vp = reinterpret_cast<uint16_t*>(a->kv_v_pool);
        const size_t lbase = static_cast<size_t>(layer_idx) * a->kv_bf16_elems_per_layer;
        const size_t s_base = lbase + static_cast<size_t>(src_phys) * a->kv_bf16_elems_per_page +
            static_cast<size_t>(src_tok) * a->kv_bf16_elems_per_token;
        const size_t d_base = lbase + static_cast<size_t>(dst_phys) * a->kv_bf16_elems_per_page +
            static_cast<size_t>(dst_tok) * a->kv_bf16_elems_per_token;
        for (uint32_t h = 0u; h < kvh; ++h) {
            kp[d_base + static_cast<size_t>(h) * 256u + tid] =
                kp[s_base + static_cast<size_t>(h) * 256u + tid];
            vp[d_base + static_cast<size_t>(h) * 256u + tid] =
                vp[s_base + static_cast<size_t>(h) * 256u + tid];
        }
    } else if (a->kv_copy_dtype == 2u) {
        const uint32_t kb = a->kv_copy_k_bytes;
        const uint32_t vb = a->kv_copy_v_bytes != 0u ? a->kv_copy_v_bytes : 136u;
        const size_t lbase = static_cast<size_t>(layer_idx) * num_pages;
        for (uint32_t h = 0u; h < kvh; ++h) {
            const size_t s_gv = ((lbase + src_phys) * pt + src_tok) * kvh + h;
            const size_t d_gv = ((lbase + dst_phys) * pt + dst_tok) * kvh + h;
            for (uint32_t b = tid; b < kb; b += 256u) {
                a->kv_k_pool[d_gv * kb + b] = a->kv_k_pool[s_gv * kb + b];
            }
            for (uint32_t b = tid; b < vb; b += 256u) {
                a->kv_v_pool[d_gv * vb + b] = a->kv_v_pool[s_gv * vb + b];
            }
        }
    }
}

__device__ __forceinline__ void mtp_qsa_commit_tree_layer(
    const ::shelf::runtime::gpu_mcu::McuMtpRollbackArgs* a,
    uint32_t state_idx,
    uint32_t tid) noexcept {
    __shared__ float s_red[256];
    __shared__ float s_norm[128];
    if (a == nullptr || a->qsa_partial_base == nullptr || a->qsa_hist_partial == nullptr ||
        a->qsa_pool_count_base == nullptr || a->qsa_partial_count_base == nullptr ||
        a->qsa_pooled_base == nullptr || state_idx >= 16u ||
        a->qsa_idx_k_norm[state_idx] == nullptr || a->qsa_compress_ratio == 0u ||
        a->tree_commit_count == 0u) {
        return;
    }
    const uint32_t slot = a->slot;
    const uint32_t ratio = a->qsa_compress_ratio;
    const uint32_t elems = a->qsa_partial_elems;
    uint16_t* partial = a->qsa_partial_base +
        static_cast<uint64_t>(slot) * a->qsa_partial_slot_stride +
        static_cast<uint64_t>(state_idx) * a->qsa_partial_layer_stride;
    const uint64_t count_off =
        static_cast<uint64_t>(slot) * a->qsa_count_slot_stride +
        static_cast<uint64_t>(state_idx) * a->qsa_count_layer_stride;
    uint32_t pool_cnt = a->qsa_pool_count_base[count_off];
    uint32_t part_cnt = a->qsa_partial_count_base[count_off];
    const uint32_t count = a->tree_commit_count < 3u ? a->tree_commit_count : 3u;
    const ::shelf::bf16_t* kw = a->qsa_idx_k_norm[state_idx];

    for (uint32_t step = 0u; step < count; ++step) {
        const uint32_t node = a->tree_commit_nodes[step];
        const uint32_t ps = a->tree_commit_base_pos + step;
        const uint16_t* src_k = a->qsa_hist_partial +
            static_cast<uint64_t>(state_idx) * a->qsa_hist_partial_state_stride +
            static_cast<uint64_t>(node) * elems;
        if (tid < 128u) {
            partial[static_cast<uint64_t>(part_cnt) * 128u + tid] = src_k[tid];
        }
        ++part_cnt;
        __syncthreads();
        if (part_cnt == ratio) {
            float mean = 0.0f;
            if (tid < 128u) {
                for (uint32_t i = 0u; i < ratio; ++i) {
                    const uint16_t bits = partial[static_cast<uint64_t>(i) * 128u + tid];
                    mean += __uint_as_float(static_cast<uint32_t>(bits) << 16u);
                }
                mean /= static_cast<float>(ratio);
            }
            s_red[tid] = (tid < 128u) ? (mean * mean) : 0.0f;
            __syncthreads();
            for (uint32_t st = 128u; st > 0u; st >>= 1u) {
                if (tid < st) s_red[tid] += s_red[tid + st];
                __syncthreads();
            }
            const float inv = detail::qsa::qsa_pooled_key_inv_rms(
                s_red[0], 128u, kQsaKeyCacheEps);
            const float k_normed = tid < 128u
                ? detail::qsa::qsa_pooled_key_norm_elem(mean, inv, kw, tid)
                : 0.0f;
            if (tid < 128u) s_norm[tid] = k_normed;
            __syncthreads();
            if (pool_cnt < a->qsa_max_blocks) {
                float val = 0.0f;
                if (tid < 128u) {
                    if (tid < 64u) {
                        const uint32_t start = ps >= (ratio - 1u) ? (ps - (ratio - 1u)) : 0u;
                        const uint32_t j = tid & 31u;
                        const float freq = (a->rope_has_inv_freq != 0u && a->rope_inv_freq != nullptr)
                            ? static_cast<float>(a->rope_inv_freq[j])
                            : powf(a->rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                        const float angle = static_cast<float>(start) * freq;
                        const float c = cosf(angle);
                        const float fsn = sinf(angle);
                        val = tid < 32u
                            ? (s_norm[tid] * c - s_norm[tid + 32u] * fsn)
                            : (s_norm[tid] * c + s_norm[tid - 32u] * fsn);
                    } else {
                        val = k_normed;
                    }
                }
                const uint64_t blk_idx =
                    (static_cast<uint64_t>(slot) * a->qsa_num_states + state_idx) *
                        a->qsa_max_blocks + pool_cnt;
                if (a->qsa_index_dtype == detail::qsa::kQsaIndexBf16) {
                    if (tid < 128u) {
                        a->qsa_pooled_base[blk_idx * 128u + tid] = detail::qsa::bf16_from(val);
                    }
                } else {
                    const float fv = isfinite(val) ? val : 0.0f;
                    s_red[tid] = tid < 128u ? fabsf(fv) : 0.0f;
                    __syncthreads();
                    for (uint32_t st = 128u; st > 0u; st >>= 1u) {
                        if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
                        __syncthreads();
                    }
                    if (tid < 128u) {
                        uint16_t scale_bits = 0u;
                        float inv_scale = 1.0f;
                        detail::qsa::qsa_make_fp16_scale(s_red[0], scale_bits, inv_scale);
                        uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(a->qsa_pooled_base) + blk_idx * 128u;
                        dst_u8[tid] = detail::qsa::qsa_encode_int8(fv * inv_scale);
                        if (tid == 0u && a->qsa_pooled_scales_base != nullptr) {
                            a->qsa_pooled_scales_base[blk_idx] = scale_bits;
                        }
                    }
                }
                ++pool_cnt;
                if (a->qsa_coarse_base != nullptr && (pool_cnt & 15u) == 0u) {
                    const uint32_t cg = (pool_cnt >> 4u) - 1u;
                    if (cg < a->qsa_max_coarse_blocks) {
                        __threadfence_block();
                        __syncthreads();
                        if (tid < 128u) {
                            const uint64_t pooled_elem_off =
                                static_cast<uint64_t>(slot) * a->qsa_pooled_slot_stride +
                                static_cast<uint64_t>(state_idx) * a->qsa_pooled_layer_stride;
                            const ::shelf::bf16_t* pooled = a->qsa_index_dtype == detail::qsa::kQsaIndexBf16
                                ? (a->qsa_pooled_base + pooled_elem_off)
                                : reinterpret_cast<const ::shelf::bf16_t*>(
                                      reinterpret_cast<const uint8_t*>(a->qsa_pooled_base) + pooled_elem_off);
                            const uint16_t* scales_layer = a->qsa_pooled_scales_base != nullptr
                                ? (a->qsa_pooled_scales_base +
                                   (static_cast<uint64_t>(slot) * a->qsa_num_states + state_idx) *
                                       a->qsa_max_blocks)
                                : nullptr;
                            ::shelf::bf16_t* coarse_layer = a->qsa_coarse_base +
                                static_cast<uint64_t>(slot) * a->qsa_coarse_slot_stride +
                                static_cast<uint64_t>(state_idx) * a->qsa_coarse_layer_stride;
                            const uint32_t b0 = cg << 4u;
                            float kmax = detail::qsa::qsa_load_pooled_elem(
                                pooled, scales_layer, b0, 128u, a->qsa_index_dtype, tid);
                            float kmin = kmax;
                            for (uint32_t bi = 1u; bi < 16u; ++bi) {
                                const float kv = detail::qsa::qsa_load_pooled_elem(
                                    pooled, scales_layer, b0 + bi, 128u, a->qsa_index_dtype, tid);
                                kmax = fmaxf(kmax, kv);
                                kmin = fminf(kmin, kv);
                            }
                            ::shelf::bf16_t* cdst = coarse_layer + static_cast<uint64_t>(cg) * 256u;
                            cdst[tid] = detail::qsa::bf16_from(kmax);
                            cdst[128u + tid] = detail::qsa::bf16_from(kmin);
                        }
                    }
                }
            }
            part_cnt = 0u;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        a->qsa_partial_count_base[count_off] = part_cnt;
        a->qsa_pool_count_base[count_off] = pool_cnt;
    }
}

}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_mtp_rollback_fused(
    const ::shelf::runtime::gpu_mcu::McuMtpRollbackArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t bx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (bx < 48u) {
        if (a->gdn_conv_base != nullptr && a->gdn_hist_conv_base != nullptr &&
            a->gdn_conv_slot_stride != 0u) {
            const uint64_t n = a->gdn_conv_slot_stride;
            auto* dst = reinterpret_cast<uint16_t*>(
                a->gdn_conv_base + static_cast<uint64_t>(a->slot) * a->gdn_conv_slot_stride);
            const auto* src = reinterpret_cast<const uint16_t*>(
                a->gdn_hist_conv_base +
                static_cast<uint64_t>(a->gdn_conv_row) * a->gdn_hist_row_stride);
            const uint64_t gtid = static_cast<uint64_t>(bx) * 256u + tid;
            const uint64_t gstride = 48ull * 256ull;
            if ((n & 7u) == 0u &&
                ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
                const uint64_t n8 = n >> 3u;
                auto* d4 = reinterpret_cast<uint4*>(dst);
                const auto* s4 = reinterpret_cast<const uint4*>(src);
                for (uint64_t i = gtid; i < n8; i += gstride) {
                    d4[i] = s4[i];
                }
            } else {
                for (uint64_t i = gtid; i < n; i += gstride) {
                    dst[i] = src[i];
                }
            }
        }
    } else if (bx < 48u + a->qsa_num_states) {
        const uint32_t state_idx = bx - 48u;
        if (a->tree_commit_mode != 0u) {
            mtp_qsa_commit_tree_layer(a, state_idx, tid);
        } else if (a->qsa_partial_base != nullptr && a->qsa_hist_partial != nullptr &&
                   a->qsa_pool_count_base != nullptr && a->qsa_partial_count_base != nullptr &&
                   a->qsa_hist_counts != nullptr) {
            const uint32_t elems = a->qsa_partial_elems;
            const uint16_t* src_partial =
                a->qsa_hist_partial +
                static_cast<uint64_t>(state_idx) * a->qsa_hist_partial_state_stride +
                static_cast<uint64_t>(a->qsa_row) * elems;
            uint16_t* dst_partial =
                a->qsa_partial_base +
                static_cast<uint64_t>(a->slot) * a->qsa_partial_slot_stride +
                static_cast<uint64_t>(state_idx) * a->qsa_partial_layer_stride;
            copy_u16_vec(dst_partial, src_partial, elems, tid, 256u);
            if (tid == 0u) {
                const uint32_t* src_counts =
                    a->qsa_hist_counts +
                    static_cast<uint64_t>(state_idx) * a->qsa_hist_count_state_stride +
                    static_cast<uint64_t>(a->qsa_row) * 2u;
                const uint64_t count_off =
                    static_cast<uint64_t>(a->slot) * a->qsa_count_slot_stride +
                    static_cast<uint64_t>(state_idx) * a->qsa_count_layer_stride;
                a->qsa_pool_count_base[count_off] = src_counts[0];
                a->qsa_partial_count_base[count_off] = src_counts[1];
            }
        }
        if (a->kv_copy_pending != 0u) {
            const uint32_t cnt = a->kv_copy_count != 0u ? a->kv_copy_count : 1u;
            if (cnt >= 1u) {
                mtp_kv_copy_token_layer(a, state_idx, a->kv_copy_src_pos, a->kv_copy_dst_pos, tid);
            }
            if (cnt >= 2u) {
                __syncthreads();
                mtp_kv_copy_token_layer(a, state_idx, a->kv_copy_src_pos2, a->kv_copy_dst_pos2, tid);
            }
        }
    } else {
        const uint32_t ple_idx = bx - (48u + a->qsa_num_states);
        if (ple_idx < a->ple_num_states &&
            a->ple_base != nullptr && a->ple_hist_store != nullptr &&
            a->ple_history_elems != 0u) {
            const uint32_t elems = a->ple_history_elems;
            const uint16_t* src =
                a->ple_hist_store +
                static_cast<uint64_t>(ple_idx) * a->ple_hist_state_stride +
                static_cast<uint64_t>(a->qsa_row) * elems;
            uint16_t* dst =
                a->ple_base +
                static_cast<uint64_t>(a->slot) * a->ple_slot_stride +
                static_cast<uint64_t>(ple_idx) * a->ple_layer_stride;
            copy_u16_vec(dst, src, elems, tid, 256u);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_mtp_copy_hidden(
    const ::shelf::runtime::gpu_mcu::McuMtpCopyHiddenArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t total_bytes = a->rows * a->row_bytes;
    if (total_bytes != 0u && a->src != nullptr && a->dst != nullptr) {
        const uint32_t gtid = blockIdx.x * 256u + threadIdx.x;
        const uint32_t gstride = gridDim.x * 256u;
        copy_bytes_vec(a->dst, a->src, total_bytes, gtid, gstride);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

namespace {

namespace mcu_mw = ::shelf::runtime::gpu_mcu;
namespace smp_mw = ::shelf::runtime::gpu_mcu::sampling;

constexpr uint32_t kMwTopKCandCap = 1024u;

__device__ __forceinline__ uint32_t mwgp_tree_m13_depth(uint32_t row) noexcept {
    return row == 0u ? 0u : (row <= 3u ? 1u : 2u);
}

__device__ __forceinline__ uint32_t mwgp_tree_m13_parent(uint32_t row) noexcept {
    return row <= 3u ? 0u : (1u + (row - 4u) / 3u);
}

__device__ __forceinline__ uint32_t mwgp_load_spec_tokens(
    const mcu_mw::McuMultiWgpSamplingArgs* a,
    uint32_t row,
    int32_t* s_spec,
    uint32_t tid) noexcept {
    if (a->verify_tokens == nullptr) return 0u;
    if (a->tree_m13_mode != 0u) {
        if (row == 0u) return 0u;
        if (row <= 3u) {
            if (tid == 0u) s_spec[0] = a->verify_tokens[row];
            return 1u;
        }
        const uint32_t parent = mwgp_tree_m13_parent(row);
        if (tid == 0u) {
            s_spec[0] = a->verify_tokens[parent];
            s_spec[1] = a->verify_tokens[row];
        }
        return 2u;
    }
    const int32_t* spec_toks = a->verify_tokens + 1u;
    const uint32_t spec_cnt =
        row < mcu_mw::kMcuMultiWgpMaxRows ? row : (mcu_mw::kMcuMultiWgpMaxRows - 1u);
    if (tid < spec_cnt) s_spec[tid] = spec_toks[tid];
    return spec_cnt;
}

__device__ __forceinline__ void mwgp_part_range(
    uint32_t vocab, uint32_t parts, uint32_t part,
    uint32_t& out_beg, uint32_t& out_end) noexcept {
    const uint32_t chunks = (vocab + 255u) >> 8u;
    const uint32_t beg_c = (chunks * part) / parts;
    const uint32_t end_c = (chunks * (part + 1u)) / parts;
    out_beg = beg_c << 8u;
    out_end = end_c << 8u;
    if (out_end > vocab) out_end = vocab;
}

__device__ __forceinline__ float mwgp_eval_score_o1(
    uint32_t tok,
    float raw,
    const smp_mw::InWgpSamplingState* s,
    bool has_presence,
    uint32_t bword,
    uint32_t lane,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    bool& out_pres) noexcept {
    out_pres = false;
    if (!smp_mw::in_wgp_is_finite_f32(raw)) return -INFINITY;
    if (!has_presence) return raw;
    const int32_t itok = static_cast<int32_t>(tok);
    bool present = ((bword >> lane) & 1u) != 0u;
    if (!present && spec_count > 0u && spec_tokens != nullptr) {
        for (uint32_t i = 0u; i < spec_count; ++i) {
            if (itok == spec_tokens[i]) {
                present = true;
                break;
            }
        }
    }
    if (!present) return raw;
    out_pres = true;
    const float sc = smp_mw::apply_presence_freq_rep_penalties(raw, s->presence, true, 1u);
    return smp_mw::in_wgp_is_finite_f32(sc) ? sc : -INFINITY;
}

__device__ __forceinline__ float mwgp_eval_single_o1(
    int32_t tok,
    const float* row_base,
    const smp_mw::InWgpSamplingState* s,
    bool has_presence,
    const int32_t* spec_tokens,
    uint32_t spec_count) noexcept {
    if (tok < 0 || static_cast<uint32_t>(tok) >= s->vocab_size) return -INFINITY;
    const float raw = row_base[static_cast<uint32_t>(tok)];
    if (!smp_mw::in_wgp_is_finite_f32(raw)) return -INFINITY;
    if (!has_presence) return raw;
    const uint32_t utok = static_cast<uint32_t>(tok);
    const uint32_t widx = utok >> 5u;
    bool present = (s->presence_bitset != nullptr && widx < s->presence_bitset_words) &&
                   ((s->presence_bitset[widx] & (1u << (utok & 31u))) != 0u);
    if (!present && spec_count > 0u && spec_tokens != nullptr) {
        for (uint32_t i = 0u; i < spec_count; ++i) {
            if (tok == spec_tokens[i]) {
                present = true;
                break;
            }
        }
    }
    if (!present) return raw;
    const float sc = smp_mw::apply_presence_freq_rep_penalties(raw, s->presence, true, 1u);
    return smp_mw::in_wgp_is_finite_f32(sc) ? sc : -INFINITY;
}

__device__ __forceinline__ void mwgp_block_argmax(
    float& bv, int32_t& bi, float* s_wval, int32_t* s_wid) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int32_t oi = __shfl_xor(bi, o, 32);
        const bool o_valid = (oi != INT32_MAX) && smp_mw::in_wgp_is_finite_f32(ov);
        const bool b_valid = (bi != INT32_MAX) && smp_mw::in_wgp_is_finite_f32(bv);
        if (o_valid && (!b_valid || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        s_wval[wave] = bv;
        s_wid[wave] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = INT32_MAX;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float wv = s_wval[w];
            const int32_t wi = s_wid[w];
            if (wi == INT32_MAX || !smp_mw::in_wgp_is_finite_f32(wv)) continue;
            if (fi == INT32_MAX || wv > fv || (wv == fv && wi < fi)) {
                fv = wv;
                fi = wi;
            }
        }
        s_wval[8] = fv;
        s_wid[8] = fi;
    }
    __syncthreads();
    bv = s_wval[8];
    bi = s_wid[8];
}

__device__ __forceinline__ void mwgp_block_argmax_flags(
    float& bv, int32_t& bi, uint32_t& bf,
    float* s_wval, int32_t* s_wid, uint32_t* s_wflg) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int32_t oi = __shfl_xor(bi, o, 32);
        const uint32_t of = __shfl_xor(bf, o, 32);
        const bool o_valid = (oi != INT32_MAX) && smp_mw::in_wgp_is_finite_f32(ov);
        const bool b_valid = (bi != INT32_MAX) && smp_mw::in_wgp_is_finite_f32(bv);
        if (o_valid && (!b_valid || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
            bf = of;
        }
    }
    if (lane == 0u) {
        s_wval[wave] = bv;
        s_wid[wave] = bi;
        s_wflg[wave] = bf;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = INT32_MAX;
        uint32_t ff = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float wv = s_wval[w];
            const int32_t wi = s_wid[w];
            if (wi == INT32_MAX || !smp_mw::in_wgp_is_finite_f32(wv)) continue;
            if (fi == INT32_MAX || wv > fv || (wv == fv && wi < fi)) {
                fv = wv;
                fi = wi;
                ff = s_wflg[w];
            }
        }
        s_wval[8] = fv;
        s_wid[8] = fi;
        s_wflg[0] = ff;
    }
    __syncthreads();
    bv = s_wval[8];
    bi = s_wid[8];
    bf = s_wflg[0];
}

__device__ __forceinline__ uint32_t mwgp_block_sum_u32(uint32_t v, uint32_t* s_wcnt) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    if (lane == 0u) s_wcnt[wave] = v;
    __syncthreads();
    if (tid == 0u) {
        uint32_t tot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wcnt[w];
        s_wcnt[8] = tot;
    }
    __syncthreads();
    return s_wcnt[8];
}

__device__ __forceinline__ double mwgp_block_sum_f64(double v, double* s_wacc) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
        const uint32_t lo = __shfl_xor(static_cast<uint32_t>(bits & 0xFFFFFFFFull), o, 32);
        const uint32_t hi = __shfl_xor(static_cast<uint32_t>(bits >> 32u), o, 32);
        const uint64_t obits = (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
        v += __longlong_as_double(static_cast<long long>(obits));
    }
    if (lane == 0u) s_wacc[wave] = v;
    __syncthreads();
    if (tid == 0u) {
        double tot = 0.0;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wacc[w];
        s_wacc[8] = tot;
    }
    __syncthreads();
    return s_wacc[8];
}

}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_mtp_sample_stage1(
    const ::shelf::runtime::gpu_mcu::McuMultiWgpSamplingArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    __shared__ float s_cand_val[kMwTopKCandCap];
    __shared__ int32_t s_cand_id[kMwTopKCandCap];
    __shared__ float s_wval[9];
    __shared__ int32_t s_wid[9];
    __shared__ uint32_t s_wflg[8];
    __shared__ uint32_t s_wcnt[9];
    __shared__ uint32_t s_cand_cnt;
    __shared__ float s_lb_val;
    __shared__ int32_t s_lb_id;
    __shared__ int32_t s_spec[mcu_mw::kMcuMultiWgpMaxRows];

    const uint32_t parts = (a != nullptr && a->parts != 0u) ? a->parts : 1u;
    const uint32_t row = blockIdx.x / parts;
    const uint32_t part = blockIdx.x - row * parts;
    const uint32_t cur_rows = (a != nullptr && a->rows_ptr != nullptr) ? *a->rows_ptr : 0u;
    const bool block_active =
        (a != nullptr && a->enabled != 0u && a->sampling_state != nullptr &&
         a->scratch != nullptr && row < cur_rows && row < mcu_mw::kMcuMultiWgpMaxRows &&
         part < parts);

    if (block_active) {
        const smp_mw::InWgpSamplingState* s = a->sampling_state;
        mcu_mw::McuMultiWgpSamplingScratch* sc = a->scratch;
        const uint32_t tid = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t vocab = s->vocab_size;
        const uint32_t base_row = s->trace_rows != 0u ? s->steps_executed : 0u;
        const float* row_base = s->cand_logits + static_cast<size_t>(base_row + row) * vocab;
        const bool has_presence =
            s->presence.presence_penalty != 0.0f ||
            s->presence.frequency_penalty != 0.0f ||
            s->presence.repetition_penalty != 1.0f;
        const uint32_t* bitset = has_presence ? s->presence_bitset : nullptr;
        const uint32_t bitset_words = has_presence ? s->presence_bitset_words : 0u;
        const uint32_t spec_cnt = mwgp_load_spec_tokens(a, row, s_spec, tid);
        __syncthreads();

        uint32_t beg = 0u;
        uint32_t end = 0u;
        mwgp_part_range(vocab, parts, part, beg, end);

        if (a->mode == 0u) {
            float bv = -INFINITY;
            int32_t bi = INT32_MAX;
            uint32_t bf = 0u;
            uint32_t t_fin = 0u;
            for (uint32_t tok = beg + tid; tok < end; tok += 256u) {
                const uint32_t widx = tok >> 5u;
                const uint32_t bw = (bitset != nullptr && widx < bitset_words) ? bitset[widx] : 0u;
                bool phit = false;
                const float v = mwgp_eval_score_o1(
                    tok, row_base[tok], s, has_presence, bw, lane, s_spec, spec_cnt, phit);
                if (smp_mw::in_wgp_is_finite_f32(v)) {
                    ++t_fin;
                    if (bi == INT32_MAX || v > bv || (v == bv && static_cast<int32_t>(tok) < bi)) {
                        bv = v;
                        bi = static_cast<int32_t>(tok);
                        bf = phit ? 1u : 0u;
                    }
                }
            }
            mwgp_block_argmax_flags(bv, bi, bf, s_wval, s_wid, s_wflg);
            const uint32_t tot_fin = mwgp_block_sum_u32(t_fin, s_wcnt);
            if (tid == 0u) {
                sc->part_lmax[row][part] = bv;
                sc->part_lmax_id[row][part] = bi;
                sc->part_lmax_flags[row][part] = bf;
                sc->part_finite[row][part] = tot_fin;
            }
        } else if (a->mode == 1u) {
            const uint32_t top_k = s->stochastic.top_k;
            float t_max_v = -INFINITY;
            int32_t t_max_i = INT32_MAX;
            uint32_t t_fin = 0u;
            for (uint32_t tok = beg + tid; tok < end; tok += 256u) {
                const uint32_t widx = tok >> 5u;
                const uint32_t bw = (bitset != nullptr && widx < bitset_words) ? bitset[widx] : 0u;
                bool phit = false;
                const float v = mwgp_eval_score_o1(
                    tok, row_base[tok], s, has_presence, bw, lane, s_spec, spec_cnt, phit);
                if (smp_mw::in_wgp_is_finite_f32(v)) {
                    ++t_fin;
                    if (t_max_i == INT32_MAX || v > t_max_v ||
                        (v == t_max_v && static_cast<int32_t>(tok) < t_max_i)) {
                        t_max_v = v;
                        t_max_i = static_cast<int32_t>(tok);
                    }
                }
            }
            const uint32_t tot_fin = mwgp_block_sum_u32(t_fin, s_wcnt);
            if (tid == 0u) {
                sc->part_finite[row][part] = tot_fin;
                s_lb_val = -INFINITY;
                s_lb_id = INT32_MAX;
                s_cand_cnt = 0u;
            }
            __syncthreads();
            if (tot_fin == 0u) {
                if (tid == 0u) {
                    sc->part_topk_cnt[row][part] = 0u;
                    sc->part_topk_overflow[row][part] = 0u;
                }
            } else {
                const uint32_t eff_k = top_k < tot_fin ? top_k : tot_fin;
                float tv = t_max_v;
                int32_t ti = t_max_i;
                for (uint32_t it = 0u; it < eff_k; ++it) {
                    float gv = tv;
                    int32_t gi = ti;
                    mwgp_block_argmax(gv, gi, s_wval, s_wid);
                    if (gi == INT32_MAX) {
                        if (tid == 0u) {
                            s_lb_val = -INFINITY;
                            s_lb_id = INT32_MAX;
                        }
                        break;
                    }
                    if (it + 1u == eff_k && tid == 0u) {
                        s_lb_val = gv;
                        s_lb_id = gi;
                    }
                    if (ti == gi) {
                        tv = -INFINITY;
                        ti = INT32_MAX;
                    }
                }
                __syncthreads();
                const float lb_v = s_lb_val;
                const int32_t lb_i = s_lb_id;
                for (uint32_t tok = beg + tid; tok < end; tok += 256u) {
                    const uint32_t widx = tok >> 5u;
                    const uint32_t bw = (bitset != nullptr && widx < bitset_words) ? bitset[widx] : 0u;
                    bool phit = false;
                    const float v = mwgp_eval_score_o1(
                        tok, row_base[tok], s, has_presence, bw, lane, s_spec, spec_cnt, phit);
                    if (smp_mw::in_wgp_is_finite_f32(v) &&
                        (lb_i == INT32_MAX || v > lb_v ||
                         (v == lb_v && static_cast<int32_t>(tok) <= lb_i))) {
                        const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
                        if (pos < kMwTopKCandCap) {
                            s_cand_val[pos] = v;
                            s_cand_id[pos] = static_cast<int32_t>(tok);
                        }
                    }
                }
                __syncthreads();
                const uint32_t cand_cnt = s_cand_cnt;
                if (cand_cnt > kMwTopKCandCap) {
                    if (tid == 0u) {
                        sc->part_topk_cnt[row][part] = 0u;
                        sc->part_topk_overflow[row][part] = 1u;
                    }
                } else {
                    for (uint32_t it = 0u; it < eff_k; ++it) {
                        float bv = -INFINITY;
                        int32_t bi = INT32_MAX;
                        for (uint32_t j = tid; j < cand_cnt; j += 256u) {
                            const float v = s_cand_val[j];
                            const int32_t id = s_cand_id[j];
                            if (smp_mw::in_wgp_is_finite_f32(v) &&
                                (bi == INT32_MAX || v > bv || (v == bv && id < bi))) {
                                bv = v;
                                bi = id;
                            }
                        }
                        mwgp_block_argmax(bv, bi, s_wval, s_wid);
                        if (tid == 0u) {
                            sc->part_topk_val[row][part][it] = bv;
                            sc->part_topk_id[row][part][it] = bi;
                        }
                        for (uint32_t j = tid; j < cand_cnt; j += 256u) {
                            if (s_cand_id[j] == bi) s_cand_val[j] = -INFINITY;
                        }
                        __syncthreads();
                    }
                    if (tid == 0u) {
                        sc->part_topk_cnt[row][part] = eff_k;
                        sc->part_topk_overflow[row][part] = 0u;
                    }
                }
            }
        } else {
            float bv = -INFINITY;
            int32_t bi = INT32_MAX;
            uint32_t t_fin = 0u;
            for (uint32_t tok = beg + tid; tok < end; tok += 256u) {
                const uint32_t widx = tok >> 5u;
                const uint32_t bw = (bitset != nullptr && widx < bitset_words) ? bitset[widx] : 0u;
                bool phit = false;
                const float v = mwgp_eval_score_o1(
                    tok, row_base[tok], s, has_presence, bw, lane, s_spec, spec_cnt, phit);
                if (smp_mw::in_wgp_is_finite_f32(v)) {
                    ++t_fin;
                    if (bi == INT32_MAX || v > bv || (v == bv && static_cast<int32_t>(tok) < bi)) {
                        bv = v;
                        bi = static_cast<int32_t>(tok);
                    }
                }
            }
            mwgp_block_argmax(bv, bi, s_wval, s_wid);
            const uint32_t tot_fin = mwgp_block_sum_u32(t_fin, s_wcnt);
            if (tid == 0u) {
                sc->part_lmax[row][part] = bv;
                sc->part_lmax_id[row][part] = bi;
                sc->part_finite[row][part] = tot_fin;
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_mtp_sample_stage2(
    const ::shelf::runtime::gpu_mcu::McuMultiWgpSamplingArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    __shared__ float s_wval[9];
    __shared__ int32_t s_wid[9];
    __shared__ uint32_t s_wcnt[9];
    __shared__ double s_wacc[9];
    __shared__ int32_t s_spec[mcu_mw::kMcuMultiWgpMaxRows];

    const uint32_t parts = (a != nullptr && a->parts != 0u) ? a->parts : 1u;
    const uint32_t row = blockIdx.x / parts;
    const uint32_t part = blockIdx.x - row * parts;
    const uint32_t cur_rows = (a != nullptr && a->rows_ptr != nullptr) ? *a->rows_ptr : 0u;
    const bool block_active =
        (a != nullptr && a->enabled != 0u && a->mode == 2u && a->sampling_state != nullptr &&
         a->scratch != nullptr && row < cur_rows && row < mcu_mw::kMcuMultiWgpMaxRows &&
         part < parts);

    if (block_active) {
        const smp_mw::InWgpSamplingState* s = a->sampling_state;
        mcu_mw::McuMultiWgpSamplingScratch* sc = a->scratch;
        const uint32_t tid = threadIdx.x;
        const uint32_t lane = tid & 31u;

        float lmax = (tid < parts) ? sc->part_lmax[row][tid] : -INFINITY;
        int32_t lmax_id = (tid < parts) ? sc->part_lmax_id[row][tid] : INT32_MAX;
        const uint32_t fin_in = (tid < parts) ? sc->part_finite[row][tid] : 0u;
        mwgp_block_argmax(lmax, lmax_id, s_wval, s_wid);
        const uint32_t total_finite = mwgp_block_sum_u32(fin_in, s_wcnt);

        if (total_finite == 0u || lmax_id == INT32_MAX || !smp_mw::in_wgp_is_finite_f32(lmax)) {
            if (tid == 0u) {
                sc->part_z[row][part] = 0.0;
                for (uint32_t att = 0u; att < mcu_mw::kMcuMultiWgpGumbelAttempts; ++att) {
                    sc->part_gval[row][att][part] = -INFINITY;
                    sc->part_gid[row][att][part] = INT32_MAX;
                }
            }
        } else {
            const uint32_t vocab = s->vocab_size;
            const float temp = s->stochastic.temperature;
            const bool compute_z = (s->stochastic.top_k == 0u && s->stochastic.top_p < 1.0f);
            const uint32_t base_row = s->trace_rows != 0u ? s->steps_executed : 0u;
            const float* row_base = s->cand_logits + static_cast<size_t>(base_row + row) * vocab;
            const bool has_presence =
                s->presence.presence_penalty != 0.0f ||
                s->presence.frequency_penalty != 0.0f ||
                s->presence.repetition_penalty != 1.0f;
            const uint32_t* bitset = has_presence ? s->presence_bitset : nullptr;
            const uint32_t bitset_words = has_presence ? s->presence_bitset_words : 0u;
            const uint32_t spec_cnt = mwgp_load_spec_tokens(a, row, s_spec, tid);
            __syncthreads();

            const uint64_t row_sidx = s->stochastic.sample_index +
                static_cast<uint64_t>(a->tree_m13_mode != 0u ? mwgp_tree_m13_depth(row) : row);
            uint64_t att_base[mcu_mw::kMcuMultiWgpGumbelAttempts];
#pragma unroll
            for (uint32_t att = 0u; att < mcu_mw::kMcuMultiWgpGumbelAttempts; ++att) {
                att_base[att] = smp_mw::in_wgp_rng_attempt_base(s->stochastic.seed, row_sidx, att);
            }

            uint32_t beg = 0u;
            uint32_t end = 0u;
            mwgp_part_range(vocab, parts, part, beg, end);

            double z_local = 0.0;
            float bg[mcu_mw::kMcuMultiWgpGumbelAttempts];
            int32_t bi[mcu_mw::kMcuMultiWgpGumbelAttempts];
#pragma unroll
            for (uint32_t att = 0u; att < mcu_mw::kMcuMultiWgpGumbelAttempts; ++att) {
                bg[att] = -INFINITY;
                bi[att] = INT32_MAX;
            }

            for (uint32_t tok = beg + tid; tok < end; tok += 256u) {
                const uint32_t widx = tok >> 5u;
                const uint32_t bw = (bitset != nullptr && widx < bitset_words) ? bitset[widx] : 0u;
                bool phit = false;
                const float v = mwgp_eval_score_o1(
                    tok, row_base[tok], s, has_presence, bw, lane, s_spec, spec_cnt, phit);
                if (!smp_mw::in_wgp_is_finite_f32(v)) continue;
                const float scaled = (v - lmax) / temp;
                if (compute_z) {
                    z_local += static_cast<double>(::expf(scaled));
                }
                const int32_t itok = static_cast<int32_t>(tok);
#pragma unroll
                for (uint32_t att = 0u; att < mcu_mw::kMcuMultiWgpGumbelAttempts; ++att) {
                    const float u = smp_mw::in_wgp_uniform_from_base(att_base[att], tok);
                    const float g = scaled + smp_mw::in_wgp_gumbel(u);
                    if (smp_mw::in_wgp_is_finite_f32(g) &&
                        (bi[att] == INT32_MAX || g > bg[att] || (g == bg[att] && itok < bi[att]))) {
                        bg[att] = g;
                        bi[att] = itok;
                    }
                }
            }

            const double z_part = compute_z ? mwgp_block_sum_f64(z_local, s_wacc) : 0.0;
            if (tid == 0u) sc->part_z[row][part] = z_part;
#pragma unroll
            for (uint32_t att = 0u; att < mcu_mw::kMcuMultiWgpGumbelAttempts; ++att) {
                mwgp_block_argmax(bg[att], bi[att], s_wval, s_wid);
                if (tid == 0u) {
                    sc->part_gval[row][att][part] = bg[att];
                    sc->part_gid[row][att][part] = bi[att];
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_mtp_sample_stage3(
    const ::shelf::runtime::gpu_mcu::McuMultiWgpSamplingArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    __shared__ float s_wval[9];
    __shared__ int32_t s_wid[9];
    __shared__ uint32_t s_wcnt[9];
    __shared__ double s_wacc[9];
    __shared__ int32_t s_cand_id[mcu_mw::kMcuMultiWgpGumbelAttempts];
    __shared__ float s_cand_logit[mcu_mw::kMcuMultiWgpGumbelAttempts];
    __shared__ uint32_t s_active_mask;
    __shared__ float s_min_active_logit;
    __shared__ int32_t s_spec[mcu_mw::kMcuMultiWgpMaxRows];

    const uint32_t parts = (a != nullptr && a->parts != 0u) ? a->parts : 1u;
    const uint32_t row = blockIdx.x / parts;
    const uint32_t part = blockIdx.x - row * parts;
    const uint32_t cur_rows = (a != nullptr && a->rows_ptr != nullptr) ? *a->rows_ptr : 0u;
    const bool block_active =
        (a != nullptr && a->enabled != 0u && a->mode == 2u && a->sampling_state != nullptr &&
         a->scratch != nullptr && row < cur_rows && row < mcu_mw::kMcuMultiWgpMaxRows &&
         part < parts);

    if (block_active) {
        const smp_mw::InWgpSamplingState* s = a->sampling_state;
        mcu_mw::McuMultiWgpSamplingScratch* sc = a->scratch;
        const uint32_t tid = threadIdx.x;
        const uint32_t lane = tid & 31u;

        float lmax = (tid < parts) ? sc->part_lmax[row][tid] : -INFINITY;
        int32_t lmax_id = (tid < parts) ? sc->part_lmax_id[row][tid] : INT32_MAX;
        const uint32_t fin_in = (tid < parts) ? sc->part_finite[row][tid] : 0u;
        mwgp_block_argmax(lmax, lmax_id, s_wval, s_wid);
        const uint32_t total_finite = mwgp_block_sum_u32(fin_in, s_wcnt);

        const uint32_t vocab = s->vocab_size;
        const float temp = s->stochastic.temperature;
        const float min_p = s->stochastic.min_p;
        const bool need_better = (s->stochastic.top_k > 0u || s->stochastic.top_p < 1.0f);
        const uint32_t base_row = s->trace_rows != 0u ? s->steps_executed : 0u;
        const float* row_base = s->cand_logits + static_cast<size_t>(base_row + row) * vocab;
        const bool has_presence =
            s->presence.presence_penalty != 0.0f ||
            s->presence.frequency_penalty != 0.0f ||
            s->presence.repetition_penalty != 1.0f;
        const uint32_t* bitset = has_presence ? s->presence_bitset : nullptr;
        const uint32_t bitset_words = has_presence ? s->presence_bitset_words : 0u;
        const uint32_t spec_cnt = mwgp_load_spec_tokens(a, row, s_spec, tid);
        __syncthreads();

        for (uint32_t att = 0u; att < mcu_mw::kMcuMultiWgpGumbelAttempts; ++att) {
            float gv = (tid < parts) ? sc->part_gval[row][att][tid] : -INFINITY;
            int32_t gi = (tid < parts) ? sc->part_gid[row][att][tid] : INT32_MAX;
            mwgp_block_argmax(gv, gi, s_wval, s_wid);
            if (tid == 0u) s_cand_id[att] = gi;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t amask = 0u;
            float min_l = INFINITY;
            for (uint32_t att = 0u; att < mcu_mw::kMcuMultiWgpGumbelAttempts; ++att) {
                const int32_t cid = s_cand_id[att];
                float clog = -INFINITY;
                if (cid != INT32_MAX && total_finite > 0u && smp_mw::in_wgp_is_finite_f32(lmax)) {
                    clog = mwgp_eval_single_o1(cid, row_base, s, has_presence, s_spec, spec_cnt);
                    const float cw = ::expf((clog - lmax) / temp);
                    if (smp_mw::in_wgp_is_finite_f32(clog) && (min_p <= 0.0f || cw >= min_p)) {
                        amask |= (1u << att);
                        if (clog < min_l) min_l = clog;
                    }
                }
                s_cand_logit[att] = clog;
                if (part == 0u) {
                    sc->row_cand_id[row][att] = cid;
                    sc->row_cand_logit[row][att] = clog;
                }
            }
            s_active_mask = amask;
            s_min_active_logit = min_l;
        }
        __syncthreads();

        const uint32_t active_mask = s_active_mask;
        const float min_active_logit = s_min_active_logit;
        if (need_better && active_mask != 0u && total_finite > 0u &&
            smp_mw::in_wgp_is_finite_f32(lmax)) {
            uint32_t beg = 0u;
            uint32_t end = 0u;
            mwgp_part_range(vocab, parts, part, beg, end);

            uint32_t bc[mcu_mw::kMcuMultiWgpGumbelAttempts] = {0u, 0u, 0u, 0u};
            double bm[mcu_mw::kMcuMultiWgpGumbelAttempts] = {0.0, 0.0, 0.0, 0.0};
            const int32_t cid0 = s_cand_id[0];
            const int32_t cid1 = s_cand_id[1];
            const int32_t cid2 = s_cand_id[2];
            const int32_t cid3 = s_cand_id[3];
            const float cl0 = s_cand_logit[0];
            const float cl1 = s_cand_logit[1];
            const float cl2 = s_cand_logit[2];
            const float cl3 = s_cand_logit[3];

            for (uint32_t tok = beg + tid; tok < end; tok += 256u) {
                const uint32_t widx = tok >> 5u;
                const uint32_t bw = (bitset != nullptr && widx < bitset_words) ? bitset[widx] : 0u;
                bool phit = false;
                const float v = mwgp_eval_score_o1(
                    tok, row_base[tok], s, has_presence, bw, lane, s_spec, spec_cnt, phit);
                if (!smp_mw::in_wgp_is_finite_f32(v) || v < min_active_logit) continue;
                const double w = static_cast<double>(::expf((v - lmax) / temp));
                const int32_t itok = static_cast<int32_t>(tok);
                if ((active_mask & 1u) != 0u && (v > cl0 || (v == cl0 && itok < cid0))) {
                    ++bc[0]; bm[0] += w;
                }
                if ((active_mask & 2u) != 0u && (v > cl1 || (v == cl1 && itok < cid1))) {
                    ++bc[1]; bm[1] += w;
                }
                if ((active_mask & 4u) != 0u && (v > cl2 || (v == cl2 && itok < cid2))) {
                    ++bc[2]; bm[2] += w;
                }
                if ((active_mask & 8u) != 0u && (v > cl3 || (v == cl3 && itok < cid3))) {
                    ++bc[3]; bm[3] += w;
                }
            }
#pragma unroll
            for (uint32_t att = 0u; att < mcu_mw::kMcuMultiWgpGumbelAttempts; ++att) {
                const uint32_t btot = mwgp_block_sum_u32(bc[att], s_wcnt);
                const double mtot = mwgp_block_sum_f64(bm[att], s_wacc);
                if (tid == 0u) {
                    sc->part_bc[row][att][part] = btot;
                    sc->part_bm[row][att][part] = mtot;
                }
            }
        } else {
            if (tid < mcu_mw::kMcuMultiWgpGumbelAttempts) {
                sc->part_bc[row][tid][part] = 0u;
                sc->part_bm[row][tid][part] = 0.0;
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}
#endif

}
