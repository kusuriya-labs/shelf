#include <shelf/kernels/fused/mtp_batch_ops.h>
#include <shelf/runtime/tp/p2p_protocol_contract.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>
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
        if (a->qsa_partial_base != nullptr && a->qsa_hist_partial != nullptr &&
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
#endif

}
