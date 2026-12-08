#include <shelf/kernels/fused/mtp_batch_ops.h>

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

}
