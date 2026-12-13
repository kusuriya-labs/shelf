#include <shelf/kernels/dflash2/feature_concat.h>
#include <shelf/kernels/optimized/detail/vector_io.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

using namespace ::shelf::kernel::detail;
constexpr uint32_t kConcatThreads = 256u;

namespace {

struct TapPointers {
    const bf16* values[kDFlash2MaxTargetTaps];
};

__global__ void feature_concat_kernel(
    TapPointers taps,
    uint32_t tap_features,
    uint32_t rows,
    bf16* output,
    uint32_t output_row_stride) {
    const uint32_t row = blockIdx.y;
    const uint32_t tap = blockIdx.z;
    if (row >= rows) return;

    const bf16* src = taps.values[tap];
    const bf16* src_row = src + static_cast<std::size_t>(row) * tap_features;
    bf16* dst_row = output + static_cast<std::size_t>(row) * output_row_stride +
                    static_cast<std::size_t>(tap) * tap_features;

    const uint32_t col0 = (blockIdx.x * blockDim.x + threadIdx.x) * kVec;
    if (col0 >= tap_features) return;
    if (col0 + kVec <= tap_features && aligned8(src_row + col0) && aligned8(dst_row + col0)) {
        store_bf16x4(dst_row + col0, load_bf16x4(src_row + col0));
        return;
    }
    for (uint32_t i = 0u; i < kVec; ++i) {
        const uint32_t c = col0 + i;
        if (c >= tap_features) break;
        dst_row[c] = src_row[c];
    }
}

constexpr uint32_t kConcatGatherChunk = 64u;

struct TapGatherRows {
    uint32_t src_rows[kConcatGatherChunk];
};

__global__ void feature_concat_gather_kernel(
    TapPointers taps,
    TapGatherRows map,
    uint32_t tap_features,
    uint32_t rows,
    bf16* output,
    uint32_t output_row_stride) {
    const uint32_t row = blockIdx.y;
    const uint32_t tap = blockIdx.z;
    if (row >= rows) return;

    const bf16* src = taps.values[tap];
    const bf16* src_row = src + static_cast<std::size_t>(map.src_rows[row]) * tap_features;
    bf16* dst_row = output + static_cast<std::size_t>(row) * output_row_stride +
                    static_cast<std::size_t>(tap) * tap_features;

    const uint32_t col0 = (blockIdx.x * blockDim.x + threadIdx.x) * kVec;
    if (col0 >= tap_features) return;
    if (col0 + kVec <= tap_features && aligned8(src_row + col0) && aligned8(dst_row + col0)) {
        store_bf16x4(dst_row + col0, load_bf16x4(src_row + col0));
        return;
    }
    for (uint32_t i = 0u; i < kVec; ++i) {
        const uint32_t c = col0 + i;
        if (c >= tap_features) break;
        dst_row[c] = src_row[c];
    }
}

__global__ void compact_draft_hidden_bf16_kernel(
    const bf16* input,
    bf16* output,
    const DFlash2RequestDescriptor* requests,
    uint32_t hidden_size) {
    const uint32_t req_idx = blockIdx.z;
    const uint32_t draft_idx = blockIdx.y;
    const DFlash2RequestDescriptor& req = requests[req_idx];
    if (draft_idx >= req.num_drafts) return;

    const uint32_t src_row_idx = req.row_begin + 1u + draft_idx;
    const uint32_t dst_row_idx = req.row_begin - req_idx + draft_idx;
    const bf16* src_row = input + static_cast<std::size_t>(src_row_idx) * hidden_size;
    bf16* dst_row = output + static_cast<std::size_t>(dst_row_idx) * hidden_size;

    const uint32_t col0 = (blockIdx.x * blockDim.x + threadIdx.x) * kVec;
    if (col0 >= hidden_size) return;
    if (col0 + kVec <= hidden_size && aligned8(src_row + col0) && aligned8(dst_row + col0)) {
        store_bf16x4(dst_row + col0, load_bf16x4(src_row + col0));
        return;
    }
    for (uint32_t i = 0u; i < kVec; ++i) {
        const uint32_t c = col0 + i;
        if (c >= hidden_size) break;
        dst_row[c] = src_row[c];
    }
}

}  // namespace

hipError_t launch_dflash2_feature_concat(
    const bf16_t* const* taps,
    uint32_t tap_count,
    uint32_t tap_features,
    uint32_t rows,
    bf16_t* output,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (taps == nullptr || tap_count == 0 || tap_count > kDFlash2MaxTargetTaps ||
        output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (tap_features == 0u || rows == 0u) {
        return hipSuccess;
    }
    if (output_row_stride / tap_count < tap_features) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks_x =
        (tap_features + kConcatThreads * kVec - 1u) / (kConcatThreads * kVec);
    TapPointers ptrs{};
    for (uint32_t t = 0; t < tap_count; ++t) {
        if (!taps[t]) return hipErrorInvalidValue;
        ptrs.values[t] = reinterpret_cast<const bf16*>(taps[t]);
    }
    dim3 grid(blocks_x, rows, tap_count);
    feature_concat_kernel<<<grid, kConcatThreads, 0, stream>>>(
        ptrs,
        tap_features,
        rows,
        reinterpret_cast<bf16*>(output),
        output_row_stride);
    return hipGetLastError();
}

hipError_t launch_dflash2_feature_concat_gather(
    const bf16_t* const* taps,
    uint32_t tap_count,
    uint32_t tap_features,
    const uint32_t* src_rows,
    uint32_t rows,
    bf16_t* output,
    uint32_t output_row_stride,
    hipStream_t stream) {
    if (taps == nullptr || tap_count == 0u || tap_count > kDFlash2MaxTargetTaps ||
        output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (tap_features == 0u || rows == 0u) {
        return hipSuccess;
    }
    if (src_rows == nullptr || output_row_stride / tap_count < tap_features) {
        return hipErrorInvalidValue;
    }
    TapPointers ptrs{};
    for (uint32_t t = 0u; t < tap_count; ++t) {
        if (!taps[t]) return hipErrorInvalidValue;
        ptrs.values[t] = reinterpret_cast<const bf16*>(taps[t]);
    }
    const uint32_t blocks_x =
        (tap_features + kConcatThreads * kVec - 1u) / (kConcatThreads * kVec);
    for (uint32_t offset = 0u; offset < rows; offset += kConcatGatherChunk) {
        const uint32_t chunk = (rows - offset) < kConcatGatherChunk
            ? (rows - offset) : kConcatGatherChunk;
        TapGatherRows map{};
        for (uint32_t i = 0u; i < chunk; ++i) {
            map.src_rows[i] = src_rows[offset + i];
        }
        dim3 grid(blocks_x, chunk, tap_count);
        feature_concat_gather_kernel<<<grid, kConcatThreads, 0, stream>>>(
            ptrs,
            map,
            tap_features,
            chunk,
            reinterpret_cast<bf16*>(output) + static_cast<std::size_t>(offset) * output_row_stride,
            output_row_stride);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
}

hipError_t launch_dflash2_compact_draft_hidden_bf16(
    const bf16_t* input,
    bf16_t* output,
    const DFlash2RequestDescriptor* requests,
    uint32_t request_count,
    uint32_t max_draft_rows,
    uint32_t hidden_size,
    hipStream_t stream) {
    if (input == nullptr || output == nullptr || requests == nullptr) {
        return hipErrorInvalidValue;
    }
    if (request_count == 0u || max_draft_rows == 0u || hidden_size == 0u) {
        return hipSuccess;
    }
    const uint32_t blocks_x =
        (hidden_size + kConcatThreads * kVec - 1u) / (kConcatThreads * kVec);
    dim3 grid(blocks_x, max_draft_rows, request_count);
    compact_draft_hidden_bf16_kernel<<<grid, kConcatThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(input),
        reinterpret_cast<bf16*>(output),
        requests,
        hidden_size);
    return hipGetLastError();
}

}
