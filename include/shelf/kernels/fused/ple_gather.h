#pragma once

#include <shelf/core/memory/types.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kPleGatherMaxCodebook = 32u;

enum class PleGatherFormat : uint32_t {
    Ngram = 0u,
    Fp8E4M3 = 1u,
};

struct PleGatherNgramHead {
    const uint8_t* codes = nullptr;
    const uint8_t* scales = nullptr;
    uint64_t rows = 0u;
    uint32_t row_bytes = 0u;
    uint32_t interleaved_stride = 0u;
    uint32_t bits = 0u;
    uint32_t scale_bytes = 0u;
    float codebook[kPleGatherMaxCodebook]{};
};

inline constexpr uint32_t ple_gather_ngram_row_bytes(uint32_t row_width, uint32_t bits) noexcept {
    return static_cast<uint32_t>((static_cast<uint64_t>(row_width) * bits + 7u) / 8u);
}

inline constexpr uint32_t ple_gather_ngram_scale_bytes(uint32_t row_width, uint32_t bits) noexcept {
    return bits == 6u ? ((row_width / 32u + (row_width % 32u != 0u)) * 2u) : 2u;
}

inline constexpr uint32_t ple_gather_ngram_interleaved_stride(uint32_t row_width, uint32_t bits) noexcept {
    return ple_gather_ngram_row_bytes(row_width, bits) +
           ple_gather_ngram_scale_bytes(row_width, bits);
}

struct PleGatherArgs {
    PleGatherFormat format = PleGatherFormat::Ngram;
    const PleGatherNgramHead* ngram_heads = nullptr;
    const uint8_t* fp8_table = nullptr;
    const uint16_t* fp8_head_bias_f16 = nullptr;
    float fp8_scale = 1.0f;
    uint64_t fp8_total_rows = 0u;
    const uint64_t* row_ids = nullptr;
    bf16_t* output = nullptr;
    uint32_t num_tokens = 0u;
    uint32_t head_count = 0u;
    uint32_t row_width = 0u;
    uint32_t output_row_stride = 0u;
    uint8_t all_heads_4bit = 0u;
};

hipError_t launch_ple_gather(const PleGatherArgs& args, hipStream_t stream);

inline constexpr uint32_t kPleDeviceMaxNgram = 8u;
inline constexpr uint32_t kPleDeviceMaxHeads = 32u;

struct PleDeviceHashParams {
    uint32_t ngram_size = 0u;
    uint32_t heads_per_ngram = 0u;
    uint32_t head_count = 0u;
    int32_t eos_token_id = 0;
    uint32_t local_for_ngram = 0u;
    uint32_t pad = 0u;
    int64_t layer_multipliers[kPleDeviceMaxNgram]{};
    int64_t head_vocab_sizes[kPleDeviceMaxHeads]{};
    int64_t head_offsets[kPleDeviceMaxHeads]{};
};

struct PleDeviceReqSlice {
    uint32_t token_begin = 0u;
    uint32_t num_tokens = 0u;
    uint32_t row_offset = 0u;
    uint32_t tail_count = 0u;
    int32_t tail[kPleDeviceMaxNgram]{};
};

hipError_t launch_ple_fill_row_ids_device(
    const PleDeviceHashParams& params,
    const PleDeviceReqSlice* slices_device,
    uint32_t request_count,
    const int32_t* token_ids_device,
    uint64_t* out_row_ids_device,
    hipStream_t stream);

}
