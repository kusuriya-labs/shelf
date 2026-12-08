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
    float codebook[kPleGatherMaxCodebook]{};
};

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

}
