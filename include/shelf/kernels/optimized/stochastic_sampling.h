#pragma once

#include <shelf/kernels/optimized/sampling_common.h>
#include <shelf/runtime/batch/device_batch_context.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kStochasticPartitionedTopKMaxK = 64u;
inline constexpr uint32_t kStochasticPartitionedTopKMaxPartitions = 64u;

struct StochasticSamplingF32Args {
    const float* logits = nullptr;
    const ::shelf::runtime::DeviceSamplingParams* sampling = nullptr;
    int32_t* sampled_tokens = nullptr;
    uint32_t outputs = 0;
    uint32_t vocab_size = 0;
    uint32_t logits_row_stride = 0;
    uint32_t* error_word = nullptr;
    uint32_t* attempts_out = nullptr;
};

struct StochasticTopKSamplingArgs {
    const float* logits = nullptr;
    const ::shelf::runtime::DeviceSamplingParams* sampling = nullptr;
    int32_t* sampled_tokens = nullptr;
    const int32_t* top_ids = nullptr;
    const float* top_logits = nullptr;
    uint32_t outputs = 0;
    uint32_t vocab_size = 0;
    uint32_t logits_row_stride = 0;
    uint32_t top_k = 0;
    uint32_t* error_word = nullptr;
    uint32_t* attempts_out = nullptr;
    uint32_t* active_count_out = nullptr;
};

struct StochasticPartitionedTopKArgs {
    const float* logits = nullptr;
    const ::shelf::runtime::DeviceSamplingParams* sampling = nullptr;
    int32_t* sampled_tokens = nullptr;
    uint32_t outputs = 0;
    uint32_t vocab_size = 0;
    uint32_t logits_row_stride = 0;
    uint32_t top_k = 0;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    uint32_t* error_word = nullptr;
    uint32_t* attempts_out = nullptr;
    uint32_t* active_count_out = nullptr;
    int32_t* top_ids_out = nullptr;
    float* top_logits_out = nullptr;
};

std::size_t stochastic_partitioned_topk_scratch_bytes(
    uint32_t outputs,
    uint32_t partitions,
    uint32_t top_k) noexcept;

std::size_t stochastic_partitioned_topk_min_scratch_bytes(
    uint32_t max_outputs,
    uint32_t vocab_size) noexcept;

uint32_t stochastic_partitioned_topk_partitions(
    uint32_t vocab_size,
    uint32_t outputs,
    uint32_t top_k,
    std::size_t scratch_bytes) noexcept;

hipError_t launch_stochastic_sampling_f32_singleblock(
    const StochasticSamplingF32Args& args,
    hipStream_t stream);

hipError_t launch_stochastic_topk_sampling_f32(
    const StochasticTopKSamplingArgs& args,
    hipStream_t stream);

hipError_t launch_stochastic_partitioned_topk_sampling_f32(
    const StochasticPartitionedTopKArgs& args,
    hipStream_t stream);

}  // namespace shelf::kernel
