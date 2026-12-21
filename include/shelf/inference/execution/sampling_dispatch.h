#pragma once
#include <shelf/core/status.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/runtime/program/program.h>
#include <shelf/inference/execution/program_executor.h>
#include <hip/hip_runtime.h>

#include <shelf/inference/execution/selectors/sampling_selector.h>
#include <cstddef>

namespace shelf::execution {

Status apply_sampling_presence(const HostExecutionContext& ctx, const HostResolvedValue& in,
                               uint32_t vocab, hipStream_t stream);
Status apply_sampling_ja_langmix_guard(const HostExecutionContext& ctx, const HostResolvedValue& in,
                                       uint32_t vocab, hipStream_t stream);

SamplingChoice sampling_choice(const HostExecutionContext& ctx, uint32_t vocab);

Status direct_sampling_f32(
    float* logits,
    uint32_t logits_row_stride,
    uint32_t vocab_size,
    int32_t* sampled_tokens,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_sampling(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    HostExecutionContext& ctx,
    hipStream_t stream);

}  // namespace shelf::execution
