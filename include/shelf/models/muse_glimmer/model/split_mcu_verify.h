#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/execution_context.h>

#include <hip/hip_runtime.h>

#include <memory>

namespace shelf::muse_glimmer {

struct DirectModelState;

struct MuseGlimmerSplitMcuSession {
    struct Impl;
    std::unique_ptr<Impl> impl;

    MuseGlimmerSplitMcuSession();
    ~MuseGlimmerSplitMcuSession() noexcept;
    MuseGlimmerSplitMcuSession(const MuseGlimmerSplitMcuSession&) = delete;
    MuseGlimmerSplitMcuSession& operator=(const MuseGlimmerSplitMcuSession&) = delete;

    Status shutdown() noexcept;
};

bool muse_glimmer_split_mcu_env_enabled() noexcept;

Status try_muse_glimmer_split_mcu_verify(
    const DirectModelState& st,
    const std::int32_t* token_ids,
    const bf16_t* input_hidden,
    bf16_t* output_hidden,
    bf16_t* selected_out,
    float* logits_out,
    std::int32_t* sampled_out,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed,
    bool& tail_completed);

}
