#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/execution_context.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>

namespace shelf::muse_glimmer {

struct DirectModelState;

class MuseGlimmerMcuSession {
public:
    MuseGlimmerMcuSession();
    ~MuseGlimmerMcuSession() noexcept;

    MuseGlimmerMcuSession(const MuseGlimmerMcuSession&) = delete;
    MuseGlimmerMcuSession& operator=(const MuseGlimmerMcuSession&) = delete;

    Status shutdown() noexcept;

    struct Impl;
    std::unique_ptr<Impl> impl;
};

bool muse_glimmer_mcu_env_enabled() noexcept;

Status try_muse_glimmer_mcu_decode(
    const DirectModelState& st,
    const bf16_t* input_hidden,
    bf16_t* output_hidden,
    bf16_t* selected_out,
    float* logits_out,
    std::int32_t* sampled_out,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed);

}
