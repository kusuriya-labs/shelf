#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/execution/execution_context.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>

namespace shelf::muse_glimmer {

struct DirectModelState;

inline constexpr std::uint32_t kMuseGlimmerVerifyBudgetDefault = 24u;
inline constexpr std::uint32_t kMuseGlimmerSingleReqMaxContextForVerifyMk = 8192u;

struct MuseGlimmerVerifyMkSession {
    struct Impl;
    std::unique_ptr<Impl> impl;

    MuseGlimmerVerifyMkSession();
    ~MuseGlimmerVerifyMkSession() noexcept;
    MuseGlimmerVerifyMkSession(const MuseGlimmerVerifyMkSession&) = delete;
    MuseGlimmerVerifyMkSession& operator=(const MuseGlimmerVerifyMkSession&) = delete;

    Status shutdown() noexcept;
};

std::uint32_t muse_glimmer_verify_batch_row_budget(std::uint32_t kv_dtype) noexcept;

bool muse_glimmer_verify_mk_eligible(const execution::HostExecutionContext& ctx);

std::uint64_t muse_glimmer_verify_mk_program_fingerprint(
    const execution::HostExecutionContext& ctx) noexcept;

bool muse_glimmer_verify_mk_graph_compatible(
    const execution::HostExecutionContext& ctx, std::uint64_t fingerprint);

Result<bool> try_muse_glimmer_verify_mk_dispatch(
    execution::HostExecutionContext& ctx, hipStream_t stream);

}
