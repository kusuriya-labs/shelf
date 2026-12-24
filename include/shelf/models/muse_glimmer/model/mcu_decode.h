#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/runtime/dflash2/dflash2_adaptive_state.h>
#include <shelf/runtime/tp/tp_execution.h>

#include <hip/hip_runtime.h>

#include <memory>

namespace shelf::muse_glimmer {

struct DirectModelState;

const runtime::DFlash2AdaptiveCostProfile* muse_glimmer_dflash2_adaptive_profile() noexcept;

struct MuseGlimmerMcuSession {
    struct Impl;
    std::unique_ptr<Impl> impl;

    MuseGlimmerMcuSession();
    ~MuseGlimmerMcuSession() noexcept;
    MuseGlimmerMcuSession(const MuseGlimmerMcuSession&) = delete;
    MuseGlimmerMcuSession& operator=(const MuseGlimmerMcuSession&) = delete;

    Status shutdown() noexcept;
};

constexpr std::uint32_t kMuseMcuVerifyMaxVisible = 512u;
constexpr std::uint32_t kMuseMcuDecodeShortMaxVisible = 1024u;

bool muse_glimmer_mcu_env_enabled() noexcept;
bool muse_glimmer_mcu_context_eligible(
    std::uint32_t rows,
    std::uint32_t num_requests,
    std::uint32_t max_visible_tokens,
    bool kv_is_rotg4 = true,
    std::uint32_t tp_size = 1u) noexcept;

Status pause_muse_glimmer_mcu_resident(const DirectModelState& st) noexcept;

Status try_muse_glimmer_mcu(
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
    bool& tail_completed,
    runtime::TpBarrierHook* tp_barrier = nullptr);

Status run_muse_glimmer_mcu_dstreamer_draft(
    const DirectModelState& st,
    std::uint32_t slot,
    std::uint32_t kv_pos,
    std::int32_t anchor_token,
    std::uint32_t num_drafts,
    const state::SequenceBlockTableDeviceView& table,
    const state::PagedKVPoolRotG4View* kv_rotg4,
    const state::PagedKVPoolBF16View* kv_bf16,
    const state::PagedKVPoolRotG4View* swa_rotg4,
    const state::PagedKVPoolBF16View* swa_bf16,
    std::uint32_t swa_ring_pages,
    bool kv_is_rotg4,
    std::uint32_t kv_k_bits,
    hipStream_t stream,
    std::vector<std::int32_t>& out_drafts,
    double& draft_ms_out);

}
