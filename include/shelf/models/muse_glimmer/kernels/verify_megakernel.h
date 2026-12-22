#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/models/muse_glimmer/kernels/megakernel.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::muse_glimmer {

struct DirectModelState;

inline constexpr std::uint32_t kMuseVerifyMaxRows = 8u;
inline constexpr std::uint32_t kMuseVerifyMaxTaps = 8u;

struct MuseGlimmerVerifyMegakernelArgs {
    void* workspace = nullptr;
    const bf16_t* input = nullptr;
    bf16_t* output = nullptr;
    const MuseGlimmerLayerDesc* layers = nullptr;
    const double* rope_inv_freq = nullptr;
    std::uint32_t rope_table_stride = 0u;
    const std::uint32_t* positions = nullptr;
    const std::uint32_t* slots = nullptr;
    state::SequenceBlockTableDeviceView table{};
    state::PagedKVPoolRotG4View kv_rotg4{};
    state::PagedKVPoolBF16View kv_bf16{};
    std::uint32_t rows = 0u;
    std::uint32_t layer_count = 0u;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float sm_scale = 0.0f;
    std::uint32_t* error_word = nullptr;
    std::uint32_t tap_count = 0u;
    std::uint32_t tap_layers[kMuseVerifyMaxTaps]{};
    bf16_t* tap_outputs[kMuseVerifyMaxTaps]{};
    bf16_t* sparse_k_centroid = nullptr;
    float* sparse_k_radius = nullptr;
    std::uint32_t sparse_num_global_layers = 0u;
    std::uint32_t sparse_kv_num_pages = 0u;
    std::uint32_t sparse_decode_enabled = 0u;
    std::uint32_t sparse_min_context = 4096u;
    std::uint32_t sparse_sink_pages = 4u;
    std::uint32_t sparse_local_pages = 64u;
    std::uint32_t sparse_topk_max_pages = 256u;
    std::uint32_t sparse_topk_auto_scale = 1u;
    float sparse_top_p_eps = 0.01f;
};

std::size_t muse_glimmer_verify_megakernel_workspace_bytes() noexcept;
bool muse_glimmer_verify_megakernel_env_enabled() noexcept;

Status preinit_muse_glimmer_verify_megakernel(
    const DirectModelState& st,
    const std::vector<runtime::WeightSlot>& weights,
    const std::vector<runtime::StaticParameterSlot>& params) noexcept;

Status try_muse_glimmer_verify_megakernel(
    const DirectModelState& st,
    const bf16_t* input_hidden,
    bf16_t* output_hidden,
    void* scratch_workspace,
    std::size_t scratch_workspace_bytes,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed);

}
