#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/runtime/program/program.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace shelf::muse_glimmer {

struct DirectModelState;

enum MuseProjIndex : std::uint32_t {
    kMuseQ = 0u,
    kMuseK = 1u,
    kMuseV = 2u,
    kMuseAttnGate = 3u,
    kMuseO = 4u,
    kMuseMlpGate = 5u,
    kMuseMlpUp = 6u,
    kMuseMlpDown = 7u,
    kMuseProjCount = 8u,
};

struct MuseGlimmerLayerDesc {
    const std::uint16_t* trellis[kMuseProjCount];
    const std::uint16_t* suh[kMuseProjCount];
    const std::uint16_t* svh[kMuseProjCount];
    const bf16_t* input_layernorm;
    const bf16_t* post_attention_layernorm;
    const bf16_t* pre_feedforward_layernorm;
    const bf16_t* post_feedforward_layernorm;
    std::uint32_t bits[kMuseProjCount];
    std::uint32_t splits[kMuseProjCount];
    std::uint32_t sliding_window;
    std::uint32_t rope_table_index;
    std::uint32_t apply_rope;
    std::uint32_t global_layer_index;
};

struct MuseGlimmerMegakernelArgs {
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
    std::uint32_t kv_is_rotg4 = 0u;
    std::uint32_t layer_count = 0u;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float sm_scale = 0.0f;
    std::uint32_t* error_word = nullptr;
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
    std::uint32_t sparse_force_all_pages = 0u;
    std::uint32_t sparse_risk_enable = 0u;
    float* sparse_tail_risk_out = nullptr;
};

class MuseGlimmerMegakernelState {
public:
    MuseGlimmerMegakernelState() = default;
    ~MuseGlimmerMegakernelState() noexcept;

    MuseGlimmerMegakernelState(const MuseGlimmerMegakernelState&) = delete;
    MuseGlimmerMegakernelState& operator=(const MuseGlimmerMegakernelState&) = delete;

    Status ensure_initialized(
        const std::vector<MuseGlimmerLayerDesc>& host_layers,
        hipStream_t stream) noexcept;

    Status shutdown() noexcept;

    bool initialized() const noexcept { return d_layers_ != nullptr && d_error_word_ != nullptr; }
    const MuseGlimmerLayerDesc* d_layers() const noexcept { return d_layers_; }
    std::uint32_t* d_error_word() const noexcept { return d_error_word_; }
    std::uint32_t layer_count() const noexcept { return layer_count_; }

private:
    MuseGlimmerLayerDesc* d_layers_ = nullptr;
    std::uint32_t* d_error_word_ = nullptr;
    std::uint32_t layer_count_ = 0u;
};

std::size_t muse_glimmer_megakernel_workspace_bytes() noexcept;
bool muse_glimmer_megakernel_env_enabled() noexcept;

Status preinit_muse_glimmer_decode_megakernel(
    const DirectModelState& st,
    const std::vector<runtime::WeightSlot>& weights,
    const std::vector<runtime::StaticParameterSlot>& params) noexcept;

Status try_muse_glimmer_decode_megakernel(
    const DirectModelState& st,
    const bf16_t* input_hidden,
    bf16_t* output_hidden,
    void* scratch_workspace,
    std::size_t scratch_workspace_bytes,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed);

}
