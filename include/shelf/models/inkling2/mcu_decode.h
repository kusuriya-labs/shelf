#pragma once

#include <shelf/core/status.h>
#include <shelf/models/inkling2/mcu_decode_abi.h>

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace shelf::inkling2 {

bool inkling2_mcu_decode_enabled(int device = -1) noexcept;
uint32_t inkling2_mcu_burst_cap() noexcept;

struct Inkling2McuInitDesc {
    int device = 0;
    const Inkling2McuLayerDesc* layers = nullptr;
    const Inkling2McuVisitDesc* visits = nullptr;
    const Inkling2McuStateDesc* states = nullptr;
    const bf16_t* embed_bf16 = nullptr;
    const int8_t* embed_codes = nullptr;
    const fp16_t* embed_scales = nullptr;
    const bf16_t* embed_norm = nullptr;
    const bf16_t* final_norm = nullptr;
    const float* output_query = nullptr;
    const uint32_t* unembed_trellis = nullptr;
    const uint16_t* unembed_suh = nullptr;
    const uint16_t* unembed_svh = nullptr;
    uint32_t vocab = 0u;
    uint32_t unpadded_vocab = 0u;
    float norm_eps = 1e-6f;
    float log_scaling_alpha = 0.0f;
    float log_scaling_floor = 1.0f;
    float qk_clip = 0.0f;
    float rel_clip = 0.0f;
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    float logit_softcap = 0.0f;
    float route_scale = 0.0f;
    int32_t kernel_size = 4;
    int32_t window = 1024;
    int32_t extent = 1024;
    bool normalize_values = true;
    float* logits_dev = nullptr;
};

struct Inkling2McuBurstOptions {
    uint32_t max_steps = kInkling2McuDefaultBurst;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0u;
    uint64_t seed = 0u;
    bool stop_on_eos = true;
    bool stop_on_meta_decision = true;
    std::array<uint32_t, kInkling2McuMaxBranchBan> initial_ban_tokens{};
    uint32_t initial_ban_count = 0u;
    float initial_temp_boost = 0.0f;
};

class Inkling2McuDecodeRuntime {
public:
    static Result<std::unique_ptr<Inkling2McuDecodeRuntime>> create(
        const Inkling2McuInitDesc& desc, hipStream_t stream);

    ~Inkling2McuDecodeRuntime() noexcept;
    Inkling2McuDecodeRuntime(const Inkling2McuDecodeRuntime&) = delete;
    Inkling2McuDecodeRuntime& operator=(const Inkling2McuDecodeRuntime&) = delete;

    Status run_logits(uint32_t token, uint32_t pos, float* host_logits, hipStream_t stream);
    Result<std::vector<uint32_t>> run_burst(
        uint32_t first_token,
        uint32_t start_pos,
        const Inkling2McuBurstOptions& options,
        std::optional<uint32_t> eos_token,
        uint32_t pos_limit,
        uint64_t& rng_state,
        hipStream_t stream);
    Result<std::vector<uint32_t>> run_greedy_burst(
        uint32_t first_token,
        uint32_t start_pos,
        uint32_t max_steps,
        std::optional<uint32_t> eos_token,
        uint32_t pos_limit,
        hipStream_t stream);
    Status configure_meta_guard(
        const Inkling2McuMetaPolicy& policy,
        std::span<const uint32_t> epistemic_token_ids,
        hipStream_t stream);
    Status configure_mid_probe(
        std::span<const float> probe_weights,
        float probe_bias,
        float probe_threshold,
        uint32_t min_steps,
        hipStream_t stream);
    Status configure_recov_probe(
        std::span<const float> probe_weights,
        float probe_bias,
        float probe_threshold,
        hipStream_t stream);
    Status configure_latent_loop(
        const Inkling2McuLatentPolicy& policy,
        std::span<const float> probe_weights,
        hipStream_t stream);
    Status configure_sidecar(
        const Inkling2McuSidecarPolicy& policy,
        const Inkling2McuSidecarWeights* weights,
        hipStream_t stream);
    Status configure_sidecar_v5(
        const Inkling2McuSidecarPolicy& policy,
        const Inkling2McuSidecarV5Weights* weights,
        hipStream_t stream);
    Status capture_conv_snapshot(uint32_t slot, uint32_t pos, hipStream_t stream);
    Status restore_conv_snapshot(uint32_t slot, uint32_t pos, hipStream_t stream);
    Status reset_meta_guard(hipStream_t stream);
    Inkling2McuMetaState meta_snapshot() const noexcept;
    Inkling2McuLatentState latent_loop_snapshot() const noexcept;
    Inkling2McuSidecarState sidecar_snapshot() const noexcept;
    Status sidecar_trace_snapshot(
        std::vector<float>& out_meta,
        std::vector<float>& out_du,
        hipStream_t stream) const;
    Status meta_ring_snapshot(std::vector<Inkling2McuMetaFrame>& out, hipStream_t stream) const;
    Status mid_v40_mean_snapshot(std::vector<float>& out, hipStream_t stream) const;
    bool meta_guard_enabled() const noexcept;
    bool mid_probe_enabled() const noexcept;
    bool recov_probe_enabled() const noexcept;
    bool latent_loop_enabled() const noexcept;
    bool sidecar_enabled() const noexcept;
    uint32_t swa_rewind_margin() const noexcept;
    Status pause() noexcept;
    Status shutdown() noexcept;
    bool valid() const noexcept;
    bool shared_wgp() const noexcept;
    uint32_t active_grid() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit Inkling2McuDecodeRuntime(std::unique_ptr<Impl> impl) noexcept;
};

}
