#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/direct_ops.h>
#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace shelf::muse_glimmer {

inline constexpr std::uint32_t kMuseQsaGlobalLayers = 13u;
inline constexpr std::uint32_t kMuseQsaHiddenSize = 6656u;
inline constexpr std::uint32_t kMuseQsaQHeads = 4u;
inline constexpr std::uint32_t kMuseQsaHeadDim = 128u;
inline constexpr std::uint32_t kMuseQsaCompressRatio = 4u;
inline constexpr std::uint32_t kMuseQsaMaxSelPages = 2048u;
inline constexpr std::uint32_t kMuseQsaMaxScoreBlocks = 524288u;
inline constexpr std::uint32_t kMuseQsaMaxCtas = 16u;
inline constexpr std::uint32_t kMuseQsaPrefillTileRows = 64u;
inline constexpr std::uint32_t kMuseQsaMinSparsePrefillTokens = 65536u;
inline constexpr float kMuseQsaFallbackRefRatio = 8.0f;

inline std::uint32_t muse_qsa_prefill_chunk_topk(std::uint32_t budget_blocks) noexcept {
    const std::uint32_t scaled = budget_blocks * 4u;
    if (scaled < 1024u) return 1024u;
    return scaled > 2048u ? 2048u : scaled;
}

inline std::uint32_t muse_qsa_prefill_tile_topk(std::uint32_t budget_blocks) noexcept {
    const std::uint32_t scaled = budget_blocks * 2u;
    if (scaled < 512u) return 512u;
    return scaled > 1024u ? 1024u : scaled;
}

inline float muse_qsa_effective_fallback_mass_th(
    float base_th,
    std::uint32_t far_blocks,
    std::uint32_t budget_blocks) noexcept {
    if (base_th <= 0.0f) return 0.0f;
    if (base_th >= 1.0f || budget_blocks == 0u) return base_th >= 1.0f ? 1.0f : base_th;
    const float ratio = static_cast<float>(far_blocks) / static_cast<float>(budget_blocks);
    if (ratio <= kMuseQsaFallbackRefRatio) return base_th;
    const float noise_ratio =
        ((1.0f - base_th) / base_th) * ((ratio - 1.0f) / (kMuseQsaFallbackRefRatio - 1.0f));
    return 1.0f / (1.0f + noise_ratio);
}

struct MuseQsaConfig {
    bool enabled = false;
    bool sparse_prefill = true;
    bool force_full_ga = false;
    std::uint32_t sink_blocks = 16u;
    std::uint32_t local_blocks = 512u;
    std::uint32_t budget_blocks = 512u;
    std::uint32_t min_sparse_tokens = 4096u;
    float fallback_mass_th = 0.88f;
};

struct MuseQsaStats {
    std::uint64_t layer_evals = 0u;
    std::uint64_t sparse_hits = 0u;
    std::uint64_t ga_rollbacks = 0u;
    std::uint64_t selected_pages_sum = 0u;
};

struct MuseQsaDeviceView {
    const std::int8_t* w_q = nullptr;
    const float* w_q_scale = nullptr;
    const std::int8_t* w_k = nullptr;
    const float* w_k_scale = nullptr;
    const float* q_ln = nullptr;
    const float* k_ln = nullptr;
    const float* head_scale = nullptr;
    const float* head_bias = nullptr;
    std::int8_t* k_cache_i8 = nullptr;
    float* k_cache_scale = nullptr;
    float* k_partial = nullptr;
    float* q_scratch = nullptr;
    float* score_scratch = nullptr;
    float* cta_sum_scratch = nullptr;
    std::uint32_t* sel_pages = nullptr;
    std::uint32_t* sel_page_counts = nullptr;
    std::uint32_t* fallback_flags = nullptr;
    std::uint64_t* stats = nullptr;
    std::uint32_t max_sequences = 0u;
    std::uint32_t max_blocks = 0u;
    std::uint32_t sink_blocks = 16u;
    std::uint32_t local_blocks = 512u;
    std::uint32_t budget_blocks = 512u;
    std::uint32_t min_sparse_tokens = 4096u;
    float fallback_mass_th = 0.88f;
    std::uint32_t force_full_ga = 0u;
};

class MuseQsaSidecarRuntime {
public:
    MuseQsaSidecarRuntime() = default;
    ~MuseQsaSidecarRuntime();

    MuseQsaSidecarRuntime(const MuseQsaSidecarRuntime&) = delete;
    MuseQsaSidecarRuntime& operator=(const MuseQsaSidecarRuntime&) = delete;

    Status load_file(const std::string& path);
    void set_config(const MuseQsaConfig& cfg);
    MuseQsaConfig config() const;

    bool fast_active() const noexcept {
        return active_flag_.load(std::memory_order_acquire);
    }
    bool weights_loaded() const noexcept {
        return loaded_flag_.load(std::memory_order_acquire);
    }

    Status ensure_device_ready(
        int device_id,
        std::uint32_t max_sequences,
        std::uint32_t max_seq_len,
        std::uint32_t max_prefill_rows = 8192u);
    MuseQsaDeviceView device_view(int device_id = -1) const noexcept;
    Status reset_sequence(std::uint32_t slot, hipStream_t stream);
    Status reset_stats(hipStream_t stream);
    Result<MuseQsaStats> read_stats(hipStream_t stream) const;

    Status update_prefill_k_cache(
        std::uint32_t global_layer_idx,
        const bf16_t* token_hidden,
        const bf16_t* input_layernorm,
        float rms_norm_eps,
        const ::shelf::execution::HostExecutionContext& ctx,
        hipStream_t stream);

    Status try_sparse_prefill(
        std::uint32_t kv_layer_idx,
        std::uint32_t global_layer_idx,
        const bf16_t* q_ready,
        std::uint32_t q_row_stride,
        float* output,
        std::uint32_t output_row_stride,
        std::uint32_t q_heads,
        std::uint32_t kv_heads,
        std::uint32_t head_dim,
        float scale,
        const ::shelf::execution::HostExecutionContext& ctx,
        hipStream_t stream,
        bool& executed);

    Status shutdown() noexcept;

private:
    void update_flags_locked();

    mutable std::mutex mu_;
    std::atomic<bool> active_flag_{false};
    std::atomic<bool> loaded_flag_{false};

    MuseQsaConfig cfg_{};
    std::string loaded_path_;

    std::vector<std::int8_t> host_w_q_i8_;
    std::vector<float> host_w_q_scale_;
    std::vector<std::int8_t> host_w_k_i8_;
    std::vector<float> host_w_k_scale_;
    std::vector<float> host_q_ln_;
    std::vector<float> host_k_ln_;
    std::vector<float> host_head_scale_;
    std::vector<float> host_head_bias_;

    struct DeviceState {
        std::uint32_t alloc_max_seq = 0u;
        std::uint32_t alloc_max_blocks = 0u;
        std::uint32_t alloc_prefill_rows = 0u;
        std::uint32_t alloc_pf_tiles = 0u;
        std::uint32_t alloc_pf_pages = 0u;
        bf16_t* d_prefill_norm = nullptr;
        float* d_pf_tile_q = nullptr;
        float* d_pf_tile_scores = nullptr;
        float* d_pf_chunk_scores = nullptr;
        std::uint32_t* d_pf_chunk_pages = nullptr;
        std::uint32_t* d_pf_active_k = nullptr;
        std::uint32_t* h_pf_fallback = nullptr;
        std::uint32_t* d_pf_tile_bits = nullptr;

        std::int8_t* d_w_q = nullptr;
        float* d_w_q_scale = nullptr;
        std::int8_t* d_w_k = nullptr;
        float* d_w_k_scale = nullptr;
        float* d_q_ln = nullptr;
        float* d_k_ln = nullptr;
        float* d_head_scale = nullptr;
        float* d_head_bias = nullptr;
        std::int8_t* d_k_cache_i8 = nullptr;
        float* d_k_cache_scale = nullptr;
        float* d_k_partial = nullptr;
        float* d_q_scratch = nullptr;
        float* d_score_scratch = nullptr;
        float* d_cta_sum_scratch = nullptr;
        std::uint32_t* d_sel_pages = nullptr;
        std::uint32_t* d_sel_page_counts = nullptr;
        std::uint32_t* d_fallback_flags = nullptr;
        std::uint64_t* d_stats = nullptr;
        bool k_cache_host_pinned = false;
        bool prefill_norm_host_pinned = false;
    };
    static constexpr std::size_t kMaxDevices = 8u;
    void free_device_state_locked(int dev_id, DeviceState& ds) noexcept;
    std::array<DeviceState, kMaxDevices> devs_{};
};

MuseQsaSidecarRuntime& global_muse_qsa_sidecar();

}
