#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/execution_context.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::muse_glimmer {

struct MuseGlimmerSparseConfig {
    bool prefill_enabled = false;
    bool decode_enabled = false;
    bool prefill_all_pages = false;
    bool use_centroid = true;
    float top_p_eps = 0.01f;
    std::uint32_t prefill_min_context = 8192u;
    std::uint32_t prefill_sink_pages = 4u;
    std::uint32_t prefill_local_pages = 64u;
    std::uint32_t prefill_chunk_topk_pages = 256u;
    std::uint32_t prefill_tile_topk_pages = 128u;
    bool prefill_chunk_topk_explicit = false;
    bool prefill_tile_topk_explicit = false;
    bool prefill_full_final_chunk = true;
    std::uint32_t prefill_full_tail_tokens = 0u;
    std::uint32_t decode_min_context = 4096u;
    std::uint32_t decode_sink_pages = 4u;
    std::uint32_t decode_local_pages = 64u;
    std::uint32_t decode_topk_min_pages = 32u;
    std::uint32_t decode_topk_max_pages = 256u;
    bool decode_topk_max_explicit = false;
};

MuseGlimmerSparseConfig read_sparse_config_from_env() noexcept;

class MuseGlimmerSparseState {
public:
    MuseGlimmerSparseState() = default;
    ~MuseGlimmerSparseState() noexcept;

    MuseGlimmerSparseState(const MuseGlimmerSparseState&) = delete;
    MuseGlimmerSparseState& operator=(const MuseGlimmerSparseState&) = delete;

    Status ensure_initialized(
        std::uint32_t num_global_layers,
        std::uint32_t kv_num_pages,
        std::uint32_t max_logical_pages,
        std::uint32_t q_heads,
        std::uint32_t kv_heads,
        std::uint32_t head_dim,
        std::uint32_t max_prefill_rows,
        bool use_centroid = true) noexcept;

    Status shutdown() noexcept;

    bool initialized() const noexcept { return (k_centroid_ != nullptr) || (k_min_ != nullptr); }
    bool use_centroid() const noexcept { return use_centroid_; }
    std::uint32_t num_global_layers() const noexcept { return num_global_layers_; }
    std::uint32_t kv_num_pages() const noexcept { return kv_num_pages_; }
    std::uint32_t max_logical_pages() const noexcept { return max_logical_pages_; }
    std::uint32_t max_tiles() const noexcept { return max_tiles_; }
    std::uint32_t max_compact_words() const noexcept { return max_compact_words_; }

    bf16_t* k_min() const noexcept { return k_min_; }
    bf16_t* k_max() const noexcept { return k_max_; }
    bf16_t* k_centroid() const noexcept { return k_centroid_; }
    float* k_radius() const noexcept { return k_radius_; }
    bf16_t* tile_q_min() const noexcept { return tile_q_min_; }
    bf16_t* tile_q_max() const noexcept { return tile_q_max_; }
    float* tile_q_radius() const noexcept { return tile_q_radius_; }
    float* tile_scores() const noexcept { return tile_scores_; }
    float* chunk_scores() const noexcept { return chunk_scores_; }
    std::uint32_t* chunk_selected_pages() const noexcept { return chunk_selected_pages_; }
    std::uint32_t* d_chunk_active_k() const noexcept { return d_chunk_active_k_; }
    std::uint32_t* tile_compact_bits() const noexcept { return tile_compact_bits_; }

private:
    bool use_centroid_ = true;
    std::uint32_t num_global_layers_ = 0u;
    std::uint32_t kv_num_pages_ = 0u;
    std::uint32_t max_logical_pages_ = 0u;
    std::uint32_t q_heads_ = 0u;
    std::uint32_t kv_heads_ = 0u;
    std::uint32_t head_dim_ = 0u;
    std::uint32_t max_tiles_ = 0u;
    std::uint32_t max_compact_words_ = 0u;

    bf16_t* k_min_ = nullptr;
    bf16_t* k_max_ = nullptr;
    bf16_t* k_centroid_ = nullptr;
    float* k_radius_ = nullptr;
    bf16_t* tile_q_min_ = nullptr;
    bf16_t* tile_q_max_ = nullptr;
    float* tile_q_radius_ = nullptr;
    float* tile_scores_ = nullptr;
    float* chunk_scores_ = nullptr;
    std::uint32_t* chunk_selected_pages_ = nullptr;
    std::uint32_t* d_chunk_active_k_ = nullptr;
    std::uint32_t* tile_compact_bits_ = nullptr;
};

Status launch_muse_quest_minmax_update(
    MuseGlimmerSparseState& state,
    const MuseGlimmerSparseConfig& cfg,
    std::uint32_t global_layer_idx,
    const bf16_t* k_ready,
    std::uint32_t k_row_stride,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    const execution::HostExecutionContext& ctx,
    hipStream_t stream);

Status try_muse_glimmer_sparse_prefill(
    MuseGlimmerSparseState& state,
    const MuseGlimmerSparseConfig& cfg,
    std::uint32_t layer_idx,
    std::uint32_t global_layer_idx,
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float* output,
    std::uint32_t output_row_stride,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float scale,
    const execution::HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed);

}
