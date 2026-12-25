#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/models/inkling2/decode_ops.h>
#include <shelf/models/inkling2/gpu_ops.h>
#include <shelf/models/inkling2/mcu_decode.h>
#include <shelf/weights/matrix_weight.h>

#include <memory>

namespace shelf::inkling2 {

class ModelWeights {
public:
    static Result<ModelWeights> load(const std::string& dir, gpu::GpuArena& arena,
                                     hipStream_t stream);
    const Config& config() const noexcept { return config_; }
    const weights::MatrixWeight& embedding() const noexcept { return embedding_; }
    const weights::MatrixWeight& lm_head() const noexcept { return lm_head_; }
    const bf16_t* embed_norm() const noexcept { return embed_norm_; }
    int device() const noexcept { return device_; }

private:
    friend class Executor;

    struct Layer {
        std::array<const float*, 3> attn_query{};
        const float *mlp_query, *attn_message, *kv_message, *router_bias;
        std::array<const bf16_t*, 3> attn_norm;
        const bf16_t *mlp_norm, *q, *k, *v, *r, *gate, *sink, *o;
        const std::int8_t* gate_codes = nullptr;
        const fp16_t* gate_scales = nullptr;
        const bf16_t *q_scale, *r_scale, *relative, *attn_conv, *mlp_conv;
        const bf16_t *k_conv, *v_conv, *k_taps, *v_taps, *router;
        std::array<gpu_ops::Controller, 4> controllers;
        gpu_ops::Packed gate_up, down;
        std::array<weights::MatrixWeight, 4> projections;
        std::array<gpu_ops::ExpertPlanes, 2> exl_experts{};
    };

    Config config_{};
    int device_ = -1;
    weights::MatrixWeight embedding_, lm_head_;
    const bf16_t *embed_norm_, *norm_;
    const float* output_query_;
    std::array<Layer, Config::layers> layers_{};
};

struct DecodeGraph {
    DecodeGraph() = default;
    DecodeGraph(const DecodeGraph&) = delete;
    DecodeGraph& operator=(const DecodeGraph&) = delete;
    ~DecodeGraph();
    Status shutdown();

    int device = -1;
    hipStream_t capture{};
    hipGraphExec_t exec{};
};

class Executor {
public:
    enum class Output { All, Last };
    enum class KvCacheDtype { Bf16, RotG4 };

    Executor(Executor&&) noexcept = default;
    Executor& operator=(Executor&&) noexcept = default;

    static Result<Executor> create(std::shared_ptr<const ModelWeights> weights, gpu::GpuArena& arena,
                                   std::size_t max_tokens, hipStream_t stream,
                                   KvCacheDtype kv_dtype = KvCacheDtype::Bf16);
    Result<std::vector<float>> forward(std::span<const std::uint32_t> tokens,
                                       Output output = Output::All);
    Result<std::vector<std::uint32_t>> decode_burst(
        std::uint32_t first_token,
        const Inkling2McuBurstOptions& options);
    Result<std::vector<std::uint32_t>> decode_greedy_burst(
        std::uint32_t first_token,
        std::size_t max_steps,
        bool stop_on_eos = true);
    bool mcu_decode() const noexcept { return mcu_ != nullptr && mcu_->valid(); }
    bool mcu_shared_wgp() const noexcept { return mcu_ != nullptr && mcu_->shared_wgp(); }
    std::uint32_t mcu_active_grid() const noexcept { return mcu_ != nullptr ? mcu_->active_grid() : 0u; }
    Status configure_meta_guard(const Inkling2McuMetaPolicy& policy,
                                std::span<const std::uint32_t> epistemic_token_ids);
    Status configure_mid_probe(std::span<const float> probe_weights,
                               float probe_bias,
                               float probe_threshold,
                               std::uint32_t min_steps);
    Status configure_recov_probe(std::span<const float> probe_weights,
                                 float probe_bias,
                                 float probe_threshold);
    Status configure_latent_loop(const Inkling2McuLatentPolicy& policy,
                                 std::span<const float> probe_weights);
    Status configure_sidecar(const Inkling2McuSidecarPolicy& policy,
                             const Inkling2McuSidecarWeights* weights);
    Status configure_sidecar_v5(const Inkling2McuSidecarPolicy& policy,
                                const Inkling2McuSidecarV5Weights* weights);
    Status capture_rewind_snapshot(std::uint32_t slot);
    Status restore_rewind_snapshot(std::uint32_t slot);
    Status reset_meta_guard();
    Inkling2McuMetaState meta_snapshot() const noexcept;
    Inkling2McuLatentState latent_loop_snapshot() const noexcept;
    Inkling2McuSidecarState sidecar_snapshot() const noexcept;
    Status sidecar_trace_snapshot(std::vector<float>& out_meta, std::vector<float>& out_du) const;
    Result<std::vector<Inkling2McuMetaFrame>> meta_ring_snapshot() const;
    Result<std::vector<float>> mid_v40_mean_snapshot() const;
    bool meta_guard_enabled() const noexcept;
    bool mid_probe_enabled() const noexcept;
    bool recov_probe_enabled() const noexcept;
    bool latent_loop_enabled() const noexcept;
    bool sidecar_enabled() const noexcept;
    std::uint32_t swa_rewind_margin() const noexcept;
    void reset() noexcept {
        position_ = 0;
        features_.clear();
        snap_valid_.fill(false);
        if (mcu_ && (mcu_->meta_guard_enabled() || mcu_->latent_loop_enabled() || mcu_->sidecar_enabled())) {
            (void)mcu_->reset_meta_guard(stream_);
        }
    }
    // SHELF_INKLING2_FEATURES=1: per position the DSpark taps (partials after visits 4, 22, 40 and the final norm output).
    bool tracing() const noexcept { return host_trace_; }
    // SHELF_INKLING2_FEATURES=device keeps the taps of the latest chunk on the device: [rows][4][hidden] BF16.
    const bf16_t* device_features() const noexcept { return work_.feat; }
    const std::vector<std::uint16_t>& features() const noexcept { return features_; }
    std::size_t position() const noexcept { return position_; }
    // Discards the positions at and after `position` (a rejected speculative suffix). The convolution history
    // and the sliding-window KV ring keep more slots than a verify pass overwrites, so moving the position suffices.
    void rewind(std::size_t position) noexcept {
        if (position >= position_) return;
        position_ = position;
        if (host_trace_) features_.resize(position * 4 * config().hidden);
    }
    std::size_t kv_bytes() const noexcept { return kv_bytes_; }
    KvCacheDtype kv_dtype() const noexcept { return kv_dtype_; }
    bool fast_experts() const noexcept { return fast_experts_; }
    const Config& config() const noexcept { return weights_->config(); }
    bool decode_graph() const noexcept { return graph_ != nullptr; }
    Status shutdown();

private:
    Executor() = default;
    Status step(std::span<const std::uint32_t> tokens, int position, Output output, float* logits);
    Status decode(std::uint32_t token, int position, float* logits);
    Status record(hipStream_t stream);
    Status exl_dense(const bf16_t* x, const weights::MatrixWeight& m, float* dst, float cap, int rows,
                     hipStream_t stream);
    Status exl_linear(const bf16_t* x, const weights::MatrixWeight& m, float* dst, float cap, int rows,
                      hipStream_t stream);
    Status capture();

    struct State {
        bf16_t *key, *value, *k_conv, *v_conv, *attn_conv, *mlp_conv;
        std::uint16_t *k_rot_codes, *k_rot_scales, *v_rot_codes, *v_rot_scales;
        int capacity, window;
    };

    struct Scratch {
        float *stack, *prelude, *bank, *mixed, *message, *rank;
        float *q, *k, *v, *r, *gate, *sink, *k_taps, *v_taps;
        float *attn_out, *conv_out, *mlp_out, *router, *routes, *expert_out, *logits;
        float *kv_conv, *attention_partial;
        float *decode_mixed, *decode_message, *decode_rank;
        bf16_t* decode_pair;
        std::uint32_t* control;
        unsigned* counter;
        bf16_t *attn, *mlp, *pair, *attended, *active, *chunk_keys, *chunk_values;
        bf16_t* expert_slots;
        int *experts, *expert_routes, *expert_counts, *expert_tiles;
        std::uint32_t* tokens;
        std::int8_t* codes;
        float *scales, *accum;
        bf16_t* grouped;
        std::uint32_t *group_expert, *group_rows, *group_count, *group_begin;
        std::int8_t* pre_codes;
        float* pre_scales;
        std::int32_t *row_token, *route_token, *route_row;
        int* exl_tiles;
        float* exl_partial;
        bf16_t* feat;
        std::uint8_t *exl_xrot, *exl_acc;
        std::int8_t* exl_plane;
        float* exl_rowscale;
    } work_{};

    std::shared_ptr<const ModelWeights> weights_;
    hipStream_t stream_{};
    std::array<State, 48> state_{};
    std::array<Visit, 48> plan_{};
    std::size_t limit_ = 0, position_ = 0;
    std::size_t kv_bytes_ = 0;
    KvCacheDtype kv_dtype_ = KvCacheDtype::Bf16;
    int batch_ = 1, exl_experts_mode_ = 2, grouped_min_ = 16;
    std::array<int, 4> exl_splits_{3, 4, 2, 3};
    std::size_t exl_accum_ = 0, exl_xrot_bytes_ = 0, exl_acc_bytes_ = 0;
    bool fast_experts_ = false;
    bool decode_ = false;
    bool failed_ = false, trace_ = false, host_trace_ = false;
    std::vector<std::uint16_t> features_;
    std::unique_ptr<DecodeGraph> graph_;
    std::unique_ptr<Inkling2McuDecodeRuntime> mcu_;
    std::array<std::size_t, kInkling2McuMaxSnapshots> snap_positions_{};
    std::array<bool, kInkling2McuMaxSnapshots> snap_valid_{};
};

}
