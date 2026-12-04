#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/stage_range.h>
#include <shelf/models/common/qwen4_hybrid/config.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/pinned_host_arena.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4_hybrid {

struct Qwen4HyperConnectionWeights {
    shelf::weights::MatrixWeight input_mix_down;  // [lowrank, hc*hidden]
    shelf::weights::MatrixWeight input_mix_up;    // [hc*hidden, lowrank]
    shelf::weights::MatrixWeight block_inject;    // [hc, hc*hidden]
    shelf::gpu::Tensor hc_norm;                   // [hc*hidden]
};

struct Qwen4AttentionWeights {
    bool is_gdn = false;

    // Gated DeltaNet (linear_attention).
    shelf::weights::MatrixWeight in_proj_qkv;
    shelf::weights::MatrixWeight in_proj_z;
    shelf::weights::MatrixWeight in_proj_a;
    shelf::weights::MatrixWeight in_proj_b;
    shelf::weights::MatrixWeight out_proj;
    shelf::gpu::Tensor conv1d;
    shelf::gpu::Tensor norm;
    shelf::gpu::Tensor a_log;
    shelf::gpu::Tensor dt_bias;

    // Qwen Sparse Attention (full_attention).
    shelf::weights::MatrixWeight q_proj;
    shelf::weights::MatrixWeight k_proj;
    shelf::weights::MatrixWeight v_proj;
    shelf::weights::MatrixWeight o_proj;
    shelf::gpu::Tensor q_norm;
    shelf::gpu::Tensor k_norm;

    // The indexer is replicated: its KV head count does not divide by TP=2.
    shelf::weights::MatrixWeight index_qk_proj;
    shelf::gpu::Tensor index_q_layernorm;
    shelf::gpu::Tensor index_k_layernorm;
};

struct Qwen4PleWeights {
    bool present = false;
    shelf::weights::MatrixWeight key_proj;    // [hc*hidden, ple_embed_dim]
    shelf::weights::MatrixWeight value_proj;  // [hidden, ple_embed_dim]
    shelf::gpu::Tensor conv1d;                // [hc*hidden, 1, conv_kernel]
    shelf::gpu::Tensor norm_key;
    shelf::gpu::Tensor norm_query;
    shelf::gpu::Tensor norm_conv;
};

// One routed-expert projection of one rank is the shared rank-3 MatrixWeight form:
// experts are contiguous global indices [expert_begin, expert_begin + experts), and the
// encoding-specific plane (EXL3 trellis / MXFP4 native) is described by MatrixWeight.
struct Qwen4ExpertRange {
    std::uint32_t global_experts = 0;
    std::uint32_t local_experts = 0;
    std::uint32_t expert_begin = 0;
};

struct Qwen4MoeWeights {
    shelf::weights::MatrixWeight router;       // [global experts, hidden] replicated
    shelf::weights::MatrixWeight shared_gate;  // [1, hidden] replicated
    shelf::weights::MatrixWeight shared_gate_proj;
    shelf::weights::MatrixWeight shared_up_proj;
    shelf::weights::MatrixWeight shared_down_proj;

    shelf::weights::MatrixWeight gate_experts;
    shelf::weights::MatrixWeight up_experts;
    shelf::weights::MatrixWeight down_experts;
    // Cold experts of the same layer. Empty when the rank keeps every expert in VRAM.
    // A host plane's expert index is the local expert index minus `vram_experts`.
    shelf::weights::MatrixWeight gate_experts_host;
    shelf::weights::MatrixWeight up_experts_host;
    shelf::weights::MatrixWeight down_experts_host;
    Qwen4ExpertRange experts;
};

struct Qwen4LayerWeights {
    Qwen4HyperConnectionWeights attn_hyper_connection;
    Qwen4HyperConnectionWeights mlp_hyper_connection;
    Qwen4AttentionWeights attention;
    Qwen4MoeWeights mlp;
    Qwen4PleWeights ple;
};

struct Qwen4MtpWeights {
    bool present = false;
    shelf::weights::MatrixWeight fc_hidden;
    shelf::weights::MatrixWeight fc_embedding;
    shelf::gpu::Tensor pre_fc_norm_hidden;
    shelf::gpu::Tensor pre_fc_norm_embedding;
    Qwen4HyperConnectionWeights mixer;
    Qwen4LayerWeights layer;
};

struct Qwen4RankWeights {
    shelf::weights::MatrixWeight embed_tokens;  // BF16, pinned host
    shelf::weights::MatrixWeight lm_head;       // replicated EXL3
    Qwen4HyperConnectionWeights mixer;       // model-level stream collapse
    std::vector<Qwen4LayerWeights> layers;
    // The draft head is a rank-local copy on rank 0. It is not sharded by the TP plan.
    Qwen4MtpWeights mtp;
    // Backs the embedding table. Pinned host memory, device-readable.
    shelf::weights::PinnedHostArena pinned_host;
    // Cold routed experts of every layer. Pinned host memory, device-readable.
    shelf::weights::PinnedHostArena expert_host;
    // Device int32 [layers][local_experts]: >= 0 is a VRAM slot, -1 - slot is a host
    // slot. Empty when no expert is offloaded.
    shelf::gpu::Tensor expert_slot_map;
    // Device uint32 [layers][local_experts]: routes observed in the current batch.
    // The expert cache reads and clears it between steps.
    shelf::gpu::Tensor expert_route_freq;
    std::uint32_t vram_experts = 0;
    std::uint32_t host_experts = 0;

    [[nodiscard]] std::uint64_t resident_bytes() const noexcept;
    [[nodiscard]] std::uint64_t host_pinned_bytes() const noexcept {
        return pinned_host.used();
    }
    [[nodiscard]] std::uint64_t host_expert_bytes() const noexcept {
        return expert_host.used();
    }
};

namespace detail {

inline std::uint64_t tensor_bytes(const gpu::Tensor& tensor) noexcept {
    if (tensor.ndim() == 0) return 0;
    std::size_t bytes = 0;
    if (!tensor.required_span_bytes(bytes).ok()) return 0;
    return bytes;
}

inline std::uint64_t matrix_bytes(const ::shelf::weights::MatrixWeight& weight) noexcept {
    const gpu::Tensor* tensors[] = {
        &weight.bf16,          &weight.data,          &weight.codes,
        &weight.scales,        &weight.row_ref,       &weight.compute_codes,
        &weight.compute_scales_bf16, &weight.exl3_suh, &weight.exl3_svh,
        &weight.exl3_marker};
    std::uint64_t total = 0;
    for (const gpu::Tensor* tensor : tensors) total += tensor_bytes(*tensor);
    return total;
}

inline void add_matrix(std::uint64_t& total, const ::shelf::weights::MatrixWeight& w) {
    total += matrix_bytes(w);
}

inline void add_tensor(std::uint64_t& total, const gpu::Tensor& t) {
    total += tensor_bytes(t);
}

inline void add_hyper(std::uint64_t& total, const Qwen4HyperConnectionWeights& hc) {
    add_matrix(total, hc.input_mix_down);
    add_matrix(total, hc.input_mix_up);
    add_matrix(total, hc.block_inject);
    add_tensor(total, hc.hc_norm);
}

}  // namespace detail

inline std::uint64_t Qwen4RankWeights::resident_bytes() const noexcept {
    std::uint64_t total = 0;
    detail::add_matrix(total, embed_tokens);
    detail::add_matrix(total, lm_head);
    detail::add_hyper(total, mixer);
    if (mtp.present) {
        detail::add_matrix(total, mtp.fc_hidden);
        detail::add_matrix(total, mtp.fc_embedding);
        detail::add_tensor(total, mtp.pre_fc_norm_hidden);
        detail::add_tensor(total, mtp.pre_fc_norm_embedding);
        detail::add_hyper(total, mtp.mixer);
        detail::add_hyper(total, mtp.layer.attn_hyper_connection);
        detail::add_hyper(total, mtp.layer.mlp_hyper_connection);
        detail::add_matrix(total, mtp.layer.attention.q_proj);
        detail::add_matrix(total, mtp.layer.attention.k_proj);
        detail::add_matrix(total, mtp.layer.attention.v_proj);
        detail::add_matrix(total, mtp.layer.attention.o_proj);
        detail::add_tensor(total, mtp.layer.attention.q_norm);
        detail::add_tensor(total, mtp.layer.attention.k_norm);
        detail::add_matrix(total, mtp.layer.attention.index_qk_proj);
        detail::add_tensor(total, mtp.layer.attention.index_q_layernorm);
        detail::add_tensor(total, mtp.layer.attention.index_k_layernorm);
        detail::add_matrix(total, mtp.layer.mlp.router);
        detail::add_matrix(total, mtp.layer.mlp.shared_gate);
        detail::add_matrix(total, mtp.layer.mlp.shared_gate_proj);
        detail::add_matrix(total, mtp.layer.mlp.shared_up_proj);
        detail::add_matrix(total, mtp.layer.mlp.shared_down_proj);
        detail::add_matrix(total, mtp.layer.mlp.gate_experts);
        detail::add_matrix(total, mtp.layer.mlp.up_experts);
        detail::add_matrix(total, mtp.layer.mlp.down_experts);
        detail::add_matrix(total, mtp.layer.ple.key_proj);
        detail::add_matrix(total, mtp.layer.ple.value_proj);
        detail::add_tensor(total, mtp.layer.ple.conv1d);
        detail::add_tensor(total, mtp.layer.ple.norm_key);
        detail::add_tensor(total, mtp.layer.ple.norm_query);
        detail::add_tensor(total, mtp.layer.ple.norm_conv);
    }
    for (const Qwen4LayerWeights& layer : layers) {
        detail::add_hyper(total, layer.attn_hyper_connection);
        detail::add_hyper(total, layer.mlp_hyper_connection);
        detail::add_matrix(total, layer.attention.in_proj_qkv);
        detail::add_matrix(total, layer.attention.in_proj_z);
        detail::add_matrix(total, layer.attention.in_proj_a);
        detail::add_matrix(total, layer.attention.in_proj_b);
        detail::add_matrix(total, layer.attention.out_proj);
        detail::add_tensor(total, layer.attention.conv1d);
        detail::add_tensor(total, layer.attention.norm);
        detail::add_tensor(total, layer.attention.a_log);
        detail::add_tensor(total, layer.attention.dt_bias);
        detail::add_matrix(total, layer.attention.q_proj);
        detail::add_matrix(total, layer.attention.k_proj);
        detail::add_matrix(total, layer.attention.v_proj);
        detail::add_matrix(total, layer.attention.o_proj);
        detail::add_tensor(total, layer.attention.q_norm);
        detail::add_tensor(total, layer.attention.k_norm);
        detail::add_matrix(total, layer.attention.index_qk_proj);
        detail::add_tensor(total, layer.attention.index_q_layernorm);
        detail::add_tensor(total, layer.attention.index_k_layernorm);
        detail::add_matrix(total, layer.mlp.router);
        detail::add_matrix(total, layer.mlp.shared_gate);
        detail::add_matrix(total, layer.mlp.shared_gate_proj);
        detail::add_matrix(total, layer.mlp.shared_up_proj);
        detail::add_matrix(total, layer.mlp.shared_down_proj);
        detail::add_matrix(total, layer.mlp.gate_experts);
        detail::add_matrix(total, layer.mlp.up_experts);
        detail::add_matrix(total, layer.mlp.down_experts);
        detail::add_matrix(total, layer.ple.key_proj);
        detail::add_matrix(total, layer.ple.value_proj);
        detail::add_tensor(total, layer.ple.conv1d);
        detail::add_tensor(total, layer.ple.norm_key);
        detail::add_tensor(total, layer.ple.norm_query);
        detail::add_tensor(total, layer.ple.norm_conv);
    }
    return total;
}

inline void note_exl3_linear(const Qwen4HyperConnectionWeights& w,
                             shelf::weights::Exl3LinearShape& shape) noexcept {
    shelf::weights::note_exl3_linear(w.input_mix_down, shape);
    shelf::weights::note_exl3_linear(w.input_mix_up, shape);
    shelf::weights::note_exl3_linear(w.block_inject, shape);
}

inline void note_exl3_linear(const Qwen4AttentionWeights& w,
                             shelf::weights::Exl3LinearShape& shape) noexcept {
    const shelf::weights::MatrixWeight* projections[] = {
        &w.in_proj_qkv, &w.in_proj_z,  &w.in_proj_a, &w.in_proj_b,
        &w.out_proj,    &w.q_proj,     &w.k_proj,    &w.v_proj,
        &w.o_proj,      &w.index_qk_proj};
    for (const shelf::weights::MatrixWeight* m : projections) {
        shelf::weights::note_exl3_linear(*m, shape);
    }
}

inline void note_exl3_linear(const Qwen4MoeWeights& w,
                             shelf::weights::Exl3LinearShape& shape) noexcept {
    shelf::weights::note_exl3_linear(w.router, shape);
    shelf::weights::note_exl3_linear(w.shared_gate, shape);
    shelf::weights::note_exl3_linear(w.shared_gate_proj, shape);
    shelf::weights::note_exl3_linear(w.shared_up_proj, shape);
    shelf::weights::note_exl3_linear(w.shared_down_proj, shape);
    shelf::weights::note_exl3_linear(w.gate_experts, shape);
    shelf::weights::note_exl3_linear(w.up_experts, shape);
    shelf::weights::note_exl3_linear(w.down_experts, shape);
}

inline void note_exl3_linear(const Qwen4PleWeights& w,
                             shelf::weights::Exl3LinearShape& shape) noexcept {
    shelf::weights::note_exl3_linear(w.key_proj, shape);
    shelf::weights::note_exl3_linear(w.value_proj, shape);
}

// The staging-plane geometry of this rank's linears. The LM head and the MTP block are
// excluded: the LM head stays on the fused path, and the MTP block runs in its own executor.
inline shelf::weights::Exl3LinearShape exl3_linear_shape(
    const Qwen4RankWeights& weights) noexcept {
    shelf::weights::Exl3LinearShape shape;
    note_exl3_linear(weights.mixer, shape);
    for (const Qwen4LayerWeights& layer : weights.layers) {
        note_exl3_linear(layer.attn_hyper_connection, shape);
        note_exl3_linear(layer.mlp_hyper_connection, shape);
        note_exl3_linear(layer.attention, shape);
        note_exl3_linear(layer.mlp, shape);
        note_exl3_linear(layer.ple, shape);
    }
    return shape;
}

// The staging-plane geometry of the MTP block and the LM head it ends with. The drafter
// runs in its own executor, so both shapes share that executor's staging plane.
inline shelf::weights::Exl3LinearShape mtp_exl3_linear_shape(
    const Qwen4RankWeights& weights) noexcept {
    shelf::weights::Exl3LinearShape shape;
    if (!weights.mtp.present) return shape;
    const Qwen4MtpWeights& mtp = weights.mtp;
    shelf::weights::note_exl3_linear(mtp.fc_hidden, shape);
    shelf::weights::note_exl3_linear(mtp.fc_embedding, shape);
    note_exl3_linear(mtp.mixer, shape);
    note_exl3_linear(mtp.layer.attn_hyper_connection, shape);
    note_exl3_linear(mtp.layer.mlp_hyper_connection, shape);
    note_exl3_linear(mtp.layer.attention, shape);
    note_exl3_linear(mtp.layer.mlp, shape);
    note_exl3_linear(mtp.layer.ple, shape);
    const shelf::weights::MatrixWeight& head = weights.lm_head;
    if (head.encoding == shelf::weights::MatrixEncoding::Exl3) {
        const std::size_t head_k = head.k_padded > head.cols ? head.k_padded : head.cols;
        if (head_k > shape.max_k) shape.max_k = head_k;
        const std::size_t head_accum = head.rows * sizeof(float) * 32u;
        if (head_accum > shape.max_int8_decode_accum_bytes)
            shape.max_int8_decode_accum_bytes = head_accum;
    }
    return shape;
}

struct Qwen4LoadOptions {
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
    // Routed expert IDs follow the expert-parallel rank. The backbone, shared expert and
    // each local expert's matrix follow tp_size / tp_rank. ep_size == 0 means EP=1.
    std::uint32_t ep_size = 0;
    std::uint32_t ep_rank = 0;
    bool ep_enabled = false;
    // The backbone's TP geometry when it differs from the routed-expert TP. EP>1 with
    // TP==1 uses the EP ranks as the backbone's tensor group, so the trunk is not
    // replicated. Zero means "same as tp_size / tp_rank".
    std::uint32_t backbone_tp_size = 0;
    std::uint32_t backbone_tp_rank = 0;
    bool verify_quantized_payload_crc = false;
    // Text-only is the first target. MTP and Vision are not loaded by this path.
    bool load_mtp = false;
    // Load the MTP block on every rank and split its attention / expert planes. When
    // false only rank 0 loads the block and it stays whole.
    bool mtp_split = false;
    bool load_vision = false;
    // Load the embedding table, LM head and MTP block only. Used by the MTP draft-head
    // test and by a rank that does not need the trunk.
    bool mtp_only = false;
    // Routed experts kept in pinned host memory per layer. 0 keeps every expert in VRAM.
    // The remaining local experts stay in VRAM and are addressed by the slot map.
    std::uint32_t moe_host_experts = 0;
    // Quantize the BF16 lm head to INT8 W32 while loading. Disabled by SHELF_LM_HEAD_INT8=0.
    bool quantize_lm_head_int8_w32 = true;
    // A pipeline stage loads only its own layer range. Embedding and final mixer / LM head
    // follow the first / last rule. A stage combined with an expert-axis rank is not wired.
    shelf::qwen_hybrid::PipelineStage stage;
};




}  // namespace qwen4_hybrid
}  // namespace shelf
