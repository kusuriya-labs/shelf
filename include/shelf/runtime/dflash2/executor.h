#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/inference/execution/drafter_linear.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/runtime/dflash2/weights.h>
#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/kernels/dflash2/feature_concat.h>
#include <shelf/kernels/optimized/embedding.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/weights/matrix_weight.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace shelf::runtime::dflash2 {

struct DFlash2ContextState;

class DFlash2ProposalDistributor {
public:
    virtual ~DFlash2ProposalDistributor() = default;
    virtual Status distribute(
        const bf16_t* hidden,
        uint32_t hidden_stride,
        uint32_t rows,
        int32_t* topk_ids,
        float* topk_logits,
        float* normalizers,
        hipStream_t stream) = 0;
};

struct DFlash2TpAllReduceState {
    uint32_t self_rank = 0u;
    uint32_t max_rows = 0u;
    void* my_inbox = nullptr;
    void* peer_inbox = nullptr;
    uint32_t* my_flags = nullptr;
    uint32_t* peer_flags = nullptr;
    uint32_t* my_seq = nullptr;
    const uint32_t* aborted = nullptr;
};

struct DFlash2Executor;

struct DFlash2TpPeerRuntime {
    DFlash2Executor* draft = nullptr;
    DFlash2ContextState* context = nullptr;
    int device = -1;
    hipStream_t stream = nullptr;
};

struct DFlash2ExecutorConfig {
    uint32_t max_rows = 0;
    uint32_t max_batch_rows = 0;
    uint32_t max_context_rows = 0;
    uint32_t max_prefill_feature_rows = 0;
    const shelf::weights::MatrixWeight* target_lm_head = nullptr;
    const shelf::weights::MatrixWeight* target_embed_tokens = nullptr;
    // Vocabulary shard owned by this drafter. `target_lm_head` holds only `local_vocab`
    // rows starting at `vocab_offset`, and the proposal logits keep that width.
    // `local_vocab == 0` keeps the whole checkpoint vocabulary.
    uint32_t vocab_offset = 0;
    uint32_t local_vocab = 0;
    DFlash2ProposalDistributor* proposal_distributor = nullptr;
    // Shards of the target embedding table. The drafter reads the whole
    // vocabulary, so it looks a token up across every rank's shard. Empty keeps
    // `target_embed_tokens` as the single table.
    shelf::kernel::EmbeddingShardTable target_embed_shards{};
    std::size_t coarse_head_bytes = 0;
    const void* shared_head_screen_codes = nullptr;
    const uint16_t* shared_head_screen_scales = nullptr;
    const void* shared_head_screen_source = nullptr;
    shelf::kernel::HeadScreenMode shared_head_screen_mode = shelf::kernel::HeadScreenMode::Off;
    uint32_t shared_head_screen_hot = 0;
    bool need_proposal_normalizers = true;
    float target_output_multiplier = 1.0f;
    float target_final_logit_softcapping = 0.0f;
    hipStream_t init_stream = nullptr;
    bool backbone_only = false;
    DFlash2TpAllReduceState tp_ar{};
};

struct DFlash2GraphDeleter {
    void operator()(hipGraphExec_t graph) const noexcept;
};

using DFlash2GraphPtr = std::unique_ptr<std::remove_pointer_t<hipGraphExec_t>, DFlash2GraphDeleter>;

struct DFlash2BatchGraphEntry {
    uint32_t request_count = 0u;
    uint32_t total_rows = 0u;
    uint32_t max_block_rows = 0u;
    DFlash2GraphPtr graph;
};

struct DFlash2Executor {
    std::vector<DFlash2GraphPtr> proposal_graphs;
    std::vector<DFlash2BatchGraphEntry> batch_proposal_graphs;
    bool proposal_graph_enabled = false;
    const DFlash2Config* config = nullptr;
    const DFlash2Weights* weights = nullptr;
    uint32_t max_rows = 0;
    uint32_t max_context_rows = 0;
    uint32_t vocab_offset = 0;
    uint32_t local_vocab = 0;
    uint32_t lm_head_rows = 0;
    bool proposal_sharded = false;
    bool need_proposal_normalizers = true;
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 0.0f;
    bool selector_softcap_after_correction = false;
    DFlash2ProposalDistributor* proposal_distributor = nullptr;

    gpu::Tensor target_concat;
    gpu::Tensor target_fc;
    gpu::Tensor target_feature;

    gpu::Tensor conv_dynamic;
    gpu::Tensor conv_output;

    gpu::Tensor layer_input_norm;
    gpu::Tensor attention_prepared;
    gpu::Tensor q_raw;
    gpu::Tensor q_norm;
    gpu::Tensor q_rope;
    gpu::Tensor k_noise_raw;
    gpu::Tensor k_noise_norm;
    gpu::Tensor k_noise_rope;
    gpu::Tensor v_noise;
    gpu::Tensor attention_context;
    gpu::Tensor attention_o;
    gpu::Tensor attention_finished;
    gpu::Tensor attention_residual;
    gpu::Tensor post_attention_norm;
    gpu::Tensor mlp_prepared;
    gpu::Tensor mlp_gate;
    gpu::Tensor mlp_up;
    gpu::Tensor mlp_swiglu;
    gpu::Tensor mlp_down;
    gpu::Tensor mlp_finished;

    gpu::Tensor k_ctx_raw;
    gpu::Tensor k_ctx_norm;
    gpu::Tensor k_ctx_rope;
    gpu::Tensor v_ctx;

    gpu::Tensor backbone_hidden_a;
    gpu::Tensor backbone_hidden_b;
    gpu::Tensor backbone_output;

    const shelf::weights::MatrixWeight* target_lm_head = nullptr;
    const shelf::weights::MatrixWeight* target_embed_tokens = nullptr;
    shelf::kernel::EmbeddingShardTable target_embed_shards{};
    uint32_t draft_rows = 0;

    gpu::Tensor noise_token_ids;
    gpu::Tensor noise_embedding;

    gpu::Tensor selector_hidden_proj;
    gpu::Tensor proposal_logits;
    gpu::Tensor proposal_vocab_stats;
    gpu::Tensor proposal_topk_ids;
    gpu::Tensor proposal_topk_logits;
    gpu::Tensor proposal_tokens;
    gpu::Tensor topk_scratch_ids;
    gpu::Tensor topk_scratch_logits;
    shelf::execution::LinearWorkspace linear_workspace;
    gpu::Tensor activation_codes;
    gpu::Tensor activation_scales;
    gpu::Tensor exl3_lm_head_accum;
    gpu::Tensor head_screen_codes;
    gpu::Tensor head_screen_scales;
    const void* head_screen_codes_ptr = nullptr;
    const uint16_t* head_screen_scales_ptr = nullptr;
    shelf::kernel::HeadScreenMode head_screen_mode = shelf::kernel::HeadScreenMode::Off;
    uint32_t head_screen_hot = 0;

    gpu::Tensor conv_row_has_prev;
    gpu::Tensor batch_descriptors;
    gpu::Tensor rope_inv_freq;

    std::vector<uint8_t> srd_shared_qkv_su;
    std::vector<uint8_t> srd_shared_kv_su;
    std::vector<uint8_t> srd_shared_gu_su;

    DFlash2TpAllReduceState tp_ar{};
    DFlash2TpPeerRuntime* tp_peer = nullptr;

    bool initialized = false;
};

Result<DFlash2Executor> create_dflash2_executor(
    const DFlash2Config& config,
    const DFlash2Weights& weights,
    gpu::GpuArena& arena,
    const DFlash2ExecutorConfig& exec_config);

Status dflash2_executor_shutdown(DFlash2Executor& executor) noexcept;

Status dflash2_linear(
    const shelf::weights::MatrixWeight& weight,
    const bf16_t* input,
    uint32_t input_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    const char* tag,
    hipStream_t stream,
    bool allow_exact_rows = true);

Status dflash2_project_target_features(
    DFlash2Executor& executor,
    const bf16_t* const* target_taps,
    uint32_t tap_count,
    uint32_t rows,
    hipStream_t stream);

Status dflash2_grouped_conv_prepare(
    DFlash2Executor& executor,
    const bf16_t* hidden,
    const DFlash2LayerWeights& layer,
    bool attention_conv,
    uint32_t rows,
    bf16_t* output,
    hipStream_t stream);

Status dflash2_grouped_conv_finish(
    DFlash2Executor& executor,
    const bf16_t* hidden,
    const DFlash2LayerWeights& layer,
    bool attention_conv,
    uint32_t rows,
    bf16_t* output,
    hipStream_t stream);

Status dflash2_forward_layer_stateless(
    DFlash2Executor& executor,
    uint32_t layer_index,
    const bf16_t* hidden_in,
    const bf16_t* target_feature,
    uint32_t context_rows,
    uint32_t context_position_start,
    uint32_t block_position_start,
    uint32_t block_rows,
    bf16_t* output,
    hipStream_t stream);

Status dflash2_forward_backbone_stateless(
    DFlash2Executor& executor,
    const bf16_t* noise_embedding,
    const bf16_t* target_feature,
    uint32_t context_rows,
    uint32_t context_position_start,
    uint32_t block_position_start,
    uint32_t block_rows,
    bf16_t* output,
    hipStream_t stream);

Status dflash2_compute_target_logits(
    DFlash2Executor& executor,
    const bf16_t* hidden,
    uint32_t rows,
    float* logits,
    uint32_t logits_row_stride,
    hipStream_t stream);

Status dflash2_run_candidate_selector(
    DFlash2Executor& executor,
    const bf16_t* hidden_proj,
    const int32_t* topk_ids,
    const float* topk_logits,
    uint32_t draft_rows,
    int32_t anchor_token,
    int32_t* output_draft_tokens,
    hipStream_t stream,
    const shelf::kernel::DFlash2SelectorSamplingParams* sampling = nullptr);

struct DFlash2AdaptiveTreeLaunchConfig {
    shelf::kernel::DFlash2AdaptiveTreeDeviceOut* tree_out = nullptr;
    uint32_t position = 0u;
    uint32_t max_nodes = shelf::kernel::kDflash2AdaptiveTreeMaxNodes;
    uint32_t force_chain = 0u;
    float p_lock = 0.85f;
    float ext_gamma = 0.75f;
};

Status dflash2_select_draft_tokens(
    DFlash2Executor& executor,
    const bf16_t* final_hidden,
    uint32_t block_rows,
    int32_t anchor_token,
    int32_t* output_draft_tokens,
    hipStream_t stream,
    const shelf::kernel::DFlash2SelectorSamplingParams* sampling = nullptr,
    const DFlash2AdaptiveTreeLaunchConfig* adaptive_tree = nullptr);

Status dflash2_forward_and_select_stateless(
    DFlash2Executor& executor,
    const bf16_t* noise_embedding,
    const bf16_t* target_feature,
    uint32_t context_rows,
    uint32_t context_position_start,
    uint32_t block_position_start,
    uint32_t block_rows,
    int32_t anchor_token,
    int32_t* output_draft_tokens,
    hipStream_t stream);

Status dflash2_forward_layer_cached(
    DFlash2Executor& executor,
    const DFlash2ContextState& context,
    uint32_t layer_index,
    const bf16_t* hidden_in,
    uint32_t block_position_start,
    uint32_t block_rows,
    bf16_t* output,
    hipStream_t stream);

Status dflash2_forward_backbone_cached(
    DFlash2Executor& executor,
    const DFlash2ContextState& context,
    const bf16_t* noise_embedding,
    uint32_t block_position_start,
    uint32_t block_rows,
    bf16_t* output,
    hipStream_t stream);

Status dflash2_forward_and_select_cached(
    DFlash2Executor& executor,
    const DFlash2ContextState& context,
    const bf16_t* noise_embedding,
    uint32_t block_position_start,
    uint32_t block_rows,
    int32_t anchor_token,
    int32_t* output_draft_tokens,
    hipStream_t stream,
    const shelf::kernel::DFlash2SelectorSamplingParams* sampling = nullptr,
    const DFlash2AdaptiveTreeLaunchConfig* adaptive_tree = nullptr);

Status dflash2_prepare_noise_embedding(
    DFlash2Executor& executor,
    int32_t anchor_token,
    uint32_t block_rows,
    hipStream_t stream);

Status dflash2_propose_cached(
    DFlash2Executor& executor,
    const DFlash2ContextState& context,
    int32_t anchor_token,
    uint32_t num_drafts,
    int32_t* output_drafts,
    hipStream_t stream,
    const shelf::kernel::DFlash2SelectorSamplingParams* sampling = nullptr,
    const DFlash2AdaptiveTreeLaunchConfig* adaptive_tree = nullptr);

struct DFlash2ProposeRequest {
    const DFlash2ContextState* context = nullptr;
    int32_t anchor_token = 0;
    uint32_t num_drafts = 0u;
    shelf::kernel::DFlash2SelectorSamplingParams sampling{};
};

Status dflash2_propose_batch(
    DFlash2Executor& executor,
    const DFlash2ProposeRequest* requests,
    int32_t* const* output_drafts,
    uint32_t request_count,
    hipStream_t stream);

struct DFlash2TargetTapAppendRequest {
    DFlash2ContextState* context = nullptr;
    std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> taps{};
    uint32_t position = 0u;
};

Status dflash2_append_target_taps_batch(
    DFlash2Executor& executor,
    const DFlash2TargetTapAppendRequest* requests,
    uint32_t request_count,
    hipStream_t stream);

struct DFlash2MultiTapAppendSlot {
    DFlash2ContextState* context = nullptr;
    uint32_t src_row_begin = 0u;
    uint32_t rows = 0u;
    uint32_t position_start = 0u;
};

Status dflash2_append_target_taps_multi(
    DFlash2Executor& executor,
    const bf16_t* const* target_taps_base,
    uint32_t tap_count,
    const DFlash2MultiTapAppendSlot* slots,
    uint32_t slot_count,
    hipStream_t stream);

Status dflash2_append_target_taps(
    DFlash2Executor& executor,
    DFlash2ContextState& context,
    const bf16_t* const* target_taps,
    uint32_t tap_count,
    uint32_t rows,
    uint32_t position_start,
    hipStream_t stream,
    bool prefill = false);

}
