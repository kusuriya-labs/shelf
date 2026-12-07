#include <shelf/runtime/dflash2/dflash2_footprint.h>

#include <shelf/runtime/dflash2_config.h>
#include <shelf/runtime/dflash2_spec_decoder.h>
#include <shelf/runtime/spec_decode.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <shelf/runtime/program/int8_activation_workspace.h>
#include <shelf/kernels/dflash2/batch.h>
#include <shelf/kernels/dflash2/topk.h>
#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/kernels/optimized/linear/head_screen.h>

#include <algorithm>
#include <cstring>

namespace shelf {
namespace runtime {

namespace {

constexpr std::size_t kAlignBytes = 256u;

std::size_t align_up(std::size_t bytes) noexcept {
    return ((bytes + kAlignBytes - 1u) / kAlignBytes) * kAlignBytes;
}

std::size_t rows_for(const ::shelf::runtime::DFlash2Config& config, uint32_t drafts, uint32_t sessions, uint32_t tree_budget) noexcept {
    const std::size_t block_size = config.block_size == 0u ? 1u : config.block_size;
    const std::size_t batch_rows =
        dflash2_session_rows(block_size, drafts, tree_budget) * (sessions == 0u ? 1u : sessions);
    return std::max(block_size,
                    std::min<std::size_t>(batch_rows, kDFlash2SpecMaxVerifyRows));
}

}  // namespace

std::size_t dflash2_coarse_head_bytes(const weights::MatrixWeight& head) noexcept {
    if (head.encoding != weights::MatrixEncoding::Exl3 ||
        head.quant_spec != quantization::QuantSpecId::EXL3_MUL24_INT8_V1 ||
        head.exl3_rate_blocks.ndim() != 0u || head.exl3_ka != 6 || head.exl3_half || head.partition || head.preshuffled ||
        head.k_padded != head.cols || head.cols == 0u || (head.cols % 128u) != 0u ||
        head.rows == 0u || (head.rows % 128u) != 0u ||
        (head.rows / 128u) > shelf::kernel::kHeadScreenMaxBlocks)
        return 0;
    return shelf::kernel::head_screen_table_bytes(
        head.rows, head.cols, shelf::kernel::default_head_screen_mode());
}

std::size_t dflash2_codebook_bytes(const ::shelf::runtime::DFlash2Config& config,
                                   bool int8_w32) noexcept {
    if (config.vocab_size == 0u || config.selector_rank == 0u) return 0u;
    if (int8_w32) {
        if ((config.selector_rank % 32u) != 0u) return 0u;
        const std::size_t per_row = config.selector_rank + (config.selector_rank / 32u) * sizeof(fp16_t);
        return 2u * config.vocab_size * per_row;
    }
    return 2u * config.vocab_size * config.selector_rank * sizeof(bf16_t);
}

bool dflash2_prefill_rows(const ::shelf::runtime::DFlash2Config& config, uint32_t tp,
                          const char* value, uint32_t& rows) noexcept {
    if (value != nullptr && std::strcmp(value, "8") != 0 &&
        (config.block_size != 16u || std::strcmp(value, "16") != 0) &&
        std::strcmp(value, "256") != 0) return false;
    const bool enabled = value == nullptr || std::strcmp(value, "256") == 0;
    rows = enabled && tp == 1u && (config.block_size == 8u || config.block_size == 16u) &&
                   config.sliding_window >= 256u ? 256u : 0u;
    return true;
}

std::size_t dflash2_context_state_bytes(const ::shelf::runtime::DFlash2Config& config) noexcept {
    return align_up(config.context_ring_bytes());
}

std::size_t dflash2_spec_workspace_bytes(const DFlash2SpecDecoderConfig& config,
                                         const ::shelf::state::GdnStatePoolDeviceView& view,
                                         bool step_buffers,
                                         bool rec_snapshot) noexcept {
    const std::size_t verify_rows = kDFlash2SpecMaxVerifyRows;
    std::size_t total = align_up(verify_rows * sizeof(int32_t)) +
                        align_up(2u * verify_rows * sizeof(int32_t));

    const std::size_t conv_bytes =
        static_cast<std::size_t>(view.conv_slot_stride) * sizeof(bf16_t);
    const std::size_t rec_bytes =
        static_cast<std::size_t>(view.recurrent_slot_stride) * sizeof(::shelf::state::GdnStateScalar);
    total += align_up(conv_bytes) + (rec_snapshot ? align_up(rec_bytes) : 0u);
    if (!step_buffers) {
        return total + align_up(sizeof(::shelf::runtime::DeviceRequestDescriptor));
    }

    const uint32_t history_rows = std::max(1u, config.verify_drafts()) +
                                  (config.tree ? 1u + config.tree_extra : 0u);
    total += align_up(static_cast<std::size_t>(history_rows) * view.conv_slot_stride *
                      sizeof(bf16_t));
    if (config.tree) {
        total += align_up(static_cast<std::size_t>(history_rows) * view.recurrent_slot_stride *
                          sizeof(::shelf::state::GdnStateScalar));
        total += align_up((2u * history_rows + 16u * history_rows) * sizeof(uint32_t));
        total += align_up((4u * history_rows + 1u + history_rows * (history_rows + 1u) / 2u) *
                          sizeof(uint32_t));
    }

    const std::size_t log_rows = static_cast<std::size_t>(config.verify_drafts()) + 1u;
    const std::size_t states = view.num_gdn_states;
    const std::size_t dper = log_rows * static_cast<std::size_t>(view.num_v_heads) * view.head_v;
    const std::size_t kper = log_rows * static_cast<std::size_t>(view.num_v_heads) * view.head_k;
    const std::size_t aper = log_rows * static_cast<std::size_t>(view.num_v_heads);
    total += align_up(states * (dper + kper + aper) * sizeof(float));
    total += align_up(sizeof(::shelf::runtime::DeviceRequestDescriptor));
    return total;
}

std::size_t dflash2_spec_workspace_bytes(const DFlash2SpecDecoderConfig& config,
                                         const ::shelf::state::GdnStatePool& pool,
                                         bool step_buffers,
                                         bool rec_snapshot) noexcept {
    return dflash2_spec_workspace_bytes(config, pool.device_view(), step_buffers, rec_snapshot);
}

std::size_t dflash2_batch_tree_metadata_bytes(std::size_t max_rows, uint32_t tree_budget) noexcept {
    if (tree_budget == 0u) return 0u;
    return 5u * align_up(max_rows * sizeof(uint32_t)) +
        align_up((max_rows + 1u) * sizeof(uint32_t)) +
        align_up(max_rows * tree_budget * sizeof(uint32_t)) +
        align_up(max_rows * sizeof(shelf::kernel::DFlash2TreeProbabilities));
}

std::size_t dflash2_spec_batch_context_bytes(const ::shelf::state::GdnStatePoolDeviceView& view,
                                             std::size_t max_rows, uint32_t tree_budget) noexcept {
    std::size_t total = align_up(max_rows * sizeof(int32_t)) +
                        align_up(2u * max_rows * sizeof(int32_t));
    total += dflash2_batch_tree_metadata_bytes(max_rows, tree_budget);
    total += align_up(max_rows * view.conv_slot_stride * sizeof(bf16_t));
    total += 2u * align_up(max_rows * sizeof(uint32_t));

    const std::size_t states = view.num_gdn_states;
    const std::size_t dper = max_rows * static_cast<std::size_t>(view.num_v_heads) * view.head_v;
    const std::size_t kper = max_rows * static_cast<std::size_t>(view.num_v_heads) * view.head_k;
    const std::size_t aper = max_rows * static_cast<std::size_t>(view.num_v_heads);
    total += align_up(states * dper * sizeof(float)) +
             align_up(states * kper * sizeof(float)) +
             align_up(states * aper * sizeof(float));
    return total;
}

std::size_t dflash2_spec_batch_context_bytes(const ::shelf::state::GdnStatePool& pool,
                                             std::size_t max_rows, uint32_t tree_budget) noexcept {
    return dflash2_spec_batch_context_bytes(pool.device_view(), max_rows, tree_budget);
}

std::size_t dflash2_draft_scratch_bytes(const ::shelf::runtime::DFlash2Config& config,
                                        std::size_t rows,
                                        std::size_t lm_head_k,
                                        std::size_t prefill_rows,
                                        bool exl3_mul24_head,
                                        bool quantized_linear) noexcept {
    const std::size_t hidden = config.hidden_size;
    const std::size_t intermediate = config.intermediate_size;
    const std::size_t q_features = config.attention_q_rows();
    const std::size_t kv_features = config.attention_kv_rows();
    const std::size_t ctx_rows = config.sliding_window == 0u ? rows : config.sliding_window;
    const std::size_t draft = rows;
    const std::size_t feature_rows = std::max(rows, std::min(prefill_rows, ctx_rows));

    std::size_t bf16_rows = 0u;
    bf16_rows += 16u * rows * hidden;
    bf16_rows += 4u * rows * q_features;
    bf16_rows += 4u * rows * kv_features;
    bf16_rows += 4u * ctx_rows * kv_features;
    bf16_rows += 3u * rows * intermediate;
    bf16_rows += rows * config.tap_feature_size();
    bf16_rows += (feature_rows - rows) * (config.tap_feature_size() + 2u * hidden);
    bf16_rows += rows * config.conv_projection_rows();
    bf16_rows += draft * config.selector_rank;
    std::size_t total = align_up(bf16_rows * sizeof(bf16_t));

    const std::size_t logits_bytes = align_up(draft * config.vocab_size * sizeof(float));
    total += logits_bytes;
    if (exl3_mul24_head) total += logits_bytes;
    total += align_up(draft * config.selector_top_k * (sizeof(int32_t) + sizeof(float)));
    total += align_up(draft * (1u + 2u * ::shelf::kernel::kDflash2TopKScratchPerRow) *
                      sizeof(int32_t));

    const uint32_t act_k = static_cast<uint32_t>(
        std::max<std::size_t>(hidden, std::max<std::size_t>(lm_head_k, 1u)));
    const auto act_layout =
        ::shelf::runtime::Int8ActivationWorkspaceLayout::make(act_k, static_cast<uint32_t>(draft));
    total += align_up(act_layout.codes_bytes()) + align_up(act_layout.scales_bytes());

    if (quantized_linear) {
        const std::size_t linear_rows = std::max(rows, ctx_rows);
        const auto linear_layout = ::shelf::runtime::Int8ActivationWorkspaceLayout::make(
            static_cast<uint32_t>(std::max({hidden, intermediate, config.tap_feature_size()})),
            static_cast<uint32_t>(linear_rows));
        total += align_up(linear_layout.codes_bytes()) + align_up(linear_layout.scales_bytes());
        total += align_up(std::max(rows * 4u, ctx_rows) *
                          std::max({hidden, intermediate, q_features, kv_features}) * sizeof(float));
    }

    total += align_up(rows * (sizeof(uint32_t) + sizeof(int32_t) +
                              sizeof(::shelf::kernel::DFlash2RequestDescriptor)));
    return total;
}

DFlash2Footprint dflash2_footprint(const ::shelf::runtime::DFlash2Config& config,
                                   const DFlash2SpecDecoderConfig& spec_config,
                                   const ::shelf::state::GdnStatePoolDeviceView& view,
                                   std::size_t draft_weights_bytes,
                                   std::size_t lm_head_k,
                                   uint32_t sessions,
                                   std::size_t prefill_rows,
                                   bool exl3_mul24_head,
                                   bool quantized_linear,
                                   uint32_t max_concurrent_requests) noexcept {
    DFlash2Footprint footprint;
    footprint.draft_weights = draft_weights_bytes;
    footprint.draft_scratch =
        dflash2_draft_scratch_bytes(
            config,
            rows_for(config, spec_config.num_drafts, sessions, spec_config.tree_budget),
            lm_head_k, prefill_rows, exl3_mul24_head, quantized_linear);
    footprint.session_slot =
        dflash2_context_state_bytes(config) +
        dflash2_spec_workspace_bytes(spec_config, view, false, false);
    const std::size_t batch_rows = dflash2_batch_max_rows(
        config.block_size == 0u ? 1u : config.block_size, spec_config.num_drafts,
        sessions, max_concurrent_requests, spec_config.tree_budget, spec_config.copy_drafts);
    const std::size_t rec_snapshot_bytes = align_up(
        static_cast<std::size_t>(view.recurrent_slot_stride) *
        sizeof(::shelf::state::GdnStateScalar));
    const std::size_t batch_ctx_bytes =
        dflash2_spec_batch_context_bytes(view, batch_rows, spec_config.tree_budget);
    const std::size_t step_only_bytes =
        dflash2_spec_workspace_bytes(spec_config, view, true, false) -
        dflash2_spec_workspace_bytes(spec_config, view, false, false);
    footprint.spec_batch = rec_snapshot_bytes + std::max(batch_ctx_bytes, step_only_bytes);
    footprint.sessions = sessions == 0u ? 1u : sessions;
    return footprint;
}

DFlash2Footprint dflash2_footprint(const ::shelf::runtime::DFlash2Config& config,
                                   const DFlash2SpecDecoderConfig& spec_config,
                                   const ::shelf::state::GdnStatePool& pool,
                                   std::size_t draft_weights_bytes,
                                   std::size_t lm_head_k,
                                   uint32_t sessions,
                                   std::size_t prefill_rows,
                                   bool exl3_mul24_head,
                                   bool quantized_linear,
                                   uint32_t max_concurrent_requests) noexcept {
    return dflash2_footprint(config, spec_config, pool.device_view(), draft_weights_bytes,
                             lm_head_k, sessions, prefill_rows, exl3_mul24_head,
                             quantized_linear, max_concurrent_requests);
}

}  // namespace runtime
}  // namespace shelf
