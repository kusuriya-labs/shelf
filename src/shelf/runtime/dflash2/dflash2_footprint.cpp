#include <shelf/runtime/dflash2/dflash2_footprint.h>

#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/runtime/spec/spec_decode.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <shelf/runtime/program/int8_activation_workspace.h>
#include <shelf/kernels/dflash2/batch.h>
#include <shelf/kernels/dflash2/topk.h>
#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/kernels/optimized/linear/head_screen.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace shelf {
namespace runtime {

namespace {

constexpr std::size_t kAlignBytes = 256u;

std::size_t align_up(std::size_t bytes) noexcept {
    return ((bytes + kAlignBytes - 1u) / kAlignBytes) * kAlignBytes;
}

std::size_t state_history_bytes(const ExecutorPlan* target, std::size_t rows) noexcept {
    if (target == nullptr) return 0u;
    std::size_t bytes = 0u;
    if (target->uses_qsa_state) {
        const std::size_t entries = rows * target->qsa_layers;
        const std::size_t keys = entries * target->qsa_head_dim * sizeof(bf16_t);
        bytes += align_up(keys * target->qsa_compress_ratio) +
            align_up(entries * 2u * sizeof(uint32_t)) + align_up(keys);
    }
    if (target->uses_ple_conv_state) {
        bytes += align_up(rows * target->ple_conv_layers * target->ple_conv_channels *
                          kernel::kPleConvHistory * sizeof(bf16_t));
    }
    return bytes;
}

}  // namespace

uint32_t DFlash2SpecDecoderConfig::compact_log_rows() const noexcept {
    if (tree) {
        const auto enabled = [](const char* name, bool fallback) {
            const char* value = std::getenv(name);
            return value == nullptr ? fallback : value[0] != '\0' && value[0] != '0';
        };
        if (enabled("SHELF_DFLASH2_TREE_COMPACT_BRANCH", false) ||
            (enabled("SHELF_GDN_VERIFY_CHUNKED", true) && enabled("SHELF_GDN_TREE_CHUNKED", false)))
            return history_rows();
    }
    return verify_drafts() + 1u;
}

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
    rows = enabled && tp >= 1u && (config.block_size == 8u || config.block_size == 16u) &&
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

    const uint32_t history_rows = config.history_rows();
    total += align_up(static_cast<std::size_t>(history_rows) * view.conv_slot_stride *
                      sizeof(bf16_t));
    if (config.tree) {
        total += align_up(static_cast<std::size_t>(history_rows) * view.recurrent_slot_stride *
                          sizeof(::shelf::state::GdnStateScalar));
        total += align_up((2u * history_rows + 16u * history_rows) * sizeof(uint32_t));
        total += align_up((4u * history_rows + 1u + history_rows * (history_rows + 1u) / 2u) *
                          sizeof(uint32_t));
    }

    const std::size_t log_rows = config.compact_log_rows();
    const std::size_t states = view.num_gdn_states;
    const std::size_t dper = log_rows * static_cast<std::size_t>(view.num_v_heads) * view.head_v;
    const std::size_t kper = log_rows * static_cast<std::size_t>(view.num_v_heads) * view.head_k;
    const std::size_t aper = log_rows * static_cast<std::size_t>(view.num_v_heads);
    total += align_up(states * dper * sizeof(float)) + align_up(states * kper * sizeof(float)) +
             align_up(states * aper * sizeof(float));
    total += 2u * align_up(config.state_history_rows() * sizeof(uint32_t));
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

    const auto tensor_bytes = [](std::size_t bytes) {
        return (bytes + 127u) & ~std::size_t{127u};
    };
    const auto bf16_bytes = [&](std::size_t count) {
        return tensor_bytes(count * sizeof(bf16_t));
    };
    std::size_t total = bf16_bytes(feature_rows * config.tap_feature_size()) +
        2u * bf16_bytes(feature_rows * hidden) + 14u * bf16_bytes(rows * hidden) +
        4u * bf16_bytes(rows * q_features) + 4u * bf16_bytes(rows * kv_features) +
        4u * bf16_bytes(ctx_rows * kv_features) + 3u * bf16_bytes(rows * intermediate) +
        bf16_bytes(rows * config.conv_projection_rows()) + bf16_bytes(draft * config.selector_rank);

    const std::size_t padded_vocab = ((config.vocab_size + 127u) / 128u) * 128u;
    const std::size_t logits_bytes = tensor_bytes(draft * padded_vocab * sizeof(float));
    total += logits_bytes;
    if (exl3_mul24_head) total += logits_bytes;
    total += tensor_bytes(draft * 2u * sizeof(float));
    total += 2u * tensor_bytes(draft * config.selector_top_k * sizeof(int32_t));
    total += tensor_bytes(draft * sizeof(int32_t));
    total += 2u * tensor_bytes(draft * ::shelf::kernel::kDflash2TopKScratchPerRow * sizeof(int32_t));

    const uint32_t act_k = static_cast<uint32_t>(
        std::max<std::size_t>(hidden, std::max<std::size_t>(lm_head_k, 1u)));
    const auto act_layout =
        ::shelf::runtime::Int8ActivationWorkspaceLayout::make(act_k, static_cast<uint32_t>(draft));
    total += tensor_bytes(act_layout.codes_bytes()) + tensor_bytes(act_layout.scales_bytes());

    if (quantized_linear) {
        const std::size_t linear_rows = std::max(rows, ctx_rows);
        const auto linear_layout = ::shelf::runtime::Int8ActivationWorkspaceLayout::make(
            static_cast<uint32_t>(std::max({hidden, intermediate, config.tap_feature_size()})),
            static_cast<uint32_t>(linear_rows));
        total += tensor_bytes(linear_layout.codes_bytes()) + tensor_bytes(linear_layout.scales_bytes());
        total += tensor_bytes(std::max(rows * 4u, ctx_rows) *
                          std::max({hidden, intermediate, q_features, kv_features,
                                    config.conv_projection_rows()}) * sizeof(float));
    }

    total += tensor_bytes(rows * sizeof(uint32_t)) + tensor_bytes(rows * sizeof(int32_t)) +
             tensor_bytes(rows * sizeof(::shelf::kernel::DFlash2RequestDescriptor)) +
             tensor_bytes((config.head_dim / 2u) * sizeof(double));
    return align_up(total);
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
                                   uint32_t max_concurrent_requests,
                                   const ExecutorPlan* target_plan) noexcept {
    DFlash2Footprint footprint;
    footprint.draft_weights = draft_weights_bytes;
    const std::size_t proposal_rows = dflash2_batch_max_rows(
        config.block_size, spec_config.num_drafts, sessions, max_concurrent_requests, spec_config.tree_budget);
    const std::size_t batch_rows = dflash2_batch_max_rows(
        config.block_size, spec_config.num_drafts,
        sessions, max_concurrent_requests, spec_config.tree_budget, spec_config.copy_drafts);
    footprint.draft_scratch =
        dflash2_draft_scratch_bytes(
            config,
            std::max(config.block_size, proposal_rows),
            lm_head_k, prefill_rows, exl3_mul24_head, quantized_linear);
    footprint.session_slot =
        dflash2_context_state_bytes(config) +
        dflash2_spec_workspace_bytes(spec_config, view, false, false);
    const std::size_t rec_snapshot_bytes = align_up(
        static_cast<std::size_t>(view.recurrent_slot_stride) *
        sizeof(::shelf::state::GdnStateScalar));
    const std::size_t batch_ctx_bytes =
        dflash2_spec_batch_context_bytes(view, batch_rows, spec_config.tree_budget);
    const std::size_t step_only_bytes =
        dflash2_spec_workspace_bytes(spec_config, view, true, false) -
        dflash2_spec_workspace_bytes(spec_config, view, false, false);
    footprint.spec_batch = rec_snapshot_bytes + std::max(
        batch_ctx_bytes + state_history_bytes(target_plan, batch_rows),
        step_only_bytes + state_history_bytes(target_plan, spec_config.state_history_rows()));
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
                                   uint32_t max_concurrent_requests,
                                   const ExecutorPlan* target_plan) noexcept {
    return dflash2_footprint(config, spec_config, pool.device_view(), draft_weights_bytes,
                             lm_head_k, sessions, prefill_rows, exl3_mul24_head,
                             quantized_linear, max_concurrent_requests, target_plan);
}

}  // namespace runtime
}  // namespace shelf
