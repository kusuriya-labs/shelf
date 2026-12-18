#include <shelf/models/model_policy.h>

#include <shelf/core/runtime_tuning.h>
#include <shelf/models/common/qwen_backbone/rope/profile.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_descriptor.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/runtime/mtp/mtp_drafter.h>

#include <algorithm>
#include <cstdlib>

namespace shelf::models {
namespace {

bool resolve_mtp_fused_verify() noexcept {
    const auto& proc = core::process_runtime_tuning();
    if (proc.mtp_fused_verify.has_value()) return *proc.mtp_fused_verify;
    const char* fused_env = std::getenv("SHELF_MTP_FUSED_VERIFY");
    return fused_env == nullptr || (fused_env[0] != '\0' && fused_env[0] != '0');
}

}

Result<AutoParallelConfig> resolve_auto_parallel_config(const std::string& model_dir,
                                                        std::uint32_t device_count) {
    if (device_count <= 1u) {
        return AutoParallelConfig{};
    }
    auto desc_res = find_model_descriptor(model_dir);
    if (!desc_res.ok()) return desc_res.status();
    const ModelDescriptor* desc = desc_res.value();
    if (desc->resolve_auto_parallel == nullptr) {
        return Status::unsupported(
            "automatic multi-GPU parallel selection is not supported for this model",
            __FILE__, __LINE__);
    }
    return desc->resolve_auto_parallel(model_dir, device_count);
}

Result<ResolvedModelOptions> resolve_model_options(const ModelRuntimeRequest& request) {
    auto desc_res = find_model_descriptor(request.model_dir);
    if (!desc_res.ok()) return desc_res.status();
    const ModelDescriptor* desc = desc_res.value();

    auto probe_res = probe_model(request.model_dir, true);
    if (!probe_res.ok()) return probe_res.status();
    const ModelProbeResult& probe = probe_res.value();
    const ModelCapabilities& caps = probe.capabilities;

    ResolvedModelOptions out;
    out.model_class = probe.model_class;
    out.display_family = caps.display_name;
    out.max_seq_len = request.max_seq_len;
    out.plamo_max_seq_len = caps.max_context_limit;
    out.supports_rotg4_kv = caps.supports_rotg4_kv;
    out.supports_embedded_mtp = caps.spec.supports_embedded_drafter;
    out.embedded_mtp_per_rank = caps.spec.embedded_drafter_per_rank;
    out.has_embedded_mtp_weights = caps.spec.has_embedded_mtp_weights;
    out.fixed_auto_context = caps.fixed_auto_context;
    out.private_target_weights =
        caps.spec.dflash2_supports_private_weights ? request.private_target_weights : false;
    out.private_target_lm_head =
        caps.spec.dflash2_supports_private_weights ? request.private_target_lm_head : false;
    out.mtp_drafts = request.mtp_drafts != 0u ? request.mtp_drafts : caps.spec.default_mtp_drafts;
    out.dflash2_host_token_ids = caps.spec.dflash2_requires_host_token_ids;
    out.dflash2_drafts = request.dflash2_drafts;
    out.supports_looped_adapter = caps.supports_looped_adapter;

    if (desc->resolve_rope != nullptr) {
        auto rope = desc->resolve_rope(request.model_dir, request.rope_factor, request.max_seq_len);
        if (!rope.ok()) return rope.status();
        if (rope.value().has_value()) {
            out.rope_profile = *rope.value();
            out.has_rope_profile = true;
            out.native_max_seq_len =
                shelf::qwen_backbone::rope_max_seq_len_cap(out.rope_profile);
        }
    }
    if (caps.max_context_limit != 0u) {
        out.native_max_seq_len = out.native_max_seq_len != 0u
            ? std::min(out.native_max_seq_len, caps.max_context_limit)
            : caps.max_context_limit;
    }

    if (request.dflash2 && caps.spec.dflash2_max_drafts != 0u &&
        out.dflash2_drafts > caps.spec.dflash2_max_drafts) {
        out.dflash2_drafts = caps.spec.dflash2_max_drafts;
        out.notices.push_back(
            caps.family_id + " DFlash2: drafts capped at " +
            std::to_string(caps.spec.dflash2_max_drafts));
    }

    return out;
}

Status validate_model_runtime_options(const ModelRuntimeRequest& request,
                                      const ResolvedModelOptions& resolved) {
    if (!request.model_dir.empty()) {
        auto probe_res = probe_model(request.model_dir);
        if (probe_res.ok()) {
            return validate_session_config(probe_res.value().capabilities, request);
        }
    }
    ModelCapabilities caps = default_capabilities_for_class(resolved.model_class);
    if (resolved.plamo_max_seq_len != 0u) {
        caps.max_context_limit = resolved.plamo_max_seq_len;
    }
    return validate_session_config(caps, request);
}

std::uint32_t pipeline_hidden_width(const std::string& model_dir, ModelClass) {
    auto probe_res = probe_model(model_dir);
    if (!probe_res.ok()) return 0u;
    return probe_res.value().capabilities.parallel.pipeline_hidden_width;
}

std::size_t mtp_batch_reserve_bytes(
    const runtime::TpRankModel& model,
    const runtime::mtp::MtpDraftGeometry& draft_geometry,
    const runtime::MtpBatchReserveConfig& config,
    const state::GdnStatePoolLayout& layout,
    std::uint32_t tp_rank) {
    shelf::runtime::mtp::MtpDrafterConfig options;
    options.num_drafts = config.num_drafts;
    options.max_seq_len = config.max_seq_len;
    options.page_tokens = config.page_tokens;
    options.max_batch_rows = config.max_batch_rows;
    options.window_tokens = config.window_tokens;
    options.sink_tokens = config.sink_tokens;
    options.kv_dtype = config.kv_dtype;
    const auto* concrete = as_model_tp_rank(&model);
    if (concrete != nullptr) {
        const LoadedModel borrowed = LoadedModel::borrow_rank_model(*concrete);
        if (!borrowed.has_mtp_block()) {
            return std::size_t{0};
        }
    }
    std::size_t drafter_bytes = 0u;
    std::size_t state_bytes = 0u;
    const bool per_rank_mtp = model.mtp_uses_per_rank_input();
    if (model.context().tp_size > 1u && per_rank_mtp) {
        options.local_kv_heads =
            static_cast<std::uint32_t>(model.context().local_key_value_heads);
    }
    const bool fused_verify = resolve_mtp_fused_verify();
    if (model.uses_qsa_state()) {
        if (per_rank_mtp || tp_rank == 0u) {
            shelf::weights::Exl3LinearShape mtp_shape = model.mtp_exl3_linear_shape();
            const auto* head = model.lm_head();
            if (!per_rank_mtp && head != nullptr && head->partition.has_value() &&
                head->encoding == shelf::weights::MatrixEncoding::Exl3) {
                const std::size_t accum = static_cast<std::size_t>(draft_geometry.vocab_size) *
                                          sizeof(float) * 32u;
                mtp_shape.max_int8_decode_accum_bytes =
                    std::max(mtp_shape.max_int8_decode_accum_bytes, accum);
            }
            const std::uint32_t batch_rows = per_rank_mtp
                ? std::max(options.max_batch_rows,
                           config.max_requests * (options.num_drafts + 1u))
                : shelf::runtime::mtp::mtp_drafter_rows(options);
            const std::size_t grouped_bytes = model.mtp_grouped_reserve_bytes(
                batch_rows, options.max_seq_len + 1u);
            if (per_rank_mtp) {
                drafter_bytes = shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
                    draft_geometry, options, model.token_row_ffn_size(),
                    grouped_bytes, model.uses_exl3_linear(), mtp_shape,
                    config.max_requests, model.normed_token_hidden_width(),
                    model.normed_token_hidden_width() != 0u);
            } else {
                shelf::runtime::mtp::MtpDrafterConfig per_request = options;
                per_request.allocate_spec_buffers = false;
                const std::uint32_t hidden_width = model.normed_token_hidden_width();
                drafter_bytes = shelf::runtime::mtp::mtp_drafter_reserve_bytes(
                    draft_geometry, per_request, model.token_row_ffn_size(),
                    grouped_bytes, model.uses_exl3_linear(), mtp_shape, &layout,
                    hidden_width, hidden_width != 0u);
            }
        }
        if (fused_verify || !per_rank_mtp) {
            const std::uint32_t spec_rows =
                shelf::runtime::mtp::mtp_spec_rows(config.max_requests, options.num_drafts);
            state_bytes = shelf::runtime::mtp::mtp_batch_rank_state_reserve_bytes(
                layout, spec_rows);
            if (concrete != nullptr) {
                const LoadedModel borrowed = LoadedModel::borrow_rank_model(*concrete);
                state_bytes += borrowed.mtp_spec_state_extra_bytes(options.max_seq_len, spec_rows);
            }
        }
    } else if (tp_rank == 0u) {
        drafter_bytes = shelf::runtime::mtp::mtp_drafter_reserve_bytes(
            draft_geometry, options, model.token_row_ffn_size(),
            model.mtp_grouped_reserve_bytes(
                shelf::runtime::mtp::mtp_drafter_rows(options),
                options.max_seq_len + 1u),
            model.uses_exl3_linear(), model.mtp_exl3_linear_shape(), &layout) *
            config.max_requests;
        state_bytes = shelf::runtime::mtp::mtp_batch_rank_state_reserve_bytes(
            layout,
            shelf::runtime::mtp::mtp_spec_rows(config.max_requests, options.num_drafts));
    }
    return drafter_bytes + state_bytes;
}

std::uint32_t max_mtp_drafts() noexcept {
    return shelf::runtime::mtp::kMtpMaxDrafts;
}

std::uint32_t max_mtp_prefill_rows() noexcept {
    return shelf::runtime::mtp::kMtpMaxPrefillRows;
}

std::size_t mtp_drafter_reserve_bytes(const LoadedModel& model,
                                      const MtpReserveRequest& request,
                                      bool batched, std::size_t max_requests) {
    shelf::runtime::mtp::MtpDrafterConfig options;
    options.num_drafts = request.num_drafts;
    options.copy_drafts = request.copy_drafts;
    options.max_seq_len = request.max_seq_len;
    options.page_tokens = request.page_tokens;
    options.max_batch_rows = request.max_batch_rows;
    options.window_tokens = request.window_tokens;
    options.sink_tokens = request.sink_tokens;
    options.kv_dtype = request.kv_dtype;
    options.rope_profile = request.rope_profile;
    if (batched) {
        return model.mtp_spec_batch_reserve_bytes(options, max_requests);
    }
    return model.mtp_drafter_reserve_bytes(options);
}

}
