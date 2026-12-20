#include <shelf/models/qwen4/exp/executor_definition.h>

#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/kernels/fused/qwen4_35b/megakernel.h>
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include <shelf/models/qwen4/model/megakernel_dispatch.h>
#include "../model/mcu_mtp_verify.h"
#include "mcu_flashnext.h"
#include <shelf/models/qwen4/model/megakernel_eligibility.h>
#include <shelf/models/common/qwen_backbone/ple/input.h>
#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/model/state_pool_layouts.h>
#include <shelf/models/qwen4/model/ple_hook.h>

#include <algorithm>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4 {
namespace exp {

namespace {

namespace qhy = shelf::qwen_hybrid;

}  // namespace

Result<::shelf::runtime::ModelDefinition> build_qwen4exp_model_definition(
    const Qwen4ExpModel& model,
    const ::shelf::runtime::ExecutorConfig& config) {
    const auto& cfg = model.text_config();
    Qwen4LowerOptions options;
    options.max_context_tokens =
        config.max_context_tokens != 0u ? config.max_context_tokens : 512u;
    options.tp_size = config.tp != nullptr ? config.tp->tp_size : 1u;
    options.tp_rank = config.tp != nullptr ? config.tp->tp_rank : 0u;
    options.lm_head_tp_size =
        config.tp != nullptr ? config.tp->lm_head_tp_size : options.tp_size;
    options.lm_head_tp_rank =
        config.tp != nullptr ? config.tp->lm_head_tp_rank : options.tp_rank;
    options.rope_attention_factor = static_cast<float>(config.rope_profile.attention_factor);
    options.hidden_taps = std::span<const std::uint32_t>(
        config.target_hidden_taps.data(), config.target_hidden_tap_count);
    options.expose_wide_hidden = config.emit_normed_token_hidden;
    options.looped_adapter = model.looped_adapter();
    options.loop_depth = config.loop_depth;
    options.loop_gate = config.loop_gate;
    options.loop_cd_alpha = config.loop_cd_alpha;
    options.enable_cvec =
        !qwen4::qwen4_flashnext_megakernel_capable(cfg, model.weights()) &&
        config.loop_depth <= 1u;
    auto lowered = lower_qwen4_to_primitives(cfg, model.weights(), options);
    if (!lowered.ok()) return lowered.status();

    ::shelf::runtime::ExecutorConfig exec_config = config;
    std::uint32_t extra_gdn = 0u;
    std::uint32_t extra_attn = 0u;
    if (model.looped_adapter() != nullptr && config.loop_depth > 1u) {
        exec_config.loop_core_start = model.looped_adapter()->meta.core_start;
        exec_config.loop_core_end = model.looped_adapter()->meta.core_end;
        exec_config.loop_think_start_id = model.looped_adapter()->think_start_token_id;
        exec_config.loop_think_end_id = model.looped_adapter()->think_end_token_id;
        if (exec_config.loop_core_end > exec_config.loop_core_start &&
            exec_config.loop_core_end <= cfg.num_hidden_layers) {
            const std::uint32_t extra_passes = config.loop_depth - 1u;
            for (std::uint32_t l = exec_config.loop_core_start;
                 l < exec_config.loop_core_end; ++l) {
                if (qhy::layer_is_gdn(cfg, l)) extra_gdn += extra_passes;
                else extra_attn += extra_passes;
            }
        }
    }

    ::shelf::runtime::ExecutorModelInput input;
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
    input.model.embed_tokens = &model.weights().embed_tokens;
    input.lowered = lowered.release();
    exec_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(cfg.attention_head_dim) * cfg.partial_rotary_factor);
    exec_config.rope.legacy_theta = cfg.rope_theta;
    exec_config.kv.head_dim = static_cast<std::uint32_t>(cfg.attention_head_dim);
    exec_config.kv.kv_heads = (config.tp != nullptr && config.tp->tp_size > 1)
        ? config.tp->local_key_value_heads
        : static_cast<std::uint32_t>(cfg.num_key_value_heads);
    exec_config.kv.num_attention_layers =
        static_cast<std::uint32_t>(qhy::count_layer_topology(cfg).attention_layers) + extra_attn;
    exec_config.gdn_key_heads = cfg.linear_num_key_heads != 0u
        ? static_cast<std::uint32_t>(cfg.linear_num_key_heads) : 16u;
    exec_config.stop_tokens = cfg.stop_tokens;
    if (qwen4::qwen4_35b_megakernel_capable(cfg, model.weights())) {
        exec_config.custom_decode.dispatch_tag = 2u;
        exec_config.custom_decode.resident_eligible = &qwen4::mcu_batch_decode_eligible;
        exec_config.custom_decode.release_resident = &qwen4::release_qwen4_35b_mcu_batch;
        exec_config.custom_decode.whole_program_dispatch =
            &::shelf::qwen4::try_qwen4_35b_megakernel_single;
        exec_config.custom_decode.tp_whole_program_dispatch =
            &::shelf::qwen4::try_qwen4_35b_megakernel_tp;
        exec_config.custom_decode.whole_program_eligible =
            &::shelf::qwen4::qwen4_35b_megakernel_eligible;
        exec_config.custom_decode.program_fingerprint =
            &::shelf::qwen4::qwen4_35b_megakernel_program_fingerprint;
        exec_config.custom_decode.graph_compatible =
            &::shelf::qwen4::qwen4_35b_megakernel_graph_compatible;
        exec_config.custom_decode.destroy_cache =
            &::shelf::qwen4::destroy_qwen4_35b_megakernel_cache_opaque;
        exec_config.custom_decode.verify_batch_row_budget =
            &::shelf::qwen4::qwen4_35b_verify_batch_row_budget;
        exec_config.custom_decode.tp4_verify_batch = true;
        exec_config.custom_decode.require_zero_target_taps = false;
        exec_config.custom_decode.prefer_full_prefill_without_prefix_cache = true;
        exec_config.custom_decode.verify_draft_cap =
            std::min<uint32_t>(::shelf::kernel::kQwen4_35bVerifyMaxM - 1u, 7u);
        exec_config.custom_decode.max_decode_graph_requests =
            ::shelf::kernel::kQwen4_35bVerifyMaxM;
    } else if (qwen4::qwen4_flashnext_megakernel_capable(cfg, model.weights())) {
        exec_config.custom_decode.dispatch_tag = 3u;
        if (options.tp_size == 2u && qwen4::mcu_flashnext_enabled()) {
            exec_config.custom_decode.resident_eligible = &qwen4::mcu_flashnext_eligible;
            exec_config.custom_decode.tp_resident_eligible = &qwen4::mcu_flashnext_eligible;
            exec_config.custom_decode.release_resident = &qwen4::release_qwen4_flashnext_mcu_opaque;
            exec_config.custom_decode.submit_mcu_mtp_commit =
                &qwen4::submit_qwen4_flashnext_mcu_mtp_commit;
            exec_config.custom_decode.wait_mcu_mtp_commit =
                &qwen4::wait_qwen4_flashnext_mcu_mtp_commit;
            exec_config.custom_decode.submit_mcu_mtp_batch_commit =
                &qwen4::submit_qwen4_flashnext_mcu_mtp_batch_commit;
            exec_config.custom_decode.wait_mcu_mtp_batch_commit =
                &qwen4::wait_qwen4_flashnext_mcu_mtp_batch_commit;
        }
        exec_config.custom_decode.whole_program_dispatch =
            &::shelf::qwen4::try_qwen4_flashnext_megakernel_single;
        exec_config.custom_decode.tp_whole_program_dispatch =
            &::shelf::qwen4::try_qwen4_flashnext_megakernel_tp;
        exec_config.custom_decode.whole_program_eligible =
            &::shelf::qwen4::qwen4_flashnext_megakernel_eligible;
        exec_config.custom_decode.program_fingerprint =
            &::shelf::qwen4::qwen4_flashnext_megakernel_program_fingerprint;
        exec_config.custom_decode.graph_compatible =
            &::shelf::qwen4::qwen4_flashnext_megakernel_graph_compatible;
        exec_config.custom_decode.destroy_cache =
            &::shelf::qwen4::destroy_qwen4_flashnext_megakernel_cache_opaque;
        exec_config.custom_decode.verify_batch_row_budget =
            &::shelf::qwen4::qwen4_flashnext_verify_batch_row_budget;
        exec_config.custom_decode.require_zero_target_taps = false;
        exec_config.custom_decode.prefer_full_prefill_without_prefix_cache = true;
        exec_config.custom_decode.verify_draft_cap = 0u;
        exec_config.custom_decode.max_decode_graph_requests =
            ::shelf::kernel::kQwen4FlashNextVerifyMaxM;
    }
    const std::string& identity = cfg.declared_text_model_type.empty()
        ? cfg.declared_model_type : cfg.declared_text_model_type;
    exec_config.default_verify_graph_cache = identity == "qwen3_5_qsa";
    const auto state_layouts = qwen4::qwen4_state_pool_layouts(
        cfg, options.max_context_tokens, extra_attn);
    input.uses_qsa_state = state_layouts.uses_qsa;
    input.qsa_layers = state_layouts.qsa.num_qsa_states;
    input.qsa_head_dim = state_layouts.qsa.head_dim;
    input.qsa_compress_ratio = state_layouts.qsa.compress_ratio;
    input.qsa_max_blocks = state_layouts.qsa.max_blocks;
    input.uses_ple_conv_state = state_layouts.uses_ple_conv;
    input.ple_conv_layers = state_layouts.ple_conv.num_ple_states;
    input.ple_conv_channels = state_layouts.ple_conv.channels;

    if (config.loop_depth > 1u) {
        const std::uint32_t expected_gdn_layers =
            static_cast<std::uint32_t>(qhy::count_layer_topology(cfg).gdn_layers) + extra_gdn;
        const auto expected_gdn = ::shelf::qwen_hybrid::make_gdn_state_layout_local(
            cfg, expected_gdn_layers,
            config.tp != nullptr ? config.tp->local_gdn_key_heads
                                 : static_cast<std::uint32_t>(cfg.linear_num_key_heads),
            config.tp != nullptr ? config.tp->local_gdn_value_heads
                                 : static_cast<std::uint32_t>(cfg.linear_num_value_heads));
        const std::uint32_t expected_attn_layers = exec_config.kv.num_attention_layers;
        const std::uint32_t expected_kv_heads = exec_config.kv.kv_heads;
        const std::uint32_t expected_head_dim = exec_config.kv.head_dim;
        exec_config.validate_geometry = [expected_gdn_layers, expected_gdn,
                                         expected_attn_layers, expected_kv_heads,
                                         expected_head_dim](
            const ::shelf::state::GdnStatePoolLayout& actual_gdn,
            const ::shelf::state::PagedKVPool& kv_pool) -> Status {
            const bool empty_gdn =
                actual_gdn.num_gdn_states == 0u && expected_gdn_layers == 0u;
            if (!empty_gdn &&
                (actual_gdn.num_gdn_states != expected_gdn.num_gdn_states ||
                 actual_gdn.conv_dim != expected_gdn.conv_dim ||
                 actual_gdn.conv_history != expected_gdn.conv_history ||
                 actual_gdn.num_v_heads != expected_gdn.num_v_heads ||
                 actual_gdn.head_k != expected_gdn.head_k ||
                 actual_gdn.head_v != expected_gdn.head_v)) {
                return Status::invalid_argument(
                    "Qwen4Exp GDN state pool geometry does not match looped config",
                    __FILE__, __LINE__);
            }
            if (kv_pool.num_attention_layers() != expected_attn_layers ||
                kv_pool.kv_heads() != expected_kv_heads ||
                kv_pool.head_dim() != expected_head_dim) {
                return Status::invalid_argument(
                    "Qwen4Exp KV pool geometry does not match looped config",
                    __FILE__, __LINE__);
            }
            return Status::make_ok();
        };
    }

    ::shelf::runtime::ModelDefinition definition;
    definition.input = std::move(input);
    definition.config = std::move(exec_config);
    if (state_layouts.uses_ple_conv) {
        qwen4::install_ple_input_hook(definition, model.ple_table(),
                                      static_cast<std::uint32_t>(cfg.hidden_size));
    }
    if (qwen4::qwen4_35b_megakernel_capable(cfg, model.weights()) &&
        config.emit_normed_token_hidden && config.target_hidden_tap_count == 0u &&
        qwen4::mcu_mtp_verify_enabled() &&
        (config.tp == nullptr || config.tp->tp_size <= 1u)) {
        definition.config.destroy_mcu_mtp = &qwen4::shutdown_qwen4_35b_mcu_mtp_verify;
        definition.config.release_mcu_mtp = &qwen4::release_qwen4_35b_mcu_mtp_verify;
        definition.config.is_mcu_mtp_resident = &qwen4::is_qwen4_35b_mcu_mtp_verify_resident;
        definition.config.set_mcu_mtp_max_loop_rounds = &qwen4::set_qwen4_35b_mcu_mtp_max_loop_rounds;
        definition.config.set_mcu_mtp_sampling_override = &qwen4::set_qwen4_35b_mcu_mtp_sampling_override;
        if (qwen4::mcu_in_wgp_env_constraints_enabled()) {
            definition.config.prepare_mcu_sampling = &qwen4::prepare_mcu_sampling;
        }
        auto prev_post = std::move(definition.post_create);
        definition.post_create = [prev_post = std::move(prev_post)](::shelf::runtime::Executor& ex) -> Status {
            if (prev_post) {
                Status st = prev_post(ex);
                if (!st.ok()) return st;
            }
            if (ex.cvec_device.valid()) {
                return Status::make_ok();
            }
            int dev = 0;
            if (hipGetDevice(&dev) == hipSuccess) {
                return qwen4::warmup_qwen4_35b_mcu_mtp_verify(dev, ex.mcu_mtp_runtime);
            }
            return Status::make_ok();
        };
    }
    return definition;
}

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
