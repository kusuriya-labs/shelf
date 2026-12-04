#include <shelf/models/qwen4exp/model/executor_definition.h>

#include <shelf/models/common/qwen4_hybrid/ple_geometry.h>
#include <shelf/models/common/qwen_backbone/ple/input.h>
#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/models/qwen4exp/model/lower_to_primitives.h>
#include <shelf/models/qwen4exp/model/state_pool_layouts.h>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4exp {

namespace {

namespace qhy = shelf::qwen_hybrid;

}  // namespace

Result<::shelf::runtime::ModelDefinition> build_qwen4exp_model_definition(
    const Qwen4ExpModel& model,
    const ::shelf::runtime::ExecutorConfig& config) {
    const auto& cfg = model.text_config();
    Qwen4ExpLowerOptions options;
    options.max_context_tokens =
        config.max_context_tokens != 0u ? config.max_context_tokens : 512u;
    options.tp_size = config.tp != nullptr ? config.tp->tp_size : 1u;
    options.tp_rank = config.tp != nullptr ? config.tp->tp_rank : 0u;
    options.ep_size = config.tp != nullptr ? config.tp->ep_size : 1u;
    options.ep_rank = config.tp != nullptr ? config.tp->ep_rank : 0u;
    options.ep_enabled = config.tp != nullptr && config.tp->ep_enabled;
    options.expert_tp_size =
        config.tp != nullptr ? config.tp->expert_tp_size : options.tp_size;
    options.expert_tp_rank =
        config.tp != nullptr ? config.tp->expert_tp_rank : options.tp_rank;
    options.rope_attention_factor = static_cast<float>(config.rope_profile.attention_factor);
    options.hidden_taps = std::span<const std::uint32_t>(
        config.target_hidden_taps.data(), config.target_hidden_tap_count);
    options.expose_wide_hidden = config.emit_normed_token_hidden;
    options.stage = config.stage;
    options.looped_adapter = model.looped_adapter();
    options.loop_depth = config.loop_depth;
    options.loop_gate = config.loop_gate;
    options.loop_cd_alpha = config.loop_cd_alpha;
    auto lowered = lower_qwen4exp_to_primitives(cfg, model.weights(), options);
    if (!lowered.ok()) return lowered.status();

    ::shelf::runtime::ExecutorConfig exec_config = config;
    std::uint32_t extra_gdn = 0u;
    std::uint32_t extra_attn = 0u;
    if (model.looped_adapter() != nullptr && config.loop_depth > 1u) {
        exec_config.loop_core_start = model.looped_adapter()->meta.core_start;
        exec_config.loop_core_end = model.looped_adapter()->meta.core_end;
        exec_config.loop_think_start_id = model.looped_adapter()->think_start_token_id;
        exec_config.loop_think_end_id = model.looped_adapter()->think_end_token_id;
        if (!config.stage.enabled &&
            exec_config.loop_core_end > exec_config.loop_core_start &&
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
        ::shelf::qwen_hybrid::stage_attention_layers(cfg, config.stage) + extra_attn;
    exec_config.gdn_key_heads = cfg.linear_num_key_heads != 0u
        ? static_cast<std::uint32_t>(cfg.linear_num_key_heads) : 16u;
    exec_config.stop_tokens = cfg.stop_tokens;
    const std::string& identity = cfg.declared_text_model_type.empty()
        ? cfg.declared_model_type : cfg.declared_text_model_type;
    exec_config.default_verify_graph_cache = identity == "qwen3_5_qsa";
    const auto state_layouts = qwen4exp_state_pool_layouts(
        cfg, options.max_context_tokens, options.stage, extra_attn);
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
            ::shelf::qwen_hybrid::stage_gdn_layers(cfg, config.stage) + extra_gdn;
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
        const auto& ple_table = model.ple_table();
        const std::uint32_t hidden = static_cast<std::uint32_t>(cfg.hidden_size);
        definition.post_create = [ple_table, hidden](::shelf::runtime::Executor& ex) -> Status {
            auto runtime = ::shelf::qwen_backbone::PleInputRuntime::create(ple_table, hidden);
            if (runtime == nullptr) {
                return Status::invalid_state("PLE input runtime is empty", __FILE__, __LINE__);
            }
            ex.external_input_preparer =
                [runtime](const ::shelf::scheduling::ScheduledBatch& batch,
                          std::vector<bf16_t>& out) {
                    return runtime->prepare(batch, out);
                };
            ex.external_prefix_restore =
                [runtime](::shelf::state::SequenceSlotId slot,
                          std::span<const int32_t> tokens) {
                    return runtime->seed(slot, tokens);
                };
            ex.external_input_stateless =
                [ple_table](std::span<const std::int32_t> prefix_tail,
                            std::span<const std::int32_t> tokens,
                            std::vector<bf16_t>& out) {
                    std::vector<std::int32_t> tail(prefix_tail.begin(), prefix_tail.end());
                    auto rows = ple_table->gather_bf16_stateless(tail, tokens);
                    if (!rows.ok()) return rows.status();
                    out = std::move(rows.value());
                    return Status::make_ok();
                };
            return Status::make_ok();
        };
    }
    return definition;
}

}  // namespace qwen4exp
}  // namespace shelf
