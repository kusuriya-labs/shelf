#include <shelf/models/qwen4/model/weights.h>
#include <shelf/models/qwen4/model/direct_forward.h>
#include <shelf/models/qwen4/exp/model.h>
#include <shelf/models/qwen4/exp/executor_definition.h>
#include <shelf/models/qwen4/moe/model.h>
#include <shelf/models/qwen4/moe/executor_definition.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/tp/tensor_parallel_context.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace q4 = shelf::qwen4;
namespace rt = shelf::runtime;

namespace {

int g_failed = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failed;
    }
}

constexpr std::uint32_t kHidden = 128u;
constexpr std::uint32_t kHc = 2u;
constexpr std::uint32_t kLowrank = 16u;
constexpr std::uint32_t kWidth = kHc * kHidden;
constexpr std::uint32_t kVocab = 128u;
constexpr std::uint32_t kExperts = 4u;
constexpr std::uint32_t kTopK = 2u;
constexpr std::uint32_t kIntermediate = 128u;
constexpr std::uint32_t kShared = 128u;
constexpr std::uint32_t kQHeads = 2u;
constexpr std::uint32_t kKvHeads = 1u;
constexpr std::uint32_t kHeadDim = 16u;
constexpr std::uint32_t kQFeatures = kQHeads * kHeadDim;
constexpr std::uint32_t kKvFeatures = kKvHeads * kHeadDim;
constexpr std::uint32_t kGdnKeyHeads = 2u;
constexpr std::uint32_t kGdnValueHeads = 4u;
constexpr std::uint32_t kGdnHeadDim = 8u;
constexpr std::uint32_t kGdnKey = kGdnKeyHeads * kGdnHeadDim;
constexpr std::uint32_t kGdnValue = kGdnValueHeads * kGdnHeadDim;
constexpr std::uint32_t kGdnConv = 2u * kGdnKey + kGdnValue;
constexpr std::uint32_t kIndexHeads = 2u;
constexpr std::uint32_t kIndexDim = 128u;

shelf::weights::MatrixWeight matrix(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.encoding = shelf::weights::MatrixEncoding::Bf16;
    w.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
    return w;
}

shelf::weights::MatrixWeight experts(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w = matrix(rows, cols);
    w.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.compute_spec =
        shelf::quantization::ComputeSpecId::EXL3_MUL24_INT8_W8A8_F32_BF16;
    w.experts = kExperts;
    w.exl3_ka = 1u;
    return w;
}

shelf::weights::MatrixWeight empty_host(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w = matrix(rows, cols);
    w.experts = 0u;
    return w;
}

q4::Qwen4HyperConnectionWeights hyper() {
    q4::Qwen4HyperConnectionWeights w;
    w.input_mix_down = matrix(kLowrank, kWidth);
    w.input_mix_up = matrix(kWidth, kLowrank);
    w.block_inject = matrix(kHc, kWidth);
    return w;
}

q4::Qwen4TextConfig make_config() {
    q4::Qwen4TextConfig config;
    config.vocab_size = kVocab;
    config.hidden_size = kHidden;
    config.num_hidden_layers = 2u;
    config.full_attention_interval = 4u;
    config.linear_num_key_heads = kGdnKeyHeads;
    config.linear_num_value_heads = kGdnValueHeads;
    config.linear_key_head_dim = kGdnHeadDim;
    config.linear_value_head_dim = kGdnHeadDim;
    config.linear_conv_kernel_dim = 4u;
    config.num_attention_heads = kQHeads;
    config.num_key_value_heads = kKvHeads;
    config.attention_head_dim = kHeadDim;
    config.rms_norm_eps = 1e-6f;
    config.rope_theta = 10000000.0f;
    config.partial_rotary_factor = 0.25f;
    config.layer_types = {0, 1};
    config.hc_count = kHc;
    config.hc_lowrank = kLowrank;
    config.ffn.num_experts = kExperts;
    config.ffn.num_experts_per_tok = kTopK;
    config.ffn.moe_intermediate_size = kIntermediate;
    config.ffn.shared_expert_intermediate_size = kShared;
    config.indexer.n_heads = kIndexHeads;
    config.indexer.kv_heads = 1u;
    config.indexer.head_dim = kIndexDim;
    config.indexer.budget = 16u;
    config.indexer.compress_ratio = 4u;
    return config;
}

q4::moe::Qwen4MoeRankWeights make_weights(const q4::Qwen4TextConfig& config) {
    q4::moe::Qwen4MoeRankWeights weights;
    weights.embed_tokens = matrix(kVocab, kHidden);
    weights.lm_head = matrix(kVocab, kHidden);
    weights.mixer = hyper();
    weights.layers.resize(config.num_hidden_layers);
    weights.ffn.resize(config.num_hidden_layers);

    for (std::uint32_t li = 0; li < config.num_hidden_layers; ++li) {
        auto& layer = weights.layers[li];
        auto& ffn = weights.ffn[li];
        layer.attn_hyper_connection = hyper();
        layer.mlp_hyper_connection = hyper();
        layer.attention.is_gdn = li == 0u;
        if (layer.attention.is_gdn) {
            layer.attention.in_proj_qkv = matrix(kGdnConv, kHidden);
            layer.attention.in_proj_z = matrix(kGdnValue, kHidden);
            layer.attention.in_proj_b = matrix(kGdnValueHeads, kHidden);
            layer.attention.in_proj_a = matrix(kGdnValueHeads, kHidden);
            layer.attention.out_proj = matrix(kHidden, kGdnValue);
        } else {
            layer.attention.q_proj = matrix(2u * kQFeatures, kHidden);
            layer.attention.k_proj = matrix(kKvFeatures, kHidden);
            layer.attention.v_proj = matrix(kKvFeatures, kHidden);
            layer.attention.o_proj = matrix(kHidden, kQFeatures);
            layer.attention.index_qk_proj =
                matrix((kIndexHeads + 1u) * kIndexDim, kHidden);
        }
        ffn.router = matrix(kExperts, kHidden);
        ffn.shared_gate = matrix(1u, kHidden);
        ffn.shared_gate_proj = matrix(kShared, kHidden);
        ffn.shared_up_proj = matrix(kShared, kHidden);
        ffn.shared_down_proj = matrix(kHidden, kShared);
        ffn.gate_experts = experts(kIntermediate, kHidden);
        ffn.up_experts = experts(kIntermediate, kHidden);
        ffn.down_experts = experts(kHidden, kIntermediate);
        ffn.num_experts = kExperts;
        ffn.gate_experts_host = empty_host(kIntermediate, kHidden);
        ffn.up_experts_host = empty_host(kIntermediate, kHidden);
        ffn.down_experts_host = empty_host(kHidden, kIntermediate);
    }
    return weights;
}

void compare_plans(const rt::ExecutorPlan& a, const rt::ExecutorPlan& b,
                   const std::string& tag) {
    const auto want = [&](bool cond, const char* what) {
        check(cond, tag + " " + what);
    };
    want(a.max_batch_rows == b.max_batch_rows, "max_batch_rows");
    want(a.max_batch_rows_padded == b.max_batch_rows_padded, "max_batch_rows_padded");
    want(a.max_scheduled_requests == b.max_scheduled_requests, "max_scheduled_requests");
    want(a.max_scheduled_output_rows == b.max_scheduled_output_rows,
         "max_scheduled_output_rows");
    want(a.logits_width == b.logits_width, "logits_width");
    want(a.external_input_count == b.external_input_count, "external_input_count");
    want(a.external_output_count == b.external_output_count, "external_output_count");
    want(a.rope_half == b.rope_half, "rope_half");
    want(a.rope_table_count == b.rope_table_count, "rope_table_count");
    want(a.uses_qsa_state == b.uses_qsa_state, "uses_qsa_state");
    want(a.qsa_layers == b.qsa_layers, "qsa_layers");
    want(a.qsa_head_dim == b.qsa_head_dim, "qsa_head_dim");
    want(a.qsa_max_blocks == b.qsa_max_blocks, "qsa_max_blocks");
    want(a.qsa_compress_ratio == b.qsa_compress_ratio, "qsa_compress_ratio");
    want(a.uses_ple_conv_state == b.uses_ple_conv_state, "uses_ple_conv_state");
    want(a.ple_conv_layers == b.ple_conv_layers, "ple_conv_layers");
    want(a.ple_conv_channels == b.ple_conv_channels, "ple_conv_channels");
    want(a.max_program_workspace_bytes == b.max_program_workspace_bytes,
         "max_program_workspace_bytes");
    want(a.exec_workspace_bytes == b.exec_workspace_bytes, "exec_workspace_bytes");
    want(a.max_staging_bytes == b.max_staging_bytes, "max_staging_bytes");
    want(a.arena_bytes == b.arena_bytes, "arena_bytes");
    want(a.host_weight_slots.size() == b.host_weight_slots.size(), "weight slot count");
    want(a.host_parameter_slots.size() == b.host_parameter_slots.size(),
         "parameter slot count");
    want(a.model.geometry.hidden_size == b.model.geometry.hidden_size, "geometry hidden");
    want(a.model.geometry.vocab_size == b.model.geometry.vocab_size, "geometry vocab");
    want(a.model.geometry.num_layers == b.model.geometry.num_layers, "geometry layers");
    want(static_cast<bool>(a.post_create) == static_cast<bool>(b.post_create),
         "post_create presence");
    want(a.direct_only == b.direct_only, "direct_only");
    want(a.direct_needs_exl3_workspace == b.direct_needs_exl3_workspace,
         "direct_needs_exl3_workspace");
    want(a.direct_needs_qsa_workspace == b.direct_needs_qsa_workspace,
         "direct_needs_qsa_workspace");
}

rt::ExecutorConfig make_exec_config() {
    rt::ExecutorConfig config;
    config.max_batch_rows = 16u;
    config.max_scheduled_requests = 1u;
    config.max_scheduled_output_rows = 1u;
    config.max_context_tokens = 64u;
    return config;
}

}  // namespace

int main() {
    const q4::Qwen4TextConfig config = make_config();
    const rt::ExecutorConfig exec_config = make_exec_config();

    {
        auto adopted = shelf::qwen4::exp::Qwen4ExpModel::adopt(make_weights(config), config);
        check(adopted.ok(), "qwen4exp model adopt");
        if (!adopted.ok()) {
            std::printf("qwen4exp adopt: %s\n", adopted.status().message().c_str());
            return 1;
        }
        const auto& model = adopted.value();
        auto definition_a =
            shelf::qwen4::exp::build_qwen4exp_model_definition(model, exec_config);
        auto definition_b =
            shelf::qwen4::exp::build_qwen4exp_model_definition(model, exec_config);
        check(definition_a.ok() && definition_b.ok(), "qwen4exp definition");
        if (!definition_a.ok() || !definition_b.ok()) {
            return 1;
        }
        auto plan_a = rt::plan_executor(std::move(definition_a.value()), 2u);
        auto plan_b = rt::plan_executor(std::move(definition_b.value()), 2u);
        check(plan_a.ok() && plan_b.ok(), "qwen4exp definition plan");
        if (!plan_a.ok() || !plan_b.ok()) {
            return 1;
        }
        compare_plans(plan_a.value(), plan_b.value(), "qwen4exp");
    }

    {
        auto adopted = shelf::qwen4::moe::Qwen4MoeModel::adopt(make_weights(config), config);
        check(adopted.ok(), "qwen4moe model adopt");
        if (!adopted.ok()) {
            std::printf("qwen4moe adopt: %s\n", adopted.status().message().c_str());
            return 1;
        }
        const auto& model = adopted.value();
        auto definition_a = shelf::qwen4::moe::build_model_definition(model, exec_config);
        auto definition_b = shelf::qwen4::moe::build_model_definition(model, exec_config);
        check(definition_a.ok() && definition_b.ok(), "qwen4moe definition");
        if (!definition_a.ok() || !definition_b.ok()) {
            return 1;
        }
        auto plan_a = rt::plan_executor(std::move(definition_a.value()), 2u);
        auto plan_b = rt::plan_executor(std::move(definition_b.value()), 2u);
        check(plan_a.ok() && plan_b.ok(), "qwen4moe definition plan");
        if (!plan_a.ok() || !plan_b.ok()) {
            return 1;
        }
        compare_plans(plan_a.value(), plan_b.value(), "qwen4moe");
    }

    {
        q4::Qwen4TextConfig tp_cfg = make_config();
        tp_cfg.vocab_size = 248320u;
        tp_cfg.hidden_size = 2048u;
        tp_cfg.hc_count = 4u;
        tp_cfg.hc_lowrank = 64u;
        const std::uint32_t tp_width = tp_cfg.hc_count * tp_cfg.hidden_size;
        const std::uint32_t local_vocab = tp_cfg.vocab_size / 2u;

        auto make_tp_hyper = [&]() {
            q4::Qwen4HyperConnectionWeights w;
            w.input_mix_down = matrix(tp_cfg.hc_lowrank, tp_width);
            w.input_mix_up = matrix(tp_width, tp_cfg.hc_lowrank);
            w.block_inject = matrix(tp_cfg.hc_count, tp_width);
            return w;
        };

        auto make_tp_weights = [&]() {
            q4::moe::Qwen4MoeRankWeights w;
            w.embed_tokens = matrix(tp_cfg.vocab_size, tp_cfg.hidden_size);
            w.lm_head = matrix(local_vocab, tp_cfg.hidden_size);
            w.lm_head.partition = shelf::weights::TensorPartitionDesc{
                0,
                0u,
                2u,
                {static_cast<std::int64_t>(tp_cfg.vocab_size),
                 static_cast<std::int64_t>(tp_cfg.hidden_size)},
                {shelf::weights::TensorPartitionRange{0u, local_vocab}}};
            w.mixer = make_tp_hyper();
            w.layers.resize(tp_cfg.num_hidden_layers);
            w.ffn.resize(tp_cfg.num_hidden_layers);
            for (std::uint32_t li = 0u; li < tp_cfg.num_hidden_layers; ++li) {
                auto& layer = w.layers[li];
                auto& ffn = w.ffn[li];
                layer.attn_hyper_connection = make_tp_hyper();
                layer.mlp_hyper_connection = make_tp_hyper();
                layer.attention.is_gdn = li == 0u;
                if (layer.attention.is_gdn) {
                    layer.attention.in_proj_qkv = matrix(kGdnConv / 2u, tp_cfg.hidden_size);
                    layer.attention.in_proj_z = matrix(kGdnValue / 2u, tp_cfg.hidden_size);
                    layer.attention.in_proj_b = matrix(kGdnValueHeads / 2u, tp_cfg.hidden_size);
                    layer.attention.in_proj_a = matrix(kGdnValueHeads / 2u, tp_cfg.hidden_size);
                    layer.attention.out_proj = matrix(tp_cfg.hidden_size, kGdnValue / 2u);
                } else {
                    layer.attention.q_proj = matrix(kQFeatures, tp_cfg.hidden_size);
                    layer.attention.k_proj = matrix(kKvFeatures, tp_cfg.hidden_size);
                    layer.attention.v_proj = matrix(kKvFeatures, tp_cfg.hidden_size);
                    layer.attention.o_proj = matrix(tp_cfg.hidden_size, kQFeatures / 2u);
                    layer.attention.index_qk_proj =
                        matrix((kIndexHeads + 1u) * kIndexDim, tp_cfg.hidden_size);
                }
                ffn.router = matrix(kExperts, tp_cfg.hidden_size);
                ffn.shared_gate = matrix(1u, tp_cfg.hidden_size);
                ffn.shared_gate_proj = matrix(kShared / 2u, tp_cfg.hidden_size);
                ffn.shared_up_proj = matrix(kShared / 2u, tp_cfg.hidden_size);
                ffn.shared_down_proj = matrix(tp_cfg.hidden_size, kShared / 2u);
                ffn.gate_experts = experts(kIntermediate / 2u, tp_cfg.hidden_size);
                ffn.up_experts = experts(kIntermediate / 2u, tp_cfg.hidden_size);
                ffn.down_experts = experts(tp_cfg.hidden_size, kIntermediate / 2u);
                ffn.num_experts = kExperts;
                ffn.gate_experts_host = empty_host(kIntermediate / 2u, tp_cfg.hidden_size);
                ffn.up_experts_host = empty_host(kIntermediate / 2u, tp_cfg.hidden_size);
                ffn.down_experts_host = empty_host(tp_cfg.hidden_size, kIntermediate / 2u);
            }
            w.mtp.present = true;
            w.mtp_split = true;
            w.mtp.fc_hidden = matrix(tp_width, tp_width);
            w.mtp.fc_embedding = matrix(tp_width, tp_cfg.hidden_size);
            w.mtp.mixer = make_tp_hyper();
            w.mtp.layer.attn_hyper_connection = make_tp_hyper();
            w.mtp.layer.mlp_hyper_connection = make_tp_hyper();
            w.mtp.layer.attention.is_gdn = false;
            w.mtp.layer.attention.q_proj = matrix(kQFeatures, tp_cfg.hidden_size);
            w.mtp.layer.attention.k_proj = matrix(kKvFeatures, tp_cfg.hidden_size);
            w.mtp.layer.attention.v_proj = matrix(kKvFeatures, tp_cfg.hidden_size);
            w.mtp.layer.attention.o_proj = matrix(tp_cfg.hidden_size, kQFeatures / 2u);
            w.mtp_ffn = w.ffn[1];
            return w;
        };

        rt::TensorParallelContext tp2;
        tp2.tp_size = 2u;
        tp2.tp_rank = 0u;
        tp2.lm_head_tp_size = 2u;
        tp2.lm_head_tp_rank = 0u;
        tp2.vocab_parallel_lm_head = true;
        tp2.local_vocab_size = local_vocab;
        tp2.local_attention_heads = kQHeads / 2u;
        tp2.local_key_value_heads = kKvHeads;
        tp2.local_gdn_key_heads = kGdnKeyHeads / 2u;
        tp2.local_gdn_value_heads = kGdnValueHeads / 2u;
        tp2.local_moe_intermediate_size = kIntermediate / 2u;
        tp2.local_shared_expert_intermediate_size = kShared / 2u;
        tp2.global_num_experts = kExperts;

        auto moe_adopted = shelf::qwen4::moe::Qwen4MoeModel::adopt(make_tp_weights(), tp_cfg);
        check(moe_adopted.ok(), "qwen4moe tp2 adopt");
        if (moe_adopted.ok()) {
            rt::ExecutorConfig mtp_cfg = make_exec_config();
            mtp_cfg.tp = &tp2;
            mtp_cfg.max_batch_rows = 2048u;
            mtp_cfg.max_scheduled_requests = 16u;
            mtp_cfg.max_scheduled_output_rows = 48u;
            auto def = shelf::qwen4::moe::build_model_definition(moe_adopted.value(), mtp_cfg);
            check(def.ok(), "qwen4moe tp2 mtp definition");
            if (def.ok()) {
                const auto& spec = def.value().config.direct_forward.plan_spec;
                const std::size_t want_vocab =
                    static_cast<std::size_t>(48u) * tp_cfg.vocab_size * sizeof(float);
                const std::size_t hidden_bytes =
                    static_cast<std::size_t>(2048u) * tp_cfg.hidden_size * sizeof(shelf::bf16_t);
                check(want_vocab > hidden_bytes, "qwen4moe tp2 vocab exceeds hidden");
                check(spec.tp_has_vocab_argmax, "qwen4moe tp2 vocab argmax flag");
                check(spec.tp_max_combine_bytes == want_vocab,
                      "qwen4moe tp2 inbox covers vocab combine");
            }

            rt::ExecutorConfig ar_cfg = make_exec_config();
            ar_cfg.tp = &tp2;
            ar_cfg.max_batch_rows = 2048u;
            ar_cfg.max_scheduled_requests = 32u;
            ar_cfg.max_scheduled_output_rows = 0u;
            auto ar_def = shelf::qwen4::moe::build_model_definition(moe_adopted.value(), ar_cfg);
            check(ar_def.ok(), "qwen4moe tp2 ar32 definition");
            if (ar_def.ok()) {
                const std::size_t want_vocab =
                    static_cast<std::size_t>(32u) * tp_cfg.vocab_size * sizeof(float);
                check(ar_def.value().config.direct_forward.plan_spec.tp_max_combine_bytes ==
                          want_vocab,
                      "qwen4moe tp2 ar32 fallback output rows cover vocab combine");
            }

            q4::Qwen4DirectOptions mtp_direct_opts;
            mtp_direct_opts.max_context_tokens = 128u;
            mtp_direct_opts.tp_size = 2u;
            mtp_direct_opts.tp_rank = 0u;
            mtp_direct_opts.lm_head_tp_size = 2u;
            mtp_direct_opts.lm_head_tp_rank = 0u;
            mtp_direct_opts.max_batch_rows = 2048u;
            mtp_direct_opts.max_output_rows = 2048u;
            auto mtp_built = q4::build_qwen4_mtp_direct_forward(
                tp_cfg, moe_adopted.value().weights(), mtp_direct_opts);
            check(mtp_built.ok(), "qwen4 mtp tp2 direct build");
            if (mtp_built.ok()) {
                const auto& mspec = mtp_built.value().hooks.plan_spec;
                const std::size_t want_hidden =
                    static_cast<std::size_t>(2048u) * tp_cfg.hidden_size * sizeof(shelf::bf16_t);
                check(mspec.tp_max_combine_bytes == want_hidden,
                      "qwen4 mtp tp2 keeps hidden combine without prefill vocab blowup");
                check(mspec.tp_has_vocab_argmax, "qwen4 mtp tp2 reports vocab argmax");
                check(mspec.logits_width == tp_cfg.vocab_size, "qwen4 mtp tp2 reports vocab width");
            }
        }

        auto exp_adopted = shelf::qwen4::exp::Qwen4ExpModel::adopt(make_tp_weights(), tp_cfg);
        check(exp_adopted.ok(), "qwen4exp tp2 adopt");
        if (exp_adopted.ok()) {
            rt::ExecutorConfig exp_cfg = make_exec_config();
            exp_cfg.tp = &tp2;
            exp_cfg.max_batch_rows = 2048u;
            exp_cfg.max_scheduled_requests = 16u;
            exp_cfg.max_scheduled_output_rows = 16u;
            auto def = shelf::qwen4::exp::build_qwen4exp_model_definition(
                exp_adopted.value(), exp_cfg);
            check(def.ok(), "qwen4exp tp2 definition");
            if (def.ok()) {
                const std::size_t want_vocab =
                    static_cast<std::size_t>(16u) * tp_cfg.vocab_size * sizeof(float);
                check(def.value().config.direct_forward.plan_spec.tp_max_combine_bytes ==
                          want_vocab,
                      "qwen4exp tp2 inbox covers vocab combine");
            }
        }
    }

    std::printf("test_qwen4_definition_contract: %s\n",
                g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
