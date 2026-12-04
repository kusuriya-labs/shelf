#include <shelf/models/common/qwen4_hybrid/weights.h>
#include <shelf/models/qwen4exp/model/qwen4exp_model.h>
#include <shelf/models/qwen4exp/runtime/tp_rank_model.h>
#include <shelf/models/qwen4moe/model/qwen4moe_model.h>
#include <shelf/models/qwen4moe/runtime/executor.h>
#include <shelf/runtime/executor.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace q4 = shelf::qwen4_hybrid;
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

q4::Qwen4RankWeights make_weights(const q4::Qwen4TextConfig& config) {
    q4::Qwen4RankWeights weights;
    weights.embed_tokens = matrix(kVocab, kHidden);
    weights.lm_head = matrix(kVocab, kHidden);
    weights.mixer = hyper();
    weights.layers.resize(config.num_hidden_layers);

    for (std::uint32_t li = 0; li < config.num_hidden_layers; ++li) {
        auto& layer = weights.layers[li];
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
        layer.mlp.router = matrix(kExperts, kHidden);
        layer.mlp.shared_gate = matrix(1u, kHidden);
        layer.mlp.shared_gate_proj = matrix(kShared, kHidden);
        layer.mlp.shared_up_proj = matrix(kShared, kHidden);
        layer.mlp.shared_down_proj = matrix(kHidden, kShared);
        layer.mlp.gate_experts = experts(kIntermediate, kHidden);
        layer.mlp.up_experts = experts(kIntermediate, kHidden);
        layer.mlp.down_experts = experts(kHidden, kIntermediate);
        layer.mlp.experts = {kExperts, kExperts, 0u};
        layer.mlp.gate_experts_host = empty_host(kIntermediate, kHidden);
        layer.mlp.up_experts_host = empty_host(kIntermediate, kHidden);
        layer.mlp.down_experts_host = empty_host(kHidden, kIntermediate);
    }
    return weights;
}

bool same_program(const rt::Program& a, const rt::Program& b) {
    if (a.dispatches.size() != b.dispatches.size()) return false;
    for (std::size_t i = 0; i < a.dispatches.size(); ++i) {
        if (a.dispatches[i].kernel_id != b.dispatches[i].kernel_id) return false;
        if (a.dispatches[i].workspace_slot != b.dispatches[i].workspace_slot) return false;
    }
    if (a.values.size() != b.values.size()) return false;
    for (std::size_t i = 0; i < a.values.size(); ++i) {
        if (a.values[i].storage != b.values[i].storage) return false;
        if (a.values[i].bytes != b.values[i].bytes) return false;
    }
    return true;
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
    want(a.first_stage == b.first_stage, "first_stage");
    want(a.last_stage == b.last_stage, "last_stage");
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
    for (std::size_t i = 0; i < rt::ProgramSet::kRowBucketCount; ++i) {
        check(same_program(a.program_set.programs[i], b.program_set.programs[i]),
              tag + " program bucket " + std::to_string(i));
    }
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
        auto adopted = shelf::qwen4exp::Qwen4ExpModel::adopt(make_weights(config), config);
        check(adopted.ok(), "qwen4exp model adopt");
        if (!adopted.ok()) {
            std::printf("qwen4exp adopt: %s\n", adopted.status().message().c_str());
            return 1;
        }
        const auto& model = adopted.value();
        auto legacy = shelf::qwen4exp::plan_qwen4exp_model_executor(model, 2u, exec_config);
        check(legacy.ok(), "qwen4exp legacy plan");
        auto definition =
            shelf::qwen4exp::build_qwen4exp_model_definition(model, exec_config);
        check(definition.ok(), "qwen4exp definition");
        if (!legacy.ok() || !definition.ok()) {
            if (!legacy.ok()) std::printf("legacy: %s\n", legacy.status().message().c_str());
            if (!definition.ok())
                std::printf("definition: %s\n", definition.status().message().c_str());
            return 1;
        }
        auto unified =
            rt::plan_executor(std::move(definition.value()), 2u);
        check(unified.ok(), "qwen4exp definition plan");
        if (!unified.ok()) {
            std::printf("unified: %s\n", unified.status().message().c_str());
            return 1;
        }
        compare_plans(legacy.value(), unified.value(), "qwen4exp");
    }

    {
        auto adopted = shelf::qwen4moe::Qwen4MoeModel::adopt(make_weights(config), config);
        check(adopted.ok(), "qwen4moe model adopt");
        if (!adopted.ok()) {
            std::printf("qwen4moe adopt: %s\n", adopted.status().message().c_str());
            return 1;
        }
        const auto& model = adopted.value();
        auto legacy = shelf::qwen4moe::plan_model_executor(model, 2u, exec_config);
        check(legacy.ok(), "qwen4moe legacy plan");
        auto definition = shelf::qwen4moe::build_model_definition(model, exec_config);
        check(definition.ok(), "qwen4moe definition");
        if (!legacy.ok() || !definition.ok()) {
            if (!legacy.ok()) std::printf("legacy: %s\n", legacy.status().message().c_str());
            if (!definition.ok())
                std::printf("definition: %s\n", definition.status().message().c_str());
            return 1;
        }
        auto unified = rt::plan_executor(std::move(definition.value()), 2u);
        check(unified.ok(), "qwen4moe definition plan");
        if (!unified.ok()) {
            std::printf("unified: %s\n", unified.status().message().c_str());
            return 1;
        }
        compare_plans(legacy.value(), unified.value(), "qwen4moe");
    }

    std::printf("test_qwen4_definition_contract: %s\n",
                g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
