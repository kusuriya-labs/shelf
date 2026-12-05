#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/runtime/graph/primitive_graph.h>

#include <cstdio>
#include <string>

namespace rt = shelf::runtime;

namespace {

int passed = 0;
int failed = 0;

void check(bool condition, const char* message) {
    if (condition) {
        ++passed;
    } else {
        ++failed;
        std::printf("FAIL: %s\n", message);
    }
}

constexpr std::uint32_t kHidden = 64u;
constexpr std::uint32_t kHc = 2u;
constexpr std::uint32_t kLowrank = 16u;
constexpr std::uint32_t kWidth = kHc * kHidden;
constexpr std::uint32_t kVocab = 128u;
constexpr std::uint32_t kExperts = 4u;
constexpr std::uint32_t kTopK = 2u;
constexpr std::uint32_t kIntermediate = 32u;
constexpr std::uint32_t kShared = 32u;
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
    return w;
}

shelf::weights::MatrixWeight experts(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w = matrix(rows, cols);
    w.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.experts = kExperts;
    w.exl3_ka = 1u;
    return w;
}

shelf::weights::MatrixWeight empty_host(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w = matrix(rows, cols);
    w.experts = 0u;
    return w;
}

shelf::qwen4::exp::Qwen4ExpHyperConnectionWeights hyper() {
    shelf::qwen4::exp::Qwen4ExpHyperConnectionWeights w;
    w.input_mix_down = matrix(kLowrank, kWidth);
    w.input_mix_up = matrix(kWidth, kLowrank);
    w.block_inject = matrix(kHc, kWidth);
    return w;
}

}  // namespace

int main() {
    shelf::qwen4::Qwen4TextConfig config;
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
    config.ple.layer_ids = {2u};
    config.ple.embed_dim = kHidden;
    config.ple.ngram_size = 3u;
    config.ple.heads_per_ngram = 8u;
    config.ple.conv_kernel_size = 4u;
    config.indexer.n_heads = kIndexHeads;
    config.indexer.kv_heads = 1u;
    config.indexer.head_dim = kIndexDim;
    config.indexer.budget = 16u;
    config.indexer.compress_ratio = 4u;

    shelf::qwen4::exp::Qwen4ExpRankWeights weights;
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
        ffn.experts = {kExperts, kExperts, 0u};
        ffn.gate_experts_host = empty_host(kIntermediate, kHidden);
        ffn.up_experts_host = empty_host(kIntermediate, kHidden);
        ffn.down_experts_host = empty_host(kHidden, kIntermediate);
        if (config.layer_has_ple(li)) {
            layer.ple.present = true;
            layer.ple.key_proj = matrix(kWidth, kHidden);
            layer.ple.value_proj = matrix(kHidden, kHidden);
        }
    }

    shelf::qwen4::Qwen4LowerOptions options;
    options.max_context_tokens = 64u;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(config, weights, options);
    if (!lowered.ok()) {
        std::printf("FAIL lowering: %s\n", lowered.status().message().c_str());
        return 1;
    }

    const auto& graph = lowered.value().graph;
    const auto status = rt::validate_primitive_graph(graph);
    if (!status.ok()) {
        std::printf("FAIL validate: %s\n", status.message().c_str());
        return 1;
    }

    std::string sequence;
    for (const auto& node : graph.nodes) {
        if (!sequence.empty()) sequence += ",";
        sequence += rt::to_string(rt::primitive_kind_of(node.node));
    }
    std::printf("sequence head: %.320s\n", sequence.c_str());

    check(graph.external_inputs.size() == 2u,
          "token ids and PLE rows are the two external inputs");
    check(graph.external_outputs.size() == 4u, "head emits four external outputs");
    check(sequence.find("EMBEDDING_LOOKUP,REPEAT_STREAMS") != std::string::npos,
          "embedding is repeated into the hyper stack");
    check(sequence.find("PLE_STREAM_DOT") != std::string::npos &&
              sequence.find("PLE_CONV") != std::string::npos,
          "PLE injection is lowered");
    check(sequence.find("STATEFUL_CAUSAL_CONV1D") != std::string::npos && sequence.find("GDN_RECURRENCE") != std::string::npos,
          "GDN layer is lowered");
    check(sequence.find("QSA_KEY_CACHE,QSA_SELECT") != std::string::npos,
          "QSA indexer is lowered");
    check(sequence.find("PAGED_ATTENTION") != std::string::npos,
          "QSA attention is lowered");
    check(sequence.find("MOE_ROUTER,MOE_GROUPED_LINEAR,MOE_GROUPED_LINEAR,SWIGLU,"
                        "MOE_GROUPED_LINEAR") != std::string::npos,
          "every layer runs the MoE FFN");
    check(sequence.size() > 40u, "all layers are present");

    std::uint32_t combines = 0;
    for (const auto& node : graph.nodes)
        if (node.tp_combine != 0) ++combines;
    check(combines == config.num_hidden_layers,
          "each layer contributes exactly one TP reduction (the MoE combine)");

    bool grouped = false;
    for (const auto& node : graph.nodes) {
        if (rt::primitive_kind_of(node.node) != rt::PrimitiveKind::PAGED_ATTENTION)
            continue;
        grouped = std::get<rt::PagedAttentionNode>(node.node).has_block_mask;
    }
    check(grouped, "QSA attention consumes the expanded mask");

    {
        const std::uint32_t tap_layers[] = {0u};
        shelf::qwen4::Qwen4LowerOptions tap_options = options;
        tap_options.hidden_taps = tap_layers;
        auto tapped = shelf::qwen4::lower_qwen4_to_primitives(config, weights,
                                                                    tap_options);
        check(tapped.ok(), "a hidden tap lowers");
        if (tapped.ok()) {
            const rt::PrimitiveGraph& tap_graph = tapped.value().graph;
            check(tap_graph.external_outputs.size() == 5u,
                  "one target feature is appended after the head outputs");
            std::string tap_sequence;
            for (const auto& node : tap_graph.nodes) {
                if (!tap_sequence.empty()) tap_sequence += ",";
                tap_sequence += rt::to_string(rt::primitive_kind_of(node.node));
            }
            check(tap_sequence.find("MEAN_STREAMS") != std::string::npos,
                  "the target feature is the mean over the hyper streams");
        }
    }

    {
        shelf::qwen4::Qwen4TextConfig tp_config = config;
        tp_config.num_key_value_heads = 2u;
        const std::uint32_t tp = 2u;
        const std::uint32_t lq = kQHeads / tp;
        const std::uint32_t lkv = tp_config.num_key_value_heads / tp;
        const std::uint32_t lqf = lq * kHeadDim;
        const std::uint32_t lkvf = lkv * kHeadDim;
        const std::uint32_t lgk = kGdnKeyHeads / tp;
        const std::uint32_t lgv = kGdnValueHeads / tp;
        const std::uint32_t lgkf = lgk * kGdnHeadDim;
        const std::uint32_t lgvf = lgv * kGdnHeadDim;
        const std::uint32_t lconv = 2u * lgkf + lgvf;
        const std::uint32_t lexperts = kExperts;
        const std::uint32_t lintermediate = kIntermediate / tp;

        shelf::qwen4::exp::Qwen4ExpRankWeights tw;
        tw.embed_tokens = matrix(kVocab, kHidden);
        tw.lm_head = matrix(kVocab, kHidden);
        tw.mixer = hyper();
        tw.layers.resize(tp_config.num_hidden_layers);
        tw.ffn.resize(tp_config.num_hidden_layers);
        for (std::uint32_t li = 0; li < tp_config.num_hidden_layers; ++li) {
            auto& layer = tw.layers[li];
            auto& ffn = tw.ffn[li];
            layer.attn_hyper_connection = hyper();
            layer.mlp_hyper_connection = hyper();
            layer.attention.is_gdn = li == 0u;
            if (layer.attention.is_gdn) {
                layer.attention.in_proj_qkv = matrix(lconv, kHidden);
                layer.attention.in_proj_z = matrix(lgvf, kHidden);
                layer.attention.in_proj_b = matrix(lgv, kHidden);
                layer.attention.in_proj_a = matrix(lgv, kHidden);
                layer.attention.out_proj = matrix(kHidden, lgvf);
            } else {
                layer.attention.q_proj = matrix(2u * lqf, kHidden);
                layer.attention.k_proj = matrix(lkvf, kHidden);
                layer.attention.v_proj = matrix(lkvf, kHidden);
                layer.attention.o_proj = matrix(kHidden, lqf);
                layer.attention.index_qk_proj =
                    matrix((kIndexHeads + 1u) * kIndexDim, kHidden);
            }
            ffn.router = matrix(kExperts, kHidden);
            ffn.shared_gate = matrix(1u, kHidden);
            ffn.shared_gate_proj = matrix(kShared, kHidden);
            ffn.shared_up_proj = matrix(kShared, kHidden);
            ffn.shared_down_proj = matrix(kHidden, kShared);
            ffn.gate_experts = experts(lintermediate, kHidden);
            ffn.gate_experts.experts = lexperts;
            ffn.up_experts = experts(lintermediate, kHidden);
            ffn.up_experts.experts = lexperts;
            ffn.down_experts = experts(kHidden, lintermediate);
            ffn.down_experts.experts = lexperts;
            ffn.experts = {kExperts, lexperts, 0u};
            ffn.gate_experts_host = empty_host(lintermediate, kHidden);
            ffn.up_experts_host = empty_host(lintermediate, kHidden);
            ffn.down_experts_host = empty_host(kHidden, lintermediate);
            if (tp_config.layer_has_ple(li)) {
                layer.ple.present = true;
                layer.ple.key_proj = matrix(kWidth, kHidden);
                layer.ple.value_proj = matrix(kHidden, kHidden);
            }
        }

        shelf::qwen4::Qwen4LowerOptions tp_options;
        tp_options.max_context_tokens = 64u;
        tp_options.tp_size = tp;
        tp_options.tp_rank = 0u;
        auto tp_lowered = shelf::qwen4::lower_qwen4_to_primitives(
            tp_config, tw, tp_options);
        check(tp_lowered.ok(), "a TP=2 rank lowers");
        if (tp_lowered.ok()) {
            const auto& tp_graph = tp_lowered.value().graph;
            check(rt::validate_primitive_graph(tp_graph).ok(), "the TP=2 graph validates");
            std::uint32_t tp_combines = 0;
            for (const auto& node : tp_graph.nodes)
                if (node.tp_combine != 0) ++tp_combines;
            check(tp_combines == 2u * tp_config.num_hidden_layers,
                  "each TP=2 layer reduces the projection output and the MoE combine");
            bool local_heads = false;
            for (const auto& node : tp_graph.nodes) {
                if (rt::primitive_kind_of(node.node) != rt::PrimitiveKind::PAGED_ATTENTION)
                    continue;
                const auto& attn = std::get<rt::PagedAttentionNode>(node.node).attention;
                local_heads = attn.query_heads == lq && attn.kv_heads == lkv;
            }
            check(local_heads, "the TP=2 attention runs the rank's local heads");
        }
    }

    {
        shelf::qwen4::Qwen4TextConfig overlap_config = config;
        overlap_config.num_key_value_heads = 2u;
        const std::uint32_t backbone_tp = 2u;
        const std::uint32_t ep = 2u;
        const std::uint32_t lq = kQHeads / backbone_tp;
        const std::uint32_t lkv = overlap_config.num_key_value_heads / backbone_tp;
        const std::uint32_t lqf = lq * kHeadDim;
        const std::uint32_t lkvf = lkv * kHeadDim;
        const std::uint32_t lgk = kGdnKeyHeads / backbone_tp;
        const std::uint32_t lgv = kGdnValueHeads / backbone_tp;
        const std::uint32_t lgkf = lgk * kGdnHeadDim;
        const std::uint32_t lgvf = lgv * kGdnHeadDim;
        const std::uint32_t lconv = 2u * lgkf + lgvf;
        const std::uint32_t local_experts = kExperts / ep;

        shelf::qwen4::exp::Qwen4ExpRankWeights ow;
        ow.embed_tokens = matrix(kVocab, kHidden);
        ow.lm_head = matrix(kVocab, kHidden);
        ow.mixer = hyper();
        ow.layers.resize(overlap_config.num_hidden_layers);
        ow.ffn.resize(overlap_config.num_hidden_layers);
        for (std::uint32_t li = 0; li < overlap_config.num_hidden_layers; ++li) {
            auto& layer = ow.layers[li];
            auto& ffn = ow.ffn[li];
            layer.attn_hyper_connection = hyper();
            layer.mlp_hyper_connection = hyper();
            layer.attention.is_gdn = li == 0u;
            if (layer.attention.is_gdn) {
                layer.attention.in_proj_qkv = matrix(lconv, kHidden);
                layer.attention.in_proj_z = matrix(lgvf, kHidden);
                layer.attention.in_proj_b = matrix(lgv, kHidden);
                layer.attention.in_proj_a = matrix(lgv, kHidden);
                layer.attention.out_proj = matrix(kHidden, lgvf);
            } else {
                layer.attention.q_proj = matrix(2u * lqf, kHidden);
                layer.attention.k_proj = matrix(lkvf, kHidden);
                layer.attention.v_proj = matrix(lkvf, kHidden);
                layer.attention.o_proj = matrix(kHidden, lqf);
                layer.attention.index_qk_proj =
                    matrix((kIndexHeads + 1u) * kIndexDim, kHidden);
            }
            ffn.router = matrix(kExperts, kHidden);
            ffn.shared_gate = matrix(1u, kHidden);
            ffn.shared_gate_proj = matrix(kShared, kHidden);
            ffn.shared_up_proj = matrix(kShared, kHidden);
            ffn.shared_down_proj = matrix(kHidden, kShared);
            ffn.gate_experts = experts(kIntermediate, kHidden);
            ffn.gate_experts.experts = local_experts;
            ffn.up_experts = experts(kIntermediate, kHidden);
            ffn.up_experts.experts = local_experts;
            ffn.down_experts = experts(kHidden, kIntermediate);
            ffn.down_experts.experts = local_experts;
            ffn.experts = {kExperts, local_experts, 0u};
            ffn.gate_experts_host = empty_host(kIntermediate, kHidden);
            ffn.up_experts_host = empty_host(kIntermediate, kHidden);
            ffn.down_experts_host = empty_host(kHidden, kIntermediate);
        }

        shelf::qwen4::Qwen4LowerOptions oo;
        oo.max_context_tokens = 64u;
        oo.tp_size = backbone_tp;
        oo.tp_rank = 0u;
        oo.ep_size = ep;
        oo.ep_rank = 0u;
        oo.ep_enabled = true;
        oo.expert_tp_size = 1u;
        auto overlap = shelf::qwen4::lower_qwen4_to_primitives(
            overlap_config, ow, oo);
        check(overlap.ok(), "an EP/backbone-overlap rank lowers");
        if (overlap.ok()) {
            const auto& graph = overlap.value().graph;
            check(rt::validate_primitive_graph(graph).ok(),
                  "the overlap graph validates");
            std::uint32_t moe_ep_combines = 0;
            std::uint32_t backbone_tp_combines = 0;
            for (const auto& node : graph.nodes) {
                if (rt::primitive_kind_of(node.node) == rt::PrimitiveKind::MOE_COMBINE) {
                    if (node.ep_combine != 0u) ++moe_ep_combines;
                    if (node.tp_combine != 0u) {
                        check(false, "overlap MoE combine must not use TP reduce");
                    }
                } else if (node.tp_combine != 0u) {
                    ++backbone_tp_combines;
                }
            }
            check(moe_ep_combines == overlap_config.num_hidden_layers,
                  "one EP-only MoE combine per layer");
            check(backbone_tp_combines == overlap_config.num_hidden_layers,
                  "backbone keeps one TP combine per layer");
        }
    }

    {
        shelf::qwen4::exp::Qwen4ExpRankWeights mw = weights;
        mw.lm_head = matrix(kVocab / 2u, kHidden);
        mw.lm_head.partition = shelf::weights::TensorPartitionDesc{0u, 2u, 0u};
        mw.mtp.present = true;
        mw.mtp.fc_hidden = matrix(kHidden, kHidden);
        mw.mtp.fc_embedding = matrix(kHidden, kHidden);
        mw.mtp.mixer = hyper();
        mw.mtp.layer.attn_hyper_connection = hyper();
        mw.mtp.layer.mlp_hyper_connection = hyper();
        mw.mtp.layer.attention.is_gdn = false;
        mw.mtp.layer.attention.q_proj = matrix(2u * kQFeatures, kHidden);
        mw.mtp.layer.attention.k_proj = matrix(kKvFeatures, kHidden);
        mw.mtp.layer.attention.v_proj = matrix(kKvFeatures, kHidden);
        mw.mtp.layer.attention.o_proj = matrix(kHidden, kQFeatures);
        mw.mtp.layer.attention.index_qk_proj =
            matrix((kIndexHeads + 1u) * kIndexDim, kHidden);
        mw.mtp_ffn = weights.ffn[0];

        const auto full_lm_head = matrix(kVocab, kHidden);
        auto overridden = shelf::qwen4::lower_qwen4_mtp_to_primitives(
            config, mw, options, &full_lm_head);
        check(overridden.ok(), "unsplit MTP with lm_head_override lowers");
        if (overridden.ok()) {
            const auto& g = overridden.value().graph;
            check(rt::validate_primitive_graph(g).ok(),
                  "unsplit MTP graph with lm_head_override validates");
            bool full_head_rows = false;
            for (const auto& node : g.nodes) {
                if (node.debug_name == "mtp.head.logits" &&
                    rt::primitive_kind_of(node.node) == rt::PrimitiveKind::LINEAR) {
                    const auto& ln = std::get<rt::LinearNode>(node.node);
                    full_head_rows =
                        ln.shape.output_features == kVocab && node.tp_combine == 0;
                }
            }
            check(full_head_rows,
                  "unsplit MTP logits node emits full vocab without tp_combine");
        }
    }

    std::printf("%s (%d passed, %d failed)\n", failed == 0 ? "PASS" : "FAIL", passed,
                failed);
    return failed == 0 ? 0 : 1;
}
