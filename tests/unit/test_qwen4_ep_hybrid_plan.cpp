#include <shelf/inference/execution/program_executor.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/weights/tp_plan.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/program/program.h>
#include <shelf/runtime/tp/tp_execution.h>
#include <shelf/weights/tensor_partition.h>

#include <cstdio>
#include <string>

namespace rt = shelf::runtime;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::printf("FAIL: %s\n", msg);
    }
}

shelf::qwen4::Qwen4TextConfig make_flashnext_like_config() {
    shelf::qwen4::Qwen4TextConfig c;
    c.vocab_size = 512u;
    c.hidden_size = 128u;
    c.num_hidden_layers = 4u;
    c.full_attention_interval = 4u;
    c.linear_num_key_heads = 2u;
    c.linear_num_value_heads = 4u;
    c.linear_key_head_dim = 8u;
    c.linear_value_head_dim = 8u;
    c.linear_conv_kernel_dim = 4u;
    c.num_attention_heads = 4u;
    c.num_key_value_heads = 2u;
    c.attention_head_dim = 16u;
    c.rms_norm_eps = 1e-6f;
    c.rope_theta = 10000000.0f;
    c.partial_rotary_factor = 0.25f;
    c.layer_types = {0, 0, 0, 1};
    c.hc_count = 2u;
    c.hc_lowrank = 16u;
    c.ffn.num_experts = 8u;
    c.ffn.num_experts_per_tok = 2u;
    c.ffn.moe_intermediate_size = 128u;
    c.ffn.shared_expert_intermediate_size = 128u;
    c.indexer.n_heads = 2u;
    c.indexer.kv_heads = 1u;
    c.indexer.head_dim = 128u;
    c.indexer.budget = 16u;
    c.indexer.compress_ratio = 4u;
    return c;
}

shelf::weights::MatrixWeight mat(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    return w;
}

shelf::weights::MatrixWeight ex_mat(std::uint32_t rows, std::uint32_t cols, std::uint32_t count) {
    auto w = mat(rows, cols);
    w.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::EXL3_MUL24_INT8_W8A8_F32_BF16;
    w.experts = count;
    w.exl3_ka = 1u;
    return w;
}

shelf::weights::MatrixWeight host_empty(std::uint32_t rows, std::uint32_t cols) {
    auto w = mat(rows, cols);
    w.experts = 0u;
    return w;
}

shelf::qwen4::exp::Qwen4ExpHyperConnectionWeights make_hc(std::uint32_t hc, std::uint32_t hidden,
                                                          std::uint32_t lowrank) {
    shelf::qwen4::exp::Qwen4ExpHyperConnectionWeights w;
    w.input_mix_down = mat(lowrank, hc * hidden);
    w.input_mix_up = mat(hc * hidden, lowrank);
    w.block_inject = mat(hc, hc * hidden);
    return w;
}

shelf::qwen4::exp::Qwen4ExpRankWeights make_rank_weights(
    const shelf::qwen4::Qwen4TextConfig& cfg, std::uint32_t backbone_tp,
    std::uint32_t ep_size, std::uint32_t ep_rank, std::uint32_t lm_head_tp,
    std::uint32_t lm_head_rank) {
    shelf::qwen4::exp::Qwen4ExpRankWeights w;
    const std::uint32_t h = static_cast<std::uint32_t>(cfg.hidden_size);
    const std::uint32_t v = static_cast<std::uint32_t>(cfg.vocab_size);
    w.embed_tokens = mat(v, h);
    const std::uint32_t local_v = v / lm_head_tp;
    w.lm_head = mat(local_v, h);
    if (lm_head_tp > 1u) {
        shelf::weights::TensorPartitionDesc p;
        p.axis = 0;
        p.index = lm_head_rank;
        p.count = lm_head_tp;
        p.global_shape = {static_cast<int64_t>(v), static_cast<int64_t>(h)};
        p.ranges = {{static_cast<uint64_t>(lm_head_rank) * local_v, local_v}};
        w.lm_head.partition = p;
    }
    w.mixer = make_hc(static_cast<std::uint32_t>(cfg.hc_count), h,
                      static_cast<std::uint32_t>(cfg.hc_lowrank));
    w.layers.resize(cfg.num_hidden_layers);
    w.ffn.resize(cfg.num_hidden_layers);
    const std::uint32_t local_q = static_cast<std::uint32_t>(
        (cfg.num_attention_heads / backbone_tp) * cfg.attention_head_dim);
    const std::uint32_t local_kv = static_cast<std::uint32_t>(
        (cfg.num_key_value_heads / backbone_tp) * cfg.attention_head_dim);
    const std::uint32_t local_gk = static_cast<std::uint32_t>(
        (cfg.linear_num_key_heads / backbone_tp) * cfg.linear_key_head_dim);
    const std::uint32_t local_gv = static_cast<std::uint32_t>(
        (cfg.linear_num_value_heads / backbone_tp) * cfg.linear_value_head_dim);
    const std::uint32_t local_conv = 2u * local_gk + local_gv;
    const std::uint32_t local_experts = static_cast<std::uint32_t>(cfg.ffn.num_experts / ep_size);
    for (std::size_t li = 0u; li < cfg.num_hidden_layers; ++li) {
        auto& lw = w.layers[li];
        lw.attn_hyper_connection = make_hc(static_cast<std::uint32_t>(cfg.hc_count), h,
                                           static_cast<std::uint32_t>(cfg.hc_lowrank));
        lw.mlp_hyper_connection = make_hc(static_cast<std::uint32_t>(cfg.hc_count), h,
                                          static_cast<std::uint32_t>(cfg.hc_lowrank));
        const bool is_gdn = cfg.layer_types[li] == 0u;
        lw.attention.is_gdn = is_gdn;
        if (is_gdn) {
            lw.attention.in_proj_qkv = mat(local_conv, h);
            lw.attention.in_proj_z = mat(local_gv, h);
            lw.attention.in_proj_a = mat(static_cast<std::uint32_t>(cfg.linear_num_value_heads / backbone_tp), h);
            lw.attention.in_proj_b = mat(static_cast<std::uint32_t>(cfg.linear_num_value_heads / backbone_tp), h);
            lw.attention.out_proj = mat(h, local_gv);
        } else {
            lw.attention.q_proj = mat(2u * local_q, h);
            lw.attention.k_proj = mat(local_kv, h);
            lw.attention.v_proj = mat(local_kv, h);
            lw.attention.o_proj = mat(h, local_q);
            lw.attention.index_qk_proj = mat(static_cast<std::uint32_t>((cfg.indexer.n_heads + 1u) * cfg.indexer.head_dim), h);
        }
        auto& ffn = w.ffn[li];
        ffn.router = mat(static_cast<std::uint32_t>(cfg.ffn.num_experts), h);
        ffn.shared_gate = mat(1u, h);
        ffn.shared_gate_proj = mat(static_cast<std::uint32_t>(cfg.ffn.shared_expert_intermediate_size), h);
        ffn.shared_up_proj = mat(static_cast<std::uint32_t>(cfg.ffn.shared_expert_intermediate_size), h);
        ffn.shared_down_proj = mat(h, static_cast<std::uint32_t>(cfg.ffn.shared_expert_intermediate_size));
        ffn.experts.global_experts = static_cast<std::uint32_t>(cfg.ffn.num_experts);
        ffn.experts.local_experts = local_experts;
        ffn.experts.expert_begin = ep_rank * local_experts;
        ffn.gate_experts = ex_mat(static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size), h, local_experts);
        ffn.up_experts = ex_mat(static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size), h, local_experts);
        ffn.down_experts = ex_mat(h, static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size), local_experts);
        ffn.gate_experts_host = host_empty(static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size), h);
        ffn.up_experts_host = host_empty(static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size), h);
        ffn.down_experts_host = host_empty(h, static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size));
    }
    return w;
}

void test_tp_plan_lm_head_4way_and_backbone_tp2() {
    const auto cfg = make_flashnext_like_config();
    {
        shelf::qwen4::Qwen4TpPlanRequest req;
        req.tp_size = 1u;
        req.tp_rank = 0u;
        req.backbone_tp_size = 1u;
        req.backbone_tp_rank = 0u;
        req.lm_head_tp_size = 4u;
        req.lm_head_tp_rank = 2u;
        req.shard_lm_head = true;
        auto plan = shelf::qwen4::build_qwen4_tp_plan(cfg, req);
        check(plan.ok(), "EP=4 lm_head=4 plan builds");
        if (plan.ok()) {
            check(shelf::weights::validate_tensor_partition_plan(plan.value()).ok(),
                  "EP=4 lm_head=4 plan validates");
            check(plan.value().tp_size == 1u && plan.value().head_tp_size == 4u &&
                  plan.value().head_tp_rank == 2u,
                  "EP=4 lm_head=4 plan records head geometry");
            check(plan.value().tensors.count("lm_head.weight") == 1u,
                  "EP=4 lm_head=4 plan includes lm_head.weight");
            check(plan.value().tensors.count("model.language_model.layers.0.linear_attn.out_proj.weight") == 0u,
                  "EP=4 backbone_tp=1 does not shard GDN");
        }
    }
    {
        shelf::qwen4::Qwen4TpPlanRequest req;
        req.tp_size = 1u;
        req.tp_rank = 0u;
        req.backbone_tp_size = 2u;
        req.backbone_tp_rank = 1u;
        req.lm_head_tp_size = 4u;
        req.lm_head_tp_rank = 3u;
        req.shard_lm_head = true;
        req.shard_mtp = true;
        auto plan = shelf::qwen4::build_qwen4_tp_plan(cfg, req);
        check(plan.ok(), "EP=4 backbone_tp=2 lm_head=4 plan builds");
        if (plan.ok()) {
            check(shelf::weights::validate_tensor_partition_plan(plan.value()).ok(),
                  "EP=4 backbone_tp=2 lm_head=4 plan validates");
            auto it_gdn = plan.value().tensors.find("model.language_model.layers.0.linear_attn.out_proj.weight");
            auto it_qsa = plan.value().tensors.find("model.language_model.layers.3.self_attn.o_proj.weight");
            auto it_head = plan.value().tensors.find("lm_head.weight");
            check(it_gdn != plan.value().tensors.end() && it_gdn->second.count == 2u && it_gdn->second.index == 1u,
                  "backbone_tp=2 shards GDN out_proj by 2");
            check(it_qsa != plan.value().tensors.end() && it_qsa->second.count == 2u && it_qsa->second.index == 1u,
                  "backbone_tp=2 shards QSA o_proj by 2");
            check(it_head != plan.value().tensors.end() && it_head->second.count == 4u && it_head->second.index == 3u,
                  "backbone_tp=2 keeps lm_head sharded by 4");
            check(plan.value().tensors.count("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight") == 0u,
                  "backbone_tp=2 keeps shared_expert unsplit");
        }
    }
    {
        shelf::qwen4::Qwen4TpPlanRequest bad;
        bad.tp_size = 1u;
        bad.backbone_tp_size = 2u;
        bad.lm_head_tp_size = 4u;
        bad.lm_head_tp_rank = 4u;
        bad.shard_lm_head = true;
        auto res = shelf::qwen4::build_qwen4_tp_plan(cfg, bad);
        check(!res.ok(), "out-of-range lm_head_tp_rank is rejected");
    }
}

void test_shared_expert_owner_and_schedule() {
    const auto cfg = make_flashnext_like_config();
    for (std::uint32_t backbone_tp : {1u, 2u}) {
        for (std::uint32_t ep_rank = 0u; ep_rank < 4u; ++ep_rank) {
            auto w = make_rank_weights(cfg, backbone_tp, 4u, ep_rank, 4u, ep_rank);
            shelf::qwen4::Qwen4LowerOptions opts;
            opts.max_context_tokens = 64u;
            opts.tp_size = backbone_tp;
            opts.tp_rank = ep_rank % backbone_tp;
            opts.ep_size = 4u;
            opts.ep_rank = ep_rank;
            opts.ep_enabled = true;
            opts.expert_tp_size = 1u;
            opts.expert_tp_rank = 0u;
            opts.lm_head_tp_size = 4u;
            opts.lm_head_tp_rank = ep_rank;
            opts.lm_head_ep_scope = true;
            auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, w, opts);
            check(lowered.ok(), "EP=4 lowering succeeds");
            if (!lowered.ok()) continue;
            const auto& g = lowered.value().graph;
            check(rt::validate_primitive_graph(g).ok(), "EP=4 graph validates");

            std::uint32_t shared_included = 0u;
            std::uint32_t shared_skipped = 0u;
            std::uint32_t head_ep_combines = 0u;
            for (const auto& node : g.nodes) {
                if (rt::primitive_kind_of(node.node) == rt::PrimitiveKind::MOE_COMBINE) {
                    const auto& mc = std::get<rt::MoeCombineNode>(node.node);
                    check(node.ep_combine == 1u && node.tp_combine == 0u,
                          "EP=4 MoE combine uses ep_combine only");
                    const auto layer = shared_included + shared_skipped;
                    check(mc.include_shared == (layer % 4u == ep_rank), "layer has one EP owner");
                    if (mc.include_shared) ++shared_included;
                    else ++shared_skipped;
                }
                if (node.debug_name == "head.logits") {
                    if (node.ep_combine == 1u && node.tp_combine == 0u &&
                        node.tp_combine_local_cols == cfg.vocab_size / 4u) {
                        ++head_ep_combines;
                    }
                }
            }
            check(shared_included == 1u && shared_skipped == 3u,
                  "each EP=4 rank owns exactly 1/4 of shared_expert layers");
            check(head_ep_combines == 1u, "EP=4 sharded lm_head marks ep_combine=1");

            rt::WeightTableView wview{
                lowered.value().weights.data(),
                lowered.value().weights.size()};
            rt::ProgramBuildOptions build_opts{};
            build_opts.max_output_rows = 4u;
            auto prog = rt::build_program(
                g, wview, rt::RowBucket::R16, rt::ExecutionClass::DECODE, build_opts);
            if (!prog.ok()) {
                std::printf("  build_program error: %s\n", prog.status().message().c_str());
                check(false, "EP=4 decode program compiles");
                continue;
            }
            check(true, "EP=4 decode program compiles");
            auto sched = rt::build_tp_execution_schedule(g, prog.value(), backbone_tp, 4u, true);
            check(sched.ok(), "EP=4 tp schedule builds");
            if (!sched.ok()) continue;

            std::uint32_t ep_hyper = 0u;
            std::uint32_t ep_hyper_norm = 0u;
            std::uint32_t tp_hyper_norm = 0u;
            std::uint32_t ep_argmax = 0u;
            for (const auto& seg : sched.value().segments) {
                if (seg.barrier_after == rt::TpBarrierKind::None) continue;
                if (seg.ep_scope && seg.fusion == rt::TpCombineFusion::HyperApply) ++ep_hyper;
                if (seg.ep_scope && seg.fusion == rt::TpCombineFusion::HyperApplyRmsNorm) {
                    check(seg.fusion_norm_dispatch != UINT32_MAX,
                          "EP HyperApplyRmsNorm records norm dispatch");
                    ++ep_hyper_norm;
                }
                if (!seg.ep_scope && seg.fusion == rt::TpCombineFusion::HyperApplyRmsNorm) {
                    check(seg.fusion_norm_dispatch != UINT32_MAX,
                          "TP HyperApplyRmsNorm records norm dispatch");
                    ++tp_hyper_norm;
                }
                if (seg.ep_scope && seg.argmax_dispatch != UINT32_MAX) ++ep_argmax;
            }
            check(ep_hyper_norm == 4u && ep_hyper == 0u,
                  "all 4 EP MoE combines fuse HyperApplyRmsNorm");
            check(tp_hyper_norm == (backbone_tp > 1u ? 4u : 0u),
                  "backbone_tp=2 fuses HyperApplyRmsNorm on all 4 attention/GDN layers");
            check(ep_argmax == 1u, "EP=4 sharded lm_head binds argmax consumer");
        }
    }
}

void test_graph_key_distinguishes_flags_and_generations() {
    shelf::execution::TpSegmentGraphKey a{};
    shelf::execution::TpSegmentGraphKey b{};
    check(a == b, "default graph keys match");
    b.graph_flags = 1u;
    check(!(a == b), "graph_flags distinguishes sampled_ids_only");
    b = a;
    b.gdn_compact.defer_state_store = 1u;
    check(!(a == b), "compact state policy distinguishes verify graphs");
    b = a;
    b.tp_buffer_generation = 2u;
    check(!(a == b), "tp_buffer_generation invalidates stale graph key");
    b = a;
    b.ep_buffer_generation = 3u;
    check(!(a == b), "ep_buffer_generation invalidates stale graph key");
}

}

int main() {
    test_tp_plan_lm_head_4way_and_backbone_tp2();
    test_shared_expert_owner_and_schedule();
    test_graph_key_distinguishes_flags_and_generations();
    std::printf("%s (%d passed, %d failed)\n", g_failed == 0 ? "PASS" : "FAIL",
                g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
