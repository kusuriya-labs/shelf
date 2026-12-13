#include <shelf/inference/execution/program_executor.h>
#include <shelf/models/common/qwen_hybrid/tensor_partition.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/weights/tp_plan.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/program/program.h>
#include <shelf/runtime/tp/tp_execution.h>
#include <shelf/weights/tensor_partition.h>

#include <array>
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
    b = a;
    b.num_verify_requests = 2u;
    check(!(a == b), "num_verify_requests invalidates stale graph key");
    b = a;
    b.request_shape_sig = 42u;
    check(!(a == b), "request_shape_sig invalidates stale graph key");
}

void test_tp4_moe_workspace_alias() {
    alignas(16) std::array<uint16_t, 256> workspace{};
    std::array<float, 2> weights{};
    std::array<int32_t, 2> slots{};
    shelf::runtime::TpSumTarget target{};
    target.rows = 2;
    target.row_stride = target.feature_count = 8;
    target.ptr = workspace.data() + 128;
    auto& m = target.moe_combine;
    m.active = m.include_experts = true;
    m.top_k = 1;
    m.sel_weight = weights.data();
    m.slot_row_of = slots.data();
    m.expert_rows = 16;
    m.expert_row_stride = 8;
    m.expert_output = workspace.data();
    check(shelf::runtime::tp4_oneshot_target_eligible(target), "separate expert and output planes");
    target.ptr = workspace.data() + 120;
    check(!shelf::runtime::tp4_oneshot_target_eligible(target), "another row still reads expert output");
    target.rows = 1;
    check(shelf::runtime::tp4_oneshot_target_eligible(target), "single block stages all expert inputs");
    target.rows = 64;
    target.moe_combine = {};
    check(shelf::runtime::tp4_oneshot_target_eligible(target), "oneshot supports 64 verify rows");
    target.rows = 65;
    check(!shelf::runtime::tp4_oneshot_target_eligible(target), "oneshot rejects >64 rows");
    target.row_stride = target.feature_count = 32u;
    for (unsigned rows = 1; rows <= 64; ++rows) {
        target.rows = rows;
        check(!shelf::runtime::tp4_twoshot_target_eligible(target, 8192), "short input");
    }
    for (auto rows : {65u, 2047u, 2048u, 8192u}) {
        target.rows = rows;
        const auto bytes = (rows + (rows & 1u)) * 64u;
        check(shelf::runtime::tp4_twoshot_target_eligible(target, bytes), "exact capacity");
        check(!shelf::runtime::tp4_twoshot_target_eligible(target, bytes - 1u), "short inbox");
    }
    target.feature_count = 31u;
    check(!shelf::runtime::tp4_twoshot_target_eligible(target, SIZE_MAX), "unaligned width");
    target.feature_count = 32u;
    m.active = m.include_experts = true;
    m.top_k = 1;
    m.sel_weight = weights.data();
    m.slot_row_of = slots.data();
    m.expert_rows = 16;
    m.expert_row_stride = 32;
    m.expert_output = workspace.data();
    check(!shelf::runtime::tp4_twoshot_target_eligible(target, SIZE_MAX), "expert aliases output");
    alignas(16) std::array<uint16_t, 65 * 32> local{}, residual{}, output{}, experts{};
    std::array<float, 65> selected{};
    std::array<int32_t, 65> row_map{};
    target.rows = 65u;
    target.ptr = local.data();
    target.fusion = rt::TpCombineFusion::ResidualAdd;
    target.residual = residual.data();
    target.fusion_output = output.data();
    target.residual_row_stride = target.output_row_stride = 32u;
    m.sel_weight = selected.data();
    m.slot_row_of = row_map.data();
    m.expert_output = experts.data();
    check(rt::tp2_pair_moe_target_eligible(target, SIZE_MAX), "TP2 separate local workspace");
    m.expert_output = local.data();
    check(!rt::tp2_pair_moe_target_eligible(target, SIZE_MAX), "TP2 expert aliases local workspace");
    m.expert_output = experts.data();
    m.sel_weight = reinterpret_cast<const float*>(local.data());
    check(!rt::tp2_pair_moe_target_eligible(target, SIZE_MAX), "TP2 weights alias local workspace");
}

void test_tp4_kv_replication_mod4_and_schedule() {
    namespace exl3 = shelf::quantization::exl3;
    check(exl3::exl3_mod4_needed(640u, 4u), "640 intermediate requires Mod-4 under TP4");
    check(!exl3::exl3_mod4_needed(512u, 4u), "512 intermediate is even under TP4");
    check(exl3::exl3_mod4_max_local_width(640u) == 256u, "640 Mod-4 max local width is 256");

    std::array<std::uint32_t, 4> packed_col{};
    for (std::uint32_t r = 0u; r < 4u; ++r) {
        packed_col[r] = exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisColN, r, 640u);
        check(exl3::exl3_mod4_total_blocks(512u, packed_col[r]) == 640u,
              "512 experts with 5 blocks each pack into 640 blocks per rank");
    }
    bool coverage_ok = true;
    bool offset_ok = true;
    for (std::uint32_t e = 0u; e < 512u; ++e) {
        std::uint32_t mask = 0u;
        for (std::uint32_t r = 0u; r < 4u; ++r) {
            const std::uint32_t cnt = exl3::exl3_mod4_expert_blocks(e, packed_col[r]);
            const std::uint32_t off = exl3::exl3_mod4_global_block_offset(e, packed_col[r]);
            for (std::uint32_t b = 0u; b < cnt; ++b) {
                const std::uint32_t bit = 1u << (off + b);
                if ((mask & bit) != 0u) coverage_ok = false;
                mask |= bit;
            }
            if (e + 1u < 512u) {
                const std::uint32_t cur_p = exl3::exl3_mod4_block_offset(e, packed_col[r]);
                const std::uint32_t nxt_p = exl3::exl3_mod4_block_offset(e + 1u, packed_col[r]);
                if (cur_p + cnt != nxt_p) offset_ok = false;
            }
        }
        if (mask != 0x1Fu) coverage_ok = false;
    }
    check(coverage_ok, "Mod-4 global blocks partition 0..4 disjointly for all 512 experts");
    check(offset_ok, "Mod-4 packed block offsets are strictly contiguous across experts");

    auto cfg = make_flashnext_like_config();
    cfg.hidden_size = 256u;
    cfg.num_hidden_layers = 8u;
    cfg.layer_types = {0, 0, 0, 1, 0, 0, 0, 1};
    cfg.linear_num_key_heads = 16u;
    cfg.linear_num_value_heads = 48u;
    cfg.linear_key_head_dim = 128u;
    cfg.linear_value_head_dim = 128u;
    cfg.num_attention_heads = 24u;
    cfg.num_key_value_heads = 2u;
    cfg.attention_head_dim = 256u;
    cfg.ffn.num_experts = 16u;
    cfg.ffn.moe_intermediate_size = 640u;
    cfg.ffn.shared_expert_intermediate_size = 640u;

    std::array<std::uint32_t, 4> shared_total_cols{0u, 0u, 0u, 0u};
    for (std::uint32_t rank = 0u; rank < 4u; ++rank) {
        shelf::qwen4::Qwen4TpPlanRequest req;
        req.tp_size = 4u;
        req.tp_rank = rank;
        req.backbone_tp_size = 4u;
        req.backbone_tp_rank = rank;
        req.lm_head_tp_size = 4u;
        req.lm_head_tp_rank = rank;
        req.shard_lm_head = true;
        req.shard_shared_expert = true;
        auto plan = shelf::qwen4::build_qwen4_tp_plan(cfg, req);
        check(plan.ok(), "TP4 FlashNext-like plan builds with KV replication");
        if (!plan.ok()) continue;
        check(shelf::weights::validate_tensor_partition_plan(plan.value()).ok(),
              "TP4 plan validates");
        const auto& k_desc = plan.value().tensors.at("model.language_model.layers.3.self_attn.k_proj.weight");
        const std::uint64_t expected_kv_off = (rank / 2u) * 256u;
        check(k_desc.ranges.size() == 1u && k_desc.ranges[0].global_offset == expected_kv_off &&
                  k_desc.ranges[0].extent == 256u,
              "TP4 replicates 2 KV heads across pairs of ranks");
        for (std::uint32_t li = 0u; li < cfg.num_hidden_layers; ++li) {
            const std::string key =
                "model.language_model.layers." + std::to_string(li) + ".mlp.shared_expert.gate_proj.weight";
            const auto& sd = plan.value().tensors.at(key);
            shared_total_cols[rank] += static_cast<std::uint32_t>(sd.ranges[0].extent);
        }
    }
    check(shared_total_cols[0] == 1280u && shared_total_cols[1] == 1280u &&
              shared_total_cols[2] == 1280u && shared_total_cols[3] == 1280u,
          "TP4 rotated shared_expert slices balance total columns across all 4 ranks");

    auto small = make_flashnext_like_config();
    small.num_attention_heads = 4u;
    small.num_key_value_heads = 2u;
    small.linear_num_key_heads = 4u;
    small.linear_num_value_heads = 4u;
    small.ffn.num_experts = 8u;
    small.ffn.moe_intermediate_size = 640u;
    small.ffn.shared_expert_intermediate_size = 640u;

    auto w = make_rank_weights(small, 4u, 1u, 0u, 4u, 0u);
    for (std::size_t li = 0u; li < small.num_hidden_layers; ++li) {
        if (!w.layers[li].attention.is_gdn) {
            w.layers[li].attention.k_proj = mat(static_cast<std::uint32_t>(small.attention_head_dim),
                                                static_cast<std::uint32_t>(small.hidden_size));
            w.layers[li].attention.v_proj = mat(static_cast<std::uint32_t>(small.attention_head_dim),
                                                static_cast<std::uint32_t>(small.hidden_size));
        }
        std::uint64_t sh_off = 0u;
        std::uint64_t sh_ext = 0u;
        shelf::qwen4::qwen4_shared_expert_slice(
            small.ffn.shared_expert_intermediate_size, 4u, 0u, li, sh_off, sh_ext);
        const std::uint32_t h = static_cast<std::uint32_t>(small.hidden_size);
        shelf::weights::TensorPartitionDesc sp{};
        sp.axis = 0;
        sp.index = 0u;
        sp.count = 4u;
        sp.global_shape = {static_cast<std::int64_t>(small.ffn.shared_expert_intermediate_size),
                           static_cast<std::int64_t>(h)};
        sp.ranges = {{sh_off, sh_ext}};
        w.ffn[li].shared_gate_proj = mat(static_cast<std::uint32_t>(sh_ext), h);
        w.ffn[li].shared_gate_proj.partition = sp;
        w.ffn[li].shared_up_proj = mat(static_cast<std::uint32_t>(sh_ext), h);
        w.ffn[li].shared_up_proj.partition = sp;
        w.ffn[li].shared_down_proj = mat(h, static_cast<std::uint32_t>(sh_ext));
        const std::uint32_t max_w = exl3::exl3_mod4_max_local_width(640u);
        w.ffn[li].gate_experts = ex_mat(max_w, h, 8u);
        w.ffn[li].gate_experts.exl3_mod4_packed =
            exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisColN, 0u, 640u);
        w.ffn[li].up_experts = ex_mat(max_w, h, 8u);
        w.ffn[li].up_experts.exl3_mod4_packed =
            exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisColN, 0u, 640u);
        w.ffn[li].down_experts = ex_mat(h, max_w, 8u);
        w.ffn[li].down_experts.exl3_mod4_packed =
            exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisRowK, 0u, 640u);
        w.ffn[li].gate_experts_host = host_empty(max_w, h);
        w.ffn[li].up_experts_host = host_empty(max_w, h);
        w.ffn[li].down_experts_host = host_empty(h, max_w);
    }
    shelf::qwen4::Qwen4LowerOptions opts;
    opts.max_context_tokens = 64u;
    opts.tp_size = 4u;
    opts.tp_rank = 0u;
    opts.ep_size = 1u;
    opts.ep_rank = 0u;
    opts.ep_enabled = false;
    opts.expert_tp_size = 4u;
    opts.expert_tp_rank = 0u;
    opts.lm_head_tp_size = 4u;
    opts.lm_head_tp_rank = 0u;
    opts.lm_head_ep_scope = false;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(small, w, opts);
    if (!lowered.ok()) std::printf("  tp4 lower err: %s\n", lowered.status().message().c_str());
    check(lowered.ok(), "TP4 Mod-4 lowering succeeds");
    if (lowered.ok()) {
        const auto& g = lowered.value().graph;
        check(rt::validate_primitive_graph(g).ok(), "TP4 Mod-4 graph validates");
        rt::WeightTableView wview{lowered.value().weights.data(), lowered.value().weights.size()};
        rt::ProgramBuildOptions bopts{};
        bopts.max_output_rows = 4u;
        auto prog = rt::build_program(g, wview, rt::RowBucket::R16, rt::ExecutionClass::DECODE, bopts);
        check(prog.ok(), "TP4 Mod-4 decode program builds");
        if (prog.ok()) {
            auto sched = rt::build_tp_execution_schedule(g, prog.value(), 4u, 1u, false);
            check(sched.ok(), "TP4 Mod-4 tp schedule builds");
            if (sched.ok()) {
                std::uint32_t moe_oneshot_segs = 0u;
                std::uint32_t moe_sigmoid_segs = 0u;
                for (const auto& seg : sched.value().segments) {
                    if (seg.producer_moe_combine_dispatch != UINT32_MAX) {
                        ++moe_oneshot_segs;
                        check(!seg.ep_scope, "TP4 MoE combine uses tp_scope");
                        if (seg.producer_moe_sigmoid_dispatch != UINT32_MAX) ++moe_sigmoid_segs;
                    }
                }
                check(moe_oneshot_segs == 4u && moe_sigmoid_segs == 4u,
                      "TP4 schedule detects producer MOE_COMBINE and SIGMOID on all 4 layers");
            }
        }
    }
}

void test_shared_expert_shardable_and_slice_boundaries() {
    using shelf::qwen4::qwen4_shared_expert_shardable;
    using shelf::qwen4::qwen4_shared_expert_slice;

    check(!qwen4_shared_expert_shardable(256u, 1u), "a single rank does not shard");
    check(!qwen4_shared_expert_shardable(0u, 4u), "zero width cannot be sharded");
    check(!qwen4_shared_expert_shardable(384u, 4u), "TP4 needs at least four blocks");
    check(qwen4_shared_expert_shardable(512u, 4u), "TP4 accepts one block per rank");
    check(!qwen4_shared_expert_shardable(513u, 4u), "TP4 rejects a partial block");
    check(qwen4_shared_expert_shardable(768u, 4u), "TP4 accepts six complete blocks");

    constexpr std::array<std::uint64_t, 4> offsets{0u, 256u, 512u, 640u};
    constexpr std::array<std::uint64_t, 4> extents{256u, 256u, 128u, 128u};
    for (std::uint32_t layer = 0; layer <= 4; ++layer) {
        for (std::uint32_t slice = 0; slice < 4; ++slice) {
            const auto rank = (layer + slice) % 4;
            std::uint64_t offset = 0;
            std::uint64_t extent = 0;
            qwen4_shared_expert_slice(768u, 4u, rank, layer, offset, extent);
            check(offset == offsets[slice] && extent == extents[slice],
                  "TP4 rotates six blocks across ranks and repeats after four layers");
        }
    }
}

void test_shared_expert_slice_tp2_rotation_and_remainder() {
    using shelf::qwen4::qwen4_shared_expert_slice;

    for (std::uint32_t layer = 0; layer <= 3; ++layer) {
        const bool even_layer = (layer % 2u) == 0u;
        std::uint64_t offset0 = 0;
        std::uint64_t extent0 = 0;
        std::uint64_t offset1 = 0;
        std::uint64_t extent1 = 0;
        qwen4_shared_expert_slice(512u, 2u, 0u, layer, offset0, extent0);
        qwen4_shared_expert_slice(512u, 2u, 1u, layer, offset1, extent1);
        check(offset0 == (even_layer ? 0u : 256u) && extent0 == 256u &&
                  offset1 == (even_layer ? 256u : 0u) && extent1 == 256u,
              "TP2 splits a 512-wide shared expert into two equal halves and swaps them per layer");

        qwen4_shared_expert_slice(384u, 2u, 0u, layer, offset0, extent0);
        qwen4_shared_expert_slice(384u, 2u, 1u, layer, offset1, extent1);
        check(offset0 == (even_layer ? 0u : 256u) && extent0 == (even_layer ? 256u : 128u) &&
                  offset1 == (even_layer ? 256u : 0u) && extent1 == (even_layer ? 128u : 256u),
              "TP2 rotates the extra block of a 384-wide shared expert across layers");
        check((offset0 + extent0 == offset1 && offset1 + extent1 == 384u) ||
                  (offset1 + extent1 == offset0 && offset0 + extent0 == 384u),
              "TP2 slices tile the 384-wide shared expert without overlap or gaps");
    }
}

void test_shared_expert_sharding_and_ep2_fusion() {
    check(shelf::qwen4::qwen4_should_shard_shared_expert(2u, 1u, 2u),
          "pure TP=2 shards shared expert");
    check(shelf::qwen4::qwen4_should_shard_shared_expert(4u, 1u, 4u),
          "pure TP=4 shards shared expert");
    check(shelf::qwen4::qwen4_should_shard_shared_expert(1u, 2u, 2u),
          "EP=2 axes_overlap shards shared expert");
    check(!shelf::qwen4::qwen4_should_shard_shared_expert(1u, 2u, 1u),
          "EP=2 non-overlap does not shard shared expert");
    check(!shelf::qwen4::qwen4_should_shard_shared_expert(1u, 4u, 2u),
          "EP=4 backbone_tp=2 does not shard shared expert");
    check(!shelf::qwen4::qwen4_should_shard_shared_expert(2u, 2u, 2u),
          "TP=2 EP=2 does not shard shared expert");
    check(!shelf::qwen4::qwen4_should_shard_shared_expert(1u, 1u, 1u),
          "single rank does not shard shared expert");

    for (std::uint32_t li = 0u; li < 4u; ++li) {
        check(shelf::qwen4::qwen4_layer_owns_shared_expert(li, true, 0u, true, 2u, 0u, 1u) &&
                  shelf::qwen4::qwen4_layer_owns_shared_expert(li, true, 1u, true, 2u, 1u, 1u),
              "sharded EP=2 owns shared expert on all layers and both ranks");
        check(shelf::qwen4::qwen4_layer_owns_shared_expert(li, false, 0u, true, 2u, li % 2u, 1u) &&
                  !shelf::qwen4::qwen4_layer_owns_shared_expert(li, false, 0u, true, 2u, (li + 1u) % 2u, 1u),
              "unsharded EP=2 alternates shared expert owner by layer");
        check(shelf::qwen4::qwen4_layer_owns_shared_expert(li, false, 0u, true, 4u, li % 4u, 1u) &&
                  !shelf::qwen4::qwen4_layer_owns_shared_expert(li, false, 0u, true, 4u, (li + 1u) % 4u, 1u),
              "unsharded EP=4 round-robins shared expert owner by layer");
    }

    auto cfg = make_flashnext_like_config();
    check(!shelf::qwen4::qwen4_shared_expert_shardable(128u, 2u),
          "128 shared_intermediate is not shardable across 2 ranks");
    cfg.ffn.shared_expert_intermediate_size = 256u;
    check(shelf::qwen4::qwen4_shared_expert_shardable(256u, 2u),
          "256 shared_intermediate is shardable across 2 ranks");
    for (std::uint32_t ep_rank = 0u; ep_rank < 2u; ++ep_rank) {
        shelf::qwen4::Qwen4TpPlanRequest req;
        req.tp_size = 1u;
        req.tp_rank = 0u;
        req.backbone_tp_size = 2u;
        req.backbone_tp_rank = ep_rank;
        req.lm_head_tp_size = 2u;
        req.lm_head_tp_rank = ep_rank;
        req.shard_lm_head = true;
        req.shard_shared_expert =
            shelf::qwen4::qwen4_should_shard_shared_expert(1u, 2u, 2u);
        auto plan = shelf::qwen4::build_qwen4_tp_plan(cfg, req);
        check(plan.ok(), "EP=2 axes_overlap plan builds");
        if (plan.ok()) {
            auto it = plan.value().tensors.find("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight");
            check(it != plan.value().tensors.end() && it->second.count == 2u &&
                      it->second.ranges.size() == 1u &&
                      it->second.ranges[0].extent == cfg.ffn.shared_expert_intermediate_size / 2u,
                  "EP=2 axes_overlap shards shared_expert gate_proj by 2");
        }

        auto w = make_rank_weights(cfg, 2u, 2u, ep_rank, 2u, ep_rank);
        const std::uint32_t h = static_cast<std::uint32_t>(cfg.hidden_size);
        const std::uint32_t sh = static_cast<std::uint32_t>(cfg.ffn.shared_expert_intermediate_size / 2u);
        for (std::size_t li = 0u; li < cfg.num_hidden_layers; ++li) {
            shelf::weights::TensorPartitionDesc sp{};
            sp.axis = 0;
            sp.index = ep_rank;
            sp.count = 2u;
            sp.global_shape = {static_cast<std::int64_t>(cfg.ffn.shared_expert_intermediate_size),
                               static_cast<std::int64_t>(h)};
            sp.ranges = {{static_cast<std::uint64_t>(ep_rank) * sh, sh}};
            w.ffn[li].shared_gate_proj = mat(sh, h);
            w.ffn[li].shared_gate_proj.partition = sp;
            w.ffn[li].shared_up_proj = mat(sh, h);
            w.ffn[li].shared_up_proj.partition = sp;
            w.ffn[li].shared_down_proj = mat(h, sh);
        }
        shelf::qwen4::Qwen4LowerOptions opts;
        opts.max_context_tokens = 64u;
        opts.tp_size = 2u;
        opts.tp_rank = ep_rank;
        opts.ep_size = 2u;
        opts.ep_rank = ep_rank;
        opts.ep_enabled = true;
        opts.expert_tp_size = 1u;
        opts.expert_tp_rank = 0u;
        opts.lm_head_tp_size = 2u;
        opts.lm_head_tp_rank = ep_rank;
        opts.lm_head_ep_scope = true;
        auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, w, opts);
        check(lowered.ok(), "EP=2 axes_overlap lowering succeeds");
        if (!lowered.ok()) continue;
        const auto& g = lowered.value().graph;
        std::uint32_t shared_included = 0u;
        for (const auto& node : g.nodes) {
            if (rt::primitive_kind_of(node.node) == rt::PrimitiveKind::MOE_COMBINE) {
                const auto& mc = std::get<rt::MoeCombineNode>(node.node);
                if (mc.include_shared) ++shared_included;
            }
        }
        check(shared_included == 4u, "EP=2 sharded shared_expert includes shared on all layers");
        rt::WeightTableView wview{lowered.value().weights.data(), lowered.value().weights.size()};
        rt::ProgramBuildOptions bopts{};
        bopts.max_output_rows = 4u;
        auto prog = rt::build_program(g, wview, rt::RowBucket::R16, rt::ExecutionClass::DECODE, bopts);
        check(prog.ok(), "EP=2 axes_overlap decode program compiles");
        if (!prog.ok()) continue;
        auto sched = rt::build_tp_execution_schedule(g, prog.value(), 2u, 2u, true);
        check(sched.ok(), "EP=2 axes_overlap tp schedule builds");
        if (!sched.ok()) continue;
        std::uint32_t ep_hyper_norm = 0u;
        for (const auto& seg : sched.value().segments) {
            if (seg.barrier_after != rt::TpBarrierKind::None && seg.ep_scope &&
                seg.fusion == rt::TpCombineFusion::HyperApplyRmsNorm) {
                ++ep_hyper_norm;
            }
        }
        check(ep_hyper_norm == 4u, "EP=2 fuses HyperApplyRmsNorm on all 4 EP MoE combines");
    }

    for (std::uint32_t rank = 0; rank < 2u; ++rank) {
        auto w = make_rank_weights(cfg, 2u, 2u, 0u, 2u, rank);
        const auto hidden = static_cast<std::uint32_t>(cfg.hidden_size);
        const auto inter = static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size / 2u);
        const auto experts = static_cast<std::uint32_t>(cfg.ffn.num_experts / 2u);
        for (auto& ffn : w.ffn) {
            ffn.gate_experts = ex_mat(inter, hidden, experts);
            ffn.up_experts = ex_mat(inter, hidden, experts);
            ffn.down_experts = ex_mat(hidden, inter, experts);
            ffn.gate_experts_host = host_empty(inter, hidden);
            ffn.up_experts_host = host_empty(inter, hidden);
            ffn.down_experts_host = host_empty(hidden, inter);
            if (rank != 0u) {
                ffn.shared_gate = {};
                ffn.shared_gate_proj = {};
                ffn.shared_up_proj = {};
                ffn.shared_down_proj = {};
            }
        }
        shelf::qwen4::Qwen4LowerOptions opts;
        opts.max_context_tokens = 64u;
        opts.tp_size = 2u;
        opts.tp_rank = rank;
        opts.expert_tp_size = 2u;
        opts.expert_tp_rank = rank;
        opts.ep_size = 2u;
        opts.ep_enabled = true;
        opts.lm_head_tp_size = 2u;
        opts.lm_head_tp_rank = rank;
        auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, w, opts);
        check(lowered.ok(), "independent TP and EP lower on both shared expert ranks");
        if (!lowered.ok()) continue;
        const auto& graph = lowered.value().graph;
        check(rt::validate_primitive_graph(graph).ok(), "independent TP and EP graph validates");
        unsigned shared_sums = 0;
        for (const auto& node : graph.nodes) {
            if (node.debug_name.ends_with("moe_shared_combine") && node.tp_combine && !node.ep_combine)
                ++shared_sums;
        }
        check(shared_sums == cfg.num_hidden_layers, "both ranks participate in every shared TP sum");
    }

    {
        auto w = make_rank_weights(cfg, 2u, 4u, 1u, 4u, 1u);
        for (std::size_t li = 0u; li < cfg.num_hidden_layers; ++li) {
            if (li % 4u != 1u) {
                w.ffn[li].shared_gate = {};
                w.ffn[li].shared_gate_proj = {};
                w.ffn[li].shared_up_proj = {};
                w.ffn[li].shared_down_proj = {};
            }
        }
        shelf::qwen4::Qwen4LowerOptions opts;
        opts.max_context_tokens = 64u;
        opts.tp_size = 2u;
        opts.tp_rank = 1u;
        opts.ep_size = 4u;
        opts.ep_rank = 1u;
        opts.ep_enabled = true;
        opts.expert_tp_size = 1u;
        opts.expert_tp_rank = 0u;
        opts.lm_head_tp_size = 4u;
        opts.lm_head_tp_rank = 1u;
        opts.lm_head_ep_scope = true;
        auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, w, opts);
        check(lowered.ok(), "EP=4 lowering succeeds with unloaded unowned shared expert weights");
        if (lowered.ok()) {
            const auto& g = lowered.value().graph;
            check(rt::validate_primitive_graph(g).ok(), "EP=4 unloaded shared graph validates");
            rt::WeightTableView wview{lowered.value().weights.data(), lowered.value().weights.size()};
            rt::ProgramBuildOptions bopts{};
            bopts.max_output_rows = 4u;
            auto prog = rt::build_program(g, wview, rt::RowBucket::R16, rt::ExecutionClass::DECODE, bopts);
            check(prog.ok(), "EP=4 unloaded shared decode program compiles");
        }
    }
}

void test_tp2_exl3_mod2_and_schedule() {
    namespace exl3 = shelf::quantization::exl3;
    check(exl3::exl3_mod4_needed(640u, 2u), "640 intermediate requires Mod-2 under TP2");
    check(!exl3::exl3_mod4_needed(512u, 2u), "512 intermediate is even under TP2");
    check(exl3::exl3_mod4_max_local_width(640u, 2u) == 384u, "640 Mod-2 max local width is 384");

    std::array<std::uint32_t, 2> packed_col{};
    std::array<std::uint32_t, 2> packed_row{};
    for (std::uint32_t r = 0u; r < 2u; ++r) {
        packed_col[r] = exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisColN, r, 640u, 2u);
        packed_row[r] = exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisRowK, r, 640u, 2u);
        check(exl3::exl3_mod4_ranks(packed_col[r]) == 2u, "Mod-2 packed header stores 2 ranks");
        check(exl3::exl3_mod4_ranks(packed_row[r]) == 2u, "Mod-2 row packed header stores 2 ranks");
        check(exl3::exl3_mod4_total_blocks(512u, packed_col[r]) == 1280u,
              "512 experts with 5 blocks each pack into 1280 blocks per rank under TP2");
        check(exl3::exl3_mod4_total_blocks(512u, packed_row[r]) == 1280u,
              "512 experts row-axis pack into 1280 blocks per rank under TP2");
    }
    bool coverage_ok = true;
    bool offset_ok = true;
    for (std::uint32_t e = 0u; e < 512u; ++e) {
        std::uint32_t mask = 0u;
        for (std::uint32_t r = 0u; r < 2u; ++r) {
            const std::uint32_t cnt = exl3::exl3_mod4_expert_blocks(e, packed_col[r]);
            const std::uint32_t off = exl3::exl3_mod4_global_block_offset(e, packed_col[r]);
            const bool owner = (e & 1u) == r;
            if (cnt != (owner ? 3u : 2u) || off != (owner ? 0u : 3u) ||
                exl3::exl3_mod4_expert_blocks(e, packed_row[r]) != cnt ||
                exl3::exl3_mod4_global_block_offset(e, packed_row[r]) != off ||
                exl3::exl3_mod4_block_offset(e, packed_row[r]) !=
                    (e / 2u) * 5u + (e & 1u) * (r == 0u ? 3u : 2u)) coverage_ok = false;
            for (std::uint32_t b = 0u; b < cnt; ++b) {
                const std::uint32_t bit = 1u << (off + b);
                if ((mask & bit) != 0u) coverage_ok = false;
                mask |= bit;
            }
            if (e + 1u < 512u) {
                const std::uint32_t cur_p = exl3::exl3_mod4_block_offset(e, packed_col[r]);
                const std::uint32_t nxt_p = exl3::exl3_mod4_block_offset(e + 1u, packed_col[r]);
                if (cur_p + cnt != nxt_p) offset_ok = false;
            }
        }
        if (mask != 0x1Fu) coverage_ok = false;
    }
    check(coverage_ok, "Mod-2 global blocks partition 0..4 disjointly for all 512 experts");
    check(offset_ok, "Mod-2 packed block offsets are strictly contiguous across experts");

    auto small = make_flashnext_like_config();
    small.num_attention_heads = 4u;
    small.num_key_value_heads = 2u;
    small.linear_num_key_heads = 4u;
    small.linear_num_value_heads = 4u;
    small.ffn.num_experts = 8u;
    small.ffn.moe_intermediate_size = 640u;
    small.ffn.shared_expert_intermediate_size = 640u;

    for (std::uint32_t rank = 0u; rank < 2u; ++rank) {
        auto w = make_rank_weights(small, 2u, 1u, 0u, 2u, rank);
        const std::uint32_t max_w = exl3::exl3_mod4_max_local_width(640u, 2u);
        const std::uint32_t h = static_cast<std::uint32_t>(small.hidden_size);
        for (std::size_t li = 0u; li < small.num_hidden_layers; ++li) {
            std::uint64_t sh_off = 0u;
            std::uint64_t sh_ext = 0u;
            shelf::qwen4::qwen4_shared_expert_slice(640u, 2u, rank, li, sh_off, sh_ext);
            const std::uint32_t sh_w = static_cast<std::uint32_t>(sh_ext);
            shelf::weights::TensorPartitionDesc sp{};
            sp.axis = 0;
            sp.index = rank;
            sp.count = 2u;
            sp.global_shape = {640, static_cast<std::int64_t>(h)};
            sp.ranges = {{sh_off, sh_ext}};
            w.ffn[li].shared_gate_proj = mat(sh_w, h);
            w.ffn[li].shared_gate_proj.partition = sp;
            w.ffn[li].shared_up_proj = mat(sh_w, h);
            w.ffn[li].shared_up_proj.partition = sp;
            w.ffn[li].shared_down_proj = mat(h, sh_w);
            w.ffn[li].gate_experts = ex_mat(max_w, h, 8u);
            w.ffn[li].gate_experts.exl3_mod4_packed =
                exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisColN, rank, 640u, 2u);
            w.ffn[li].up_experts = ex_mat(max_w, h, 8u);
            w.ffn[li].up_experts.exl3_mod4_packed =
                exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisColN, rank, 640u, 2u);
            w.ffn[li].down_experts = ex_mat(h, max_w, 8u);
            w.ffn[li].down_experts.exl3_mod4_packed =
                exl3::exl3_mod4_pack_for_width(exl3::kExl3Mod4AxisRowK, rank, 640u, 2u);
            w.ffn[li].gate_experts_host = host_empty(max_w, h);
            w.ffn[li].up_experts_host = host_empty(max_w, h);
            w.ffn[li].down_experts_host = host_empty(h, max_w);
        }
        shelf::qwen4::Qwen4LowerOptions opts;
        opts.max_context_tokens = 64u;
        opts.tp_size = 2u;
        opts.tp_rank = rank;
        opts.ep_size = 1u;
        opts.ep_rank = 0u;
        opts.ep_enabled = false;
        opts.expert_tp_size = 2u;
        opts.expert_tp_rank = rank;
        opts.lm_head_tp_size = 2u;
        opts.lm_head_tp_rank = rank;
        auto lowered = shelf::qwen4::lower_qwen4_to_primitives(small, w, opts);
        check(lowered.ok(), "TP2 EXL3 Mod-2 lowering succeeds");
        if (!lowered.ok()) continue;
        const auto& g = lowered.value().graph;
        check(rt::validate_primitive_graph(g).ok(), "TP2 EXL3 Mod-2 graph validates");
        rt::WeightTableView wview{lowered.value().weights.data(), lowered.value().weights.size()};
        rt::ProgramBuildOptions bopts{};
        bopts.max_output_rows = 4u;
        auto prog = rt::build_program(g, wview, rt::RowBucket::R16, rt::ExecutionClass::DECODE, bopts);
        check(prog.ok(), "TP2 EXL3 Mod-2 decode program compiles");
        if (!prog.ok()) continue;
        auto sched = rt::build_tp_execution_schedule(g, prog.value(), 2u, 1u, false);
        check(sched.ok(), "TP2 EXL3 Mod-2 TP schedule builds");
        const auto mx = [](uint32_t rows, uint32_t cols) {
            auto v = mat(rows, cols);
            v.encoding = shelf::weights::MatrixEncoding::Mxfp4;
            v.quant_spec = shelf::quantization::QuantSpecId::MXFP4_E8M0_G32_V1;
            v.compute_spec = shelf::quantization::ComputeSpecId::MXFP4_W4A8_F32_BF16;
            v.experts = 8u;
            return v;
        };
        for (auto& ffn : w.ffn) {
            ffn.gate_experts = mx(320u, h);
            ffn.up_experts = mx(320u, h);
            ffn.down_experts = mx(h, 320u);
            ffn.gate_experts_host = host_empty(320u, h);
            ffn.up_experts_host = host_empty(320u, h);
            ffn.down_experts_host = host_empty(h, 320u);
        }
        auto even = shelf::qwen4::lower_qwen4_to_primitives(small, w, opts);
        check(even.ok() && rt::validate_primitive_graph(even.value().graph).ok(),
              "TP2 MXFP4 retains even 320-wide expert split");
    }
}

}

int main() {
    test_tp_plan_lm_head_4way_and_backbone_tp2();
    test_shared_expert_owner_and_schedule();
    test_shared_expert_shardable_and_slice_boundaries();
    test_shared_expert_slice_tp2_rotation_and_remainder();
    test_shared_expert_sharding_and_ep2_fusion();
    test_graph_key_distinguishes_flags_and_generations();
    test_tp4_moe_workspace_alias();
    test_tp4_kv_replication_mod4_and_schedule();
    test_tp2_exl3_mod2_and_schedule();
    std::printf("%s (%d passed, %d failed)\n", g_failed == 0 ? "PASS" : "FAIL",
                g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
