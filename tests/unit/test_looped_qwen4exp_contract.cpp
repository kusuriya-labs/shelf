#include <shelf/io/safetensors_reader.h>
#include <shelf/models/qwen4/exp/looped_adapter.h>
#include <shelf/models/qwen4/exp/lower_to_primitives.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/loop_gate.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace rt = shelf::runtime;

namespace {

int g_failures = 0;

void check(bool ok, const char* name) {
    if (!ok) {
        std::printf("FAIL: %s\n", name);
        ++g_failures;
    }
}

void test_metadata_and_slot_clamping() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "shelf_test_looped_qwen4exp_adapter";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    const fs::path st = tmp / "ckpt_final.safetensors";
    const fs::path js = tmp / "ckpt_final.json";
    {
        std::ofstream f(st, std::ios::binary);
        f << "dummy";
    }
    {
        std::ofstream f(js);
        f << R"({
            "version": 3,
            "T_max": 9,
            "num_tensors": 863,
            "loop_config": {
                "core_start": 16,
                "core_end": 32,
                "num_passes": 2,
                "max_passes": 8,
                "hc_count": 4,
                "hidden_size": 2560,
                "entry_rank": 128,
                "mixer_rank": 128,
                "lora_rank": 16,
                "lora_alpha": 32.0,
                "coda_lora_rank": 16,
                "coda_lora_layers": 8,
                "lora_moe_router": true,
                "router_lora_rank": 16,
                "coda_router_lora_rank": 16,
                "per_pass_conditioning": true,
                "mode": "gated_workspace",
                "s_hat_mode": "mul_ref_rms",
                "mixer_source": "core_exit",
                "loop_cd_omega": 0.0,
                "loop_cd_ref": "prev",
                "loop_cd_rms_mode": "global"
            }
        })";
    }

    auto resolved = shelf::qwen4::exp::resolve_looped_adapter_files(tmp.string());
    check(resolved.ok(), "resolve ckpt_final directory");
    check(resolved.value().first == st.string(), "resolved safetensors path");
    check(resolved.value().second == js.string(), "resolved json path");

    auto meta_res = shelf::qwen4::exp::read_looped_adapter_metadata(js.string());
    check(meta_res.ok(), "read alesha_v3 metadata");
    if (meta_res.ok()) {
        const auto& m = meta_res.value();
        check(m.version == 3u, "version 3");
        check(m.core_start == 16u && m.core_end == 32u, "core range 16..32");
        check(m.hc_count == 4u && m.hidden_size == 2560u, "hc=4 hidden=2560");
        check(m.t_max == 9u && m.max_passes == 8u, "t_max=9 max_passes=8");
        check(m.router_lora_rank == 16u && m.coda_router_lora_rank == 16u, "router lora ranks");
        check(m.loop_cd_omega == 0.0f && m.loop_cd_ref == "prev", "loop_cd defaults");
        check(m.num_tensors == 863u, "num_tensors 863");
    }

    // 7-slot tensor clamping under T_max = 9 (trained_cap = 7, max_slot = 6).
    for (std::uint32_t e = 0u; e < 7u; ++e) {
        auto pair = rt::resolve_loop_pass_slots(e, 8u, 7u, 7u, 9u);
        check(pair.pass_idx == e && pair.rem_idx == (6u - e), "T=8 exact 7-slot indexing");
    }
    auto p10 = rt::resolve_loop_pass_slots(8u, 10u, 7u, 7u, 9u);
    check(p10.pass_idx == 6u && p10.rem_idx == 0u, "T=10 clamps pass_idx to slot 6");

    // Reject wrong version, unsupported s_hat_mode, and invalid JSON.
    {
        std::ofstream f(js);
        f << R"({"version":2,"T_max":9,"loop_config":{"core_start":16,"core_end":32,"mixer_rank":128,"lora_rank":16,"lora_alpha":32.0,"per_pass_conditioning":true}})";
    }
    check(!shelf::qwen4::exp::read_looped_adapter_metadata(js.string()).ok(), "reject version 2");

    {
        std::ofstream f(js);
        f << R"({"version":3,"T_max":9,"loop_config":{"core_start":16,"core_end":32,"mixer_rank":128,"lora_rank":16,"lora_alpha":32.0,"per_pass_conditioning":true,"s_hat_mode":"match_anchor_rms"}})";
    }
    check(!shelf::qwen4::exp::read_looped_adapter_metadata(js.string()).ok(),
          "reject wrong s_hat_mode");

    {
        std::ofstream f(js);
        f << R"({"version":"bad")";
    }
    check(!shelf::qwen4::exp::read_looped_adapter_metadata(js.string()).ok(), "reject malformed json");
    fs::remove_all(tmp, ec);
}

shelf::weights::MatrixWeight make_matrix(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    return w;
}

shelf::weights::MatrixWeight make_experts(std::uint32_t rows, std::uint32_t cols, std::uint32_t k_exp) {
    shelf::weights::MatrixWeight w = make_matrix(rows, cols);
    w.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.experts = k_exp;
    w.exl3_ka = 1u;
    return w;
}

shelf::weights::MatrixWeight make_empty_host(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w = make_matrix(rows, cols);
    w.experts = 0u;
    return w;
}

shelf::qwen4::exp::LoopedLoraPair make_lora_pair(
    std::uint32_t in_dim,
    std::uint32_t out_dim,
    std::uint32_t rank,
    std::uint32_t num_slots) {
    shelf::qwen4::exp::LoopedLoraPair p;
    p.lora_a = make_matrix(rank, in_dim);
    p.lora_b = make_matrix(out_dim, rank);
    p.coda_scale = 2.0f;
    p.pass_gates.assign(num_slots, shelf::gpu::Tensor{});
    return p;
}

void test_looped_lowering_contracts() {
    constexpr std::uint32_t kHidden = 64u;
    constexpr std::uint32_t kHc = 4u;
    constexpr std::uint32_t kLowrank = 16u;
    constexpr std::uint32_t kWidth = kHc * kHidden;
    constexpr std::uint32_t kVocab = 128u;
    constexpr std::uint32_t kExperts = 4u;
    constexpr std::uint32_t kTopK = 2u;
    constexpr std::uint32_t kInter = 32u;
    constexpr std::uint32_t kShared = 32u;
    constexpr std::uint32_t kQHeads = 2u;
    constexpr std::uint32_t kKvHeads = 1u;
    constexpr std::uint32_t kHeadDim = 16u;
    constexpr std::uint32_t kQFeat = kQHeads * kHeadDim;
    constexpr std::uint32_t kKvFeat = kKvHeads * kHeadDim;
    constexpr std::uint32_t kGdnKeyHeads = 2u;
    constexpr std::uint32_t kGdnValHeads = 4u;
    constexpr std::uint32_t kGdnHeadDim = 8u;
    constexpr std::uint32_t kGdnConv = 2u * (kGdnKeyHeads * kGdnHeadDim) + (kGdnValHeads * kGdnHeadDim);
    constexpr std::uint32_t kGdnVal = kGdnValHeads * kGdnHeadDim;
    constexpr std::uint32_t kIdxHeads = 2u;
    constexpr std::uint32_t kIdxDim = 128u;
    constexpr std::uint32_t kRank = 8u;
    constexpr std::uint32_t kEntryRank = 16u;

    shelf::qwen4::exp::Qwen4ExpTextConfig config;
    config.vocab_size = kVocab;
    config.hidden_size = kHidden;
    config.num_hidden_layers = 8u;
    config.full_attention_interval = 4u;
    config.linear_num_key_heads = kGdnKeyHeads;
    config.linear_num_value_heads = kGdnValHeads;
    config.linear_key_head_dim = kGdnHeadDim;
    config.linear_value_head_dim = kGdnHeadDim;
    config.linear_conv_kernel_dim = 4u;
    config.num_attention_heads = kQHeads;
    config.num_key_value_heads = kKvHeads;
    config.attention_head_dim = kHeadDim;
    config.rms_norm_eps = 1e-6f;
    config.rope_theta = 10000000.0f;
    config.partial_rotary_factor = 0.25f;
    // 8 layers: GDN at 0,1,2, 4,5,6; QSA full attention at 3, 7.
    // Core [2, 6): GDN at 2,4,5 (3 GDN) + QSA at 3 (1 QSA).
    config.layer_types = {0, 0, 0, 1, 0, 0, 0, 1};
    config.hc_count = kHc;
    config.hc_lowrank = kLowrank;
    config.ffn.num_experts = kExperts;
    config.ffn.num_experts_per_tok = kTopK;
    config.ffn.moe_intermediate_size = kInter;
    config.ffn.shared_expert_intermediate_size = kShared;
    config.ple.layer_ids = {2u};  // 1-based -> 0-based layer 1 (in prelude, not core [2, 6)).
    config.ple.embed_dim = kHidden;
    config.ple.ngram_size = 3u;
    config.ple.heads_per_ngram = 8u;
    config.ple.conv_kernel_size = 4u;
    config.indexer.n_heads = kIdxHeads;
    config.indexer.kv_heads = 1u;
    config.indexer.head_dim = kIdxDim;
    config.indexer.budget = 16u;
    config.indexer.compress_ratio = 4u;

    shelf::qwen4::exp::Qwen4ExpRankWeights weights;
    weights.embed_tokens = make_matrix(kVocab, kHidden);
    weights.lm_head = make_matrix(kVocab, kHidden);
    weights.mixer.input_mix_down = make_matrix(kLowrank, kWidth);
    weights.mixer.input_mix_up = make_matrix(kWidth, kLowrank);
    weights.mixer.block_inject = make_matrix(kHc, kWidth);
    weights.layers.resize(config.num_hidden_layers);
    weights.ffn.resize(config.num_hidden_layers);

    for (std::uint32_t li = 0; li < config.num_hidden_layers; ++li) {
        auto& layer = weights.layers[li];
        auto& ffn = weights.ffn[li];
        layer.attn_hyper_connection.input_mix_down = make_matrix(kLowrank, kWidth);
        layer.attn_hyper_connection.input_mix_up = make_matrix(kWidth, kLowrank);
        layer.attn_hyper_connection.block_inject = make_matrix(kHc, kWidth);
        layer.mlp_hyper_connection = layer.attn_hyper_connection;
        layer.attention.is_gdn = config.layer_types[li] == 0;
        if (layer.attention.is_gdn) {
            layer.attention.in_proj_qkv = make_matrix(kGdnConv, kHidden);
            layer.attention.in_proj_z = make_matrix(kGdnVal, kHidden);
            layer.attention.in_proj_b = make_matrix(kGdnValHeads, kHidden);
            layer.attention.in_proj_a = make_matrix(kGdnValHeads, kHidden);
            layer.attention.out_proj = make_matrix(kHidden, kGdnVal);
        } else {
            layer.attention.q_proj = make_matrix(2u * kQFeat, kHidden);
            layer.attention.k_proj = make_matrix(kKvFeat, kHidden);
            layer.attention.v_proj = make_matrix(kKvFeat, kHidden);
            layer.attention.o_proj = make_matrix(kHidden, kQFeat);
            layer.attention.index_qk_proj = make_matrix((kIdxHeads + 1u) * kIdxDim, kHidden);
        }
        ffn.router = make_matrix(kExperts, kHidden);
        ffn.shared_gate = make_matrix(1u, kHidden);
        ffn.shared_gate_proj = make_matrix(kShared, kHidden);
        ffn.shared_up_proj = make_matrix(kShared, kHidden);
        ffn.shared_down_proj = make_matrix(kHidden, kShared);
        ffn.gate_experts = make_experts(kInter, kHidden, kExperts);
        ffn.up_experts = make_experts(kInter, kHidden, kExperts);
        ffn.down_experts = make_experts(kHidden, kInter, kExperts);
        ffn.experts = {kExperts, kExperts, 0u};
        ffn.gate_experts_host = make_empty_host(kInter, kHidden);
        ffn.up_experts_host = make_empty_host(kInter, kHidden);
        ffn.down_experts_host = make_empty_host(kHidden, kInter);
        if (config.layer_has_ple(li)) {
            layer.ple.present = true;
            layer.ple.key_proj = make_matrix(kWidth, kHidden);
            layer.ple.value_proj = make_matrix(kHidden, kHidden);
        }
    }

    shelf::qwen4::exp::Qwen4ExpLoopedAdapterWeights adapter;
    adapter.meta.version = 3u;
    adapter.meta.core_start = 2u;
    adapter.meta.core_end = 6u;
    adapter.meta.t_max = 5u;
    adapter.meta.max_passes = 4u;
    adapter.meta.hc_count = kHc;
    adapter.meta.hidden_size = kHidden;
    adapter.meta.entry_rank = kEntryRank;
    adapter.meta.mixer_rank = kEntryRank;
    adapter.meta.lora_rank = kRank;
    adapter.meta.lora_alpha = 16.0f;
    adapter.meta.coda_lora_rank = kRank;
    adapter.meta.coda_lora_layers = 1u;  // Layer 6 gets coda LoRA; layer 7 stays frozen.
    adapter.meta.router_lora_rank = kRank;
    adapter.meta.coda_router_lora_rank = kRank;
    adapter.loop_depth = 3u;
    adapter.entry_a = {{}, kEntryRank, 2u * kWidth};
    adapter.entry_b = {{}, kWidth, kEntryRank};
    adapter.entry_gates.resize(2u);

    auto make_layer_lora = [&](std::uint32_t li, std::uint32_t slots) {
        shelf::qwen4::exp::Qwen4ExpLoopedLayerLoraWeights l;
        l.is_gdn = config.layer_types[li] == 0;
        if (l.is_gdn) {
            l.gdn_qkv = make_lora_pair(kHidden, kGdnConv, kRank, slots);
            l.gdn_z = make_lora_pair(kHidden, kGdnVal, kRank, slots);
            l.gdn_b = make_lora_pair(kHidden, kGdnValHeads, kRank, slots);
            l.gdn_a = make_lora_pair(kHidden, kGdnValHeads, kRank, slots);
            l.gdn_out = make_lora_pair(kGdnVal, kHidden, kRank, slots);
        } else {
            l.attn_q = make_lora_pair(kHidden, 2u * kQFeat, kRank, slots);
            l.attn_k = make_lora_pair(kHidden, kKvFeat, kRank, slots);
            l.attn_v = make_lora_pair(kHidden, kKvFeat, kRank, slots);
            l.attn_o = make_lora_pair(kQFeat, kHidden, kRank, slots);
        }
        l.shared_gate = make_lora_pair(kHidden, kShared, kRank, slots);
        l.shared_up = make_lora_pair(kHidden, kShared, kRank, slots);
        l.shared_down = make_lora_pair(kShared, kHidden, kRank, slots);
        l.moe_router.lora_a = {{}, kRank, kHidden};
        l.moe_router.lora_b = {{}, kExperts, kRank};
        l.moe_router.pass_gates.resize(slots);
        return l;
    };

    for (std::uint32_t li = adapter.meta.core_start; li < adapter.meta.core_end; ++li) {
        shelf::qwen4::exp::Qwen4ExpLoopedCoreStepWeights step;
        step.mix_a = {{}, kEntryRank, kWidth};
        step.mix_b = {{}, kWidth, kEntryRank};
        step.mix_gates.resize(2u);
        step.lora = make_layer_lora(li, 2u);
        adapter.core_steps.push_back(std::move(step));
    }
    adapter.coda_layers.push_back(make_layer_lora(6u, 0u));

    // 1) T=1 must stay bit-exact with no adapter.
    shelf::qwen4::exp::Qwen4ExpLowerOptions base_opts;
    base_opts.max_context_tokens = 64u;
    auto base_res = shelf::qwen4::exp::lower_qwen4exp_to_primitives(config, weights, base_opts);
    if (!base_res.ok()) std::printf("base_res error: %s\n", base_res.status().message().c_str());
    check(base_res.ok(), "base lowering succeeds");

    shelf::qwen4::exp::Qwen4ExpLowerOptions t1_opts = base_opts;
    t1_opts.looped_adapter = &adapter;
    t1_opts.loop_depth = 1u;
    auto t1_res = shelf::qwen4::exp::lower_qwen4exp_to_primitives(config, weights, t1_opts);
    if (!t1_res.ok()) std::printf("t1_res error: %s\n", t1_res.status().message().c_str());
    check(t1_res.ok(), "T=1 lowering succeeds");
    if (base_res.ok() && t1_res.ok()) {
        check(base_res.value().graph.nodes.size() == t1_res.value().graph.nodes.size(),
              "T=1 exact zero overhead node count");
    }

    // 2) T=2 with loop_cd_alpha = 0.0 (ckpt_final.safetensors default).
    shelf::qwen4::exp::Qwen4ExpLowerOptions t2_opts = base_opts;
    t2_opts.looped_adapter = &adapter;
    t2_opts.loop_depth = 2u;
    t2_opts.loop_gate = rt::LoopGateMode::Think;
    t2_opts.loop_cd_alpha = 0.0f;
    adapter.loop_depth = 2u;
    auto t2_res = shelf::qwen4::exp::lower_qwen4exp_to_primitives(config, weights, t2_opts);
    if (!t2_res.ok()) std::printf("t2_res error: %s\n", t2_res.status().message().c_str());
    check(t2_res.ok(), "T=2 lowering succeeds");
    if (t2_res.ok()) {
        const auto& g = t2_res.value().graph;
        check(rt::validate_primitive_graph(g).ok(), "T=2 graph validates");
        std::uint32_t ws_cnt = 0u, mix_cnt = 0u, cd_cnt = 0u, gdn_cnt = 0u, pa_cnt = 0u;
        std::uint32_t lora_cnt = 0u, router_lora_f32_cnt = 0u;
        rt::ValueId previous_exit{};
        for (std::size_t ni = 0u; ni < g.nodes.size(); ++ni) {
            const auto& nw = g.nodes[ni];
            const auto kind = rt::primitive_kind_of(nw.node);
            if (kind == rt::PrimitiveKind::LOOPED_WORKSPACE_ENTRY) {
                ++ws_cnt;
                previous_exit = nw.inputs[0];
                const auto& wn = std::get<rt::LoopedWorkspaceEntryNode>(nw.node);
                check(wn.hc_count == kHc && wn.s_hat_mode == 1u,
                      "WorkspaceEntry uses 4-stream mul_ref_rms");
            } else if (kind == rt::PrimitiveKind::LOOPED_CROSS_PASS_MIXER) {
                ++mix_cnt;
                const auto& mn = std::get<rt::LoopedCrossPassMixerNode>(nw.node);
                check(nw.inputs[1].id == previous_exit.id, "all mixers read the previous core exit");
                check(mn.hc_count == kHc, "CrossPassMixer uses hc=4");
            } else if (kind == rt::PrimitiveKind::LOOPED_CD_HIDDEN) {
                ++cd_cnt;
            } else if (kind == rt::PrimitiveKind::GDN_RECURRENCE) {
                ++gdn_cnt;
            } else if (kind == rt::PrimitiveKind::PAGED_ATTENTION) {
                ++pa_cnt;
            } else if (kind == rt::PrimitiveKind::LOOPED_LORA_ADD) {
                ++lora_cnt;
                if (ni > 0u &&
                    rt::primitive_kind_of(g.nodes[ni - 1u].node) == rt::PrimitiveKind::LINEAR &&
                    g.nodes[ni - 1u].debug_name.find("moe_router_logits") != std::string::npos) {
                    const auto& ln = std::get<rt::LinearNode>(g.nodes[ni - 1u].node);
                    check(ln.out_dtype == rt::ValueDType::F32,
                          "MoE router with LoRA keeps F32 output");
                    const auto& adapter_node = std::get<rt::LoopedLoraAddNode>(nw.node);
                    const auto& slots = t2_res.value().weights;
                    check(slots[adapter_node.lora_a_weight_index].payload_dtype == rt::ValueDType::F32 &&
                          slots[adapter_node.lora_b_weight_index].payload_dtype == rt::ValueDType::F32 &&
                          !adapter_node.bf16_intermediates, "router preserves checkpoint precision");
                    ++router_lora_f32_cnt;
                }
            }
        }
        check(ws_cnt == 1u, "T=2 has 1 WorkspaceEntry");
        check(mix_cnt == 4u, "T=2 has 4 CrossPassMixers (core_end-core_start)");
        check(cd_cnt == 0u, "T=2 alpha=0 omits LoopCD-Hidden");
        check(gdn_cnt == 6u + 3u, "T=2 allocates extra logical GDN states");
        check(pa_cnt == 2u + 1u, "T=2 allocates extra logical attention states");
        // Core [2..5] on pass 1 has 4 router LoRAs + coda L6 has 1 router LoRA = 5.
        check(router_lora_f32_cnt == 5u, "router LoRA on Core pass 1 + Coda L6 (not frozen L7)");
        // Total LoRAs for T=2: Core (3 GDN * 9 + 1 Attn * 8 = 35) + Coda L6 (1 GDN * 9) = 44.
        check(lora_cnt == 44u, "total LOOPED_LORA_ADD count across Core pass 1 + Coda L6");
    }

    // 3) T=3 with loop_cd_alpha = 0.15 emits LoopCD-Hidden and scales logical states.
    shelf::qwen4::exp::Qwen4ExpLowerOptions t3_opts = t2_opts;
    t3_opts.loop_depth = 3u;
    t3_opts.loop_cd_alpha = 0.15f;
    check(!shelf::qwen4::exp::lower_qwen4exp_to_primitives(config, weights, t3_opts).ok(),
          "reject gates folded for another depth");
    adapter.loop_depth = 3u;
    auto t3_res = shelf::qwen4::exp::lower_qwen4exp_to_primitives(config, weights, t3_opts);
    check(t3_res.ok(), "T=3 lowering succeeds");
    if (t3_res.ok()) {
        const auto& g = t3_res.value().graph;
        check(rt::validate_primitive_graph(g).ok(), "T=3 graph validates");
        std::uint32_t ws_cnt = 0u, mix_cnt = 0u, cd_cnt = 0u, gdn_cnt = 0u, pa_cnt = 0u;
        for (const auto& nw : g.nodes) {
            const auto kind = rt::primitive_kind_of(nw.node);
            if (kind == rt::PrimitiveKind::LOOPED_WORKSPACE_ENTRY) ++ws_cnt;
            else if (kind == rt::PrimitiveKind::LOOPED_CROSS_PASS_MIXER) ++mix_cnt;
            else if (kind == rt::PrimitiveKind::LOOPED_CD_HIDDEN) ++cd_cnt;
            else if (kind == rt::PrimitiveKind::GDN_RECURRENCE) ++gdn_cnt;
            else if (kind == rt::PrimitiveKind::PAGED_ATTENTION) ++pa_cnt;
        }
        check(ws_cnt == 2u && mix_cnt == 8u && cd_cnt == 1u, "T=3 loop primitive counts");
        check(gdn_cnt == 6u + 6u && pa_cnt == 2u + 2u, "T=3 logical KV/GDN state counts");
    }

    // 4) Reject PLE inside Core.
    adapter.loop_depth = 2u;
    weights.layers[2].ple.present = true;
    auto bad_ple = shelf::qwen4::exp::lower_qwen4exp_to_primitives(config, weights, t2_opts);
    check(!bad_ple.ok(), "reject PLE layer inside Core");
}

}  // namespace

int main() {
    test_metadata_and_slot_clamping();
    test_looped_lowering_contracts();
    if (g_failures == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("%d FAILURES\n", g_failures);
    return 1;
}
