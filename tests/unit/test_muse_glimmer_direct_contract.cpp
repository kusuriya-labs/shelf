#include <shelf/models/muse_glimmer/kernels/mcu_abi.h>
#include <shelf/models/muse_glimmer/kernels/split_mcu_abi.h>
#include <shelf/models/muse_glimmer/model/split_mcu_verify.h>
#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>
#include <shelf/models/muse_glimmer/model/direct_forward.h>
#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/model/mcu_decode.h>
#include <shelf/runtime/executor.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>

namespace {

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL:%d: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

}

int main() {
    shelf::muse_glimmer::Config c;
    c.num_hidden_layers = 4;
    c.hidden_size = 6656;
    c.intermediate_size = 19968;
    c.num_attention_heads = 32;
    c.num_key_value_heads = 2;
    c.head_dim = 128;
    c.vocab_size = 202048;
    c.max_position_embeddings = 1048576;
    c.sliding_window = 2048;
    c.rms_norm_eps = 1e-5;
    c.post_norm_eps = 1e-8;
    c.qk_scale_factor = 3.87;
    c.output_multiplier = 0.19611613513818404;
    c.final_logit_softcapping = 20.0;
    c.rope_theta = 500000.0;
    c.tie_word_embeddings = false;
    c.is_sliding_layer = {1, 1, 1, 0};
    c.layer_rope_theta = {500000.0, 500000.0, 500000.0, 0.0};

    shelf::muse_glimmer::ModelWeights w;
    w.layers.resize(4);
    auto shape = [](auto& m, std::uint32_t rows, std::uint32_t cols) {
        m.rows = rows;
        m.cols = cols;
        m.k_padded = cols;
    };
    shape(w.embed_tokens, 202048, 6656);
    shape(w.lm_head, 202048, 6656);
    for (auto& l : w.layers) {
        shape(l.q_proj, 4096, 6656);
        shape(l.k_proj, 256, 6656);
        shape(l.v_proj, 256, 6656);
        shape(l.attn_gate_proj, 4096, 6656);
        shape(l.o_proj, 6656, 4096);
        shape(l.mlp_gate_proj, 19968, 6656);
        shape(l.mlp_up_proj, 19968, 6656);
        shape(l.mlp_down_proj, 6656, 19968);
        for (auto* m : {&l.q_proj, &l.k_proj, &l.v_proj, &l.attn_gate_proj, &l.o_proj,
                        &l.mlp_gate_proj, &l.mlp_up_proj, &l.mlp_down_proj}) {
            m->encoding = shelf::weights::MatrixEncoding::Exl3;
            m->quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
            m->exl3_ka = 4;
        }
    }

    const std::uint32_t taps[2] = {1u, 2u};
    auto direct = shelf::muse_glimmer::build_direct_forward(
        c, w, std::span<const std::uint32_t>(taps, 2), 16u, 16u);
    CHECK(direct.ok());
    CHECK(direct.value().hooks.active());
    CHECK(direct.value().hooks.plan_spec.external_output_count == 6u);
    CHECK(direct.value().hooks.plan_spec.logits_width == 202048u);
    CHECK(direct.value().hooks.plan_spec.needs_exl3_workspace);
    CHECK(direct.value().rope_profiles.size() == 1u);
    CHECK(direct.value().parameters.size() == 17u);

    const std::uint32_t dup_taps[2] = {1u, 1u};
    CHECK(!shelf::muse_glimmer::build_direct_forward(
        c, w, std::span<const std::uint32_t>(dup_taps, 2), 16u, 16u).ok());
    const std::uint32_t oob_taps[1] = {4u};
    CHECK(!shelf::muse_glimmer::build_direct_forward(
        c, w, std::span<const std::uint32_t>(oob_taps, 1), 16u, 16u).ok());

    shelf::runtime::ExecutorConfig ecfg;
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 1u;
    ecfg.max_scheduled_output_rows = 16u;
    ecfg.target_hidden_tap_count = 2u;
    ecfg.target_hidden_taps[0] = 1u;
    ecfg.target_hidden_taps[1] = 2u;
    shelf::weights::Exl3LinearShape exl3;
    auto def = shelf::muse_glimmer::build_model_definition(c, w, ecfg, exl3);
    CHECK(def.ok());
    CHECK(def.value().input.lowered.graph.nodes.empty());
    CHECK(def.value().config.direct_forward.active());
    CHECK(def.value().config.custom_decode.resident_eligible != nullptr);
    CHECK(def.value().config.rope_profiles.size() == 1u);

    auto plan = shelf::runtime::plan_executor(def.release(), 2u);
    CHECK(plan.ok());
    CHECK(plan.value().direct_only);
    CHECK(plan.value().program_set.programs[0].dispatches.empty());
    CHECK(plan.value().external_output_count == 6u);
    CHECK(plan.value().logits_width == 202048u);
    CHECK(plan.value().rope_table_count == 1u);
    CHECK(plan.value().direct_needs_exl3_workspace);

    static_assert(shelf::muse_glimmer::kMuseMcuMaxGrid == 128u);
    static_assert(shelf::muse_glimmer::kMuseMcuMaxSplits == 64u);
    static_assert(shelf::muse_glimmer::kMuseMcuRingCap == 2048u);
    static_assert(shelf::muse_glimmer::kMuseMcuMaxCtrlPages == 65536u);
    static_assert(alignof(shelf::muse_glimmer::MuseMcuWorkspace) >= 256u);
    static_assert(alignof(shelf::muse_glimmer::MuseGlimmerSparseFallbackState) >= 64u);
    static_assert(alignof(shelf::muse_glimmer::MuseGlimmerMcuDecodeArgs) >= 64u);
    static_assert(alignof(shelf::muse_glimmer::MuseGlimmerMcuLmHeadArgs) >= 64u);

    {
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_FULL_FINAL_CHUNK");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_TOPK_MAX");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_CHUNK_TOPK");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_TILE_TOPK");
        unsetenv("SHELF_MUSE_GLIMMER_MCU");
        const auto def_sp = shelf::muse_glimmer::read_sparse_config_from_env();
        CHECK(!def_sp.decode_enabled);
        CHECK(!def_sp.prefill_enabled);
        CHECK(def_sp.use_centroid);
        CHECK(def_sp.prefill_full_final_chunk);
        CHECK(!def_sp.prefill_chunk_topk_explicit);
        CHECK(!def_sp.prefill_tile_topk_explicit);
        CHECK(!def_sp.decode_topk_max_explicit);
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_env_enabled());

        setenv("SHELF_MUSE_GLIMMER_SPARSE", "1", 1);
        setenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL", "1", 1);
        setenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_FULL_FINAL_CHUNK", "0", 1);
        setenv("SHELF_MUSE_GLIMMER_SPARSE_TOPK_MAX", "512", 1);
        setenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_CHUNK_TOPK", "384", 1);
        setenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_TILE_TOPK", "192", 1);
        setenv("SHELF_MUSE_GLIMMER_MCU", "1", 1);
        const auto on_sp = shelf::muse_glimmer::read_sparse_config_from_env();
        CHECK(on_sp.decode_enabled);
        CHECK(on_sp.prefill_enabled);
        CHECK(!on_sp.prefill_full_final_chunk);
        CHECK(on_sp.decode_topk_max_explicit);
        CHECK(on_sp.decode_topk_max_pages == 512u);
        CHECK(on_sp.prefill_chunk_topk_explicit);
        CHECK(on_sp.prefill_chunk_topk_pages == 384u);
        CHECK(on_sp.prefill_tile_topk_explicit);
        CHECK(on_sp.prefill_tile_topk_pages == 192u);
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_env_enabled());

        unsetenv("SHELF_MUSE_GLIMMER_SPARSE");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_FULL_FINAL_CHUNK");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_TOPK_MAX");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_CHUNK_TOPK");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_TILE_TOPK");
        unsetenv("SHELF_MUSE_GLIMMER_MCU");
        unsetenv("SHELF_MUSE_GLIMMER_SPLIT_MCU");
        CHECK(!shelf::muse_glimmer::muse_glimmer_split_mcu_env_enabled());
        setenv("SHELF_MUSE_GLIMMER_SPLIT_MCU", "1", 1);
        CHECK(shelf::muse_glimmer::muse_glimmer_split_mcu_env_enabled());
        unsetenv("SHELF_MUSE_GLIMMER_SPLIT_MCU");
    }

    {
        shelf::muse_glimmer::MuseGlimmerSparseState sp_state;
        CHECK(!sp_state.initialized());
        CHECK(sp_state.shutdown().ok());
        CHECK(sp_state.shutdown().ok());

        shelf::muse_glimmer::MuseGlimmerMcuSession mcu_session;
        CHECK(mcu_session.shutdown().ok());
        CHECK(mcu_session.shutdown().ok());

        shelf::muse_glimmer::MuseGlimmerSplitMcuSession split_session;
        CHECK(split_session.shutdown().ok());
        CHECK(split_session.shutdown().ok());

        shelf::muse_glimmer::MuseSplitControlState ctrl{};
        CHECK(ctrl.sparse_mode == 1u);
        CHECK(ctrl.ffn_skip_mode == shelf::muse_glimmer::kSplitFfnSkipOff);
        CHECK(ctrl.ffn_skip_active == 1u);
    }

    std::printf("test_muse_glimmer_direct_contract: PASS\n");
    return 0;
}
