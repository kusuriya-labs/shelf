#include <shelf/components/spec/speculative_budget.h>
#include <shelf/models/muse_glimmer/kernels/mcu_abi.h>
#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>
#include <shelf/models/muse_glimmer/kernels/sparse_fp8_cuboid.h>
#include <shelf/models/muse_glimmer/model/direct_forward.h>
#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/model/mcu_decode.h>
#include <shelf/models/muse_glimmer/model/verify_mk_dispatch.h>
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
    CHECK(def.value().config.direct_forward.active());
    CHECK(def.value().config.kv.num_attention_layers == 1u);
    CHECK(def.value().input.uses_swa_ring_state);
    CHECK(def.value().input.swa_layers == 3u);
    CHECK(def.value().input.swa_window == 2048u);
    CHECK(def.value().config.custom_decode.resident_eligible != nullptr);
    CHECK(def.value().config.custom_decode.release_resident != nullptr);
    CHECK(def.value().config.custom_decode.dispatch_tag == 6u);
    CHECK(def.value().config.custom_decode.whole_program_dispatch != nullptr);
    CHECK(def.value().config.custom_decode.whole_program_eligible != nullptr);
    CHECK(def.value().config.custom_decode.program_fingerprint != nullptr);
    CHECK(def.value().config.custom_decode.graph_compatible != nullptr);
    CHECK(def.value().config.custom_decode.verify_batch_row_budget != nullptr);
    CHECK(!def.value().config.custom_decode.require_zero_target_taps);
    CHECK(def.value().config.default_verify_graph_cache);

    {
        const auto budget_fn = def.value().config.custom_decode.verify_batch_row_budget;
        CHECK(budget_fn(static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::ROTG4)) == 24u);
        CHECK(budget_fn(static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::FP8_E4M3)) == 24u);
        CHECK(budget_fn(static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::BF16)) == 24u);
        CHECK(budget_fn(0xFFu) == 0u);
        CHECK(!shelf::runtime::spec_auto_ar_fallback_triggered(
            8u, 24u, shelf::runtime::SpecEngineKind::DFlash2));
        CHECK(shelf::runtime::spec_auto_ar_fallback_triggered(
            9u, 24u, shelf::runtime::SpecEngineKind::DFlash2));
        CHECK(shelf::runtime::spec_auto_ar_fallback_triggered(
            10u, 24u, shelf::runtime::SpecEngineKind::DFlash2));
    }

    {
        const auto res_fn = def.value().config.custom_decode.resident_eligible;
        shelf::execution::HostExecutionContext mctx{};
        mctx.role = shelf::runtime::ExecutionRole::Decode;
        mctx.actual_rows = 1u;
        mctx.num_requests = 1u;
        mctx.spec.max_visible_tokens = 512u;
        mctx.model_state.kv_dtype = static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::FP8_E4M3);
        CHECK(!res_fn(mctx));
        mctx.model_state.kv_dtype = static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::BF16);
        CHECK(res_fn(mctx));
        mctx.model_state.kv_dtype = static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
        mctx.model_state.kv_rotg4.format.k_bits = 5u;
        mctx.model_state.kv_rotg4.format.v_bits = 4u;
        CHECK(res_fn(mctx));
        mctx.model_state.kv_rotg4.format.v_bits = 3u;
        CHECK(!res_fn(mctx));
        mctx.model_state.kv_rotg4.format.v_bits = 4u;
        mctx.model_state.kv_rotg4.format.k_bits = 3u;
        CHECK(!res_fn(mctx));
        mctx.model_state.kv_rotg4.format.k_bits = 5u;
        mctx.role = shelf::runtime::ExecutionRole::Verify;
        mctx.actual_rows = 16u;
        mctx.num_requests = 4u;
        CHECK(res_fn(mctx));
        mctx.actual_rows = 32u;
        mctx.num_requests = 8u;
        CHECK(res_fn(mctx));
        mctx.actual_rows = 33u;
        mctx.num_requests = 8u;
        CHECK(!res_fn(mctx));
    }

    {
        unsetenv("SHELF_MUSE_GLIMMER_MCU");
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE");
        shelf::execution::HostExecutionContext vctx{};
        vctx.role = shelf::runtime::ExecutionRole::Verify;
        vctx.actual_rows = 16u;
        vctx.num_requests = 4u;
        vctx.spec.max_visible_tokens = 512u;
        vctx.model_state.kv_dtype = static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
        vctx.model_state.kv_rotg4.format.k_bits = 5u;
        vctx.model_state.kv_rotg4.format.v_bits = 4u;
        CHECK(!shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.actual_rows = 36u;
        vctx.num_requests = 8u;
        CHECK(shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.spec.max_visible_tokens = 16384u;
        CHECK(shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.model_state.kv_dtype = static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
        vctx.actual_rows = 16u;
        vctx.num_requests = 1u;
        vctx.spec.max_visible_tokens = 512u;
        CHECK(shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.spec.max_visible_tokens = 8192u;
        CHECK(shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.spec.max_visible_tokens = 8193u;
        CHECK(!shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.model_state.kv_dtype = static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::BF16);
        vctx.actual_rows = 16u;
        vctx.num_requests = 4u;
        vctx.spec.max_visible_tokens = 512u;
        CHECK(!shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.spec.max_visible_tokens = 600u;
        CHECK(shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.num_requests = 1u;
        vctx.spec.max_visible_tokens = 512u;
        CHECK(shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.spec.max_visible_tokens = 8193u;
        CHECK(!shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.num_requests = 4u;
        vctx.spec.max_visible_tokens = 16384u;
        CHECK(shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        vctx.model_state.kv_dtype = static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::FP8_E4M3);
        vctx.num_requests = 1u;
        vctx.spec.max_visible_tokens = 256u;
        CHECK(shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        setenv("SHELF_MUSE_GLIMMER_MCU", "0", 1);
        vctx.model_state.kv_dtype = static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
        vctx.actual_rows = 16u;
        vctx.num_requests = 4u;
        vctx.spec.max_visible_tokens = 512u;
        CHECK(shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
        unsetenv("SHELF_MUSE_GLIMMER_MCU");
        vctx.role = shelf::runtime::ExecutionRole::Decode;
        CHECK(!shelf::muse_glimmer::muse_glimmer_verify_mk_eligible(vctx));
    }
    CHECK(def.value().config.custom_decode.dflash2_adaptive_profile != nullptr);
    CHECK(def.value().config.custom_decode.dflash2_adaptive_profile->initial_k == 15u);
    {
        shelf::runtime::DFlash2AdaptiveController ctrl(15u);
        ctrl.set_cost_profile(*def.value().config.custom_decode.dflash2_adaptive_profile);
        CHECK(ctrl.current_k == 15u);
        for (int r = 0; r < 16; ++r) {
            ctrl.observe(3u, 15u, false, 1u, 0u);
        }
        CHECK(ctrl.current_k == 15u);
    }
    CHECK(def.value().config.rope_profiles.size() == 1u);

    auto plan = shelf::runtime::plan_executor(def.release(), 2u);
    CHECK(plan.ok());
    CHECK(plan.value().direct_only);
    CHECK(plan.value().uses_swa_ring_state);
    CHECK(plan.value().swa_layers == 3u);
    CHECK(plan.value().swa_window == 2048u);
    CHECK(shelf::state::swa_ring_kv_pages(2048u, 2048u, 16u) == 259u);
    CHECK(shelf::state::swa_ring_kv_checkpoint_pages(2048u, 16u) == 129u);
    {
        const auto lay = shelf::state::SwaRingKvPoolLayout::make(
            39u, 2048u, 2048u, 16u, 2u, 128u, shelf::kernel::KVCacheDType::ROTG4);
        const auto bytes = shelf::state::swa_ring_kv_pool_bytes(4u, 32769u, lay);
        CHECK(bytes.k_pool > 0u && bytes.v_pool > 0u && bytes.k_sink > 0u && bytes.block_table > 0u);
        CHECK(bytes.total_aligned() < 256ull * 1024ull * 1024ull);
    }
    CHECK(plan.value().external_output_count == 6u);
    CHECK(plan.value().logits_width == 202048u);
    CHECK(plan.value().rope_table_count == 1u);
    CHECK(plan.value().direct_needs_exl3_workspace);

    {
        auto tp2_ctx_res = shelf::muse_glimmer::make_tensor_parallel_context(c, 2u, 0u);
        CHECK(tp2_ctx_res.ok());
        const auto tp2_ctx = tp2_ctx_res.release();
        CHECK(tp2_ctx.tp_size == 2u);
        CHECK(tp2_ctx.local_attention_heads == 16u);
        CHECK(tp2_ctx.local_key_value_heads == 1u);
        CHECK(tp2_ctx.local_intermediate_size == 9984u);
        CHECK(tp2_ctx.vocab_parallel_lm_head);
        CHECK(tp2_ctx.local_vocab_size == 101120u);
        CHECK(tp2_ctx.lm_head_tp_size == 2u);
        CHECK(tp2_ctx.lm_head_tp_rank == 0u);

        auto tp2_nosplit_res = shelf::muse_glimmer::make_tensor_parallel_context(c, 2u, 0u, false);
        CHECK(tp2_nosplit_res.ok());
        CHECK(!tp2_nosplit_res.value().vocab_parallel_lm_head);
        CHECK(tp2_nosplit_res.value().local_vocab_size == 202048u);

        auto tp4_ctx_res = shelf::muse_glimmer::make_tensor_parallel_context(c, 4u, 2u);
        CHECK(tp4_ctx_res.ok());
        CHECK(tp4_ctx_res.value().local_attention_heads == 8u);
        CHECK(tp4_ctx_res.value().local_key_value_heads == 1u);
        CHECK(tp4_ctx_res.value().local_intermediate_size == 4992u);

        shelf::muse_glimmer::ModelWeights w2;
        w2.layers.resize(4);
        shape(w2.embed_tokens, 202048, 6656);
        shape(w2.lm_head, 101120, 6656);
        w2.lm_head.partition = shelf::weights::TensorPartitionDesc{
            0, 0u, 2u, {202240, 6656}, {shelf::weights::TensorPartitionRange{0u, 101120u}}};
        for (auto& l : w2.layers) {
            shape(l.q_proj, 2048, 6656);
            shape(l.k_proj, 128, 6656);
            shape(l.v_proj, 128, 6656);
            shape(l.attn_gate_proj, 2048, 6656);
            shape(l.o_proj, 6656, 2048);
            shape(l.mlp_gate_proj, 9984, 6656);
            shape(l.mlp_up_proj, 9984, 6656);
            shape(l.mlp_down_proj, 6656, 9984);
            for (auto* m : {&l.q_proj, &l.k_proj, &l.v_proj, &l.attn_gate_proj, &l.o_proj,
                            &l.mlp_gate_proj, &l.mlp_up_proj, &l.mlp_down_proj}) {
                m->encoding = shelf::weights::MatrixEncoding::Exl3;
                m->quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
                m->exl3_ka = 4;
            }
        }
        shelf::runtime::ExecutorConfig tp_ecfg = ecfg;
        tp_ecfg.tp = &tp2_ctx;
        auto tp_def = shelf::muse_glimmer::build_model_definition(c, w2, tp_ecfg, exl3);
        CHECK(tp_def.ok());
        CHECK(tp_def.value().config.direct_forward.run_tp != nullptr);
        CHECK(tp_def.value().config.direct_forward.plan_spec.tp_has_vocab_argmax);
        CHECK(tp_def.value().config.direct_forward.plan_spec.logits_width == 202240u);
        CHECK(tp_def.value().config.direct_forward.plan_spec.tp_max_combine_bytes > 0u);
        CHECK(tp_def.value().config.custom_decode.resident_eligible != nullptr);
        CHECK(tp_def.value().config.custom_decode.tp_whole_program_dispatch != nullptr);
        CHECK(tp_def.value().config.kv.kv_heads == 1u);
        CHECK(tp_def.value().input.swa_kv_heads == 1u);
        auto tp_plan = shelf::runtime::plan_executor(tp_def.release(), 2u);
        CHECK(tp_plan.ok());
        CHECK(tp_plan.value().uses_swa_ring_state);
    }

    static_assert(shelf::muse_glimmer::kMuseMcuMaxRows == 32u);
    static_assert(alignof(shelf::muse_glimmer::MuseMcuWorkspace) >= 256u);
    static_assert(alignof(shelf::muse_glimmer::MuseMcuControlState) >= 64u);
    static_assert(alignof(shelf::muse_glimmer::MuseMcuDynamicArgs) >= 64u);
    static_assert(alignof(shelf::muse_glimmer::MuseMcuLayerNodeArgs) >= 64u);

    {
        unsetenv("SHELF_MUSE_GLIMMER_SPARSE");
        unsetenv("SHELF_MUSE_GLIMMER_MCU");
        const auto def_sp = shelf::muse_glimmer::read_sparse_config_from_env();
        CHECK(!def_sp.enabled);
        CHECK(!shelf::muse_glimmer::muse_glimmer_sparse_env_enabled());
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_env_enabled());

        setenv("SHELF_MUSE_GLIMMER_SPARSE", "0", 1);
        setenv("SHELF_MUSE_GLIMMER_MCU", "0", 1);
        const auto off_sp = shelf::muse_glimmer::read_sparse_config_from_env();
        CHECK(!off_sp.enabled);
        CHECK(!shelf::muse_glimmer::muse_glimmer_sparse_env_enabled());
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_env_enabled());

        setenv("SHELF_MUSE_GLIMMER_SPARSE", "1", 1);
        setenv("SHELF_MUSE_GLIMMER_MCU", "1", 1);
        const auto on_sp = shelf::muse_glimmer::read_sparse_config_from_env();
        CHECK(on_sp.enabled);
        CHECK(shelf::muse_glimmer::muse_glimmer_sparse_env_enabled());
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_env_enabled());

        unsetenv("SHELF_MUSE_GLIMMER_SPARSE");
        unsetenv("SHELF_MUSE_GLIMMER_MCU");
    }

    {
        shelf::muse_glimmer::MuseGlimmerSparseState sp_state;
        CHECK(!sp_state.initialized());
        CHECK(sp_state.shutdown().ok());
        CHECK(sp_state.shutdown().ok());

        shelf::muse_glimmer::MuseGlimmerMcuSession mcu_session;
        CHECK(mcu_session.shutdown().ok());
        CHECK(mcu_session.shutdown().ok());

        shelf::muse_glimmer::MuseGlimmerVerifyMkSession verify_mk_session;
        CHECK(verify_mk_session.shutdown().ok());
        CHECK(verify_mk_session.shutdown().ok());

        shelf::muse_glimmer::MuseMcuControlState ctrl{};
        CHECK(ctrl.steps_executed == 0u);

        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(0u, 1u, 128u, true));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(32u, 1u, 128u, true, 2u));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(33u, 1u, 128u, true, 2u));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(4u, 0u, 128u, true));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(4u, 5u, 128u, true));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(1u, 1u, 0u, true));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(4u, 4u, 80000u, true));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(16u, 16u, 262144u, true));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(16u, 1u, 8192u, true));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(8u, 1u, 512u, true));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(8u, 1u, 8193u, true));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(16u, 4u, 12288u, true));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(16u, 1u, 80000u, true));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(16u, 4u, 262144u, true));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(16u, 1u, 512u, false));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(8u, 1u, 512u, false));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(8u, 1u, 513u, false));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(16u, 4u, 512u, false));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(16u, 4u, 513u, false));
        CHECK(shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(4u, 4u, 1024u, false));
        CHECK(!shelf::muse_glimmer::muse_glimmer_mcu_context_eligible(4u, 4u, 1025u, false));

        const float test_vals[] = {
            -11.3137f, -5.1f, -1.03f, -0.123f, -0.003f, -1e-5f,
            0.0f, 1e-5f, 0.003f, 0.123f, 1.03f, 5.1f, 11.3137f};
        for (float v : test_vals) {
            const std::uint8_t lo = shelf::muse_glimmer::detail::f32_to_fp8_e4m3_floor_scalar(v);
            const std::uint8_t hi = shelf::muse_glimmer::detail::f32_to_fp8_e4m3_ceil_scalar(v);
            const float flo = shelf::muse_glimmer::detail::fp8_e4m3_to_f32_scalar(lo);
            const float fhi = shelf::muse_glimmer::detail::fp8_e4m3_to_f32_scalar(hi);
            CHECK(flo <= v);
            CHECK(fhi >= v);
        }
    }

    {
        std::uint16_t dummy_bf16[4] = {};
        std::int8_t dummy_codes[4] = {};
        std::uint16_t dummy_scales[4] = {};

        shelf::muse_glimmer::ModelWeights wp = w;
        wp.embed_tokens.encoding = shelf::weights::MatrixEncoding::Bf16;
        wp.embed_tokens.host_resident = true;
        wp.embed_tokens.residency = shelf::weights::ResidencyKind::PinnedHostUnified;
        wp.embed_tokens.host_payload = dummy_bf16;
        wp.lm_head.host_resident = false;
        wp.lm_head.residency = shelf::weights::ResidencyKind::DeviceVram;

        auto d_bf16 = shelf::muse_glimmer::build_direct_forward(
            c, wp, std::span<const std::uint32_t>(taps, 2), 16u, 16u);
        CHECK(d_bf16.ok());
        CHECK(!d_bf16.value().weights.empty());
        CHECK(d_bf16.value().weights.front().residency ==
              shelf::weights::ResidencyKind::PinnedHostUnified);
        CHECK(d_bf16.value().weights.front().payload.bf16.data == dummy_bf16);
        CHECK(d_bf16.value().weights.back().residency ==
              shelf::weights::ResidencyKind::DeviceVram);

        wp.embed_tokens.encoding = shelf::weights::MatrixEncoding::Int8W32;
        wp.embed_tokens.host_payload = nullptr;
        wp.embed_tokens.host_codes = dummy_codes;
        wp.embed_tokens.host_scales = dummy_scales;
        auto d_i8 = shelf::muse_glimmer::build_direct_forward(
            c, wp, std::span<const std::uint32_t>(taps, 2), 16u, 16u);
        CHECK(d_i8.ok());
        CHECK(d_i8.value().weights.front().residency ==
              shelf::weights::ResidencyKind::PinnedHostUnified);
        CHECK(d_i8.value().weights.front().payload.block.codes == dummy_codes);
        CHECK(d_i8.value().weights.front().payload.block.scales == dummy_scales);
        CHECK(d_i8.value().weights.back().residency ==
              shelf::weights::ResidencyKind::DeviceVram);
    }

    std::printf("test_muse_glimmer_direct_contract: PASS\n");
    return 0;
}
