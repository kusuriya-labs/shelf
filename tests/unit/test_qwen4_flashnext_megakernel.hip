#include "support/test_harness.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/model/megakernel_dispatch.h>
#include <shelf/models/qwen4/model/megakernel_eligibility.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/runtime/dflash2/dflash2_tree.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/program/device_program.h>
#include <shelf/runtime/gdn_spec_history.h>
#include <shelf/runtime/scheduling_types.h>
#include <shelf/runtime/spec_verify_options.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

shelf_test::TestContext g_ctx;

void check(bool cond, const char* msg) {
    g_ctx.check(cond, msg);
}

namespace q4 = shelf::qwen4::exp;
namespace rt = shelf::runtime;
namespace st = shelf::state;
namespace ex = shelf::execution;

template <typename T>
shelf::Result<shelf::gpu::Tensor> upload_tensor(shelf::gpu::GpuArena& arena,
                                                const std::vector<size_t>& shape,
                                                const std::vector<T>& host) {
    size_t elems = 1u;
    for (size_t d : shape) elems *= d;
    std::vector<size_t> strides(shape.size(), 1u);
    for (size_t i = shape.size(); i > 1u; --i) {
        strides[i - 2u] = strides[i - 1u] * shape[i - 1u];
    }
    auto view = arena.allocate_aligned(elems * sizeof(T), 256u);
    if (!view.ok()) return view.status();
    auto t = shelf::gpu::Tensor::create<T>(view.value(), shape, strides);
    if (!t.ok()) return t.status();
    if (hipMemcpy(t.value().template data<void>(), host.data(), elems * sizeof(T),
                  hipMemcpyHostToDevice) != hipSuccess) {
        return shelf::Status::hip_error("upload_tensor", "hipMemcpy failed", __FILE__, __LINE__);
    }
    return t;
}

shelf::gpu::Tensor make_bf16_gpu(shelf::gpu::GpuArena& arena,
                                 const std::vector<size_t>& shape,
                                 std::mt19937& rng, float scale, float offset = 0.0f) {
    size_t n = 1u;
    for (size_t d : shape) n *= d;
    std::vector<uint16_t> host(n);
    for (size_t i = 0; i < n; ++i) {
        const float v = offset + (static_cast<float>(static_cast<int32_t>(rng() % 2001u) - 1000) * scale);
        host[i] = shelf::f32_to_bf16_rne(v);
    }
    return upload_tensor<uint16_t>(arena, shape, host).release();
}

shelf::weights::MatrixWeight make_bf16_matrix(shelf::gpu::GpuArena& arena,
                                              uint32_t rows, uint32_t cols,
                                              std::mt19937& rng, float scale) {
    shelf::weights::MatrixWeight w;
    w.quant_spec = shelf::quantization::QuantSpecId::BF16_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
    w.encoding = shelf::weights::MatrixEncoding::Bf16;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = 1u;
    w.bf16 = make_bf16_gpu(arena, {rows, cols}, rng, scale);
    return w;
}

shelf::weights::MatrixWeight make_int8_w32_matrix(shelf::gpu::GpuArena& arena,
                                                  uint32_t rows, uint32_t cols,
                                                  std::mt19937& rng, float scale_mag) {
    shelf::weights::MatrixWeight w;
    w.quant_spec = shelf::quantization::QuantSpecId::BF16_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
    w.encoding = shelf::weights::MatrixEncoding::Int8W32;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = 1u;
    w.weight_scale_group = 32u;
    w.codes_row_stride_bytes = cols;
    const uint32_t groups = cols / 32u;
    w.scale_row_stride_bytes = groups * sizeof(uint16_t);
    std::vector<uint8_t> codes(static_cast<size_t>(rows) * cols);
    for (auto& c : codes) {
        const int8_t q = static_cast<int8_t>(static_cast<int32_t>(rng() % 201u) - 100);
        c = static_cast<uint8_t>(q);
    }
    std::vector<uint16_t> scales(static_cast<size_t>(rows) * groups);
    for (auto& s : scales) {
        const float sv = scale_mag * (0.5f + static_cast<float>(rng() % 1001u) * 0.001f);
        s = static_cast<uint16_t>(__half_as_ushort(__float2half(sv)));
    }
    w.codes = upload_tensor<uint8_t>(arena, {rows, cols}, codes).release();
    w.scales = upload_tensor<uint16_t>(arena, {rows, groups}, scales).release();
    return w;
}

shelf::weights::MatrixWeight make_exl3_matrix(shelf::gpu::GpuArena& arena,
                                              uint32_t rows, uint32_t cols,
                                              uint32_t experts, uint32_t ka,
                                              std::mt19937& rng, float svh_scale) {
    shelf::weights::MatrixWeight w;
    w.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::EXL3_MUL24_INT8_W8A8_F32_BF16;
    w.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = experts;
    w.exl3_ka = ka;
    w.exl3_half = false;
    const uint32_t rate_x2 = 2u * ka;
    const size_t tile_words = 4u * rate_x2;
    const size_t single_words = static_cast<size_t>(cols / 16u) * (rows / 16u) * tile_words;
    const size_t single_bytes = single_words * sizeof(uint32_t);
    const size_t total_bytes = static_cast<size_t>(experts) * single_bytes;

    auto codes_view = arena.allocate_aligned(total_bytes, 256u).release();
    auto codes_t = shelf::gpu::Tensor::create<uint32_t>(
        codes_view, {experts, cols / 16u, rows / 16u, tile_words},
        {single_words, (rows / 16u) * tile_words, tile_words, 1u}).release();
    std::vector<uint32_t> seed(single_words);
    for (size_t i = 0u; i < std::min<size_t>(4096u, single_words); ++i) seed[i] = rng();
    for (size_t i = 4096u; i < single_words; ++i) seed[i] = seed[i % 4096u];
    auto d_seed = upload_tensor<uint32_t>(arena, {single_words}, seed).release();
    for (uint32_t e = 0u; e < experts; ++e) {
        check(hipMemcpy(codes_t.data<uint32_t>() + static_cast<size_t>(e) * single_words,
                        d_seed.data<void>(), single_bytes, hipMemcpyDeviceToDevice) == hipSuccess,
              "copy exl3 codes");
    }

    std::vector<uint16_t> suh(static_cast<size_t>(experts) * cols);
    std::vector<uint16_t> svh(static_cast<size_t>(experts) * rows);
    for (auto& s : suh) s = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    for (auto& s : svh) {
        const float mag = svh_scale * (0.5f + static_cast<float>(rng() % 1001u) * 0.001f);
        const float val = (rng() & 1u) ? mag : -mag;
        s = static_cast<uint16_t>(__half_as_ushort(__float2half(val)));
    }
    std::vector<uint32_t> marker(experts, 0u);
    w.codes = codes_t;
    w.codes_row_stride_bytes = static_cast<uint32_t>((rows / 16u) * tile_words * sizeof(uint32_t));
    w.exl3_suh = upload_tensor<uint16_t>(arena, {experts, cols}, suh).release();
    w.exl3_svh = upload_tensor<uint16_t>(arena, {experts, rows}, svh).release();
    w.exl3_marker = upload_tensor<uint32_t>(arena, {experts, 1u}, marker).release();
    if (experts > 1u) {
        w.codes_batch_stride_bytes = single_bytes;
        w.exl3_suh_batch_stride_bytes = static_cast<uint64_t>(cols) * sizeof(uint16_t);
        w.exl3_svh_batch_stride_bytes = static_cast<uint64_t>(rows) * sizeof(uint16_t);
        w.exl3_marker_batch_stride_bytes = sizeof(uint32_t);
    }
    return w;
}

shelf::weights::MatrixWeight make_empty_host(uint32_t rows, uint32_t cols) {
    shelf::weights::MatrixWeight w;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = 0u;
    return w;
}

shelf::qwen4::Qwen4TextConfig make_flashnext_synthetic_config(uint32_t vocab_size) {
    shelf::qwen4::Qwen4TextConfig cfg;
    cfg.declared_model_type = "qwen3_5_qsa";
    cfg.declared_text_model_type = "qwen3_5_qsa";
    cfg.vocab_size = vocab_size;
    cfg.hidden_size = 2560u;
    cfg.num_hidden_layers = 48u;
    cfg.full_attention_interval = 4u;
    cfg.linear_num_key_heads = 16u;
    cfg.linear_num_value_heads = 48u;
    cfg.linear_key_head_dim = 128u;
    cfg.linear_value_head_dim = 128u;
    cfg.linear_conv_kernel_dim = 4u;
    cfg.num_attention_heads = 24u;
    cfg.num_key_value_heads = 2u;
    cfg.attention_head_dim = 256u;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000000.0f;
    cfg.partial_rotary_factor = 0.25f;
    cfg.layer_types.resize(48u);
    for (size_t i = 0; i < 48u; ++i) cfg.layer_types[i] = (i % 4u == 3u) ? 1 : 0;
    cfg.hc_count = 4u;
    cfg.hc_lowrank = 320u;
    cfg.ffn.num_experts = 512u;
    cfg.ffn.num_experts_per_tok = 10u;
    cfg.ffn.moe_intermediate_size = 640u;
    cfg.ffn.shared_expert_intermediate_size = 640u;
    cfg.ple.layer_ids = {2u};
    cfg.ple.embed_dim = 2560u;
    cfg.ple.ngram_size = 3u;
    cfg.ple.heads_per_ngram = 8u;
    cfg.ple.conv_kernel_size = 4u;
    cfg.indexer.n_heads = 4u;
    cfg.indexer.kv_heads = 1u;
    cfg.indexer.head_dim = 128u;
    cfg.indexer.budget = 2048u;
    cfg.indexer.compress_ratio = 4u;
    cfg.output_gate_type = "sigmoid";
    return cfg;
}

void apply_flashnext_config(rt::ExecutorConfig& ec,
                            const shelf::qwen4::Qwen4TextConfig& cfg,
                            const q4::Qwen4ExpRankWeights& weights) {
    ec.rope.rotary_dim = 64u;
    ec.rope.legacy_theta = cfg.rope_theta;
    ec.kv.head_dim = 256u;
    ec.kv.kv_heads = 2u;
    ec.kv.num_attention_layers = 12u;
    ec.gdn_key_heads = 16u;
    check(shelf::qwen4::qwen4_flashnext_megakernel_capable(cfg, weights),
          "qwen4_flashnext_megakernel_capable true on synthetic weights");
    ec.custom_decode.dispatch_tag = 3u;
    ec.custom_decode.whole_program_dispatch = &shelf::qwen4::try_qwen4_flashnext_megakernel_single;
    ec.custom_decode.tp_whole_program_dispatch = &shelf::qwen4::try_qwen4_flashnext_megakernel_tp;
    ec.custom_decode.whole_program_eligible = &shelf::qwen4::qwen4_flashnext_megakernel_eligible;
    ec.custom_decode.program_fingerprint = &shelf::qwen4::qwen4_flashnext_megakernel_program_fingerprint;
    ec.custom_decode.graph_compatible = &shelf::qwen4::qwen4_flashnext_megakernel_graph_compatible;
    ec.custom_decode.destroy_cache = &shelf::qwen4::destroy_qwen4_flashnext_megakernel_cache_opaque;
    ec.custom_decode.verify_batch_row_budget = nullptr;
    ec.custom_decode.verify_draft_cap = 0u;
    ec.custom_decode.max_decode_graph_requests = shelf::kernel::kQwen4FlashNextVerifyMaxM;
    ec.custom_decode.require_zero_target_taps = false;
}

void build_synthetic_flashnext_weights(shelf::gpu::GpuArena& arena,
                                       const shelf::qwen4::Qwen4TextConfig& cfg,
                                       q4::Qwen4ExpRankWeights& weights,
                                       std::mt19937& rng) {
    constexpr uint32_t kH = 2560u;
    constexpr uint32_t kW = 10240u;
    constexpr uint32_t kLow = 320u;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kExperts = 512u;
    constexpr uint32_t kInter = 640u;

    weights.embed_tokens = make_int8_w32_matrix(arena, static_cast<uint32_t>(cfg.vocab_size), kH, rng, 0.001f);
    weights.lm_head = make_exl3_matrix(arena, static_cast<uint32_t>(cfg.vocab_size), kH, 1u, 4u, rng, 0.005f);
    weights.mixer.hc_norm = make_bf16_gpu(arena, {kW}, rng, 0.0001f, 0.0f);
    weights.mixer.input_mix_down = make_int8_w32_matrix(arena, kLow, kW, rng, 0.0002f);
    weights.mixer.input_mix_up = make_int8_w32_matrix(arena, kW, kLow, rng, 0.0002f);

    auto hc_down = make_int8_w32_matrix(arena, kLow, kW, rng, 0.0002f);
    auto hc_up = make_int8_w32_matrix(arena, kW, kLow, rng, 0.0002f);
    auto hc_inj = make_bf16_matrix(arena, kHc, kW, rng, 0.00005f);
    auto hc_norm = make_bf16_gpu(arena, {kW}, rng, 0.0001f, 0.0f);

    auto gdn_qkv = make_exl3_matrix(arena, 10240u, kH, 1u, 4u, rng, 0.004f);
    auto gdn_z = make_exl3_matrix(arena, 6144u, kH, 1u, 4u, rng, 0.004f);
    auto gdn_b = make_bf16_matrix(arena, 48u, kH, rng, 0.00004f);
    auto gdn_a = make_bf16_matrix(arena, 48u, kH, rng, 0.00004f);
    auto gdn_out = make_exl3_matrix(arena, kH, 6144u, 1u, 4u, rng, 0.004f);
    auto gdn_conv = make_bf16_gpu(arena, {10240u, 4u}, rng, 0.0005f, 0.25f);

    std::vector<uint16_t> dt_host(48u);
    for (uint32_t h = 0u; h < 48u; ++h) {
        dt_host[h] = shelf::f32_to_bf16_rne((h & 1u) == 0u ? -6.0f : 3.0f);
    }
    auto gdn_dt = upload_tensor<uint16_t>(arena, {48u}, dt_host).release();
    auto gdn_alog = make_bf16_gpu(arena, {48u}, rng, 0.0005f, -0.5f);
    auto gdn_norm = make_bf16_gpu(arena, {128u}, rng, 0.0001f, 1.0f);

    auto qsa_q = make_exl3_matrix(arena, 12288u, kH, 1u, 4u, rng, 0.004f);
    auto qsa_k = make_exl3_matrix(arena, 512u, kH, 1u, 4u, rng, 0.004f);
    auto qsa_v = make_exl3_matrix(arena, 512u, kH, 1u, 4u, rng, 0.004f);
    auto qsa_o = make_exl3_matrix(arena, kH, 6144u, 1u, 4u, rng, 0.004f);
    auto qsa_idx = make_exl3_matrix(arena, 640u, kH, 1u, 4u, rng, 0.004f);
    auto qsa_q_norm = make_bf16_gpu(arena, {256u}, rng, 0.0001f, 0.0f);
    auto qsa_k_norm = make_bf16_gpu(arena, {256u}, rng, 0.0001f, 0.0f);
    auto qsa_idx_q_norm = make_bf16_gpu(arena, {128u}, rng, 0.0001f, 0.0f);
    auto qsa_idx_k_norm = make_bf16_gpu(arena, {128u}, rng, 0.0001f, 0.0f);

    auto router = make_bf16_matrix(arena, kExperts, kH, rng, 0.0002f);
    auto sh_gate = make_bf16_matrix(arena, 1u, kH, rng, 0.0002f);
    auto sh_gate_p = make_exl3_matrix(arena, kInter, kH, 1u, 4u, rng, 0.004f);
    auto sh_up_p = make_exl3_matrix(arena, kInter, kH, 1u, 4u, rng, 0.004f);
    auto sh_down_p = make_exl3_matrix(arena, kH, kInter, 1u, 4u, rng, 0.004f);
    auto exp_gate = make_exl3_matrix(arena, kInter, kH, kExperts, 4u, rng, 0.003f);
    auto exp_up = make_exl3_matrix(arena, kInter, kH, kExperts, 4u, rng, 0.003f);
    auto exp_down = make_exl3_matrix(arena, kH, kInter, kExperts, 4u, rng, 0.003f);

    auto ple_key = make_exl3_matrix(arena, kW, kH, 1u, 4u, rng, 0.004f);
    auto ple_val = make_exl3_matrix(arena, kH, kH, 1u, 4u, rng, 0.004f);
    auto ple_n_key = make_bf16_gpu(arena, {kW}, rng, 0.0001f, 0.0f);
    auto ple_n_qry = make_bf16_gpu(arena, {kW}, rng, 0.0001f, 0.0f);
    auto ple_n_conv = make_bf16_gpu(arena, {kW}, rng, 0.0001f, 0.0f);
    auto ple_conv = make_bf16_gpu(arena, {kW, 4u}, rng, 0.0005f, 0.2f);

    weights.layers.resize(48u);
    weights.ffn.resize(48u);
    for (uint32_t li = 0u; li < 48u; ++li) {
        auto& lw = weights.layers[li];
        lw.attn_hyper_connection.hc_norm = hc_norm;
        lw.attn_hyper_connection.input_mix_down = hc_down;
        lw.attn_hyper_connection.input_mix_up = hc_up;
        lw.attn_hyper_connection.block_inject = hc_inj;
        lw.mlp_hyper_connection.hc_norm = hc_norm;
        lw.mlp_hyper_connection.input_mix_down = hc_down;
        lw.mlp_hyper_connection.input_mix_up = hc_up;
        lw.mlp_hyper_connection.block_inject = hc_inj;

        const bool is_gdn = (li % 4u != 3u);
        lw.attention.is_gdn = is_gdn;
        if (is_gdn) {
            lw.attention.in_proj_qkv = gdn_qkv;
            lw.attention.in_proj_z = gdn_z;
            lw.attention.in_proj_b = gdn_b;
            lw.attention.in_proj_a = gdn_a;
            lw.attention.out_proj = gdn_out;
            lw.attention.conv1d = gdn_conv;
            lw.attention.dt_bias = gdn_dt;
            lw.attention.a_log = gdn_alog;
            lw.attention.norm = gdn_norm;
        } else {
            lw.attention.q_proj = qsa_q;
            lw.attention.k_proj = qsa_k;
            lw.attention.v_proj = qsa_v;
            lw.attention.o_proj = qsa_o;
            lw.attention.index_qk_proj = qsa_idx;
            lw.attention.q_norm = qsa_q_norm;
            lw.attention.k_norm = qsa_k_norm;
            lw.attention.index_q_layernorm = qsa_idx_q_norm;
            lw.attention.index_k_layernorm = qsa_idx_k_norm;
        }
        if (li == 1u) {
            lw.ple.present = true;
            lw.ple.key_proj = ple_key;
            lw.ple.value_proj = ple_val;
            lw.ple.norm_key = ple_n_key;
            lw.ple.norm_query = ple_n_qry;
            lw.ple.norm_conv = ple_n_conv;
            lw.ple.conv1d = ple_conv;
        }

        auto& ffn = weights.ffn[li];
        ffn.num_experts = kExperts;
        ffn.router = router;
        ffn.shared_gate = sh_gate;
        ffn.shared_gate_proj = sh_gate_p;
        ffn.shared_up_proj = sh_up_p;
        ffn.shared_down_proj = sh_down_p;
        ffn.gate_experts = exp_gate;
        ffn.up_experts = exp_up;
        ffn.down_experts = exp_down;
        ffn.gate_experts_host = make_empty_host(kInter, kH);
        ffn.up_experts_host = make_empty_host(kInter, kH);
        ffn.down_experts_host = make_empty_host(kH, kInter);
    }
}

rt::ScheduledBatch make_batch(st::PagedSequenceState& seq,
                              std::vector<rt::ScheduledRequest>& reqs,
                              const std::vector<int32_t>& tokens) {
    rt::ScheduledRequest req;
    req.sequence = &seq;
    req.handle = seq.request_handle();
    req.execution_class = tokens.size() > 1u ? rt::ExecutionClass::PREFILL : rt::ExecutionClass::DECODE;
    req.token_begin = 0u;
    req.num_tokens = static_cast<uint32_t>(tokens.size());
    req.prefix_tokens = seq.position;
    req.compute_logits = true;
    req.sample = true;
    req.sampling.temperature = 0.0f;
    req.num_output_rows = 1u;
    reqs.assign(1u, req);

    rt::ScheduledBatch batch;
    batch.token_ids = tokens.data();
    batch.token_ids_location = rt::TokenIdsLocation::Host;
    batch.requests = reqs;
    batch.num_tokens = static_cast<uint32_t>(tokens.size());
    batch.num_requests = 1u;
    batch.num_decode_requests = tokens.size() == 1u ? 1u : 0u;
    batch.num_prefill_requests = tokens.size() > 1u ? 1u : 0u;
    return batch;
}

void test_eligibility_and_fallbacks() {
    std::printf("--- test_eligibility_and_fallbacks ---\n");
    unsetenv("SHELF_FLASHNEXT_MEGAKERNEL");
    unsetenv("SHELF_FLASHNEXT_VERIFY_MEGAKERNEL");
    unsetenv("SHELF_FLASHNEXT_BATCH_MEGAKERNEL");

    ex::HostExecutionContext ctx{};
    ctx.role = rt::ExecutionRole::Decode;
    ctx.actual_rows = 1u;
    ctx.num_requests = 1u;
    ctx.num_decode_requests = 1u;
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
    ctx.tp_size = 1u;

    check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "M=1 TP1 Decode eligible");

    setenv("SHELF_FLASHNEXT_MEGAKERNEL", "0", 1);
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "SHELF_FLASHNEXT_MEGAKERNEL=0 disables");
    setenv("SHELF_FLASHNEXT_MEGAKERNEL", "1", 1);

    ctx.prefix_capture_count = 1u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "prefix_capture_count>0 falls back");
    ctx.prefix_capture_count = 0u;

    ctx.value_trace = reinterpret_cast<rt::ValueTraceSink*>(0x1);
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "value_trace!=nullptr falls back");
    ctx.value_trace = nullptr;

    ctx.actual_rows = 16u;
    ctx.num_requests = 16u;
    ctx.num_decode_requests = 16u;
    check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "M=16 BatchDecode eligible");

    ctx.actual_rows = 17u;
    ctx.num_requests = 17u;
    ctx.num_decode_requests = 17u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "M=17 falls back");

    ctx.actual_rows = 1u;
    ctx.num_requests = 1u;
    ctx.num_decode_requests = 1u;
    ctx.tp_size = 2u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP2 without fg4 rejected");
    ctx.tp_size = 3u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP3 rejected");
    ctx.tp_size = 4u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP4 without fg4 rejected");
    uint32_t dummy = 0u;
    for (int r = 0; r < 4; ++r) {
        ctx.tp_fg4_inbox[r] = &dummy;
        ctx.tp_fg4_flags[r] = &dummy;
    }
    ctx.tp_fg4_seq = &dummy;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP4 requires abort signal");
    ctx.tp_fg4_aborted = &dummy;
    ctx.tp_size = 2u;
    ctx.tp_rank = 2u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP2 invalid rank");
    ctx.tp_rank = 1u;
    setenv("SHELF_MCU", "0", 1);
    for (uint32_t rows : {1u, 2u, 3u, 4u, 6u, 7u, 16u, 17u}) {
        ctx.actual_rows = ctx.num_requests = ctx.num_decode_requests = rows;
        check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx) == (rows <= 3u),
              "TP2 Decode row boundary (MCU OFF)");
    }
    setenv("SHELF_MCU", "1", 1);
    for (uint32_t rows : {1u, 2u, 3u, 4u, 6u, 8u, 16u, 17u}) {
        ctx.actual_rows = ctx.num_requests = ctx.num_decode_requests = rows;
        check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx) == (rows <= 3u),
              "TP2 Decode row boundary (MCU ON)");
    }
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::FP8_E4M3);
    ctx.actual_rows = ctx.num_requests = ctx.num_decode_requests = 3u;
    check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP2 Decode FP8_E4M3 eligible");
    setenv("SHELF_MCU", "0", 1);
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "FP8 preserves OFF fallback");
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
    unsetenv("SHELF_MCU");
    ctx.actual_rows = ctx.num_requests = ctx.num_decode_requests = 1u;
    check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP2 with fg4 eligible");
    ctx.tp_size = 4u;
    ctx.tp_rank = 4u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP4 invalid rank");
    ctx.tp_rank = 3u;
    for (uint32_t rows : {1u, 2u, 3u, 4u, 15u, 16u, 17u}) {
        ctx.actual_rows = ctx.num_requests = ctx.num_decode_requests = rows;
        check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx) == (rows <= 16u),
              "TP4 Decode row boundary");
    }
    ctx.actual_rows = ctx.num_requests = ctx.num_decode_requests = 1u;
    check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP4 with fg4 eligible");

    ctx.role = rt::ExecutionRole::Verify;
    ctx.actual_rows = 16u;
    ctx.num_requests = 4u;
    ctx.num_decode_requests = 0u;
    ctx.num_verify_requests = 4u;
    float fdummy = 0.0f;
    shelf::bf16_t bdummy{};
    ctx.spec.gdn_compact.defer_state_store = 2u;
    ctx.spec.gdn_compact.delta = &fdummy;
    ctx.spec.gdn_compact.k = &fdummy;
    ctx.spec.gdn_compact.a = &fdummy;
    ctx.spec.gdn_spec_history.conv_history = &bdummy;
    ctx.spec.gdn_spec_history.capture_rows = 15u;
    ctx.spec.ple_conv_history.store = &bdummy;
    ctx.spec.ple_conv_history.rows = 16u;
    ctx.spec.qsa_spec_history.partial = &bdummy;
    ctx.spec.qsa_spec_history.counts = &dummy;
    ctx.spec.qsa_spec_history.rows = 16u;
    ctx.tp_size = 2u;
    ctx.tp_rank = 0u;
    ctx.num_requests = ctx.num_verify_requests = 1u;
    ctx.tp_fg4_inbox[2] = ctx.tp_fg4_inbox[3] = nullptr;
    ctx.tp_fg4_flags[2] = ctx.tp_fg4_flags[3] = nullptr;
    setenv("SHELF_MCU", "0", 1);
    for (uint32_t rows = 1u; rows <= 7u; ++rows) {
        ctx.actual_rows = rows;
        check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx) == (rows >= 2u && rows <= 6u),
              "TP2 Verify row boundary (MCU OFF)");
    }
    setenv("SHELF_MCU", "1", 1);
    for (uint32_t rows : {1u, 2u, 6u, 12u, 16u, 17u}) {
        ctx.actual_rows = rows;
        check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx) == (rows >= 2u && rows <= 6u),
              "TP2 Verify row boundary (MCU ON)");
    }
    unsetenv("SHELF_MCU");
    ctx.actual_rows = 6u;
    ctx.num_requests = ctx.num_verify_requests = 2u;
    check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP2 Verify two requests K=2");
    ctx.spec.gdn_spec_history.capture_rows = 4u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP2 insufficient GDN history");
    ctx.spec.gdn_spec_history.capture_rows = 15u;
    ctx.tp_fg4_inbox[2] = ctx.tp_fg4_inbox[3] = &dummy;
    ctx.tp_fg4_flags[2] = ctx.tp_fg4_flags[3] = &dummy;
    ctx.tp_size = 4u;
    ctx.tp_rank = 3u;
    ctx.actual_rows = 16u;
    ctx.num_requests = ctx.num_verify_requests = 4u;
    check(shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP4 M=16 Verify defer=2 eligible");
    ctx.spec.ple_conv_history.rows = 15u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "short PLE history");
    ctx.spec.ple_conv_history.rows = 16u;
    ctx.spec.gdn_spec_history.capture_rows = 14u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "short conv history");
    ctx.spec.gdn_spec_history.capture_rows = 16u;
    ctx.spec.qsa_spec_history.rows = 15u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "short QSA history");
    ctx.spec.qsa_spec_history.rows = 17u;
    ctx.spec.ple_conv_history.rows = 17u;
    setenv("SHELF_FLASHNEXT_MEGAKERNEL", "0", 1);
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP4 Verify disabled");
    unsetenv("SHELF_FLASHNEXT_MEGAKERNEL");
    ctx.value_trace = reinterpret_cast<rt::ValueTraceSink*>(0x1);
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "Verify trace fallback");
    ctx.value_trace = nullptr;
    ctx.prefix_capture_count = 1u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "Verify prefix fallback");
    ctx.prefix_capture_count = 0u;
    ctx.actual_rows = 17u;
    check(!shelf::qwen4::qwen4_flashnext_megakernel_eligible(ctx), "TP4 M=17 Verify falls back");

    unsetenv("SHELF_FLASHNEXT_MEGAKERNEL");
}

void test_e2e_parity_suite(hipStream_t stream) {
    std::printf("--- test_e2e_parity_suite (48L M=1, M=4 BatchDecode, M=2..17 Verify defer=2) ---\n");
    constexpr uint32_t kVocab = 512u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_flashnext_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "e2e GpuArena::create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena weights_arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(28501u);
    build_synthetic_flashnext_weights(weights_arena, cfg, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "e2e lower_qwen4_to_primitives");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen_hybrid::make_gdn_state_layout_local(cfg, 36u, 16u, 48u);
    const auto kv_dtype = shelf::kernel::KVCacheDType::ROTG4;
    const shelf::kernel::RotG4KVCacheFormat rot_fmt{4u, 4u, 16u};

    auto make_ple_preparer = [](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
        out.resize(static_cast<size_t>(b.num_tokens) * 2560u);
        for (uint32_t r = 0u; r < b.num_tokens; ++r) {
            const int32_t tok = b.token_ids[r];
            for (uint32_t c = 0u; c < 2560u; ++c) {
                const float v = 0.01f * std::sin(0.011f * static_cast<float>((tok * 19 + c) % 257));
                out[static_cast<size_t>(r) * 2560u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
            }
        }
        return shelf::Status::make_ok();
    };

    {
        auto run_m1 = [&](bool enable_mega, std::vector<std::vector<float>>& logits_out,
                          uint64_t& launches) {
            setenv("SHELF_FLASHNEXT_MEGAKERNEL", enable_mega ? "1" : "0", 1);
            setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
            auto run_arena_res = shelf::gpu::GpuArena::create(0, 2048ull * 1024ull * 1024ull);
            check(run_arena_res.ok(), "m1 run arena");
            if (!run_arena_res.ok()) return;
            shelf::gpu::GpuArena arena = run_arena_res.release();
            auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
            auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
            auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 12u, 2u, 256u, kv_dtype, rot_fmt);
            auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(slots.ok() && gdn.ok() && kv.ok() && seq.ok(), "m1 pools");

            rt::ExecutorModelInput input;
            input.model.geometry.hidden_size = cfg.hidden_size;
            input.model.geometry.vocab_size = cfg.vocab_size;
            input.model.geometry.num_layers = 48u;
            input.model.embed_tokens = &weights.embed_tokens;
            input.lowered = lowered.value();
            input.uses_qsa_state = true;
            input.qsa_layers = 12u;
            input.qsa_head_dim = 128u;
            input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
            input.qsa_compress_ratio = 4u;
            input.uses_ple_conv_state = true;
            input.ple_conv_layers = 1u;
            input.ple_conv_channels = 10240u;

            rt::ExecutorConfig ec;
            apply_flashnext_config(ec, cfg, weights);
            ec.max_batch_rows = 16u;
            ec.max_scheduled_requests = 1u;
            ec.max_scheduled_output_rows = 1u;
            ec.max_context_tokens = kMaxSeq;
            ec.external_hidden_input = true;
            ec.external_hidden_width = 2560u;

            auto ex_res = rt::create_executor(std::move(input), slots.value(), gdn.value(),
                                              kv.value(), arena, ec);
            if (!ex_res.ok()) {
                std::fprintf(stderr, "  m1 create_executor err: %s\n", ex_res.status().message().c_str());
            }
            check(ex_res.ok(), "m1 create_executor");
            if (!ex_res.ok()) return;
            rt::Executor exec = ex_res.release();
            exec.external_input_preparer = make_ple_preparer;

            std::vector<rt::ScheduledRequest> reqs;
            check(rt::execute_batch(exec, make_batch(seq.value(), reqs, {7, 19, 33, 51}), stream).ok(),
                  "m1 prefill");
            logits_out.resize(4u);
            ex::perf_stats_reset();
            for (uint32_t s = 0u; s < 4u; ++s) {
                const int32_t tok = static_cast<int32_t>(64 + s * 17u);
                auto dr = rt::execute_batch(exec, make_batch(seq.value(), reqs, {tok}), stream);
                check(dr.ok(), "m1 decode");
                check(hipStreamSynchronize(stream) == hipSuccess, "m1 sync");
                logits_out[s].resize(kVocab);
                check(hipMemcpy(logits_out[s].data(), dr.value().logits.data(),
                                kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "m1 copy logits");
            }
            launches = ex::perf_stats_instance().physical_kernel_launches;
        };

        std::vector<std::vector<float>> ref_l, mk_l;
        uint64_t ref_launches = 0u, mk_launches = 0u;
        run_m1(false, ref_l, ref_launches);
        run_m1(true, mk_l, mk_launches);
        float max_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t s = 0u; s < ref_l.size(); ++s) {
            for (size_t v = 0u; v < kVocab; ++v) {
                const float a = ref_l[s][v], b = mk_l[s][v];
                max_diff = std::max(max_diff, std::fabs(a - b));
                dot += static_cast<double>(a) * b;
                na += static_cast<double>(a) * a;
                nb += static_cast<double>(b) * b;
            }
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("  M=1 ROTG4-k4v4: cos=%.6f max_abs_diff=%.6f launches=%llu -> %llu\n",
                    cos_sim, max_diff, static_cast<unsigned long long>(ref_launches),
                    static_cast<unsigned long long>(mk_launches));
        check(cos_sim >= 0.9999 && max_diff < 0.15f, "M=1 Decode ROTG4 logits parity");
        check(mk_launches < ref_launches / 10u, "M=1 Decode launch reduction");
    }

    {
        auto run_batch = [&](bool enable_mega, std::vector<float>& logits_out, uint64_t& launches) {
            setenv("SHELF_FLASHNEXT_MEGAKERNEL", enable_mega ? "1" : "0", 1);
            setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
            constexpr uint32_t kReqs = 4u;
            auto run_arena_res = shelf::gpu::GpuArena::create(0, 2048ull * 1024ull * 1024ull);
            check(run_arena_res.ok(), "batch run arena");
            if (!run_arena_res.ok()) return;
            shelf::gpu::GpuArena arena = run_arena_res.release();
            auto slots = st::SequenceSlotPool::create(arena, kReqs + 1u, kPages * kReqs);
            auto gdn = st::GdnStatePool::create(arena, kReqs + 1u, gdn_layout);
            auto kv = st::PagedKVPool::create(arena, kPages * kReqs, kPageTokens, 12u, 2u, 256u, kv_dtype, rot_fmt);
            check(slots.ok() && gdn.ok() && kv.ok(), "batch pools");

            rt::ExecutorModelInput input;
            input.model.geometry.hidden_size = cfg.hidden_size;
            input.model.geometry.vocab_size = cfg.vocab_size;
            input.model.geometry.num_layers = 48u;
            input.model.embed_tokens = &weights.embed_tokens;
            input.lowered = lowered.value();
            input.uses_qsa_state = true;
            input.qsa_layers = 12u;
            input.qsa_head_dim = 128u;
            input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
            input.qsa_compress_ratio = 4u;
            input.uses_ple_conv_state = true;
            input.ple_conv_layers = 1u;
            input.ple_conv_channels = 10240u;

            rt::ExecutorConfig ec;
            apply_flashnext_config(ec, cfg, weights);
            ec.max_batch_rows = 16u;
            ec.max_scheduled_requests = kReqs;
            ec.max_scheduled_output_rows = kReqs;
            ec.max_context_tokens = kMaxSeq;
            ec.external_hidden_input = true;
            ec.external_hidden_width = 2560u;

            auto ex_res = rt::create_executor(std::move(input), slots.value(), gdn.value(),
                                              kv.value(), arena, ec);
            if (!ex_res.ok()) {
                std::fprintf(stderr, "  batch create_executor err: %s\n", ex_res.status().message().c_str());
            }
            check(ex_res.ok(), "batch create_executor");
            if (!ex_res.ok()) return;
            rt::Executor exec = ex_res.release();
            exec.external_input_preparer = make_ple_preparer;

            std::vector<st::PagedSequenceState> seqs;
            std::vector<rt::ScheduledRequest> preq;
            for (uint32_t r = 0u; r < kReqs; ++r) {
                auto sq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
                check(sq.ok(), "batch seq create");
                seqs.push_back(sq.release());
                std::vector<int32_t> prompt = {
                    static_cast<int32_t>(10 + r * 5u),
                    static_cast<int32_t>(20 + r * 7u),
                    static_cast<int32_t>(30 + r * 3u),
                    static_cast<int32_t>(40 + r * 11u)};
                check(rt::execute_batch(exec, make_batch(seqs.back(), preq, prompt), stream).ok(),
                      "batch prefill");
            }

            std::vector<int32_t> dtoks(kReqs);
            std::vector<rt::ScheduledRequest> dreqs(kReqs);
            for (uint32_t r = 0u; r < kReqs; ++r) {
                dtoks[r] = static_cast<int32_t>(100 + r * 13u);
                dreqs[r].sequence = &seqs[r];
                dreqs[r].handle = seqs[r].request_handle();
                dreqs[r].execution_class = rt::ExecutionClass::DECODE;
                dreqs[r].token_begin = r;
                dreqs[r].num_tokens = 1u;
                dreqs[r].prefix_tokens = seqs[r].position;
                dreqs[r].compute_logits = true;
                dreqs[r].sample = true;
                dreqs[r].sampling.temperature = 0.0f;
                dreqs[r].num_output_rows = 1u;
            }
            rt::ScheduledBatch dbatch;
            dbatch.token_ids = dtoks.data();
            dbatch.token_ids_location = rt::TokenIdsLocation::Host;
            dbatch.requests = dreqs;
            dbatch.num_tokens = kReqs;
            dbatch.num_requests = kReqs;
            dbatch.num_decode_requests = kReqs;

            ex::perf_stats_reset();
            auto dr = rt::execute_batch(exec, dbatch, stream);
            check(dr.ok(), "batch decode");
            check(hipStreamSynchronize(stream) == hipSuccess, "batch sync");
            launches = ex::perf_stats_instance().physical_kernel_launches;
            logits_out.resize(static_cast<size_t>(kReqs) * kVocab);
            check(hipMemcpy(logits_out.data(), dr.value().logits.data(),
                            logits_out.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "batch copy logits");
        };

        std::vector<float> ref_l, mk_l;
        uint64_t ref_launches = 0u, mk_launches = 0u;
        run_batch(false, ref_l, ref_launches);
        run_batch(true, mk_l, mk_launches);
        float max_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0u; i < ref_l.size(); ++i) {
            const float a = ref_l[i], b = mk_l[i];
            max_diff = std::max(max_diff, std::fabs(a - b));
            dot += static_cast<double>(a) * b;
            na += static_cast<double>(a) * a;
            nb += static_cast<double>(b) * b;
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("  M=4 BatchDecode ROTG4-k4v4: cos=%.6f max_abs_diff=%.6f launches=%llu -> %llu\n",
                    cos_sim, max_diff, static_cast<unsigned long long>(ref_launches),
                    static_cast<unsigned long long>(mk_launches));
        check(cos_sim >= 0.9999 && max_diff < 0.15f, "M=4 BatchDecode logits parity");
        check(mk_launches < ref_launches / 10u, "M=4 BatchDecode launch reduction");
    }

    for (uint32_t m_rows : {2u, 3u, 4u, 8u, 9u, 15u, 16u, 17u}) {
        struct VerifyOut {
            std::vector<float> logits;
            std::vector<float> compact_a;
            std::vector<float> gdn_rec;
            uint64_t launches = 0u;
        };
        auto run_verify = [&](bool enable_mega, VerifyOut& out) {
            setenv("SHELF_FLASHNEXT_MEGAKERNEL", enable_mega ? "1" : "0", 1);
            setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
            auto run_arena_res = shelf::gpu::GpuArena::create(0, 2048ull * 1024ull * 1024ull);
            check(run_arena_res.ok(), "verify run arena");
            if (!run_arena_res.ok()) return;
            shelf::gpu::GpuArena arena = run_arena_res.release();
            auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
            auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
            auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 12u, 2u, 256u, kv_dtype, rot_fmt);
            auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(slots.ok() && gdn.ok() && kv.ok() && seq.ok(), "verify pools");

            rt::ExecutorModelInput input;
            input.model.geometry.hidden_size = cfg.hidden_size;
            input.model.geometry.vocab_size = cfg.vocab_size;
            input.model.geometry.num_layers = 48u;
            input.model.embed_tokens = &weights.embed_tokens;
            input.lowered = lowered.value();
            input.uses_qsa_state = true;
            input.qsa_layers = 12u;
            input.qsa_head_dim = 128u;
            input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
            input.qsa_compress_ratio = 4u;
            input.uses_ple_conv_state = true;
            input.ple_conv_layers = 1u;
            input.ple_conv_channels = 10240u;

            rt::ExecutorConfig ec;
            apply_flashnext_config(ec, cfg, weights);
            ec.max_batch_rows = 32u;
            ec.max_scheduled_requests = 1u;
            ec.max_scheduled_output_rows = 32u;
            ec.max_context_tokens = kMaxSeq;
            ec.external_hidden_input = true;
            ec.external_hidden_width = 2560u;

            auto ex_res = rt::create_executor(std::move(input), slots.value(), gdn.value(),
                                              kv.value(), arena, ec);
            if (!ex_res.ok()) {
                std::fprintf(stderr, "  verify create_executor err: %s\n", ex_res.status().message().c_str());
            }
            check(ex_res.ok(), "verify create_executor");
            if (!ex_res.ok()) return;
            rt::Executor exec = ex_res.release();
            exec.external_input_preparer = make_ple_preparer;

            std::vector<rt::ScheduledRequest> reqs;
            check(rt::execute_batch(exec, make_batch(seq.value(), reqs, {5, 13, 29, 41}), stream).ok(),
                  "verify prefill");

            const uint32_t capture_rows = m_rows - 1u;
            const uint32_t ple_elems = m_rows * shelf::kernel::kQwen4FlashNextPleConvHist * 10240u;
            const auto ple_view = exec.ple_conv_state_pool->device_view();
            std::vector<uint16_t> before(ple_view.layer_stride);
            check(hipMemcpy(before.data(), ple_view.base + seq.value().slot * ple_view.slot_stride,
                            before.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                  "read pre-verify PLE");
            const uint32_t qsa_p_stride = m_rows * 4u * 128u;
            const uint32_t qsa_c_stride = m_rows * 2u;
            auto ple_buf = upload_tensor<uint16_t>(arena, {ple_elems}, std::vector<uint16_t>(ple_elems, 0u)).release();
            auto gdn_hist = rt::create_gdn_spec_history(arena, gdn.value(), capture_rows, false).release();
            auto gdn_dev = gdn.value().device_view();
            auto compact_view = rt::create_gdn_compact_log(arena, gdn_dev, m_rows).release();
            const uint32_t slot = seq.value().slot;
            float* state = gdn_dev.recurrent_base + slot * gdn_dev.recurrent_slot_stride;
            const size_t bytes = gdn_dev.recurrent_slot_stride * sizeof(float);
            std::vector<float> original(gdn_dev.recurrent_slot_stride);
            check(hipMemcpy(original.data(), state, bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  "read initial GDN state");
            compact_view.defer_state_store = 2u;
            auto qsa_p_buf = upload_tensor<uint16_t>(arena, {12u * qsa_p_stride},
                                                     std::vector<uint16_t>(12u * qsa_p_stride, 0u)).release();
            auto qsa_c_buf = upload_tensor<uint32_t>(arena, {12u * qsa_c_stride},
                                                     std::vector<uint32_t>(12u * qsa_c_stride, 0u)).release();

            rt::SpecVerifyStateView view;
            view.gdn_history = rt::gdn_spec_history_view(gdn_hist, capture_rows);
            view.gdn_compact = compact_view;
            view.qsa_history.partial = qsa_p_buf.data<shelf::bf16_t>();
            view.qsa_history.counts = qsa_c_buf.data<uint32_t>();
            view.qsa_history.rows = m_rows;
            view.qsa_history.partial_state_stride = qsa_p_stride;
            view.qsa_history.count_state_stride = qsa_c_stride;
            view.ple_history.store = ple_buf.data<shelf::bf16_t>();
            view.ple_history.rows = m_rows;
            view.ple_history.state_stride = ple_elems;
            rt::ExecuteBatchOptions opts = rt::make_verify_options(view, false);

            std::vector<int32_t> vtoks(m_rows);
            for (uint32_t m = 0u; m < m_rows; ++m) vtoks[m] = static_cast<int32_t>(120 + m * 7u);
            rt::ScheduledRequest vreq;
            vreq.sequence = &seq.value();
            vreq.handle = seq.value().request_handle();
            vreq.execution_class = rt::ExecutionClass::SPEC_VERIFY;
            vreq.token_begin = 0u;
            vreq.num_tokens = m_rows;
            vreq.prefix_tokens = seq.value().position;
            vreq.compute_logits = true;
            vreq.sample = true;
            vreq.sampling.temperature = 0.0f;
            vreq.num_output_rows = m_rows;
            reqs.assign(1u, vreq);

            rt::ScheduledBatch vbatch;
            vbatch.token_ids = vtoks.data();
            vbatch.token_ids_location = rt::TokenIdsLocation::Host;
            vbatch.requests = reqs;
            vbatch.num_tokens = m_rows;
            vbatch.num_requests = 1u;
            vbatch.num_verify_requests = 1u;
            vbatch.speculative_verify = true;

            ex::perf_stats_reset();
            auto vr = rt::execute_batch(exec, vbatch, stream, opts);
            check(vr.ok(), "verify execute_batch");
            check(hipStreamSynchronize(stream) == hipSuccess, "verify sync");
            out.launches = ex::perf_stats_instance().physical_kernel_launches;

            out.logits.resize(static_cast<size_t>(m_rows) * kVocab);
            check(hipMemcpy(out.logits.data(), vr.value().logits.data(),
                            out.logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "verify copy logits");
            std::vector<uint16_t> history(ple_elems);
            check(hipMemcpy(history.data(), ple_buf.data(), history.size() * sizeof(uint16_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "copy PLE history");
            check(std::equal(before.begin(), before.end(), history.begin()), "PLE snapshot before first token");
            for (uint32_t row = 1u; row < m_rows; ++row) {
                const auto prev = history.begin() + (row - 1u) * before.size();
                check(std::equal(prev + 10240u, prev + before.size(), prev + before.size()),
                      "PLE history shifts once per token");
            }
            std::vector<uint32_t> counts(12u * qsa_c_stride);
            check(hipMemcpy(counts.data(), qsa_c_buf.data(), counts.size() * sizeof(uint32_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "copy QSA history");
            for (uint32_t i = 0u; i < counts.size(); i += 2u) {
                const uint32_t pos = 4u + (i / 2u) % m_rows;
                check(counts[i] == pos / 4u && counts[i + 1u] == pos % 4u, "QSA pre-token counts");
            }
            out.compact_a.resize(36u * m_rows * 48u);
            check(hipMemcpy(out.compact_a.data(), compact_view.a,
                            out.compact_a.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "verify copy compact_a");

            const size_t rec_floats = 48u * 128u * 128u;
            out.gdn_rec.resize(rec_floats);
            check(hipMemcpy(out.gdn_rec.data(),
                            gdn_dev.recurrent_base + static_cast<size_t>(seq.value().slot) * gdn_dev.recurrent_slot_stride,
                            rec_floats * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "verify copy gdn_rec");
            if (enable_mega) {
                std::vector<float> anchored(original.size()), expected(original.size()), actual(original.size());
                check(hipMemcpy(anchored.data(), state, bytes, hipMemcpyDeviceToHost) == hipSuccess,
                      "read early GDN state");
                auto replay = [&](uint32_t committed, bool early, std::vector<float>& result) {
                    auto decay = out.compact_a;
                    if (!early) for (auto& v : decay) v = std::fabs(v);
                    check(hipMemcpy(state, early ? anchored.data() : original.data(), bytes,
                                    hipMemcpyHostToDevice) == hipSuccess, "reset GDN state");
                    check(hipMemcpy(compact_view.a, decay.data(), decay.size() * sizeof(float),
                                    hipMemcpyHostToDevice) == hipSuccess, "restore compact decay");
                    shelf::kernel::GdnCommitBatch batch{};
                    batch.count = 1u;
                    batch.anchor_write = early;
                    batch.entries[0] = {slot, 0u, committed};
                    check(rt::commit_gdn_compact_log_batch(gdn.value(), compact_view, batch,
                                                           16u, stream, true).ok(), "GDN replay");
                    check(hipStreamSynchronize(stream) == hipSuccess &&
                          hipMemcpy(result.data(), state, bytes, hipMemcpyDeviceToHost) == hipSuccess,
                          "copy committed GDN state");
                };
                for (uint32_t committed : {1u, (m_rows + 1u) / 2u, m_rows}) {
                    replay(committed, false, expected);
                    replay(committed, true, actual);
                    check(std::memcmp(actual.data(), expected.data(), bytes) == 0,
                          "all GDN layers bit-exact after accepted prefix replay");
                }
            }
        };

        VerifyOut ref_v, mk_v;
        run_verify(false, ref_v);
        run_verify(true, mk_v);
        float max_logit_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0u; i < ref_v.logits.size(); ++i) {
            const float a = ref_v.logits[i], b = mk_v.logits[i];
            max_logit_diff = std::max(max_logit_diff, std::fabs(a - b));
            dot += static_cast<double>(a) * b;
            na += static_cast<double>(a) * a;
            nb += static_cast<double>(b) * b;
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        uint32_t anchor_sign_mismatch = 0u;
        uint32_t anchor_neg_count = 0u;
        for (size_t i = 0u; i < ref_v.compact_a.size(); ++i) {
            const bool rn = std::signbit(ref_v.compact_a[i]);
            const bool mn = std::signbit(mk_v.compact_a[i]);
            check(std::isfinite(ref_v.compact_a[i]) && std::isfinite(mk_v.compact_a[i]), "finite compact log");
            if (rn) ++anchor_neg_count;
            if (rn != mn) ++anchor_sign_mismatch;
        }
        float max_rec_diff = 0.0f;
        for (size_t i = 0u; i < ref_v.gdn_rec.size(); ++i) {
            const float diff = std::fabs(ref_v.gdn_rec[i] - mk_v.gdn_rec[i]);
            if (!std::isfinite(diff)) {
                check(false, "non-finite GDN state");
                break;
            }
            max_rec_diff = std::max(max_rec_diff, diff);
        }
        std::printf("  M=%u Verify defer=2 ROTG4-k4v4: cos=%.6f logit_diff=%.6f rec_diff=%.9g anchor_neg=%u sign_mismatch=%u launches=%llu -> %llu\n",
                    m_rows, cos_sim, max_logit_diff, max_rec_diff, anchor_neg_count, anchor_sign_mismatch,
                    static_cast<unsigned long long>(ref_v.launches),
                    static_cast<unsigned long long>(mk_v.launches));
        check(cos_sim >= 0.9999 && max_logit_diff < 0.25f, "Verify logits parity");
        check(max_rec_diff < 1e-6f, "Verify first-layer GDN numeric parity");
        check((anchor_neg_count > 0u) == (m_rows <= 8u), "GDN anchor length limit");
        check(anchor_sign_mismatch == 0u, "Verify GDN compact_a anchor sign bit exact parity");
        if (m_rows > shelf::kernel::kQwen4FlashNextVerifyMaxM) {
            check(mk_v.launches == ref_v.launches && mk_v.logits == ref_v.logits, "M=17 standard path");
        } else {
            check(mk_v.launches < ref_v.launches / 10u, "Verify launch reduction");
        }
    }

    unsetenv("SHELF_FLASHNEXT_MEGAKERNEL");
}

void test_fg4_allreduce_and_prefetch(hipStream_t stream, uint32_t ranks) {
    std::printf("--- simulated %u-rank fg4 P2P ---\n", ranks);
    constexpr uint32_t kH = 2560u;
    constexpr uint32_t kW = 10240u;
    constexpr uint32_t kLow = 320u;
    constexpr uint32_t kHc = 4u;
    const uint32_t kGdnQkv = 10240u / ranks;
    const uint32_t kGdnVal = 6144u / ranks;
    const uint32_t kGdnVHeads = 48u / ranks;
    constexpr uint32_t kExperts = 512u;
    const uint32_t kMoeInter = 640u / ranks;

    auto arena_res = shelf::gpu::GpuArena::create(0, 4096ull * 1024ull * 1024ull);
    check(arena_res.ok(), "fg4 sim arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    std::vector<shelf::gpu::Tensor> owned;
    std::vector<rt::WeightSlot> weights;
    std::vector<rt::StaticParameterSlot> params;
    auto add_bf16_w = [&](uint32_t rows, uint32_t cols, uint32_t experts, float val) -> uint32_t {
        const size_t n = static_cast<size_t>(experts) * rows * cols;
        std::vector<uint16_t> h(n, shelf::f32_to_bf16_rne(val));
        owned.push_back(upload_tensor<uint16_t>(arena, {n}, h).release());
        rt::WeightSlot ws{};
        ws.rows = rows;
        ws.cols = cols;
        ws.k_padded = cols;
        ws.experts = experts;
        ws.format = shelf::quantization::WeightFormat::Bf16;
        ws.payload_dtype = rt::ValueDType::BF16;
        ws.payload.bf16.data = owned.back().data();
        ws.payload.bf16.bytes = n * sizeof(uint16_t);
        weights.push_back(ws);
        return static_cast<uint32_t>(weights.size() - 1u);
    };
    auto add_bf16_p = [&](size_t n, float val) -> uint32_t {
        std::vector<uint16_t> h(n, shelf::f32_to_bf16_rne(val));
        owned.push_back(upload_tensor<uint16_t>(arena, {n}, h).release());
        rt::StaticParameterSlot ps{};
        ps.device_ptr = owned.back().data();
        ps.elements = n;
        ps.dtype = rt::ValueDType::BF16;
        params.push_back(ps);
        return static_cast<uint32_t>(params.size() - 1u);
    };

    const uint32_t w_embed = add_bf16_w(16u, kH, 1u, 0.05f);
    const uint32_t w_hc_down = add_bf16_w(kLow, kW, 1u, 0.001f);
    const uint32_t w_hc_up = add_bf16_w(kW, kLow, 1u, 0.001f);
    const uint32_t w_hc_inj = add_bf16_w(kHc, kW, 1u, 0.0f);
    const uint32_t p_hc_norm = add_bf16_p(kW, 0.0f);
    const uint32_t w_gdn_qkv = add_bf16_w(kGdnQkv, kH, 1u, 0.002f);
    const uint32_t w_gdn_z = add_bf16_w(kGdnVal, kH, 1u, 0.002f);
    const uint32_t w_gdn_b = add_bf16_w(kGdnVHeads, kH, 1u, 0.001f);
    const uint32_t w_gdn_a = add_bf16_w(kGdnVHeads, kH, 1u, 0.001f);
    const uint32_t w_gdn_out = add_bf16_w(kH, kGdnVal, 1u, 0.002f);
    const uint32_t p_gdn_conv = add_bf16_p(static_cast<size_t>(kGdnQkv) * 4u, 0.25f);
    const uint32_t p_gdn_dt = add_bf16_p(kGdnVHeads, 0.0f);
    const uint32_t p_gdn_alog = add_bf16_p(kGdnVHeads, 0.0f);
    const uint32_t p_gdn_norm = add_bf16_p(128u, 1.0f);
    const uint32_t w_router = add_bf16_w(kExperts, kH, 1u, 0.001f);
    const uint32_t w_sh_gate = add_bf16_w(1u, kH, 1u, 0.0f);
    const uint32_t w_sh_gp = add_bf16_w(kMoeInter, kH, 1u, 0.002f);
    const uint32_t w_sh_up = add_bf16_w(kMoeInter, kH, 1u, 0.002f);
    const uint32_t w_sh_dn = add_bf16_w(kH, kMoeInter, 1u, 0.002f);
    const uint32_t w_exp_g = add_bf16_w(kMoeInter, kH, kExperts, 0.002f);
    const uint32_t w_exp_u = add_bf16_w(kMoeInter, kH, kExperts, 0.002f);
    const uint32_t w_exp_d = add_bf16_w(kH, kMoeInter, kExperts, 0.002f);

    shelf::kernel::Qwen4FlashNextLayerDesc ld{};
    ld.is_gdn = 1u;
    ld.state_index = 0u;
    ld.w_attn_hc_down = w_hc_down;
    ld.w_attn_hc_up = w_hc_up;
    ld.w_attn_hc_inject = w_hc_inj;
    ld.p_attn_hc_norm = p_hc_norm;
    ld.w_attn0 = w_gdn_qkv;
    ld.w_attn1 = w_gdn_z;
    ld.w_attn2 = w_gdn_b;
    ld.w_attn3 = w_gdn_a;
    ld.w_attn4 = w_gdn_out;
    ld.p_attn0 = p_gdn_conv;
    ld.p_attn1 = p_gdn_dt;
    ld.p_attn2 = p_gdn_alog;
    ld.p_attn3 = p_gdn_norm;
    ld.w_mlp_hc_down = w_hc_down;
    ld.w_mlp_hc_up = w_hc_up;
    ld.w_mlp_hc_inject = w_hc_inj;
    ld.p_mlp_hc_norm = p_hc_norm;
    ld.w_router = w_router;
    ld.w_shared_gate = w_sh_gate;
    ld.w_gate_experts = w_exp_g;
    ld.w_up_experts = w_exp_u;
    ld.w_down_experts = w_exp_d;
    ld.w_shared_gate_proj = w_sh_gp;
    ld.w_shared_up_proj = w_sh_up;
    ld.w_shared_down_proj = w_sh_dn;

    auto qsa = ld;
    qsa.is_gdn = 0u;
    qsa.w_attn0 = add_bf16_w(12288u / ranks, kH, 1u, 0.001f);
    qsa.w_attn1 = add_bf16_w(256u, kH, 1u, 0.001f);
    qsa.w_attn2 = add_bf16_w(256u, kH, 1u, 0.002f);
    qsa.w_attn3 = add_bf16_w(kH, 6144u / ranks, 1u, 0.001f);
    qsa.w_attn4 = add_bf16_w(640u, kH, 1u, 0.001f);
    qsa.p_attn0 = qsa.p_attn1 = add_bf16_p(256u, 0.0f);
    qsa.p_attn2 = qsa.p_attn3 = add_bf16_p(128u, 0.0f);
    auto d_qsa = upload_tensor<uint8_t>(
        arena, {sizeof(qsa)},
        std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(&qsa),
                             reinterpret_cast<const uint8_t*>(&qsa) + sizeof(qsa))).release();
    auto d_layers = upload_tensor<uint8_t>(
        arena, {sizeof(ld)},
        std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(&ld),
                             reinterpret_cast<const uint8_t*>(&ld) + sizeof(ld))).release();
    auto d_weights = upload_tensor<uint8_t>(
        arena, {weights.size() * sizeof(rt::WeightSlot)},
        std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(weights.data()),
                             reinterpret_cast<const uint8_t*>(weights.data()) + weights.size() * sizeof(rt::WeightSlot))).release();
    auto d_params = upload_tensor<uint8_t>(
        arena, {params.size() * sizeof(rt::StaticParameterSlot)},
        std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(params.data()),
                             reinterpret_cast<const uint8_t*>(params.data()) + params.size() * sizeof(rt::StaticParameterSlot))).release();

    std::vector<std::pair<uint32_t, bool>> cases{{1u, false}, {1u, true}};
    if (ranks == 2u) {
        for (uint32_t rows = 2u; rows <= 6u; ++rows) cases.emplace_back(rows, false);
    } else {
        cases.emplace_back(4u, false);
        cases.emplace_back(16u, false);
    }
    for (const auto& [m_rows, test_bf16] : cases) {
        constexpr uint32_t initial = UINT32_MAX - 1u;
        auto run_sim = [&](uint32_t prefetch_on, std::vector<uint16_t>& final_out,
                           std::vector<uint32_t>& seq_after) {
            constexpr uint32_t kSelfRank = 1u;
            const size_t inbox_bytes = 4ull * ranks * 64ull * 512ull * sizeof(uint4);
            const size_t flags_elems = 64ull * 4ull * ranks * 16ull;

            std::vector<shelf::gpu::Tensor> inboxes;
            std::vector<shelf::gpu::Tensor> flags;
            for (uint32_t r = 0u; r < ranks; ++r) {
                std::vector<uint16_t> h_in(inbox_bytes / sizeof(uint16_t), 0u);
                if (r == kSelfRank) {

                    for (uint32_t slot : {3u, 0u}) {
                        const uint16_t pv = shelf::f32_to_bf16_rne(slot == 3u ? 0.125f : -0.0625f);
                        for (uint32_t pr = 0u; pr < ranks; ++pr) {
                            if (pr == kSelfRank) continue;
                            for (uint32_t row = 0u; row < m_rows; ++row) {
                                const size_t u4_off =
                                    static_cast<size_t>(slot) * (ranks * 64u * 512u) +
                                    static_cast<size_t>(pr) * (64u * 512u) +
                                    static_cast<size_t>(row) * 512u;
                                for (uint32_t c = 0u; c < kH; ++c) {
                                    h_in[u4_off * 8u + c] = pv;
                                }
                            }
                        }
                    }
                }
                inboxes.push_back(upload_tensor<uint16_t>(arena, {h_in.size()}, h_in).release());

                std::vector<uint32_t> h_fl(flags_elems, 0u);
                if (r == kSelfRank) {
                    for (uint32_t row = 0u; row < m_rows; ++row) {
                        for (uint32_t seq : {UINT32_MAX, 0u}) {
                            const uint32_t slot = seq & 3u;
                            for (uint32_t pr = 0u; pr < ranks; ++pr) {
                                if (pr == kSelfRank) continue;
                                const size_t fidx =
                                    ((static_cast<size_t>(row) * 4u + slot) * ranks + pr) * 16u;
                                h_fl[fidx] = seq;
                            }
                        }
                    }
                }
                flags.push_back(upload_tensor<uint32_t>(arena, {flags_elems}, h_fl).release());
            }
            auto d_seq = upload_tensor<uint32_t>(arena, {64u}, std::vector<uint32_t>(64u, initial)).release();
            auto d_abort = upload_tensor<uint32_t>(arena, {1u}, std::vector<uint32_t>(1u, 0u)).release();
            auto d_toks = upload_tensor<int32_t>(arena, {m_rows}, std::vector<int32_t>(m_rows, 3)).release();
            auto d_pos = upload_tensor<uint32_t>(arena, {m_rows}, std::vector<uint32_t>(m_rows, 0u)).release();
            std::vector<uint32_t> h_slots(m_rows);
            for (uint32_t m = 0u; m < m_rows; ++m) h_slots[m] = m;
            auto d_slots = upload_tensor<uint32_t>(arena, {m_rows}, h_slots).release();
            auto d_final = upload_tensor<uint16_t>(arena, {static_cast<size_t>(m_rows) * kH},
                                                   std::vector<uint16_t>(static_cast<size_t>(m_rows) * kH, 0u)).release();
            auto d_ctrl = upload_tensor<uint8_t>(arena, {sizeof(shelf::kernel::Qwen4FlashNextCtrl)},
                                                 std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4FlashNextCtrl), 0u)).release();
            auto d_vctrl = upload_tensor<uint8_t>(arena, {sizeof(shelf::kernel::Qwen4FlashNextVerifyCtrl)},
                                                  std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4FlashNextVerifyCtrl), 0u)).release();
            const size_t sc_bytes = m_rows == 1u
                ? shelf::kernel::kQwen4FlashNextTotalFixedScratchBytes
                : shelf::kernel::kQwen4FlashNextVerifyTotalFixedScratchBytes;
            auto d_scratch = arena.allocate_aligned(sc_bytes, 256u).release();
            check(hipMemsetAsync(d_scratch.data(), 0, sc_bytes, stream) == hipSuccess, "fg4 sim zero scratch");
            auto d_conv = upload_tensor<uint16_t>(
                arena, {static_cast<size_t>(m_rows) * 3u * kGdnQkv},
                std::vector<uint16_t>(static_cast<size_t>(m_rows) * 3u * kGdnQkv, 0u)).release();
            auto d_rec = upload_tensor<float>(
                arena, {static_cast<size_t>(m_rows) * kGdnVHeads * 128u * 128u},
                std::vector<float>(static_cast<size_t>(m_rows) * kGdnVHeads * 128u * 128u, 0.0f)).release();

            shelf::kernel::Qwen4FlashNextMegakernelArgs args{};
            args.layers = reinterpret_cast<const shelf::kernel::Qwen4FlashNextLayerDesc*>(d_layers.data());
            args.layer_count = 1u;
            args.eps = 1e-6f;
            args.w_embed = w_embed;
            args.w_mixer_down = w_hc_down;
            args.w_mixer_up = w_hc_up;
            args.p_mixer_norm = p_hc_norm;
            args.weights = reinterpret_cast<const rt::WeightSlot*>(d_weights.data());
            args.params = reinterpret_cast<const rt::StaticParameterSlot*>(d_params.data());
            args.token_ids = d_toks.data<int32_t>();
            args.final_hidden_out = d_final.data<shelf::bf16_t>();
            args.positions = d_pos.data<uint32_t>();
            args.slots = d_slots.data<uint32_t>();
            args.kv_dtype = shelf::kernel::KVCacheDType::ROTG4;
            args.tp_size = ranks;
            args.tp_rank = kSelfRank;
            args.gdn_val_heads = kGdnVHeads;
            args.gdn_key_heads = 16u / ranks;
            args.qsa_num_heads = 24u / ranks;
            args.qsa_kv_heads = 1u;
            args.moe_inter = kMoeInter;
            for (uint32_t r = 0u; r < ranks; ++r) {
                args.fg4_inbox[r] = inboxes[r].data<void>();
                args.fg4_flags[r] = flags[r].data<uint32_t>();
            }
            args.fg4_seq = d_seq.data<uint32_t>();
            args.fg4_aborted = d_abort.data<uint32_t>();
            args.prefetch_enabled = prefetch_on;
            args.gdn_state.conv_base = d_conv.data<shelf::bf16_t>();
            args.gdn_state.recurrent_base = d_rec.data<float>();
            args.gdn_state.max_sequences = m_rows;
            args.gdn_state.conv_history_stride = kGdnQkv;
            args.gdn_state.conv_layer_stride = 3ull * kGdnQkv;
            args.gdn_state.conv_slot_stride = 3ull * kGdnQkv;
            args.gdn_state.recurrent_layer_stride = static_cast<uint64_t>(kGdnVHeads) * 128u * 128u;
            args.gdn_state.recurrent_slot_stride = static_cast<uint64_t>(kGdnVHeads) * 128u * 128u;
            args.ctrl = d_ctrl.data<shelf::kernel::Qwen4FlashNextCtrl>();
            args.verify_ctrl = d_vctrl.data<shelf::kernel::Qwen4FlashNextVerifyCtrl>();
            args.scratch = static_cast<uint8_t*>(d_scratch.data());
            args.rows = m_rows;

            constexpr uint16_t guard = 0x55AAu;
            auto kv = upload_tensor<uint16_t>(arena, {1024u}, std::vector<uint16_t>(1024u, guard)).release();
            auto table = upload_tensor<uint32_t>(arena, {2u}, std::vector<uint32_t>(2u, 0u)).release();
            if (test_bf16) {
                args.layers = reinterpret_cast<const shelf::kernel::Qwen4FlashNextLayerDesc*>(d_qsa.data());
                args.kv_dtype = shelf::kernel::KVCacheDType::BF16;
                args.kv_bf16 = {kv.data<shelf::bf16_t>(), kv.data<shelf::bf16_t>() + 512u,
                                1u, 1u, 1u, 1u, 256u, 256u, 256u, 256u};
                args.table = {table.data<uint32_t>(), 1u, 1u};
                args.block_mask = reinterpret_cast<uint8_t*>(table.data<uint32_t>() + 1u);
                args.qsa_max_blocks = 1u;
                args.qsa_top_k = 1u;
            }
            auto bad = args;
            bad.tp_rank = ranks;
            check(shelf::kernel::launch_qwen4_flashnext_megakernel(bad, stream) == hipErrorInvalidValue,
                  "invalid rank rejected at launch");
            bad = args;
            bad.fg4_inbox[0] = static_cast<uint8_t*>(args.fg4_inbox[0]) + 2u;
            check(shelf::kernel::launch_qwen4_flashnext_megakernel(bad, stream) == hipErrorInvalidValue,
                  "misaligned inbox rejected at launch");
            bad = args;
            bad.fg4_flags[0] = nullptr;
            check(shelf::kernel::launch_qwen4_flashnext_verify_megakernel(bad, stream) == hipErrorInvalidValue,
                  "missing peer flag rejected at launch");
            const hipError_t err = m_rows == 1u
                ? shelf::kernel::launch_qwen4_flashnext_megakernel(args, stream)
                : shelf::kernel::launch_qwen4_flashnext_verify_megakernel(args, stream);
            check(err == hipSuccess, "fg4 sim launch");
            check(hipStreamSynchronize(stream) == hipSuccess, "fg4 sim sync");

            if (test_bf16) {
                std::vector<uint16_t> host(1024u);
                check(hipMemcpy(host.data(), kv.data(), host.size() * sizeof(uint16_t),
                                hipMemcpyDeviceToHost) == hipSuccess, "read TP4 BF16 KV");
                for (uint32_t i = 0u; i < host.size(); ++i) {
                    check((host[i] == guard) == (i % 512u >= 256u), "fg4 BF16 KV single head bounds");
                }
            }
            final_out.resize(static_cast<size_t>(m_rows) * kH);
            check(hipMemcpy(final_out.data(), d_final.data(),
                            final_out.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                  "fg4 sim copy out");
            seq_after.resize(m_rows);
            check(hipMemcpy(seq_after.data(), d_seq.data(),
                            m_rows * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess,
                  "fg4 sim copy seq");
            if (prefetch_on == 0u) {
                check(hipMemsetAsync(args.fg4_aborted, 1, sizeof(uint32_t), stream) == hipSuccess,
                      "set abort");
                auto error = upload_tensor<uint32_t>(arena, {1u}, std::vector<uint32_t>(1u, 0u)).release();
                args.error_word = error.data<uint32_t>();
                const auto abort_err = m_rows == 1u
                    ? shelf::kernel::launch_qwen4_flashnext_megakernel(args, stream)
                    : shelf::kernel::launch_qwen4_flashnext_verify_megakernel(args, stream);
                uint32_t word = 0u;
                check(abort_err == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
                      hipMemcpy(&word, args.error_word, sizeof(word), hipMemcpyDeviceToHost) == hipSuccess &&
                      word == static_cast<uint32_t>(rt::ProgramStatus::DISPATCH_FAILED), "fg4 wait abort");
            }
        };

        std::vector<uint16_t> out_pf0, out_pf1;
        std::vector<uint32_t> seq_pf0, seq_pf1;
        run_sim(0u, out_pf0, seq_pf0);
        run_sim(1u, out_pf1, seq_pf1);

        bool seq_ok = true;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            if (seq_pf0[r] != 0u || seq_pf1[r] != 0u) seq_ok = false;
        }
        bool bit_exact = (out_pf0 == out_pf1);
        bool non_zero = std::any_of(out_pf1.begin(), out_pf1.end(), [](uint16_t x) { return x != 0u; });
        std::printf("  TP%u sim M=%u bf16_kv=%d: seq_wrap=%d prefetch_bit_exact=%d non_zero=%d\n",
                    ranks, m_rows, int(test_bf16), int(seq_ok), int(bit_exact), int(non_zero));
        check(seq_ok, "fg4 fg4_seq advanced by 2 per layer");
        check(bit_exact, "fg4 L3 prefetch bit-exact vs prefetch=0");
        check(non_zero, "fg4 output non-zero");
    }
}

}

int main() {
    std::printf("=== Qwen3.8-Flash-Next TP4/TP2/TP1 Persistent Megakernel Unit Tests ===\n");
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    check(hipSetDevice(0) == hipSuccess, "hipSetDevice(0)");
    check(shelf::kernel::qwen4_flashnext_megakernel_supported(),
          "qwen4_flashnext_megakernel_supported on gfx1201");
    check(shelf::kernel::qwen4_flashnext_verify_megakernel_supported(),
          "qwen4_flashnext_verify_megakernel_supported on gfx1201");

    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess,
          "hipStreamCreateWithFlags");

    test_eligibility_and_fallbacks();
    test_e2e_parity_suite(stream);
    for (uint32_t ranks : {2u, 4u}) test_fg4_allreduce_and_prefetch(stream, ranks);

    check(hipStreamDestroy(stream) == hipSuccess, "hipStreamDestroy");
    std::printf("%s (failures=%d)\n", g_ctx.failed == 0 ? "PASS" : "FAIL", g_ctx.failed);
    return g_ctx.failed == 0 ? 0 : 1;
}
