#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/models/qwen4/model/megakernel_dispatch.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/fused/moe/persistent_m1.h>
#include <shelf/kernels/fused/qwen4_35b/megakernel.h>
#include <shelf/kernels/optimized/qsa.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/dflash2/dflash2_tree.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/gdn_spec_history.h>
#include <shelf/runtime/spec_verify_options.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/megakernel_eligibility.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/runtime/exl3_dense_workspace.h>
#include <shelf/runtime/scheduling_types.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace q35 = shelf::runtime;
namespace q4 = shelf::qwen4::exp;
namespace rt = shelf::runtime;
namespace st = shelf::state;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void apply_qwen4_config(shelf::runtime::ExecutorConfig& ec,
                        const shelf::qwen4::Qwen4TextConfig& cfg,
                        const q4::Qwen4ExpRankWeights& weights) {
    ec.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(cfg.attention_head_dim) * cfg.partial_rotary_factor);
    ec.rope.legacy_theta = cfg.rope_theta;
    ec.kv.head_dim = static_cast<std::uint32_t>(cfg.attention_head_dim);
    ec.kv.kv_heads = static_cast<std::uint32_t>(cfg.num_key_value_heads);
    ec.kv.num_attention_layers =
        shelf::qwen35::qwen35_stage_attention_layers(cfg, {});
    ec.gdn_key_heads = static_cast<std::uint32_t>(cfg.linear_num_key_heads);
    if (shelf::qwen4::qwen4_35b_megakernel_capable(cfg, weights)) {
        ec.custom_decode.dispatch_tag = 2u;
        ec.custom_decode.whole_program_dispatch = &shelf::qwen4::try_qwen4_35b_megakernel_single;
        ec.custom_decode.tp_whole_program_dispatch = &shelf::qwen4::try_qwen4_35b_megakernel_tp;
        ec.custom_decode.whole_program_eligible = &shelf::qwen4::qwen4_35b_megakernel_eligible;
        ec.custom_decode.program_fingerprint = &shelf::qwen4::qwen4_35b_megakernel_program_fingerprint;
        ec.custom_decode.graph_compatible = &shelf::qwen4::qwen4_35b_megakernel_graph_compatible;
        ec.custom_decode.destroy_cache = &shelf::qwen4::destroy_qwen4_35b_megakernel_cache_opaque;
        ec.custom_decode.verify_batch_row_budget = &shelf::qwen4::qwen4_35b_verify_batch_row_budget;
        ec.custom_decode.max_decode_graph_requests = shelf::kernel::kQwen4_35bVerifyMaxM;
        ec.custom_decode.require_zero_target_taps = false;
    }
}

shelf::qwen4::Qwen4TextConfig make_qwen4_35b_synthetic_config(uint32_t vocab_size) {
    shelf::qwen4::Qwen4TextConfig config;
    config.declared_model_type = "qwen4_moe";
    config.vocab_size = vocab_size;
    config.hidden_size = 2048u;
    config.num_hidden_layers = 40u;
    config.full_attention_interval = 4u;
    config.linear_num_key_heads = 16u;
    config.linear_num_value_heads = 32u;
    config.linear_key_head_dim = 128u;
    config.linear_value_head_dim = 128u;
    config.linear_conv_kernel_dim = 4u;
    config.num_attention_heads = 16u;
    config.num_key_value_heads = 2u;
    config.attention_head_dim = 256u;
    config.rms_norm_eps = 1e-6f;
    config.rope_theta = 10000000.0f;
    config.partial_rotary_factor = 0.25f;
    config.layer_types.resize(40u);
    for (size_t i = 0; i < 40u; ++i) config.layer_types[i] = (i % 4u == 3u) ? 1 : 0;
    config.hc_count = 4u;
    config.hc_lowrank = 256u;
    config.ffn.num_experts = 256u;
    config.ffn.num_experts_per_tok = 8u;
    config.ffn.moe_intermediate_size = 512u;
    config.ffn.shared_expert_intermediate_size = 512u;
    config.ple.layer_ids = {2u};
    config.ple.embed_dim = 2048u;
    config.ple.ngram_size = 3u;
    config.ple.heads_per_ngram = 8u;
    config.ple.conv_kernel_size = 4u;
    config.indexer.n_heads = 4u;
    config.indexer.kv_heads = 1u;
    config.indexer.head_dim = 128u;
    config.indexer.budget = 2048u;
    config.indexer.compress_ratio = 4u;
    config.output_gate_type = "sigmoid";
    return config;
}

template <typename T>
shelf::Result<shelf::gpu::Tensor> upload_tensor(shelf::gpu::GpuArena& arena,
                                                const std::vector<size_t>& shape,
                                                const std::vector<T>& host) {
    size_t elems = 1u;
    for (size_t d : shape) elems *= d;
    if (host.size() != elems) {
        return shelf::Status::invalid_argument("host size mismatch", __FILE__, __LINE__);
    }
    std::vector<size_t> strides(shape.size(), 1u);
    for (size_t i = shape.size(); i > 1u; --i) {
        strides[i - 2u] = strides[i - 1u] * shape[i - 1u];
    }
    auto view = arena.allocate_aligned(elems * sizeof(T), 256u);
    if (!view.ok()) return view.status();
    auto t = shelf::gpu::Tensor::create<T>(view.value(), shape, strides);
    if (!t.ok()) return t.status();
    if (hipMemcpy(t.value().template data<void>(), host.data(), elems * sizeof(T), hipMemcpyHostToDevice) !=
        hipSuccess) {
        return shelf::Status::hip_error("upload_tensor hipMemcpy", "copy failed", __FILE__, __LINE__);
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
        const float v = offset + (float(int32_t(rng() % 2001u) - 1000) * scale);
        host[i] = shelf::f32_to_bf16_rne(v);
    }
    return upload_tensor<uint16_t>(arena, shape, host).release();
}

shelf::weights::MatrixWeight make_bf16_matrix_gpu(shelf::gpu::GpuArena& arena,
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

shelf::weights::MatrixWeight make_int8_w32_matrix_gpu(shelf::gpu::GpuArena& arena,
                                                       uint32_t rows, uint32_t cols,
                                                       std::mt19937& rng) {
    shelf::weights::MatrixWeight w;
    w.quant_spec = shelf::quantization::QuantSpecId::BF16_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
    w.encoding = shelf::weights::MatrixEncoding::Int8W32;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = 1u;
    w.codes_row_stride_bytes = cols;
    w.scale_row_stride_bytes = (cols / 32u) * 2u;
    std::vector<uint8_t> codes_host(static_cast<size_t>(rows) * cols);
    std::vector<uint16_t> scales_host(static_cast<size_t>(rows) * (cols / 32u));
    constexpr uint16_t kPow2Fp16[3] = {0x1400u, 0x1800u, 0x1C00u};  // 2^-10, 2^-9, 2^-8
    for (size_t i = 0; i < codes_host.size(); ++i) {
        const int8_t q = static_cast<int8_t>(int32_t(rng() % 201u) - 100);
        codes_host[i] = static_cast<uint8_t>(q);
    }
    for (size_t i = 0; i < scales_host.size(); ++i) {
        scales_host[i] = kPow2Fp16[rng() % 3u];
    }
    w.codes = upload_tensor<uint8_t>(arena, {rows, cols}, codes_host).release();
    w.scales = upload_tensor<uint16_t>(arena, {rows, cols / 32u}, scales_host).release();
    return w;
}

shelf::weights::MatrixWeight make_exl3_matrix_gpu(shelf::gpu::GpuArena& arena,
                                                   uint32_t rows, uint32_t cols,
                                                   uint32_t experts, uint32_t ka, bool half,
                                                   std::mt19937& rng, float svh_scale) {
    shelf::weights::MatrixWeight w;
    w.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::EXL3_MUL24_INT8_W8A8_F32_BF16;
    w.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.preshuffled = false;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = experts;
    w.exl3_ka = ka;
    w.exl3_half = half;
    const uint32_t rate_x2 = 2u * ka + (half ? 1u : 0u);
    const size_t words_per_exp = static_cast<size_t>(rows) * cols * rate_x2 / 64u;
    const size_t total_words = static_cast<size_t>(experts) * words_per_exp;
    // Populate deterministic trellis words fast by filling a small seed chunk and repeating across experts.
    std::vector<uint32_t> pattern(std::min<size_t>(words_per_exp, 65536u));
    for (auto& x : pattern) x = rng();
    auto codes_view = arena.allocate_aligned(total_words * sizeof(uint32_t), 256u).release();
    auto codes_t = shelf::gpu::Tensor::create<uint32_t>(
        codes_view, {experts, cols / 16u, rows / 16u, 4u * rate_x2},
        {(words_per_exp), (rows / 16u) * 4u * rate_x2, 4u * rate_x2, 1u}).release();
    std::vector<uint32_t> one_expert(words_per_exp);
    for (size_t i = 0; i < words_per_exp; ++i) one_expert[i] = pattern[i % pattern.size()];
    uint32_t* dst_codes = codes_t.data<uint32_t>();
    check(hipMemcpy(dst_codes, one_expert.data(), words_per_exp * sizeof(uint32_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload expert trellis seed");
    for (uint32_t e = 1u; e < experts; ++e) {
        check(hipMemcpyDtoD(dst_codes + static_cast<size_t>(e) * words_per_exp,
                            dst_codes, words_per_exp * sizeof(uint32_t)) == hipSuccess,
              "clone expert trellis");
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
    w.codes_row_stride_bytes = static_cast<uint32_t>((rows / 16u) * 4u * rate_x2 * sizeof(uint32_t));
    w.exl3_suh = upload_tensor<uint16_t>(arena, {experts, cols}, suh).release();
    w.exl3_svh = upload_tensor<uint16_t>(arena, {experts, rows}, svh).release();
    w.exl3_marker = upload_tensor<uint32_t>(arena, {experts, 1u}, marker).release();
    if (experts > 1u) {
        w.codes_batch_stride_bytes = words_per_exp * sizeof(uint32_t);
        w.exl3_suh_batch_stride_bytes = static_cast<uint64_t>(cols) * sizeof(uint16_t);
        w.exl3_svh_batch_stride_bytes = static_cast<uint64_t>(rows) * sizeof(uint16_t);
        w.exl3_marker_batch_stride_bytes = sizeof(uint32_t);
    }
    return w;
}

shelf::weights::MatrixWeight make_mixed_exl3_grouped_gpu(shelf::gpu::GpuArena& arena,
                                                         uint32_t rows, uint32_t cols,
                                                         uint32_t experts,
                                                         std::mt19937& rng, float svh_scale) {
    shelf::weights::MatrixWeight w;
    w.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::EXL3_MUL24_INT8_W8A8_F32_BF16;
    w.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.preshuffled = false;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = experts;
    w.exl3_ka = 0u;
    w.exl3_half = false;

    const size_t tiles_per_exp = static_cast<size_t>(cols / 16u) * (rows / 16u);
    std::vector<shelf::quantization::exl3::RateBlock> table(experts + 1u);
    uint64_t total_words = 0u;
    for (uint32_t e = 0u; e < experts; ++e) {
        const uint32_t rate_x2 = (e & 1u) == 0u ? 8u : 6u;
        table[e].word_offset = total_words;
        table[e].rate_x2 = rate_x2;
        total_words += tiles_per_exp * 4u * rate_x2;
    }
    table[experts].word_offset = total_words;
    table[experts].rate_x2 = 0u;

    const size_t bytes = static_cast<size_t>(total_words) * sizeof(uint32_t);
    auto codes_view = arena.allocate_aligned(bytes, 256u).release();
    auto codes_t = shelf::gpu::Tensor::create<uint8_t>(codes_view, {bytes}, {1u}).release();

    const size_t words_r8 = tiles_per_exp * 4u * 8u;
    const size_t words_r6 = tiles_per_exp * 4u * 6u;
    std::vector<uint32_t> seed_r8(words_r8), seed_r6(words_r6);
    for (size_t i = 0u; i < 4096u && i < words_r8; ++i) seed_r8[i] = rng();
    for (size_t i = 4096u; i < words_r8; ++i) seed_r8[i] = seed_r8[i % 4096u];
    for (size_t i = 0u; i < 4096u && i < words_r6; ++i) seed_r6[i] = rng();
    for (size_t i = 4096u; i < words_r6; ++i) seed_r6[i] = seed_r6[i % 4096u];

    auto d_seed_r8 = upload_tensor<uint32_t>(arena, {words_r8}, seed_r8).release();
    auto d_seed_r6 = upload_tensor<uint32_t>(arena, {words_r6}, seed_r6).release();
    uint32_t* dst = reinterpret_cast<uint32_t*>(codes_t.data<uint8_t>());
    for (uint32_t e = 0u; e < experts; ++e) {
        const uint32_t* src = (table[e].rate_x2 == 8u) ? d_seed_r8.data<uint32_t>() : d_seed_r6.data<uint32_t>();
        const size_t wcount = tiles_per_exp * 4u * table[e].rate_x2;
        check(hipMemcpy(dst + table[e].word_offset, src, wcount * sizeof(uint32_t),
                        hipMemcpyDeviceToDevice) == hipSuccess,
              "copy mixed grouped expert trellis");
    }

    const size_t meta_bytes = table.size() * sizeof(shelf::quantization::exl3::RateBlock);
    auto meta_view = arena.allocate_aligned(meta_bytes, 256u).release();
    auto meta_t = shelf::gpu::Tensor::create<uint8_t>(meta_view, {meta_bytes}, {1u}).release();
    check(hipMemcpy(meta_t.data<void>(), table.data(), meta_bytes, hipMemcpyHostToDevice) == hipSuccess,
          "upload mixed rate_blocks");

    std::vector<uint16_t> suh(static_cast<size_t>(experts) * cols);
    std::vector<uint16_t> svh(static_cast<size_t>(experts) * rows);
    for (auto& s : suh) s = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    for (auto& s : svh) {
        const float mag = svh_scale * (0.5f + static_cast<float>(rng() % 1001u) * 0.001f);
        const float val = (rng() & 1u) ? mag : -mag;
        s = static_cast<uint16_t>(__half_as_ushort(__float2half(val)));
    }
    std::vector<uint32_t> marker(experts, shelf::quantization::exl3::kExl3Mul24Multiplier);
    w.codes = codes_t;
    w.exl3_rate_blocks = meta_t;
    w.exl3_suh = upload_tensor<uint16_t>(arena, {experts, cols}, suh).release();
    w.exl3_svh = upload_tensor<uint16_t>(arena, {experts, rows}, svh).release();
    w.exl3_marker = upload_tensor<uint32_t>(arena, {experts, 1u}, marker).release();
    w.codes_batch_stride_bytes = 0u;
    w.codes_row_stride_bytes = 0u;
    w.exl3_suh_batch_stride_bytes = static_cast<uint64_t>(cols) * sizeof(uint16_t);
    w.exl3_svh_batch_stride_bytes = static_cast<uint64_t>(rows) * sizeof(uint16_t);
    w.exl3_marker_batch_stride_bytes = sizeof(uint32_t);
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

rt::ScheduledBatch make_batch(st::PagedSequenceState& seq,
                              std::vector<rt::ScheduledRequest>& requests,
                              const std::vector<int32_t>& tokens) {
    rt::ScheduledRequest req;
    req.sequence = &seq;
    req.handle = seq.request_handle();
    req.execution_class = tokens.size() == 1u ? rt::ExecutionClass::DECODE
                                              : rt::ExecutionClass::PREFILL;
    req.token_begin = 0u;
    req.num_tokens = static_cast<uint32_t>(tokens.size());
    req.prefix_tokens = seq.position;
    req.compute_logits = true;
    req.sample = false;
    req.num_output_rows = 1u;
    requests.clear();
    requests.push_back(req);

    rt::ScheduledBatch batch;
    batch.token_ids = tokens.data();
    batch.token_ids_location = rt::TokenIdsLocation::Host;
    batch.requests = requests;
    batch.num_tokens = static_cast<uint32_t>(tokens.size());
    batch.num_requests = 1u;
    batch.num_decode_requests = tokens.size() == 1u ? 1u : 0u;
    batch.num_verify_requests = 0u;
    batch.num_prefill_requests = tokens.size() == 1u ? 0u : 1u;
    return batch;
}

void build_synthetic_weights(shelf::gpu::GpuArena& arena,
                             const shelf::qwen4::Qwen4TextConfig& cfg,
                             uint32_t exl3_ka, bool exl3_half,
                             q4::Qwen4ExpRankWeights& weights,
                             std::mt19937& rng,
                             bool mixed_grouped_exl3 = false) {
    const uint32_t H = cfg.hidden_size;      // 2048
    const uint32_t W = cfg.hc_count * H;     // 8192
    const uint32_t L = cfg.hc_lowrank;       // 256
    const uint32_t gdn_key = 16u * 128u;
    const uint32_t gdn_val = 32u * 128u;
    const uint32_t gdn_conv = 2u * gdn_key + gdn_val;  // 8192
    const uint32_t q_feat = 16u * 256u;                // 4096
    const uint32_t kv_feat = 2u * 256u;                // 512

    weights.embed_tokens = make_bf16_matrix_gpu(arena, cfg.vocab_size, H, rng, 0.0005f);
    weights.lm_head = make_exl3_matrix_gpu(arena, cfg.vocab_size, H, 1u, exl3_ka, exl3_half, rng, 0.005f);

    auto make_hc = [&]() {
        q4::Qwen4ExpHyperConnectionWeights hc;
        hc.hc_norm = make_bf16_gpu(arena, {W}, rng, 0.0001f);
        hc.input_mix_down = make_exl3_matrix_gpu(arena, L, W, 1u, exl3_ka, exl3_half, rng, 0.004f);
        hc.input_mix_up = make_exl3_matrix_gpu(arena, W, L, 1u, exl3_ka, exl3_half, rng, 0.004f);
        hc.block_inject = make_bf16_matrix_gpu(arena, cfg.hc_count, W, rng, 0.0002f);
        return hc;
    };

    weights.mixer.hc_norm = make_bf16_gpu(arena, {W}, rng, 0.0001f);
    weights.mixer.input_mix_down = make_exl3_matrix_gpu(arena, L, W, 1u, exl3_ka, exl3_half, rng, 0.004f);
    weights.mixer.input_mix_up = make_exl3_matrix_gpu(arena, W, L, 1u, exl3_ka, exl3_half, rng, 0.004f);

    // Share one 256-expert bank + one GDN bank + one QSA bank across all 40 layers so full 40L fits in < 1.5 GiB!
    const auto shared_gate_exp = mixed_grouped_exl3
        ? make_mixed_exl3_grouped_gpu(arena, 512u, H, 256u, rng, 0.003f)
        : make_exl3_matrix_gpu(arena, 512u, H, 256u, exl3_ka, exl3_half, rng, 0.003f);
    const auto shared_up_exp = mixed_grouped_exl3
        ? make_mixed_exl3_grouped_gpu(arena, 512u, H, 256u, rng, 0.003f)
        : make_exl3_matrix_gpu(arena, 512u, H, 256u, exl3_ka, exl3_half, rng, 0.003f);
    const auto shared_down_exp = mixed_grouped_exl3
        ? make_mixed_exl3_grouped_gpu(arena, H, 512u, 256u, rng, 0.003f)
        : make_exl3_matrix_gpu(arena, H, 512u, 256u, exl3_ka, exl3_half, rng, 0.003f);
    const auto sh_gate_proj = make_exl3_matrix_gpu(arena, 512u, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto sh_up_proj = make_exl3_matrix_gpu(arena, 512u, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto sh_down_proj = make_exl3_matrix_gpu(arena, H, 512u, 1u, exl3_ka, exl3_half, rng, 0.004f);

    const auto gdn_qkv = make_exl3_matrix_gpu(arena, gdn_conv, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto gdn_z = make_exl3_matrix_gpu(arena, gdn_val, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto gdn_b = make_bf16_matrix_gpu(arena, 32u, H, rng, 0.0004f);
    const auto gdn_a = make_bf16_matrix_gpu(arena, 32u, H, rng, 0.0004f);
    const auto gdn_out = make_exl3_matrix_gpu(arena, H, gdn_val, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto gdn_conv1d = make_bf16_gpu(arena, {gdn_conv, 4u}, rng, 0.0005f);
    const auto gdn_norm = make_bf16_gpu(arena, {128u}, rng, 0.0001f, 1.0f);
    const auto gdn_dt = make_bf16_gpu(arena, {32u}, rng, 0.0005f);
    const auto gdn_alog = make_bf16_gpu(arena, {32u}, rng, 0.0005f, -1.0f);

    const auto qsa_q = make_exl3_matrix_gpu(arena, 2u * q_feat, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto qsa_k = make_exl3_matrix_gpu(arena, kv_feat, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto qsa_v = make_exl3_matrix_gpu(arena, kv_feat, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto qsa_o = make_exl3_matrix_gpu(arena, H, q_feat, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto qsa_idx_qk = make_exl3_matrix_gpu(arena, 5u * 128u, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
    const auto qsa_q_norm = make_bf16_gpu(arena, {256u}, rng, 0.0001f);
    const auto qsa_k_norm = make_bf16_gpu(arena, {256u}, rng, 0.0001f);
    const auto qsa_iq_norm = make_bf16_gpu(arena, {128u}, rng, 0.0001f);
    const auto qsa_ik_norm = make_bf16_gpu(arena, {128u}, rng, 0.0001f);

    const auto shared_hc = make_hc();
    const auto shared_router = make_bf16_matrix_gpu(arena, 256u, H, rng, 0.001f);
    const auto shared_sg = make_bf16_matrix_gpu(arena, 1u, H, rng, 0.001f);

    weights.layers.resize(40u);
    weights.ffn.resize(40u);
    for (uint32_t li = 0u; li < 40u; ++li) {
        auto& l = weights.layers[li];
        l.attn_hyper_connection = shared_hc;
        l.mlp_hyper_connection = shared_hc;
        l.attention.is_gdn = (li % 4u) != 3u;
        if (l.attention.is_gdn) {
            l.attention.in_proj_qkv = gdn_qkv;
            l.attention.in_proj_z = gdn_z;
            l.attention.in_proj_b = gdn_b;
            l.attention.in_proj_a = gdn_a;
            l.attention.out_proj = gdn_out;
            l.attention.conv1d = gdn_conv1d;
            l.attention.norm = gdn_norm;
            l.attention.dt_bias = gdn_dt;
            l.attention.a_log = gdn_alog;
        } else {
            l.attention.q_proj = qsa_q;
            l.attention.k_proj = qsa_k;
            l.attention.v_proj = qsa_v;
            l.attention.o_proj = qsa_o;
            l.attention.index_qk_proj = qsa_idx_qk;
            l.attention.q_norm = qsa_q_norm;
            l.attention.k_norm = qsa_k_norm;
            l.attention.index_q_layernorm = qsa_iq_norm;
            l.attention.index_k_layernorm = qsa_ik_norm;
        }
        auto& f = weights.ffn[li];
        f.router = shared_router;
        f.shared_gate = shared_sg;
        f.shared_gate_proj = sh_gate_proj;
        f.shared_up_proj = sh_up_proj;
        f.shared_down_proj = sh_down_proj;
        f.gate_experts = shared_gate_exp;
        f.up_experts = shared_up_exp;
        f.down_experts = shared_down_exp;
        f.experts = {256u, 256u, 0u};
        f.gate_experts_host = make_empty_host(512u, H);
        f.up_experts_host = make_empty_host(512u, H);
        f.down_experts_host = make_empty_host(H, 512u);

        if (cfg.layer_has_ple(li)) {
            l.ple.present = true;
            l.ple.key_proj = make_exl3_matrix_gpu(arena, W, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
            l.ple.value_proj = make_exl3_matrix_gpu(arena, H, H, 1u, exl3_ka, exl3_half, rng, 0.004f);
            l.ple.norm_key = make_bf16_gpu(arena, {W}, rng, 0.0001f);
            l.ple.norm_query = make_bf16_gpu(arena, {W}, rng, 0.0001f);
            l.ple.norm_conv = make_bf16_gpu(arena, {W}, rng, 0.0001f);
            l.ple.conv1d = make_bf16_gpu(arena, {W, 4u}, rng, 0.0005f);
        }
    }
}

void run_parity_suite(const char* tag,
                      uint32_t exl3_ka, bool exl3_half,
                      shelf::kernel::KVCacheDType kv_dtype,
                      shelf::kernel::RotG4KVCacheFormat rot_fmt,
                      bool measure_perf,
                      hipStream_t stream,
                      bool mixed_grouped_exl3 = false,
                      float rope_attention_factor = 1.0f,
                      bool use_alt_rope_positions = false,
                      float rms_norm_eps = 1e-6f) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    auto cfg = make_qwen4_35b_synthetic_config(kVocab);
    cfg.rms_norm_eps = rms_norm_eps;

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "GpuArena::create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(42u + exl3_ka * 10u + static_cast<uint32_t>(kv_dtype) +
                     (mixed_grouped_exl3 ? 1000u : 0u));
    build_synthetic_weights(arena, cfg, exl3_ka, exl3_half, weights, rng, mixed_grouped_exl3);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    lopts.rope_attention_factor = rope_attention_factor;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "lower_qwen4_to_primitives");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_mode = [&](bool enable_mega, std::vector<std::vector<float>>& step_logits,
                        std::vector<uint16_t>& qsa_pooled_out,
                        uint64_t& decode_launches, double& decode_ms) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);

        auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        check(slots.ok() && gdn.ok() && kv.ok(), "create state pools");
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "create_paged_sequence_state");

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 8u;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), arena, ec);
        if (!ex_res.ok()) {
            std::fprintf(stderr, "FAIL create_executor (%s mega=%d): %s\n",
                         tag, int(enable_mega), ex_res.status().message().c_str());
            ++g_failures;
            return;
        }
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.013f * float((tok * 17 + c) % 251));
                    out[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        // Prefill 4 prompt tokens (crosses QSA compress_ratio=4 boundary)
        std::vector<rt::ScheduledRequest> reqs;
        const std::vector<int32_t> prompt{11, 27, 45, 89};
        auto pr = q35::execute_batch(ex, make_batch(seq.value(), reqs, prompt), stream);
        check(pr.ok(), "prefill execute_batch");
        if (!pr.ok()) {
            std::fprintf(stderr, "  err: %s\n", pr.status().message().c_str());
            return;
        }

        // 6 decode steps (crossing next compress_ratio=4 & page boundaries)
        step_logits.resize(6u);
        decode_launches = 0u;
        std::vector<uint32_t> host_rp(1u, 0u);
        auto dev_rp_res = upload_tensor<uint32_t>(arena, {1u}, host_rp);
        check(dev_rp_res.ok(), "alloc dev_rope_pos");
        auto dev_rp = dev_rp_res.release();

        for (uint32_t step = 0u; step < 6u; ++step) {
            const std::vector<int32_t> tok{static_cast<int32_t>(100 + step * 7)};
            if (step == 0u) shelf::execution::perf_stats_reset();
            q35::ExecuteBatchOptions opts{};
            if (use_alt_rope_positions) {
                host_rp[0] = seq.value().position + 17u;
                check(hipMemcpy(dev_rp.data<uint32_t>(), host_rp.data(), sizeof(uint32_t),
                                hipMemcpyHostToDevice) == hipSuccess,
                      "upload rope_positions");
                opts.rope_positions = dev_rp.data<uint32_t>();
            }
            auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok), stream, opts);
            check(dr.ok(), "decode execute_batch");
            if (!dr.ok()) {
                std::fprintf(stderr, "  decode step %u err: %s\n", step, dr.status().message().c_str());
                (void)st::release_paged_sequence_state(seq.value(), stream);
                (void)q35::executor_shutdown(ex);
                return;
            }
            if (step == 0u) {
                decode_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
            }
            step_logits[step].resize(kVocab);
            check(hipMemcpy(step_logits[step].data(), dr.value().logits.data(),
                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "copy logits");
        }

        const auto& qsa_view = ex.host_model_state.qsa;
        const uint32_t seq_slot = seq.value().request_handle().slot;
        if (qsa_view.pooled_base != nullptr && qsa_view.max_blocks >= 2u) {
            qsa_pooled_out.resize(10u * 2u * 128u);
            for (uint32_t l = 0u; l < 10u; ++l) {
                const shelf::bf16_t* src = qsa_view.pooled_base +
                    static_cast<size_t>(seq_slot) * qsa_view.pooled_slot_stride +
                    static_cast<size_t>(l) * qsa_view.pooled_layer_stride;
                check(hipMemcpy(qsa_pooled_out.data() + static_cast<size_t>(l) * 256u, src,
                                256u * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                      "copy qsa pooled keys");
            }
        }

        decode_ms = 0.0;
        if (measure_perf) {
            constexpr uint32_t kPerfIters = 16u;
            check(hipStreamSynchronize(stream) == hipSuccess, "sync before bench");
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t it = 0u; it < kPerfIters; ++it) {
                const std::vector<int32_t> tok{static_cast<int32_t>(200 + it)};
                auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok), stream);
                check(dr.ok(), "bench execute_batch");
            }
            check(hipStreamSynchronize(stream) == hipSuccess, "sync after bench");
            decode_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count() /
                        double(kPerfIters);
        }
        (void)st::release_paged_sequence_state(seq.value(), stream);
        (void)q35::executor_shutdown(ex);
    };

    std::vector<std::vector<float>> ref_logits, mega_logits;
    std::vector<uint16_t> ref_pooled, mega_pooled;
    uint64_t ref_launches = 0u, mega_launches = 0u;
    double ref_ms = 0.0, mega_ms = 0.0;
    run_mode(false, ref_logits, ref_pooled, ref_launches, ref_ms);
    run_mode(true, mega_logits, mega_pooled, mega_launches, mega_ms);

    if (!ref_pooled.empty() && ref_pooled.size() == mega_pooled.size()) {
        double max_pool_diff = 0.0, pdot = 0.0, pna = 0.0, pnb = 0.0;
        for (size_t i = 0u; i < ref_pooled.size(); ++i) {
            const float a = __bfloat162float(__ushort_as_bfloat16(ref_pooled[i]));
            const float b = __bfloat162float(__ushort_as_bfloat16(mega_pooled[i]));
            max_pool_diff = std::max(max_pool_diff, std::abs(double(a) - double(b)));
            pdot += double(a) * double(b);
            pna += double(a) * double(a);
            pnb += double(b) * double(b);
        }
        const double pcos = (pna > 0.0 && pnb > 0.0) ? pdot / (std::sqrt(pna) * std::sqrt(pnb)) : 0.0;
        std::printf("[%s] QSA pooled keys cos=%.7f max_abs_diff=%.6f\n", tag, pcos, max_pool_diff);
        check(pcos >= 0.9998 && max_pool_diff <= 0.1, "QSA pooled keys match reference");
    }

    std::printf("[%s] launches/step: std=%llu mega=%llu\n", tag,
                static_cast<unsigned long long>(ref_launches),
                static_cast<unsigned long long>(mega_launches));
    check(mega_launches > 0u && mega_launches <= 8u, "megakernel reduced launch count <= 8/step");
    check(ref_launches > 500u, "standard path emits >500 launches/step");
    if (measure_perf && mega_ms > 0.0 && ref_ms > 0.0) {
        std::printf("[%s] B=1 decode latency: std=%.3f ms/tok (%.1f tok/s), mega=%.3f ms/tok (%.1f tok/s), speedup=%.2fx\n",
                    tag, ref_ms, 1000.0 / ref_ms, mega_ms, 1000.0 / mega_ms, ref_ms / mega_ms);
    }

    for (size_t s = 0u; s < ref_logits.size() && s < mega_logits.size(); ++s) {
        if (ref_logits[s].size() < kVocab || mega_logits[s].size() < kVocab) continue;
        double max_abs = 0.0, dot = 0.0, n_ref = 0.0, n_mega = 0.0, l2_diff = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        bool finite = true;
        for (size_t i = 0u; i < kVocab; ++i) {
            const float a = ref_logits[s][i];
            const float b = mega_logits[s][i];
            if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
            const double d = double(a) - double(b);
            max_abs = std::max(max_abs, std::abs(d));
            l2_diff += d * d;
            dot += double(a) * double(b);
            n_ref += double(a) * double(a);
            n_mega += double(b) * double(b);
            if (a > ref_logits[s][arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (b > mega_logits[s][arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (n_ref > 0.0 && n_mega > 0.0) ? dot / (std::sqrt(n_ref) * std::sqrt(n_mega)) : 0.0;
        std::printf("[%s] step=%zu max_abs=%.6f rms_ref=%.6f rms_diff=%.6f cos=%.7f top1=(%u,%u)\n",
                    tag, s, max_abs, std::sqrt(n_ref / double(kVocab)),
                    std::sqrt(l2_diff / double(kVocab)), cos_sim, arg_ref, arg_mega);
        check(finite, "logits finite");
        check(cos_sim >= (use_alt_rope_positions ? 0.9997 : 0.9998), "cosine similarity >= threshold");
        check(max_abs <= 0.05, "max_abs_diff <= 0.05");
        if (!use_alt_rope_positions) {
            check(arg_ref == arg_mega, "top1 token matches reference");
        }
    }
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN35_PERF_STATS");
}

void test_eligibility_contract() {
    shelf::execution::HostExecutionContext ctx{};
    ctx.role = rt::ExecutionRole::Decode;
    ctx.actual_rows = 1u;
    ctx.num_requests = 1u;
    ctx.num_decode_requests = 1u;
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);

    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx),
          "shape-only gate accepts a decode batch");

    setenv("SHELF_QWEN4_35B_MEGAKERNEL", "0", 1);
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "env=0 disables megakernel");
    setenv("SHELF_QWEN4_35B_MEGAKERNEL", "1", 1);
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "env=1 enables megakernel");

    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "ROTG4 KV accepted");

    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::FP8_E4M3);
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "FP8 KV rejected");
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);

    ctx.actual_rows = 2u;
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=2 mismatched num_requests rejected");
    ctx.num_requests = 2u;
    ctx.num_decode_requests = 2u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=2 BatchDecode accepted");
    setenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL", "0", 1);
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=2 disabled when batch env=0");
    unsetenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL");
    ctx.actual_rows = 7u;
    ctx.num_requests = 7u;
    ctx.num_decode_requests = 7u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=7 BF16 BatchDecode accepted");
    ctx.actual_rows = 8u;
    ctx.num_requests = 8u;
    ctx.num_decode_requests = 8u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=8 BF16 BatchDecode accepted");
    ctx.actual_rows = 16u;
    ctx.num_requests = 16u;
    ctx.num_decode_requests = 16u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=16 BF16 BatchDecode accepted");
    ctx.actual_rows = 17u;
    ctx.num_requests = 17u;
    ctx.num_decode_requests = 17u;
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=17 BF16 rejected");
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
    ctx.actual_rows = 16u;
    ctx.num_requests = 16u;
    ctx.num_decode_requests = 16u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=16 ROTG4 BatchDecode accepted");
    ctx.actual_rows = 17u;
    ctx.num_requests = 17u;
    ctx.num_decode_requests = 17u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=17 ROTG4 BatchDecode accepted");
    ctx.actual_rows = 64u;
    ctx.num_requests = 64u;
    ctx.num_decode_requests = 64u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=64 ROTG4 BatchDecode accepted");
    ctx.actual_rows = 65u;
    ctx.num_requests = 65u;
    ctx.num_decode_requests = 65u;
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=65 ROTG4 BatchDecode rejected");
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);
    ctx.actual_rows = 1u;
    ctx.num_requests = 1u;
    ctx.num_decode_requests = 1u;

    ctx.role = rt::ExecutionRole::Prefill;
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "Prefill rejected");
    ctx.role = rt::ExecutionRole::Decode;

    setenv("SHELF_QWEN35_KERNEL_MODE", "correctness", 1);
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx),
          "SHELF_QWEN35_KERNEL_MODE=correctness disables megakernel");
    unsetenv("SHELF_QWEN35_KERNEL_MODE");

    {
        int dummy = 1;
        auto* fake_bf16 = reinterpret_cast<shelf::bf16_t*>(&dummy);
        auto* fake_u32 = reinterpret_cast<uint32_t*>(&dummy);
        auto* fake_i32 = reinterpret_cast<int32_t*>(&dummy);
        auto* fake_f32 = reinterpret_cast<float*>(&dummy);

        shelf::execution::HostExecutionContext hctx = ctx;
        hctx.spec.gdn_spec_history.conv_history = fake_bf16;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "GDN conv_history disables megakernel");
        hctx = ctx;
        hctx.spec.gdn_spec_history.capture_rows = 1u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "GDN capture_rows disables megakernel");
        hctx = ctx;
        hctx.spec.gdn_compact.delta = fake_f32;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "GDN compact log disables megakernel");
        hctx = ctx;
        hctx.spec.qsa_spec_history.partial = fake_bf16;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "QSA spec_history disables megakernel");
        hctx = ctx;
        hctx.spec.qsa_replay.row_map = fake_i32;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "QSA replay disables megakernel");
        hctx = ctx;
        hctx.spec.ple_conv_history.store = fake_bf16;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "PLE conv_history disables megakernel");
        hctx = ctx;
        hctx.external_output_count = 4u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "external_output_count=4 eligible");
        hctx.external_output_count = 5u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "external_output_count=5 (wide hidden) eligible");
        hctx.external_output_count = 4u + shelf::kernel::kQwen4_35bMaxTaps + 1u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "external_output_count=13 (8 taps + wide hidden) eligible");
        hctx.external_output_count = 4u + shelf::kernel::kQwen4_35bMaxTaps + 2u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "external_output_count=14 rejected");
        hctx.external_output_count = 4u;
        hctx.prefix_capture_count = 1u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "prefix_capture_count!=0 disables megakernel");
        (void)fake_u32;
    }

    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");

    {
        int dummy = 1;
        auto* fake_bf16 = reinterpret_cast<shelf::bf16_t*>(&dummy);
        auto* fake_u32 = reinterpret_cast<uint32_t*>(&dummy);
        auto* fake_f32 = reinterpret_cast<float*>(&dummy);

        shelf::execution::HostExecutionContext vctx{};
        vctx.role = rt::ExecutionRole::Verify;
        vctx.actual_rows = 3u;
        vctx.num_requests = 1u;
        vctx.num_decode_requests = 0u;
        vctx.num_verify_requests = 1u;
        vctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);
        vctx.spec.gdn_compact.defer_state_store = 1u;
        vctx.spec.gdn_compact.delta = fake_f32;
        vctx.spec.gdn_compact.k = fake_f32;
        vctx.spec.gdn_compact.a = fake_f32;
        vctx.spec.gdn_spec_history.conv_history = fake_bf16;
        vctx.spec.gdn_spec_history.capture_rows = 2u;
        vctx.spec.ple_conv_history.store = fake_bf16;
        vctx.spec.ple_conv_history.rows = 3u;
        vctx.spec.qsa_spec_history.partial = fake_bf16;
        vctx.spec.qsa_spec_history.counts = fake_u32;
        vctx.spec.qsa_spec_history.rows = 3u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "verify M=3 defer=1 accepted");

        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", "0", 1);
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "verify env=0 disables verify megakernel");
        unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");

        vctx.actual_rows = 8u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify BF16 single M=8 accepted");
        vctx.num_requests = 2u;
        vctx.num_verify_requests = 2u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify BF16 multi M=8 accepted");
        vctx.num_requests = 4u;
        vctx.num_verify_requests = 4u;
        vctx.actual_rows = 16u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify BF16 multi M=16 rejected");
        vctx.num_requests = 1u;
        vctx.num_verify_requests = 1u;
        vctx.actual_rows = 9u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify BF16 single M=9 rejected");
        vctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
        vctx.actual_rows = 16u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify ROTG4 M=16 accepted");
        vctx.actual_rows = 17u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify ROTG4 M=17 accepted");
        vctx.actual_rows = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify ROTG4 M=64 accepted");
        vctx.actual_rows = 65u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify ROTG4 M=65 rejected");
        vctx.num_requests = 8u;
        vctx.num_verify_requests = 8u;
        vctx.actual_rows = 24u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "multi-request verify ROTG4 R=8 M=24 accepted");
        vctx.num_requests = 16u;
        vctx.num_verify_requests = 16u;
        vctx.actual_rows = 48u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "multi-request verify ROTG4 R=16 M=48 accepted");
        vctx.actual_rows = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "multi-request verify ROTG4 R=16 M=64 accepted");
        vctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);
        vctx.num_requests = 1u;
        vctx.num_verify_requests = 1u;
        vctx.actual_rows = 3u;
        vctx.spec.gdn_compact.defer_state_store = 0u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "verify defer_state_store=0 rejected");
    }

    {
        uint16_t dummy_inbox[4]{};
        uint32_t dummy_flags[4]{};
        int dummy = 1;
        auto* fake_bf16 = reinterpret_cast<shelf::bf16_t*>(&dummy);
        auto* fake_u32 = reinterpret_cast<uint32_t*>(&dummy);
        auto* fake_f32 = reinterpret_cast<float*>(&dummy);
        shelf::execution::HostExecutionContext tpctx = ctx;
        tpctx.tp_size = 2u;
        tpctx.tp_rank = 1u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 without fg p2p buffers rejected");

        tpctx.tp_fg_my_inbox = dummy_inbox;
        tpctx.tp_fg_peer_inbox = dummy_inbox;
        tpctx.tp_fg_my_flags = dummy_flags;
        tpctx.tp_fg_peer_flags = dummy_flags;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 with fg p2p buffers accepted for B=1");

        tpctx.actual_rows = 4u;
        tpctx.num_requests = 4u;
        tpctx.num_decode_requests = 4u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 with fg p2p buffers accepted for B=4 BatchDecode");

        tpctx.actual_rows = 17u;
        tpctx.num_requests = 17u;
        tpctx.num_decode_requests = 17u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 BF16 B=17 BatchDecode rejected");

        tpctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
        tpctx.actual_rows = 64u;
        tpctx.num_requests = 64u;
        tpctx.num_decode_requests = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 ROTG4 B=64 BatchDecode accepted");

        tpctx.role = rt::ExecutionRole::Verify;
        tpctx.num_decode_requests = 0u;
        tpctx.num_requests = 16u;
        tpctx.num_verify_requests = 16u;
        tpctx.actual_rows = 48u;
        tpctx.spec.gdn_compact.defer_state_store = 1u;
        tpctx.spec.gdn_compact.delta = fake_f32;
        tpctx.spec.gdn_compact.k = fake_f32;
        tpctx.spec.gdn_compact.a = fake_f32;
        tpctx.spec.gdn_spec_history.conv_history = fake_bf16;
        tpctx.spec.gdn_spec_history.capture_rows = 48u;
        tpctx.spec.ple_conv_history.store = fake_bf16;
        tpctx.spec.ple_conv_history.rows = 48u;
        tpctx.spec.qsa_spec_history.partial = fake_bf16;
        tpctx.spec.qsa_spec_history.counts = fake_u32;
        tpctx.spec.qsa_spec_history.rows = 48u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 ROTG4 Verify R=16 M=48 accepted");

        tpctx.actual_rows = 64u;
        tpctx.spec.gdn_spec_history.capture_rows = 64u;
        tpctx.spec.ple_conv_history.rows = 64u;
        tpctx.spec.qsa_spec_history.rows = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 ROTG4 Verify R=16 M=64 accepted");

        tpctx.tp_fg_peer_inbox = nullptr;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 ROTG4 Verify without peer inbox rejected");
        tpctx.tp_fg_peer_inbox = dummy_inbox;

        tpctx.tp_active = true;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 with tp_active=true rejected");
    }
}

void test_contract_fallbacks_result_and_vram_cleanup(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kQsaTokens = 16u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "contract test arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(777u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kQsaTokens;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "contract lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    auto slots = st::SequenceSlotPool::create(arena, 4u, kPages);
    auto gdn = st::GdnStatePool::create(arena, 4u, gdn_layout);
    auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u,
                                      shelf::kernel::KVCacheDType::BF16, {});
    auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
    check(seq.ok(), "contract seq");

    q35::ExecutorModelInput input;
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
    input.model.embed_tokens = &weights.embed_tokens;
    input.lowered = lowered.value();
    input.uses_qsa_state = true;
    input.qsa_layers = 10u;
    input.qsa_head_dim = 128u;
    input.qsa_max_blocks = kQsaTokens / 4u;
    input.qsa_compress_ratio = 4u;
    input.uses_ple_conv_state = true;
    input.ple_conv_layers = 1u;
    input.ple_conv_channels = 4u * 2048u;

    q35::ExecutorConfig ec;
    apply_qwen4_config(ec, cfg, weights);
    ec.max_batch_rows = 8u;
    ec.max_scheduled_requests = 1u;
    ec.max_scheduled_output_rows = 2u;
    ec.max_context_tokens = kQsaTokens;
    ec.external_hidden_input = true;
    ec.external_hidden_width = 2048u;

    auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                       kv.value(), arena, ec);
    check(ex_res.ok(), "contract create_executor");
    if (!ex_res.ok()) return;
    q35::Executor ex = ex_res.release();
    ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
        out.assign(static_cast<size_t>(b.num_tokens) * 2048u, shelf::bf16_t{0});
        return shelf::Status::make_ok();
    };

    size_t vram_free_before = 0u, vram_total = 0u;
    check(hipMemGetInfo(&vram_free_before, &vram_total) == hipSuccess, "hipMemGetInfo before");

    std::vector<rt::ScheduledRequest> reqs;
    const std::vector<int32_t> tok1{11};
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    auto exec_r = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok1), stream);
    check(exec_r.ok(), "contract decode step");
    check(ex.custom_decode_cache != nullptr,
          "executor owns custom_decode_cache after decode");

    size_t vram_free_active = 0u;
    check(hipMemGetInfo(&vram_free_active, &vram_total) == hipSuccess, "hipMemGetInfo active");
    check(vram_free_active < vram_free_before,
          "megakernel cache allocated device memory while executor alive");

    // Check Result<bool> direct return contract & fallback rejections on mutated program copies.
    const rt::Program* base_prog = ex.program_set.resolve(rt::RowBucket::R16);
    check(base_prog != nullptr, "found M=1 decode program");
    if (base_prog != nullptr) {
        shelf::execution::HostExecutionContext dctx{};
        dctx.role = rt::ExecutionRole::Decode;
        dctx.actual_rows = 1u;
        dctx.num_requests = 1u;
        dctx.num_decode_requests = 1u;
        dctx.model_state = ex.host_model_state;
        dctx.weights = ex.host_weight_slots.data();
        dctx.device_weights = ex.host_weight_table;
        dctx.weight_count = base_prog->weight_slot_count;
        dctx.parameters = ex.host_parameter_table;
        dctx.parameter_count = base_prog->parameter_slot_count;
        dctx.host_parameters = ex.host_parameter_slots.data();
        dctx.host_parameter_count = static_cast<uint32_t>(ex.host_parameter_slots.size());
        dctx.row_positions = ex.batch_context_storage.row_positions.data<uint32_t>();
        dctx.rope_inv_freq = ex.rope_inv_freq.data<double>();
        dctx.rope_table_stride = ex.rope_table_stride;
        dctx.rope_table_count = ex.rope_table_count;
        dctx.row_sequence_slots = ex.batch_context_storage.row_sequence_slots.data<uint32_t>();
        dctx.external_input_count = base_prog->external_input_count;
        dctx.external_output_count = base_prog->external_output_count;
        dctx.external_input_storage[0] = ex.input_ids.data<void>();
        dctx.external_input_storage[1] = ex.input_hidden.data<void>();
        dctx.external_inputs = dctx.external_input_storage;
        dctx.external_output_storage[0] = ex.output_hidden.data<void>();
        dctx.external_output_storage[1] = ex.logits.data<void>();
        dctx.external_output_storage[2] = ex.sampled_tokens.data<void>();
        dctx.external_output_storage[3] = ex.token_hidden.data<void>();
        dctx.external_outputs = dctx.external_output_storage;
        dctx.error_word = ex.execution_status.data<uint32_t>();
        dctx.batch_context = ex.batch_context;
        dctx.workspace = ex.execution_workspace.data<uint8_t>();
        dctx.workspace_bytes = ex.execution_workspace.allocation_bytes();
        dctx.custom_decode_cache = &ex.custom_decode_cache;

        auto missing_bound = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(!missing_bound.ok() && missing_bound.status().code() == shelf::Status::Code::invalid_state,
              "可視長未指定で KV ページ表全体が QSA プールに収まらない場合は拒否する");
        dctx.spec.max_visible_tokens = kQsaTokens + 1u;
        auto too_long = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(!too_long.ok() && too_long.status().code() == shelf::Status::Code::invalid_state,
              "Megakernel はマスクの余剰ビットに収まるプール超過も拒否する");
        dctx.spec.max_visible_tokens = kQsaTokens;
        auto direct_res = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(direct_res.ok() && direct_res.value(),
              "try_qwen4_35b_megakernel returns Result<bool>{ok=true, val=true}");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync after direct try_qwen4_35b_megakernel");

        rt::Program bad_compress = *base_prog;
        for (auto& d : bad_compress.dispatches) {
            if (d.kernel_id == rt::KernelId::QSA_KEY_CACHE) { d.group_size = 8u; break; }
        }
        auto r_comp = shelf::qwen4::try_qwen4_35b_megakernel(bad_compress, dctx, stream);
        check(r_comp.ok() && !r_comp.value(), "QSA compress_ratio != 4 falls back cleanly");

        rt::Program bad_topk = *base_prog;
        for (auto& d : bad_topk.dispatches) {
            if (d.kernel_id == rt::KernelId::QSA_SELECT) { d.compute_spec = 16u; break; }
        }
        auto r_topk = shelf::qwen4::try_qwen4_35b_megakernel(bad_topk, dctx, stream);
        check(r_topk.ok() && !r_topk.value(), "QSA mismatched top_k falls back cleanly");

        rt::Program bad_moe = *base_prog;
        for (auto& d : bad_moe.dispatches) {
            if (d.kernel_id == rt::KernelId::MOE_ROUTER) { d.scratch_top_k = 4u; break; }
        }
        auto r_moe = shelf::qwen4::try_qwen4_35b_megakernel(bad_moe, dctx, stream);
        check(r_moe.ok() && !r_moe.value(), "MoE scratch_top_k != 8 falls back cleanly");

        // Regression #2: in-place mutation of fields on the SAME Program address must invalidate fingerprint.
        rt::Program mut_prog = *base_prog;
        auto r_mut_ok = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
        check(r_mut_ok.ok() && r_mut_ok.value(), "mut_prog populates megakernel cache");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync mut_prog initial");

        for (auto& d : mut_prog.dispatches) {
            if (d.kernel_id == rt::KernelId::MOE_ROUTER) {
                d.scratch_top_k = 4u;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "in-place scratch_top_k mutation invalidates cache");
                d.scratch_top_k = 8u;
                break;
            }
        }
        check(shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream).value(),
              "restored scratch_top_k hits/rebuilds cache");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync mut_prog 1");

        for (auto& d : mut_prog.dispatches) {
            if (d.kernel_id == rt::KernelId::QSA_SELECT) {
                const uint32_t orig_spec = d.compute_spec;
                d.compute_spec = 16u;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "in-place QSA compute_spec mutation invalidates cache");
                d.compute_spec = orig_spec;
                break;
            }
        }
        check(shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream).value(),
              "restored compute_spec hits/rebuilds cache");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync mut_prog 2");

        for (auto& d : mut_prog.dispatches) {
            if (d.kernel_id == rt::KernelId::ROPE) {
                d.rotary_dim = 32u;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "in-place rotary_dim mutation invalidates cache");
                d.rotary_dim = 64u;
                break;
            }
        }
        check(shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream).value(),
              "restored rotary_dim hits/rebuilds cache");
        check(hipStreamSynchronize(stream) == hipSuccess, "sync mut_prog 3");

        for (auto& d : mut_prog.dispatches) {
            if (d.kernel_id == rt::KernelId::QSA_ROPE) {
                d.scalar_b = 2.0f;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "in-place scalar_b mutation invalidates cache");
                d.scalar_b = 1.0f;
                break;
            }
        }

        // Regression #3b: vocab_sharded and vocab_offset != 0 must be rejected.
        auto mut_weights = ex.host_weight_slots;
        dctx.weights = mut_weights.data();
        mut_weights[0].vocab_sharded = true;
        auto r_sharded = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(r_sharded.ok() && !r_sharded.value(), "vocab_sharded=true rejected");
        mut_weights[0].vocab_sharded = false;
        mut_weights[0].vocab_offset = 16u;
        auto r_voff = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
        check(r_voff.ok() && !r_voff.value(), "vocab_offset!=0 rejected");
        dctx.weights = ex.host_weight_slots.data();

        // Rev3 #2: PLE SCALE.scalar_a and GDN SCALE.scalar_a mismatch must be rejected.
        for (size_t di = 0u; di < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::PLE_STREAM_DOT &&
                di + 1u < mut_prog.dispatches.size() &&
                mut_prog.dispatches[di + 1u].kernel_id == rt::KernelId::SCALE) {
                const float orig_scale = mut_prog.dispatches[di + 1u].scalar_a;
                mut_prog.dispatches[di + 1u].scalar_a = 0.5f;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "PLE SCALE.scalar_a mismatch rejected");
                mut_prog.dispatches[di + 1u].scalar_a = orig_scale;
                break;
            }
        }
        for (size_t di = 0u; di < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::L2_NORMALIZE &&
                di + 2u < mut_prog.dispatches.size() &&
                mut_prog.dispatches[di + 2u].kernel_id == rt::KernelId::SCALE) {
                const float orig_scale = mut_prog.dispatches[di + 2u].scalar_a;
                mut_prog.dispatches[di + 2u].scalar_a = 0.5f;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "GDN SCALE.scalar_a mismatch rejected");
                mut_prog.dispatches[di + 2u].scalar_a = orig_scale;
                break;
            }
        }

        // Rev3 #3: g1.weight_index >= ctx.weight_count and malformed op io counts rejected without OOB read.
        for (size_t di = 0u; di + 1u < mut_prog.dispatches.size(); ++di) {
            const auto& d0 = mut_prog.dispatches[di];
            if ((d0.kernel_id == rt::KernelId::LINEAR_BF16 ||
                 d0.kernel_id == rt::KernelId::LINEAR_EXL3_INT8) &&
                d0.weight_index < dctx.weight_count &&
                dctx.weights[d0.weight_index].rows == 8192u &&
                di + 4u < mut_prog.dispatches.size() &&
                mut_prog.dispatches[di + 4u].kernel_id == rt::KernelId::STATEFUL_CAUSAL_CONV1D) {
                const uint32_t orig_w = mut_prog.dispatches[di + 1u].weight_index;
                mut_prog.dispatches[di + 1u].weight_index = dctx.weight_count;
                auto inv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv.ok() && !inv.value(), "GDN g1.weight_index >= weight_count rejected cleanly");
                mut_prog.dispatches[di + 1u].weight_index = orig_w;
                break;
            }
        }

        // Rev4 #3: MoE SwiGLU gate/up input order & down_proj wiring must be strictly checked.
        for (size_t di = 0u; di + 10u < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::MOE_ROUTER &&
                mut_prog.dispatches[di + 5u].kernel_id == rt::KernelId::SWIGLU &&
                mut_prog.dispatches[di + 9u].kernel_id == rt::KernelId::SWIGLU) {
                auto& sw_routed = mut_prog.dispatches[di + 5u];
                std::swap(sw_routed.input_slots[0], sw_routed.input_slots[1]);
                auto inv_sw = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_sw.ok() && !inv_sw.value(), "routed MoE SwiGLU swapped gate/up rejected");
                std::swap(sw_routed.input_slots[0], sw_routed.input_slots[1]);

                sw_routed.flags = 1u;
                auto inv_swf = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_swf.ok() && !inv_swf.value(), "routed MoE SwiGLU flags!=0 rejected");
                sw_routed.flags = 0u;

                auto& down_routed = mut_prog.dispatches[di + 6u];
                const uint32_t orig_down_in = down_routed.input_slots[0];
                down_routed.input_slots[0] = mut_prog.dispatches[di + 3u].output_slots[0];
                auto inv_dn = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_dn.ok() && !inv_dn.value(), "routed MoE down_proj wrong input slot rejected");
                down_routed.input_slots[0] = orig_down_in;

                auto& sw_shared = mut_prog.dispatches[di + 9u];
                std::swap(sw_shared.input_slots[0], sw_shared.input_slots[1]);
                auto inv_shsw = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_shsw.ok() && !inv_shsw.value(), "shared MoE SwiGLU swapped gate/up rejected");
                std::swap(sw_shared.input_slots[0], sw_shared.input_slots[1]);

                auto& down_shared = mut_prog.dispatches[di + 10u];
                const uint32_t orig_sh_down_in = down_shared.input_slots[0];
                down_shared.input_slots[0] = mut_prog.dispatches[di + 7u].output_slots[0];
                auto inv_shdn = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_shdn.ok() && !inv_shdn.value(), "shared MoE down_proj wrong input slot rejected");
                down_shared.input_slots[0] = orig_sh_down_in;

                // Rev6b #3: MOE_ROUTER / MOE_PLAN_SCAN / MOE_PLAN_SCATTER / grouped linear / MOE_COMBINE counts.
                auto& router = mut_prog.dispatches[di];
                router.output_count = 1u;
                auto inv_ro = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_ro.ok() && !inv_ro.value(), "MOE_ROUTER output_count!=0 rejected");
                router.output_count = 0u;

                auto& scan = mut_prog.dispatches[di + 1u];
                scan.input_count = 1u;
                auto inv_si = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_si.ok() && !inv_si.value(), "MOE_PLAN_SCAN input_count!=0 rejected");
                scan.input_count = 0u;
                scan.output_count = 1u;
                auto inv_so = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_so.ok() && !inv_so.value(), "MOE_PLAN_SCAN output_count!=0 rejected");
                scan.output_count = 0u;

                auto& scatter = mut_prog.dispatches[di + 2u];
                scatter.input_count = 1u;
                auto inv_sci = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_sci.ok() && !inv_sci.value(), "MOE_PLAN_SCATTER input_count!=0 rejected");
                scatter.input_count = 0u;
                scatter.output_count = 1u;
                auto inv_sco = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_sco.ok() && !inv_sco.value(), "MOE_PLAN_SCATTER output_count!=0 rejected");
                scatter.output_count = 0u;

                auto& gate_exp = mut_prog.dispatches[di + 3u];
                gate_exp.input_count = 2u;
                auto inv_gei = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gei.ok() && !inv_gei.value(), "MOE_GROUPED_LINEAR input_count!=1 rejected");
                gate_exp.input_count = 1u;

                auto& combine = mut_prog.dispatches[di + 12u];
                combine.input_count = 4u;
                auto inv_mci = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_mci.ok() && !inv_mci.value(), "MOE_COMBINE input_count!=3 rejected");
                combine.input_count = 3u;
                break;
            }
        }

        // Rev5 #2 + Rev6: QSA KV_APPEND/PAGED_ATTENTION/SPLIT/view wiring & GDN/prologue/tail checks.
        for (size_t di = 2u; di + 14u < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::QSA_ROPE &&
                mut_prog.dispatches[di + 11u].kernel_id == rt::KernelId::KV_APPEND &&
                mut_prog.dispatches[di + 12u].kernel_id == rt::KernelId::PAGED_ATTENTION) {
                auto& q1 = mut_prog.dispatches[di - 1u];
                auto& q3 = mut_prog.dispatches[di + 1u];
                std::swap(q1.input_slots[0], q3.input_slots[0]);
                auto inv_qv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_qv.ok() && !inv_qv.value(), "QSA swapped q1/q3 views rejected");
                std::swap(q1.input_slots[0], q3.input_slots[0]);

                auto& q8 = mut_prog.dispatches[di + 6u];
                const uint32_t orig_q8_flags = q8.flags;
                q8.flags = 0u;
                auto inv_sp = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_sp.ok() && !inv_sp.value(), "QSA SPLIT non-interleaved flags rejected");
                q8.flags = orig_q8_flags;

                auto& q13 = mut_prog.dispatches[di + 11u];
                std::swap(q13.input_slots[0], q13.input_slots[1]);
                auto inv_kv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_kv.ok() && !inv_kv.value(), "QSA KV_APPEND swapped K/V input slots rejected");
                std::swap(q13.input_slots[0], q13.input_slots[1]);

                auto& q10 = mut_prog.dispatches[di + 8u];
                q10.flags = 1u;
                auto inv_rf = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_rf.ok() && !inv_rf.value(), "QSA ROPE flags!=0 rejected");
                q10.flags = 0u;

                const uint32_t orig_kv_gs = q13.group_size;
                q13.group_size = 128u;
                auto inv_kvg = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_kvg.ok() && !inv_kvg.value(), "QSA KV_APPEND wrong group_size rejected");
                q13.group_size = orig_kv_gs;

                auto& q14 = mut_prog.dispatches[di + 12u];
                std::swap(q14.input_slots[0], q14.input_slots[1]);
                auto inv_pa = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_pa.ok() && !inv_pa.value(), "QSA PAGED_ATTENTION swapped Q/select rejected");
                std::swap(q14.input_slots[0], q14.input_slots[1]);

                auto& q16 = mut_prog.dispatches[di + 14u];
                std::swap(q16.input_slots[0], q16.input_slots[1]);
                auto inv_mul = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_mul.ok() && !inv_mul.value(), "QSA gate MUL swapped inputs rejected");
                std::swap(q16.input_slots[0], q16.input_slots[1]);

                // Rev8 #2: QSA_SELECT.scalar_b NaN / -1.0f / 1e20f must be rejected safely without UB.
                auto& q4 = mut_prog.dispatches[di + 2u];
                const float orig_q4_sb = q4.scalar_b;
                for (float bad_sb : {std::nanf(""), -1.0f, 1.0e20f}) {
                    q4.scalar_b = bad_sb;
                    auto inv_sb = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_sb.ok() && !inv_sb.value(), "QSA_SELECT out-of-range/NaN scalar_b rejected");
                }
                q4.scalar_b = orig_q4_sb;
                break;
            }
        }

        for (size_t di = 0u; di + 5u < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::STATEFUL_CAUSAL_CONV1D &&
                mut_prog.dispatches[di + 5u].kernel_id == rt::KernelId::GDN_RECURRENCE) {
                // Rev6b #2: GDN SILU scalar_a != 1.0f and RMS_NORM scalar_b != 0.0f must be rejected.
                auto& g5 = mut_prog.dispatches[di + 1u];
                g5.scalar_a = 0.5f;
                auto inv_gs = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gs.ok() && !inv_gs.value(), "GDN SILU scalar_a!=1.0 rejected");
                g5.scalar_a = 1.0f;

                auto& g6 = mut_prog.dispatches[di + 2u];
                auto& g7 = mut_prog.dispatches[di + 3u];
                std::swap(g6.input_slots[0], g7.input_slots[0]);
                auto inv_gv = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gv.ok() && !inv_gv.value(), "GDN swapped g6/g7 views rejected");
                std::swap(g6.input_slots[0], g7.input_slots[0]);

                auto& g9 = mut_prog.dispatches[di + 5u];
                std::swap(g9.input_slots[0], g9.input_slots[1]);
                auto inv_gqk = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gqk.ok() && !inv_gqk.value(), "GDN_RECURRENCE swapped Q/K rejected");
                std::swap(g9.input_slots[0], g9.input_slots[1]);

                std::swap(g9.input_slots[3], g9.input_slots[4]);
                auto inv_gab = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_gab.ok() && !inv_gab.value(), "GDN_RECURRENCE swapped a/b rejected");
                std::swap(g9.input_slots[3], g9.input_slots[4]);

                auto& g10 = mut_prog.dispatches[di + 6u];
                g10.scalar_b = 1.0f;
                auto inv_grb = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_grb.ok() && !inv_grb.value(), "GDN RMS_NORM scalar_b!=0 rejected");
                g10.scalar_b = 0.0f;
                break;
            }
        }

        for (auto& vb : mut_prog.values) {
            if (vb.logical_value.id == mut_prog.dispatches[0].input_slots[0] &&
                vb.storage == rt::ValueStorage::EXTERNAL_INPUT) {
                const uint32_t orig_slot = vb.slot;
                vb.slot = 1u;
                auto inv_tok = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                check(inv_tok.ok() && !inv_tok.value(), "EMBEDDING_LOOKUP wrong external input slot rejected");
                vb.slot = orig_slot;
                break;
            }
        }

        size_t last_mix = 0u;
        for (size_t di = 0u; di < mut_prog.dispatches.size(); ++di) {
            if (mut_prog.dispatches[di].kernel_id == rt::KernelId::HYPER_MIX) last_mix = di;
        }
        if (last_mix >= 2u && last_mix + 1u < mut_prog.dispatches.size()) {
            auto& tail0 = mut_prog.dispatches[last_mix + 1u];
            const uint32_t orig_tail_in = tail0.input_slots[0];
            tail0.input_slots[0] = mut_prog.dispatches[last_mix - 1u].output_slots[0];
            auto inv_tail = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
            check(inv_tail.ok() && !inv_tail.value(), "tail op reading unmaterialized body slot rejected");
            tail0.input_slots[0] = orig_tail_in;

            // Rev6b: tail op reading an unmaterialized body output via WORKSPACE_VIEW (or overlapping bytes)
            // must be rejected even while tail0 still canonically consumes final_hidden_slot.
            if (last_mix + 2u < mut_prog.dispatches.size()) {
                uint32_t max_val_id = 0u;
                for (const auto& vb : mut_prog.values) {
                    max_val_id = std::max(max_val_id, vb.logical_value.id);
                }
                const uint32_t body_out_id = mut_prog.dispatches[last_mix - 1u].output_slots[0];
                const rt::ValueBinding* body_vb = mut_prog.find_value(rt::ValueId{body_out_id});
                if (body_vb != nullptr && body_vb->storage == rt::ValueStorage::WORKSPACE) {
                    rt::ValueBinding body_view = *body_vb;
                    body_view.logical_value = rt::ValueId{max_val_id + 1u};
                    body_view.storage = rt::ValueStorage::WORKSPACE_VIEW;
                    body_view.bytes = std::min<uint64_t>(body_view.bytes, 256u);
                    mut_prog.values.push_back(body_view);

                    auto& tail1 = mut_prog.dispatches[last_mix + 2u];
                    const uint32_t orig_tail1_in = tail1.input_slots[0];
                    tail1.input_slots[0] = body_view.logical_value.id;
                    auto inv_view = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_view.ok() && !inv_view.value(),
                          "tail op reading WORKSPACE_VIEW of unmaterialized body slot rejected");

                    // Even if slot metadata is altered to another range index, byte-range overlap still rejects.
                    mut_prog.values.back().slot = 0u;
                    auto inv_overlap = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_overlap.ok() && !inv_overlap.value(),
                          "tail op reading WORKSPACE_VIEW with overlapping body byte range rejected");

                    tail1.input_slots[0] = orig_tail1_in;
                    mut_prog.values.pop_back();
                }

                // Rev6b #1: exact B=1 tail written byte-range tracking (reject unwritten slice on
                // same tail base slot; accept reading a WORKSPACE_VIEW written by a prior tail op).
                bool tested_tail_ws_views = false;
                uint64_t scratch_safe_off = 0u;
                bool found_safe_off = false;
                for (const auto& vb : mut_prog.values) {
                    if (vb.storage == rt::ValueStorage::WORKSPACE &&
                        vb.slot != mut_prog.plan_scratch_slot &&
                        vb.slot < mut_prog.workspace.ranges.size()) {
                        const auto& r = mut_prog.workspace.ranges[vb.slot];
                        if (r.bytes >= 8192u) {
                            scratch_safe_off = r.offset;
                            found_safe_off = true;
                            break;
                        }
                    }
                }
                auto& tail1_op = mut_prog.dispatches[last_mix + 2u];
                if (found_safe_off && tail0.output_count == 1u &&
                    tail1_op.input_count >= 1u && tail1_op.input_slots[0] == tail0.output_slots[0]) {
                    const uint32_t new_tail_slot = static_cast<uint32_t>(mut_prog.workspace.ranges.size());
                    rt::WorkspaceRange tail_range{};
                    tail_range.offset = scratch_safe_off;
                    tail_range.bytes = 8192u;
                    tail_range.first_command = static_cast<uint32_t>(last_mix + 1u);
                    tail_range.last_command = static_cast<uint32_t>(last_mix + 2u);
                    mut_prog.workspace.ranges.push_back(tail_range);

                    constexpr uint64_t kRowBytes = 2048u * 2u;
                    rt::ValueBinding written_view{};
                    written_view.logical_value = rt::ValueId{max_val_id + 2u};
                    written_view.storage = rt::ValueStorage::WORKSPACE_VIEW;
                    written_view.dtype = rt::ValueDType::BF16;
                    written_view.row_domain = rt::ValueRowDomain::OUTPUT_ROWS;
                    written_view.slot = new_tail_slot;
                    written_view.feature_count = 2048u;
                    written_view.row_stride = 2048u;
                    written_view.offset = scratch_safe_off;
                    written_view.bytes = kRowBytes;
                    mut_prog.values.push_back(written_view);

                    rt::ValueBinding unwritten_view = written_view;
                    unwritten_view.logical_value = rt::ValueId{max_val_id + 3u};
                    unwritten_view.offset = scratch_safe_off + kRowBytes;
                    mut_prog.values.push_back(unwritten_view);

                    const uint32_t orig_t0_out = tail0.output_slots[0];
                    const uint32_t orig_t1_in = tail1_op.input_slots[0];

                    // Preceding tail op writes [off, off+4096) via WORKSPACE_VIEW; next op reads [off+4096, off+8192).
                    tail0.output_slots[0] = written_view.logical_value.id;
                    tail1_op.input_slots[0] = unwritten_view.logical_value.id;
                    auto inv_unwritten = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_unwritten.ok() && !inv_unwritten.value(),
                          "tail op reading unwritten byte slice on same base slot rejected");

                    // Rev8 #1: OUTPUT_GATHER declaring an extra 2nd output must be rejected immediately.
                    tail0.output_slots[0] = orig_t0_out;
                    tail0.output_slots[1] = unwritten_view.logical_value.id;
                    tail0.output_count = 2u;
                    auto inv_extra_out = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(inv_extra_out.ok() && !inv_extra_out.value(),
                          "tail OUTPUT_GATHER extra 2nd output rejected");
                    tail0.output_count = 1u;
                    tail0.output_slots[1] = 0u;
                    tail0.output_slots[0] = written_view.logical_value.id;

                    // Same WORKSPACE_VIEW written by preceding tail op and consumed by next tail op succeeds.
                    tail1_op.input_slots[0] = written_view.logical_value.id;
                    auto ok_view = shelf::qwen4::try_qwen4_35b_megakernel(mut_prog, dctx, stream);
                    check(ok_view.ok() && ok_view.value(),
                          "tail op reading WORKSPACE_VIEW written by preceding tail op accepted");
                    check(hipStreamSynchronize(stream) == hipSuccess, "sync after tail WORKSPACE_VIEW test");

                    tail0.output_slots[0] = orig_t0_out;
                    tail1_op.input_slots[0] = orig_t1_in;
                    mut_prog.values.pop_back();
                    mut_prog.values.pop_back();
                    mut_prog.workspace.ranges.pop_back();
                    tested_tail_ws_views = true;
                }
                check(tested_tail_ws_views, "exercised tail WORKSPACE_VIEW written/unwritten slice checks");
            }
        }

        // Int8W32 embed_tokens is supported in megakernel with strict slot validation.
        {
            auto int8_weights = ex.host_weight_slots;
            const void* embed_ptr = int8_weights[0].payload.bf16.data;
            int8_weights[0].format = shelf::quantization::WeightFormat::Int8W32;
            int8_weights[0].compute = shelf::quantization::ComputePolicy::Default;
            int8_weights[0].payload = {};
            int8_weights[0].payload.block.codes = embed_ptr;
            int8_weights[0].payload.block.scales = embed_ptr;
            int8_weights[0].k_padded = shelf::kernel::kQwen4_35bHidden;
            int8_weights[0].payload.block.codes_row_stride_bytes = shelf::kernel::kQwen4_35bHidden;
            int8_weights[0].payload.block.scale_row_stride_bytes = (shelf::kernel::kQwen4_35bHidden >> 5u) * 2u;
            int8_weights[0].payload.block.weight_scale_group = 32u;
            dctx.weights = int8_weights.data();
            const uint64_t fp_valid = shelf::qwen4::qwen4_35b_megakernel_program_fingerprint(*base_prog, dctx);
            check(shelf::qwen4::qwen4_35b_megakernel_graph_compatible(*base_prog, dctx, fp_valid),
                  "Int8W32 embed_tokens accepted by graph_compatible");
            auto r_i8 = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
            check(r_i8.ok() && r_i8.value(), "Int8W32 embed_tokens runs in megakernel");
            check(hipStreamSynchronize(stream) == hipSuccess, "sync after Int8W32 embed eligibility test");

            auto expect_i8_reject = [&](auto mutator, const char* msg) {
                auto bad_weights = int8_weights;
                mutator(bad_weights[0]);
                dctx.weights = bad_weights.data();
                const uint64_t bad_fp =
                    shelf::qwen4::qwen4_35b_megakernel_program_fingerprint(*base_prog, dctx);
                check(!shelf::qwen4::qwen4_35b_megakernel_graph_compatible(
                          *base_prog, dctx, bad_fp),
                      msg);
                auto bad_r = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
                check(bad_r.ok() && !bad_r.value(), msg);
            };
            expect_i8_reject([](auto& s) { s.payload.block.codes = nullptr; }, "Int8W32 null codes rejected");
            expect_i8_reject([](auto& s) { s.payload.block.scales = nullptr; }, "Int8W32 null scales rejected");
            expect_i8_reject([](auto& s) { s.k_padded = 1024u; }, "Int8W32 bad k_padded rejected");
            expect_i8_reject([](auto& s) { s.payload.block.codes_row_stride_bytes = shelf::kernel::kQwen4_35bHidden * 2u; },
                             "Int8W32 bad codes_row_stride_bytes rejected");
            expect_i8_reject([](auto& s) { s.payload.block.scale_row_stride_bytes = 64u; },
                             "Int8W32 bad scale_row_stride_bytes rejected");
            expect_i8_reject([](auto& s) { s.payload.block.weight_scale_group = 64u; },
                             "Int8W32 bad weight_scale_group rejected");
            expect_i8_reject([](auto& s) { s.vocab_sharded = true; },
                             "Int8W32 vocab_sharded rejected");
            expect_i8_reject([](auto& s) { s.vocab_offset = 128u; },
                             "Int8W32 vocab_offset rejected");
            expect_i8_reject([](auto& s) { s.payload.block.preshuffled = true; },
                             "Int8W32 preshuffled rejected");
            expect_i8_reject(
                [](auto& s) {
                    s.format = shelf::quantization::WeightFormat::Fp8PerChannel;
                },
                "unsupported Fp8PerChannel embed_tokens rejected");
            void* short_codes = nullptr;
            void* short_scales = nullptr;
            check(hipMalloc(&short_codes, 1u) == hipSuccess, "alloc short Int8W32 codes");
            check(hipMalloc(&short_scales, 2u) == hipSuccess, "alloc short Int8W32 scales");
            if (short_codes != nullptr) {
                expect_i8_reject([&](auto& s) { s.payload.block.codes = short_codes; },
                                 "Int8W32 short codes buffer (1B) rejected");
                check(hipFree(short_codes) == hipSuccess, "free short Int8W32 codes");
            }
            if (short_scales != nullptr) {
                expect_i8_reject([&](auto& s) { s.payload.block.scales = short_scales; },
                                 "Int8W32 short scales buffer (2B) rejected");
                check(hipFree(short_scales) == hipSuccess, "free short Int8W32 scales");
            }
            dctx.weights = ex.host_weight_slots.data();
        }
    }

    // Rev3 #1 + Rev4 #1/#4/#5: HIP Graph capture/invalidation (when SHELF_HIP_GRAPH is ON) and
    // non-graph execution + slot validation (when SHELF_HIP_GRAPH is OFF).
    {
        auto seq_g = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq_g.ok(), "hip graph invalidation seq");
        if (seq_g.ok()) {
            unsetenv("SHELF_DISABLE_HIP_GRAPH");
            setenv("SHELF_QWEN4_35B_MEGAKERNEL", "1", 1);
            setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
            check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {21}), stream).ok(),
                  "graph test warmup step 1");
            check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {22}), stream).ok(),
                  "graph test capture step 2");

            int captured_slot = -1;
            for (int si = 0; si < static_cast<int>(ex.graph_cache.size()); ++si) {
                if (ex.graph_cache[si].valid && ex.graph_cache[si].custom_program_active) {
                    captured_slot = si;
                    break;
                }
            }
#ifdef SHELF_HIP_GRAPH
            check(captured_slot >= 0 &&
                  ex.graph_cache[captured_slot].custom_program_fingerprint != 0u,
                  "B=1 decode captured megakernel HIP Graph with non-zero fingerprint");

            shelf::execution::perf_stats_reset();
            check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {23}), stream).ok(),
                  "graph test replay step 3");
            check(shelf::execution::perf_stats_instance().physical_kernel_launches == 0u,
                  "step 3 replayed captured megakernel HIP Graph (0 program launches)");
#else
            check(captured_slot < 0, "SHELF_HIP_GRAPH=OFF does not capture HIP Graph");
            shelf::execution::perf_stats_reset();
            check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {23}), stream).ok(),
                  "SHELF_HIP_GRAPH=OFF step 3 decode succeeds");
            check(shelf::execution::perf_stats_instance().physical_kernel_launches > 0u &&
                  shelf::execution::perf_stats_instance().physical_kernel_launches <= 8u,
                  "SHELF_HIP_GRAPH=OFF runs megakernel directly");
#endif

            rt::Program* mutable_live_prog = ex.program_set.resolve(rt::RowBucket::R16);
            check(mutable_live_prog != nullptr, "live R16 program for graph invalidation");
            if (mutable_live_prog != nullptr) {
                uint32_t target_scratch_slot = rt::kNoWorkspace;
                for (const auto& d : mutable_live_prog->dispatches) {
                    if (d.kernel_id == rt::KernelId::MOE_ROUTER) {
                        target_scratch_slot = d.scratch_slot;
                        break;
                    }
                }
                check(target_scratch_slot != rt::kNoWorkspace, "found MOE_ROUTER scratch_slot");
                for (auto& d : mutable_live_prog->dispatches) {
                    if (d.scratch_slot == target_scratch_slot && d.scratch_top_k == 8u) {
                        d.scratch_top_k = 4u;
                    }
                }

                shelf::execution::perf_stats_reset();
                auto r_mut = q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {24}), stream);
                check(r_mut.ok(), "mutated scratch_top_k=4 falls back to standard path cleanly");
#ifdef SHELF_HIP_GRAPH
                if (captured_slot >= 0) {
                    check(!ex.graph_cache[captured_slot].valid,
                          "mutated scratch_top_k invalidated captured megakernel HIP Graph");
                }
#endif
                check(shelf::execution::perf_stats_instance().physical_kernel_launches > 500u,
                      "mutated scratch_top_k ran standard multi-kernel fallback instead of stale graph");

                for (auto& d : mutable_live_prog->dispatches) {
                    if (d.scratch_slot == target_scratch_slot && d.scratch_top_k == 4u) {
                        d.scratch_top_k = 8u;
                    }
                }
                check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {25}), stream).ok(),
                      "restored scratch_top_k=8 re-enables megakernel");
#ifdef SHELF_HIP_GRAPH
                check(captured_slot >= 0 && ex.graph_cache[captured_slot].valid &&
                      ex.graph_cache[captured_slot].custom_program_active,
                      "restored scratch_top_k=8 recaptures megakernel HIP Graph");
#endif

                // Rev4 #1: plan_scratch_slot & workspace mutations invalidate captured graph and reject OOB.
                const uint32_t orig_plan_slot = mutable_live_prog->plan_scratch_slot;
                check(orig_plan_slot < mutable_live_prog->workspace.ranges.size(),
                      "live program has valid plan_scratch_slot");
                const size_t oob_slot = mutable_live_prog->workspace.ranges.size();
                mutable_live_prog->plan_scratch_slot = static_cast<uint32_t>(oob_slot);
                auto r_ps_oob = q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {26}), stream);
                check(!r_ps_oob.ok(),
                      "out-of-range plan_scratch_slot rejected without replaying stale graph");
#ifdef SHELF_HIP_GRAPH
                if (captured_slot >= 0) {
                    check(!ex.graph_cache[captured_slot].valid,
                          "out-of-range plan_scratch_slot invalidated captured graph");
                }
#endif
                mutable_live_prog->plan_scratch_slot = orig_plan_slot;
                check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {26}), stream).ok(),
                      "restored plan_scratch_slot recovers cleanly");
#ifdef SHELF_HIP_GRAPH
                check(captured_slot >= 0 && ex.graph_cache[captured_slot].valid &&
                      ex.graph_cache[captured_slot].custom_program_active,
                      "restored plan_scratch_slot recaptures megakernel HIP Graph");
                const uint64_t fp_before_ws = ex.graph_cache[captured_slot].custom_program_fingerprint;
                mutable_live_prog->workspace.ranges[orig_plan_slot].bytes += 64u;
                auto r_ws_mut = q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {27}), stream);
                check(r_ws_mut.ok(), "mutated workspace range bytes runs cleanly");
                check(!ex.graph_cache[captured_slot].valid ||
                      ex.graph_cache[captured_slot].custom_program_fingerprint != fp_before_ws,
                      "mutated workspace range invalidates previous HIP Graph");
                mutable_live_prog->workspace.ranges[orig_plan_slot].bytes -= 64u;
                check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {28}), stream).ok(),
                      "restored workspace range bytes recovers cleanly");
#endif

                // Rev4 #4: Program::weight_slot_count > host_weight_slots.size() must be rejected before fingerprint scan.
                const uint32_t orig_wcount = mutable_live_prog->weight_slot_count;
                mutable_live_prog->weight_slot_count = static_cast<uint32_t>(ex.host_weight_slots.size()) + 1u;
                auto r_wc_oob = q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {29}), stream);
                check(!r_wc_oob.ok(),
                      "weight_slot_count > host_weight_slots.size() rejected immediately");
                mutable_live_prog->weight_slot_count = orig_wcount;
                check(q35::execute_batch(ex, make_batch(seq_g.value(), reqs, {29}), stream).ok(),
                      "restored weight_slot_count executes cleanly");
            }
            auto& sequence = seq_g.value();
            for (uint32_t pos = sequence.position; pos + 1u < kQsaTokens; ++pos) {
                check(q35::execute_batch(ex, make_batch(sequence, reqs, {30}), stream).ok(),
                      "QSA プール上限の直前まで decode できる");
            }
            const std::vector<int32_t> candidates{31, 32};
            auto verify = make_batch(sequence, reqs, candidates);
            reqs[0].execution_class = rt::ExecutionClass::SPEC_VERIFY;
            reqs[0].sample = true;
            reqs[0].num_output_rows = 2u;
            verify.num_prefill_requests = 0u;
            verify.num_verify_requests = 1u;
            auto rejected_verify = q35::execute_batch(ex, verify, stream);
            check(!rejected_verify.ok() && rejected_verify.status().code() == shelf::Status::Code::invalid_state &&
                      sequence.position == kQsaTokens - 1u && sequence.is_usable(),
                  "最後の候補で QSA 容量を超える verify は状態を進めず拒否する");

            shelf::execution::perf_stats_reset();
            check(q35::execute_batch(ex, make_batch(sequence, reqs, {31}), stream).ok() &&
                      sequence.position == kQsaTokens,
                  "QSA プール上限ちょうどの decode は成功する");
#ifdef SHELF_HIP_GRAPH
            check(shelf::execution::perf_stats_instance().physical_kernel_launches == 0u,
                  "QSA 上限ちょうどでキャプチャ済みの decode Graph を再生する");
#endif
            auto rejected_decode = q35::execute_batch(ex, make_batch(sequence, reqs, {32}), stream);
            check(!rejected_decode.ok() && rejected_decode.status().code() == shelf::Status::Code::invalid_state &&
                      sequence.position == kQsaTokens && sequence.is_usable(),
                  "QSA プール上限を 1 トークン超える decode は状態を進めず拒否する");
#ifdef SHELF_HIP_GRAPH
            // Rev5 #1: Standard-path (SHELF_QWEN4_35B_MEGAKERNEL=0) HIP Graph must invalidate on workspace pointer swap.
            {
                auto seq_std1 = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
                auto seq_std2 = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
                const size_t ws_bytes = ex.execution_workspace.allocation_bytes();
                auto ws_b_view = arena.allocate_aligned(ws_bytes, 256u);
                check(seq_std1.ok() && seq_std2.ok() && ws_b_view.ok() && ws_bytes > 0u,
                      "alloc second workspace for standard-path HIP Graph test");
                if (seq_std1.ok() && seq_std2.ok() && ws_b_view.ok() && ws_bytes > 0u) {
                    auto ws_b_res = shelf::gpu::Tensor::create<uint8_t>(
                        ws_b_view.value(), {ws_bytes}, {1u});
                    check(ws_b_res.ok(), "create ws_B tensor");
                    if (ws_b_res.ok()) {
                        shelf::gpu::Tensor ws_a = ex.execution_workspace;
                        shelf::gpu::Tensor ws_b = ws_b_res.value();
                        auto saved_preparer = std::move(ex.external_input_preparer);
                        ex.external_input_preparer = nullptr;
                        if (ex.input_hidden.data<void>() != nullptr) {
                            check(hipMemsetAsync(ex.input_hidden.data<void>(), 0,
                                                 ex.input_hidden.allocation_bytes(), stream) == hipSuccess,
                                  "zero input_hidden for std graph test");
                        }

                        // Clear existing graph slots first so std_slot is cleanly identifiable.
                        for (auto& s : ex.graph_cache) {
                            if (s.valid) {
                                (void)hipGraphExecDestroy(s.exec);
                                s = q35::GraphCacheSlot{};
                            }
                        }

                        setenv("SHELF_QWEN4_35B_MEGAKERNEL", "0", 1);
                        check(q35::execute_batch(ex, make_batch(seq_std1.value(), reqs, {31}), stream).ok(),
                              "std graph warmup step 1");
                        check(q35::execute_batch(ex, make_batch(seq_std1.value(), reqs, {32}), stream).ok(),
                              "std graph capture step 2");

                        int std_slot = -1;
                        for (int si = 0; si < static_cast<int>(ex.graph_cache.size()); ++si) {
                            if (ex.graph_cache[si].valid && !ex.graph_cache[si].custom_program_active) {
                                std_slot = si;
                                break;
                            }
                        }
                        check(std_slot >= 0 &&
                              ex.graph_cache[std_slot].workspace_ptr == ws_a.data<void>() &&
                              ex.graph_cache[std_slot].workspace_bytes == ws_bytes,
                              "standard path captured HIP Graph tracking ws_A");

                        auto r_ref = q35::execute_batch(ex, make_batch(seq_std1.value(), reqs, {33}), stream);
                        check(r_ref.ok(), "std graph reference step 3 on ws_A");
                        std::vector<float> logits_ref(kVocab, 0.0f);
                        if (r_ref.ok()) {
                            check(hipMemcpy(logits_ref.data(), r_ref.value().logits.data(),
                                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                                  "copy std ws_A logits");
                        }

                        // Advance seq_std2 to the identical state before step 3 on ws_A.
                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {31}), stream).ok(),
                              "std seq2 step 1");
                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {32}), stream).ok(),
                              "std seq2 step 2");

                        // Zero both ws_A and ws_B, swap executor workspace to ws_B, then execute step 3 on seq_std2.
                        check(hipMemsetAsync(ws_a.data<void>(), 0, ws_bytes, stream) == hipSuccess, "zero ws_A");
                        check(hipMemsetAsync(ws_b.data<void>(), 0, ws_bytes, stream) == hipSuccess, "zero ws_B");
                        check(hipStreamSynchronize(stream) == hipSuccess, "sync zero workspaces");

                        ex.execution_workspace = ws_b;
                        auto r_swapped = q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {33}), stream);
                        check(r_swapped.ok(), "std step 3 after swapping execution_workspace to ws_B");
                        check(hipStreamSynchronize(stream) == hipSuccess, "sync after ws_B step 3");

                        std::vector<float> logits_b(kVocab, 0.0f);
                        if (r_swapped.ok()) {
                            check(hipMemcpy(logits_b.data(), r_swapped.value().logits.data(),
                                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                                  "copy std ws_B logits");
                            float max_diff = 0.0f;
                            for (size_t i = 0u; i < kVocab; ++i) {
                                max_diff = std::max(max_diff, std::fabs(logits_ref[i] - logits_b[i]));
                            }
                            check(max_diff < 1e-4f, "std ws_B logits match ws_A reference");
                        }

                        // Run steps 4 and 5 on ws_B so new graph captures and replays cleanly on ws_B.
                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {34}), stream).ok(),
                              "std step 4 on ws_B captures");
                        shelf::execution::perf_stats_reset();
                        check(q35::execute_batch(ex, make_batch(seq_std2.value(), reqs, {35}), stream).ok(),
                              "std step 5 on ws_B replays");
                        check(hipStreamSynchronize(stream) == hipSuccess, "sync after ws_B step 5");

                        check(std_slot >= 0 &&
                              ex.graph_cache[std_slot].valid &&
                              !ex.graph_cache[std_slot].custom_program_active &&
                              ex.graph_cache[std_slot].workspace_ptr == ws_b.data<void>() &&
                              ex.graph_cache[std_slot].workspace_bytes == ws_bytes,
                              "std graph cache invalidated old ws_A and recaptured tracking ws_B");
                        check(shelf::execution::perf_stats_instance().physical_kernel_launches == 0u,
                              "std step 5 replayed newly captured ws_B graph");

                        std::vector<uint8_t> host_ws_a(ws_bytes, 0xffu);
                        std::vector<uint8_t> host_ws_b(ws_bytes, 0u);
                        check(hipMemcpy(host_ws_a.data(), ws_a.data<void>(), ws_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                              "read back ws_A");
                        check(hipMemcpy(host_ws_b.data(), ws_b.data<void>(), ws_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                              "read back ws_B");
                        const bool ws_a_still_zero = std::all_of(host_ws_a.begin(), host_ws_a.end(),
                                                                 [](uint8_t b) { return b == 0u; });
                        const bool ws_b_written = std::any_of(host_ws_b.begin(), host_ws_b.end(),
                                                              [](uint8_t b) { return b != 0u; });
                        check(ws_a_still_zero, "old workspace ws_A untouched after swap (no stale graph write)");
                        check(ws_b_written, "new workspace ws_B written after swap");

                        ex.execution_workspace = ws_a;
                        ex.external_input_preparer = std::move(saved_preparer);
                    }
                }
                if (seq_std1.ok()) (void)st::release_paged_sequence_state(seq_std1.value(), stream);
                if (seq_std2.ok()) (void)st::release_paged_sequence_state(seq_std2.value(), stream);
            }
#endif
            unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
            unsetenv("SHELF_QWEN35_PERF_STATS");
            (void)st::release_paged_sequence_state(seq_g.value(), stream);
        }
    }

    check(shelf::qwen4::destroy_qwen4_35b_megakernel_cache(nullptr).ok(),
          "destroy_qwen4_35b_megakernel_cache(nullptr) returns ok");

    (void)st::release_paged_sequence_state(seq.value(), stream);
    size_t vram_free_pre_shutdown = 0u;
    check(hipMemGetInfo(&vram_free_pre_shutdown, &vram_total) == hipSuccess, "hipMemGetInfo pre-shutdown");
    check(ex.custom_decode_cache != nullptr,
          "cache still attached after rejected fallback checks");
    check(q35::executor_shutdown(ex).ok(), "contract executor_shutdown");
    check(ex.custom_decode_cache == nullptr,
          "executor_shutdown clears custom_decode_cache");

    size_t vram_free_after = 0u;
    check(hipMemGetInfo(&vram_free_after, &vram_total) == hipSuccess, "hipMemGetInfo after");
    std::printf("[vram] before=%.2f MiB active=%.2f MiB pre_shutdown=%.2f MiB after=%.2f MiB\n",
                double(vram_free_before) / (1024.0 * 1024.0),
                double(vram_free_active) / (1024.0 * 1024.0),
                double(vram_free_pre_shutdown) / (1024.0 * 1024.0),
                double(vram_free_after) / (1024.0 * 1024.0));
    check(vram_free_after >= vram_free_pre_shutdown,
          "executor_shutdown does not leak megakernel GPU cache allocations");
}

void test_wide_hidden_and_tap_rejection(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "wide hidden test arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(901u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);
    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto check_wide_for_weights = [&](uint32_t seed, q4::Qwen4ExpRankWeights& w) {
        shelf::qwen4::Qwen4LowerOptions lopts;
        lopts.max_context_tokens = kMaxSeq;
        lopts.expose_wide_hidden = true;
        auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, w, lopts);
        check(lowered.ok(), "wide hidden lower");
        if (!lowered.ok()) return;

        auto run_wide = [&](bool enable_mega, std::vector<uint16_t>& wide_out,
                            std::vector<float>& logits_out) {
            setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
            auto run_arena_res = shelf::gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
            check(run_arena_res.ok(), "wide hidden run arena");
            if (!run_arena_res.ok()) return;
            shelf::gpu::GpuArena run_arena = run_arena_res.release();
            auto slots = st::SequenceSlotPool::create(run_arena, 2u, kPages);
            auto gdn = st::GdnStatePool::create(run_arena, 2u, gdn_layout);
            auto kv = st::PagedKVPool::create(run_arena, kPages, kPageTokens, 10u, 2u, 256u,
                                              shelf::kernel::KVCacheDType::BF16, {});
            auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(seq.ok(), "wide hidden seq");

            q35::ExecutorModelInput input;
            input.model.geometry.hidden_size = cfg.hidden_size;
            input.model.geometry.vocab_size = cfg.vocab_size;
            input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
            input.model.embed_tokens = &w.embed_tokens;
            input.lowered = lowered.value();
            input.uses_qsa_state = true;
            input.qsa_layers = 10u;
            input.qsa_head_dim = 128u;
            input.qsa_max_blocks = kMaxSeq / 4u;
            input.qsa_compress_ratio = 4u;
            input.uses_ple_conv_state = true;
            input.ple_conv_layers = 1u;
            input.ple_conv_channels = 4u * 2048u;

            q35::ExecutorConfig ec;
            apply_qwen4_config(ec, cfg, w);
            ec.max_batch_rows = 8u;
            ec.max_scheduled_requests = 1u;
            ec.max_scheduled_output_rows = 1u;
            ec.max_context_tokens = kMaxSeq;
            ec.external_hidden_input = true;
            ec.external_hidden_width = 2048u;
            ec.emit_normed_token_hidden = true;
            ec.normed_token_hidden_width = 8192u;

            auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                               kv.value(), run_arena, ec);
            if (!ex_res.ok()) {
                std::fprintf(stderr, "wide hidden create_executor failed: %s\n",
                             ex_res.status().message().c_str());
            }
            check(ex_res.ok(), "wide hidden create_executor");
            if (!ex_res.ok()) return;
            q35::Executor ex = ex_res.release();
            ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
                out.assign(static_cast<size_t>(b.num_tokens) * 2048u, shelf::bf16_t{0});
                return shelf::Status::make_ok();
            };

            std::vector<rt::ScheduledRequest> reqs;
            const std::vector<int32_t> prompt{5, 19, 33, 47};
            check(q35::execute_batch(ex, make_batch(seq.value(), reqs, prompt), stream).ok(),
                  "wide hidden prefill");
            const std::vector<int32_t> tok1{61};
            auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok1), stream);
            check(dr.ok(), "wide hidden decode");
            if (dr.ok()) {
                check(hipStreamSynchronize(stream) == hipSuccess, "wide hidden decode sync");
                wide_out.resize(8192u);
                check(hipMemcpy(wide_out.data(), ex.normed_token_hidden.data<uint16_t>(),
                                8192u * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                      "copy normed_token_hidden");
                logits_out.resize(kVocab);
                check(hipMemcpy(logits_out.data(), dr.value().logits.data(),
                                kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "copy wide hidden decode logits");
            }
            (void)st::release_paged_sequence_state(seq.value(), stream);
            check(q35::executor_shutdown(ex).ok(), "wide hidden executor_shutdown");
            unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        };

        std::vector<uint16_t> ref_wide, mega_wide;
        std::vector<float> ref_logits, mega_logits;
        run_wide(false, ref_wide, ref_logits);
        run_wide(true, mega_wide, mega_logits);

        check(ref_wide.size() == 8192u && mega_wide.size() == 8192u, "wide_hidden size == 8192");
        if (ref_wide.size() == 8192u && mega_wide.size() == 8192u) {
            double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0u; i < 8192u; ++i) {
                const float a = __bfloat162float(__ushort_as_bfloat16(ref_wide[i]));
                const float b = __bfloat162float(__ushort_as_bfloat16(mega_wide[i]));
                max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
                dot += double(a) * double(b);
                na += double(a) * double(a);
                nb += double(b) * double(b);
            }
            const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            std::printf("[wide_hidden 8192 seed=%u] cos=%.7f max_abs_diff=%.6f\n",
                        seed, cos_sim, max_abs);
            check(cos_sim >= 0.9999 && max_abs <= 0.05 && na > 0.0,
                  "wide_hidden 8192 elements match reference and are non-zero");
        }
    };

    check_wide_for_weights(901u, weights);
    {
        auto arena904_res = shelf::gpu::GpuArena::create(0, 2048ull * 1024ull * 1024ull);
        check(arena904_res.ok(), "wide hidden 904 arena");
        if (arena904_res.ok()) {
            shelf::gpu::GpuArena arena904 = arena904_res.release();
            q4::Qwen4ExpRankWeights w904;
            std::mt19937 rng904(904u);
            build_synthetic_weights(arena904, cfg, 4u, false, w904, rng904);
            check_wide_for_weights(904u, w904);
        }
    }

    // DFlash2 target_hidden_taps (`external_output_count == 5`, non-hyper slot 4) executes via megakernel.
    const std::array<uint32_t, 1> tap_layers{5u};
    shelf::qwen4::Qwen4LowerOptions tap_opts;
    tap_opts.max_context_tokens = kMaxSeq;
    tap_opts.hidden_taps = tap_layers;
    auto tap_lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, tap_opts);
    check(tap_lowered.ok(), "tap lower");
    if (tap_lowered.ok()) {
        auto tap_arena_res = shelf::gpu::GpuArena::create(0, 1024ull * 1024ull * 1024ull);
        check(tap_arena_res.ok(), "tap run arena");
        if (!tap_arena_res.ok()) return;
        shelf::gpu::GpuArena tap_arena = tap_arena_res.release();
        auto slots = st::SequenceSlotPool::create(tap_arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(tap_arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(tap_arena, kPages, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::BF16, {});
        q35::ExecutorModelInput tinput;
        tinput.model.geometry.hidden_size = cfg.hidden_size;
        tinput.model.geometry.vocab_size = cfg.vocab_size;
        tinput.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        tinput.model.embed_tokens = &weights.embed_tokens;
        tinput.lowered = tap_lowered.value();
        tinput.uses_qsa_state = true;
        tinput.qsa_layers = 10u;
        tinput.qsa_head_dim = 128u;
        tinput.qsa_max_blocks = kMaxSeq / 4u;
        tinput.qsa_compress_ratio = 4u;
        tinput.uses_ple_conv_state = true;
        tinput.ple_conv_layers = 1u;
        tinput.ple_conv_channels = 4u * 2048u;
        q35::ExecutorConfig tec;
        apply_qwen4_config(tec, cfg, weights);
        tec.max_batch_rows = 8u;
        tec.max_scheduled_requests = 1u;
        tec.max_scheduled_output_rows = 1u;
        tec.max_context_tokens = kMaxSeq;
        tec.external_hidden_input = true;
        tec.external_hidden_width = 2048u;
        tec.target_hidden_taps[0] = tap_layers[0];
        tec.target_hidden_tap_count = 1u;
        auto tex_res = q35::create_executor(std::move(tinput), slots.value(), gdn.value(),
                                            kv.value(), tap_arena, tec);
        if (!tex_res.ok()) {
            std::fprintf(stderr, "tap create_executor failed: %s\n",
                         tex_res.status().message().c_str());
        }
        check(tex_res.ok(), "tap create_executor");
        if (tex_res.ok()) {
            q35::Executor tex = tex_res.release();
            const rt::Program* tprog = tex.program_set.resolve(rt::RowBucket::R16);
            check(tprog != nullptr && tprog->external_output_count == 5u,
                  "tap program has external_output_count=5");
            if (tprog != nullptr) {
                shelf::execution::HostExecutionContext tctx{};
                tctx.role = rt::ExecutionRole::Decode;
                tctx.actual_rows = 1u;
                tctx.num_requests = 1u;
                tctx.num_decode_requests = 1u;
                tctx.model_state = tex.host_model_state;
                tctx.weights = tex.host_weight_slots.data();
                tctx.device_weights = tex.host_weight_table;
                tctx.weight_count = tprog->weight_slot_count;
                tctx.parameters = tex.host_parameter_table;
                tctx.parameter_count = tprog->parameter_slot_count;
                tctx.host_parameters = tex.host_parameter_slots.data();
                tctx.host_parameter_count = static_cast<uint32_t>(tex.host_parameter_slots.size());
                tctx.row_positions = tex.batch_context_storage.row_positions.data<uint32_t>();
                tctx.row_sequence_slots = tex.batch_context_storage.row_sequence_slots.data<uint32_t>();
                tctx.external_input_count = tprog->external_input_count;
                tctx.external_output_count = tprog->external_output_count;
                tctx.external_input_storage[0] = tex.input_ids.data<void>();
                tctx.external_input_storage[1] = tex.input_hidden.data<void>();
                tctx.external_inputs = tctx.external_input_storage;
                tctx.external_output_storage[0] = tex.output_hidden.data<void>();
                tctx.external_output_storage[1] = tex.logits.data<void>();
                tctx.external_output_storage[2] = tex.sampled_tokens.data<void>();
                tctx.external_output_storage[3] = tex.token_hidden.data<void>();
                tctx.external_output_storage[4] = tex.dflash_target_hidden[0].data<void>();
                tctx.external_outputs = tctx.external_output_storage;
                tctx.error_word = tex.execution_status.data<uint32_t>();
                tctx.batch_context = tex.batch_context;
                tctx.workspace = tex.execution_workspace.data<uint8_t>();
                tctx.workspace_bytes = tex.execution_workspace.allocation_bytes();
                tctx.custom_decode_cache = &tex.custom_decode_cache;
                auto tres = shelf::qwen4::try_qwen4_35b_megakernel(*tprog, tctx, stream);
                check(tres.ok() && tres.value(), "target_hidden_taps executes on megakernel");
                check(hipStreamSynchronize(stream) == hipSuccess, "tap sync");
            }
            check(q35::executor_shutdown(tex).ok(), "tap executor_shutdown");
        }
    }
}

void test_invalid_token_id_bounds(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "oob token test arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(313u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "oob token lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    auto slots = st::SequenceSlotPool::create(arena, 4u, kPages);
    auto gdn = st::GdnStatePool::create(arena, 4u, gdn_layout);
    auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u,
                                      shelf::kernel::KVCacheDType::BF16, {});
    auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
    check(seq.ok(), "oob token seq");

    q35::ExecutorModelInput input;
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
    input.model.embed_tokens = &weights.embed_tokens;
    input.lowered = lowered.value();
    input.uses_qsa_state = true;
    input.qsa_layers = 10u;
    input.qsa_head_dim = 128u;
    input.qsa_max_blocks = kMaxSeq / 4u;
    input.qsa_compress_ratio = 4u;
    input.uses_ple_conv_state = true;
    input.ple_conv_layers = 1u;
    input.ple_conv_channels = 4u * 2048u;

    q35::ExecutorConfig ec;
    apply_qwen4_config(ec, cfg, weights);
    ec.max_batch_rows = 8u;
    ec.max_scheduled_requests = 1u;
    ec.max_scheduled_output_rows = 1u;
    ec.max_context_tokens = kMaxSeq;
    ec.external_hidden_input = true;
    ec.external_hidden_width = 2048u;

    auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                       kv.value(), arena, ec);
    check(ex_res.ok(), "oob token create_executor");
    if (!ex_res.ok()) return;
    q35::Executor ex = ex_res.release();
    ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
        out.assign(static_cast<size_t>(b.num_tokens) * 2048u, shelf::bf16_t{0});
        return shelf::Status::make_ok();
    };

    setenv("SHELF_QWEN4_35B_MEGAKERNEL", "1", 1);
    std::vector<rt::ScheduledRequest> reqs;
    check(q35::execute_batch(ex, make_batch(seq.value(), reqs, {7}), stream).ok(),
          "oob test valid pre-step");
    check(ex.custom_decode_cache != nullptr, "oob test megakernel active");

    auto r_oob = q35::execute_batch(ex, make_batch(seq.value(), reqs, {static_cast<int32_t>(kVocab)}), stream);
    check(!r_oob.ok() && r_oob.status().message().find("status=3") != std::string::npos,
          "token_id == vocab_size returns GPU INVALID_BINDING (status=3) instead of OOB read");
    std::printf("[oob_token] token=%u status=%s\n", kVocab, r_oob.status().message().c_str());

    // Rev3 #5: negative token_id = -1 must hit GPU INVALID_BINDING (status=3) on a FRESH healthy sequence.
    auto seq_neg = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
    check(seq_neg.ok(), "oob token fresh seq_neg");
    if (seq_neg.ok()) {
        auto r_neg = q35::execute_batch(ex, make_batch(seq_neg.value(), reqs, {-1}), stream);
        check(!r_neg.ok() && r_neg.status().message().find("status=3") != std::string::npos,
              "negative token_id=-1 reaches GPU and returns INVALID_BINDING (status=3)");
        std::printf("[neg_token] token=-1 status=%s\n", r_neg.status().message().c_str());
        (void)st::release_paged_sequence_state(seq_neg.value(), stream);
    }

    // complete_batch poisons seq/seq_neg on error; create another fresh sequence on the SAME Executor + dev_ctrl
    // to prove the ctrl barrier epoch remained uncorrupted across both OOB early-return paths.
    auto seq2 = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
    check(seq2.ok(), "oob test recovery seq2");
    if (seq2.ok()) {
        auto r_after = q35::execute_batch(ex, make_batch(seq2.value(), reqs, {19}), stream);
        if (!r_after.ok()) {
            std::fprintf(stderr, "post-oob decode failed: %s\n", r_after.status().message().c_str());
        }
        check(r_after.ok(), "valid decode succeeds cleanly after OOB error return");
        if (r_after.ok()) {
            std::vector<float> logits(kVocab, 0.0f);
            check(hipMemcpy(logits.data(), r_after.value().logits.data(),
                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "copy post-oob logits");
            bool all_finite = true;
            for (float v : logits) {
                if (!std::isfinite(v)) { all_finite = false; break; }
            }
            check(all_finite, "post-oob decode logits finite");
        }
        (void)st::release_paged_sequence_state(seq2.value(), stream);
    }

    (void)st::release_paged_sequence_state(seq.value(), stream);
    check(q35::executor_shutdown(ex).ok(), "oob executor_shutdown");
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
}

void test_qsa_long_context_rope_and_over_512_blocks(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 2104u;       // Exactly 526 QSA blocks (> 512)
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = (kMaxSeq + kPageTokens - 1u) / kPageTokens;  // 132 pages
    constexpr uint32_t kPrefillTokens = 2100u;  // 525 blocks > 512
    constexpr uint32_t kLongQsaPos = 1048572u;  // Actual row_positions ~1M (pooled start = 1048569)
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 2560ull * 1024ull * 1024ull);
    check(arena_res.ok(), "long-ctx >512 arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(5150u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "long-ctx >512 lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_long = [&](bool enable_mega, std::vector<float>& logits_e2e,
                        std::vector<float>& logits_1m,
                        std::vector<uint16_t>& block_525_1m,
                        std::vector<uint32_t>& mask_1m) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        auto run_arena_res = shelf::gpu::GpuArena::create(0, 1280ull * 1024ull * 1024ull);
        check(run_arena_res.ok(), "long-ctx >512 run arena");
        if (!run_arena_res.ok()) return;
        shelf::gpu::GpuArena run_arena = run_arena_res.release();

        auto slots = st::SequenceSlotPool::create(run_arena, 4u, kPages);
        auto gdn = st::GdnStatePool::create(run_arena, 4u, gdn_layout);
        auto kv = st::PagedKVPool::create(run_arena, kPages * 2u, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::BF16, {});
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "long-ctx >512 seq");

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = kMaxSeq / 4u;  // 526 blocks > 512
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 128u;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), run_arena, ec);
        check(ex_res.ok(), "long-ctx >512 create_executor");
        if (!ex_res.ok()) return;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.017f * float((tok * 29 + c) % 257));
                    out[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        auto prefill_to_2103 = [&](st::PagedSequenceState& target_seq) -> bool {
            std::vector<rt::ScheduledRequest> reqs;
            for (uint32_t off = 0u; off < kPrefillTokens; off += 105u) {
                std::vector<int32_t> chunk(105u);
                for (uint32_t i = 0u; i < 105u; ++i) {
                    chunk[i] = static_cast<int32_t>((off + i * 13u + 7u) % (kVocab - 1u));
                }
                auto pr = q35::execute_batch(ex, make_batch(target_seq, reqs, chunk), stream);
                if (!pr.ok()) {
                    std::fprintf(stderr, "long-ctx prefill chunk off=%u failed: %s\n",
                                 off, pr.status().message().c_str());
                }
                check(pr.ok(), "long-ctx prefill chunk");
                if (!pr.ok()) return false;
            }
            // 3 decode tokens -> 2103 tokens (pool_count = 525, partial_count = 3) + 1-row staging populated.
            for (uint32_t s = 0u; s < 3u; ++s) {
                const std::vector<int32_t> tok{static_cast<int32_t>(300u + s * 11u)};
                auto dr = q35::execute_batch(ex, make_batch(target_seq, reqs, tok), stream);
                if (!dr.ok()) {
                    std::fprintf(stderr, "long-ctx pre-step decode s=%u failed: %s\n",
                                 s, dr.status().message().c_str());
                }
                check(dr.ok(), "long-ctx pre-step decode");
                if (!dr.ok()) return false;
            }
            return true;
        };

        // Part A: normal E2E decode crossing block 525 -> 526 (> 512 blocks).
        if (seq.ok() && prefill_to_2103(seq.value())) {
            std::vector<rt::ScheduledRequest> reqs;
            const std::vector<int32_t> tok{333};
            auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok), stream);
            check(dr.ok(), "long-ctx E2E >512 block 526 decode");
            if (dr.ok()) {
                logits_e2e.resize(kVocab);
                check(hipMemcpy(logits_e2e.data(), dr.value().logits.data(),
                                kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "long-ctx E2E copy logits");
            }
        }
        if (seq.ok()) (void)st::release_paged_sequence_state(seq.value(), stream);

        // Part B: Direct actual row_positions = kLongQsaPos (1,048,572) through both standard path and megakernel,
        // comparing exact layer-39 QSA block_mask (512 selected of 526 blocks), pooled K[525] (start=1,048,569), and logits.
        auto seq_1m = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq_1m.ok(), "long-ctx 1M seq");
        if (seq_1m.ok() && prefill_to_2103(seq_1m.value())) {
            const rt::Program* base_prog = ex.program_set.resolve(rt::RowBucket::R16);
            check(base_prog != nullptr, "long-ctx 1M resolved R16 program");
            if (base_prog != nullptr) {
                const uint32_t seq1m_slot = seq_1m.value().request_handle().slot;
                // Upload extended block_table up to pos 1,048,572 (65536 pages -> real pages 0..131, unused valid page for 132+ so paged_decode's valid-page guard never aborts while QSA mask still hides 526+).
                constexpr uint32_t kBt1mPages = 65536u;
                std::vector<uint32_t> host_bt(ex.host_model_state.block_table.block_table_stride);
                const uint32_t* bt_dev = ex.host_model_state.block_table.block_tables +
                    static_cast<size_t>(seq1m_slot) * ex.host_model_state.block_table.block_table_stride;
                check(hipMemcpy(host_bt.data(), bt_dev, host_bt.size() * sizeof(uint32_t),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      "copy seq_1m block_table");
                const uint32_t num_kv_pages = kv.value().num_pages();
                std::vector<uint8_t> page_used(num_kv_pages, 0u);
                for (uint32_t p = 0u; p < host_bt.size(); ++p) {
                    if (host_bt[p] < num_kv_pages) page_used[host_bt[p]] = 1u;
                }
                uint32_t dummy_phys = num_kv_pages;
                for (uint32_t cand = 0u; cand < num_kv_pages; ++cand) {
                    if (page_used[cand] == 0u) {
                        dummy_phys = cand;
                        break;
                    }
                }
                check(dummy_phys < num_kv_pages, "found unused KV page for 1M block_table tail");
                std::vector<uint32_t> ext_bt(
                    static_cast<size_t>(ex.host_model_state.block_table.max_sequences) * kBt1mPages,
                    dummy_phys);
                for (uint32_t p = 0u; p < host_bt.size() && p < kBt1mPages; ++p) {
                    if (host_bt[p] < num_kv_pages) {
                        ext_bt[static_cast<size_t>(seq1m_slot) * kBt1mPages + p] = host_bt[p];
                    }
                }
                auto dev_bt_res = upload_tensor<uint32_t>(run_arena, {ext_bt.size()}, ext_bt);
                check(dev_bt_res.ok(), "upload extended 1M block_table");

                if (dev_bt_res.ok() && dummy_phys < num_kv_pages) {
                    const int32_t tok_1m_val = 333;
                    const uint32_t pos_1m_val = kLongQsaPos;
                    const uint32_t out_row_val = 0u;
                    check(hipMemcpy(ex.batch_context_storage.token_ids.data<int32_t>(),
                                    &tok_1m_val, sizeof(tok_1m_val), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M batch token_id");
                    check(hipMemcpy(ex.batch_context_storage.row_positions.data<uint32_t>(),
                                    &pos_1m_val, sizeof(pos_1m_val), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M batch row_position");
                    check(hipMemcpy(ex.batch_context_storage.row_sequence_slots.data<uint32_t>(),
                                    &seq1m_slot, sizeof(seq1m_slot), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M batch row_sequence_slot");
                    check(hipMemcpy(ex.batch_context_storage.output_rows.data<uint32_t>(),
                                    &out_row_val, sizeof(out_row_val), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M batch output_rows");

                    std::vector<shelf::bf16_t> host_ext_in(2048u);
                    for (uint32_t c = 0u; c < 2048u; ++c) {
                        const float v = 0.01f * std::sin(0.017f * float((333 * 29 + c) % 257));
                        host_ext_in[c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                    }
                    check(hipMemcpy(ex.input_hidden.data<shelf::bf16_t>(), host_ext_in.data(),
                                    2048u * sizeof(shelf::bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M ple input hidden");

                    // Ensure 1-row DeviceRequestDescriptor carries visible sequence length = 2104 (526 blocks).
                    rt::DeviceRequestDescriptor req_desc{};
                    req_desc.request_handle = seq_1m.value().request_handle();
                    req_desc.row_begin = 0u;
                    req_desc.row_count = 1u;
                    req_desc.prefix_length = 2103u;
                    req_desc.sequence_length = 2104u;
                    req_desc.output_index = 0u;
                    req_desc.execution_class = rt::ExecutionClass::DECODE;
                    req_desc.compute_logits = 1u;
                    req_desc.output_count = 1u;
                    check(hipMemcpy(ex.batch_context_storage.requests.data<rt::DeviceRequestDescriptor>(),
                                    &req_desc, sizeof(req_desc), hipMemcpyHostToDevice) == hipSuccess,
                          "upload 1M device request descriptor");
                    check(ex.host_request_staging != nullptr, "1M host_request_staging ready");
                    if (ex.host_request_staging != nullptr) {
                        std::memcpy(ex.host_request_staging, &req_desc, sizeof(req_desc));
                    }
                    check(hipMemset(ex.execution_status.data<uint32_t>(), 0, sizeof(uint32_t)) == hipSuccess,
                          "zero execution status");

                    auto ws_base = ex.execution_workspace.data<uint8_t>();
                    const uint64_t ws_bytes = ex.execution_workspace.allocation_bytes();
                    const uint64_t scratch_off =
                        (static_cast<uint64_t>(base_prog->workspace.total_bytes) + 255ull) & ~255ull;
                    const uint64_t attn_off =
                        (scratch_off + 3145728ull * sizeof(float) + 255ull) & ~255ull;
                    const uint64_t score_bytes =
                        static_cast<uint64_t>(shelf::kernel::kQsaScoreRowTile) *
                        shelf::kernel::kQsaScoreBlockTile * sizeof(float);
                    const uint64_t state_bytes =
                        static_cast<uint64_t>(shelf::kernel::kQsaScoreRowTile) * 2u *
                        shelf::kernel::kQsaSelectMaxTopK * sizeof(float);
                    const uint64_t qsa_total = score_bytes + 2u * state_bytes;
                    const uint64_t qsa_base =
                        (attn_off + shelf::runtime::kDecodeAttnPartialBytes + 255ull) & ~255ull;
                    const uint64_t qsa_end = (qsa_base + qsa_total + 255ull) & ~255ull;
                    constexpr uint64_t kCtrlBytes = (sizeof(shelf::kernel::MoePersistentCtrl) + 255ull) & ~255ull;
                    const uint64_t ctrl_off = (ws_bytes - kCtrlBytes) & ~255ull;
                    const uint64_t exl3_wspace_end = ctrl_off;
                    const auto exl3 = rt::exl3_workspace_bytes(ec.max_batch_rows, ec.exl3_linear_shape);
                    const uint64_t exl3_xrot_bytes = exl3.xrot;
                    const uint64_t exl3_dense_bytes = exl3.dense;
                    const uint64_t exl3_accum_bytes = exl3.accum;

                    shelf::execution::HostExecutionContext dctx{};
                    dctx.role = rt::ExecutionRole::Decode;
                    dctx.actual_rows = 1u;
                    dctx.actual_outputs = 1u;
                    dctx.num_requests = 1u;
                    dctx.num_decode_requests = 1u;
                    dctx.model_state = ex.host_model_state;
                    dctx.model_state.block_table.block_tables = dev_bt_res.value().data<uint32_t>();
                    dctx.model_state.block_table.block_table_stride = kBt1mPages;
                    dctx.weights = ex.host_weight_slots.data();
                    dctx.device_weights = ex.host_weight_table;
                    dctx.weight_count = base_prog->weight_slot_count;
                    dctx.parameters = ex.host_parameter_table;
                    dctx.parameter_count = base_prog->parameter_slot_count;
                    dctx.host_parameters = ex.host_parameter_slots.data();
                    dctx.host_parameter_count = static_cast<uint32_t>(ex.host_parameter_slots.size());
                    dctx.row_positions = ex.batch_context_storage.row_positions.data<uint32_t>();
                    dctx.rope_positions = nullptr;
                    dctx.rope_inv_freq = ex.rope_inv_freq.data<double>();
                    dctx.rope_table_stride = ex.rope_table_stride;
                    dctx.rope_table_count = ex.rope_table_count;
                    dctx.row_sequence_slots = ex.batch_context_storage.row_sequence_slots.data<uint32_t>();
                    dctx.external_input_count = base_prog->external_input_count;
                    dctx.external_output_count = base_prog->external_output_count;
                    dctx.external_input_storage[0] = ex.batch_context_storage.token_ids.data<void>();
                    dctx.external_input_storage[1] = ex.input_hidden.data<void>();
                    dctx.external_inputs = dctx.external_input_storage;
                    dctx.external_output_storage[0] = ex.output_hidden.data<void>();
                    dctx.external_output_storage[1] = ex.logits.data<void>();
                    dctx.external_output_storage[2] = ex.sampled_tokens.data<void>();
                    dctx.external_output_storage[3] = ex.token_hidden.data<void>();
                    dctx.external_outputs = dctx.external_output_storage;
                    dctx.error_word = ex.execution_status.data<uint32_t>();
                    dctx.bucket_m = static_cast<uint32_t>(base_prog->row_bucket);
                    dctx.staging = ex.dispatch_staging;
                    dctx.staging_bytes = ex.dispatch_staging_bytes;
                    dctx.host_staging = ex.host_dispatch_staging;
                    dctx.staging_pool = &ex.staging_pool;
                    const size_t meta_idx = static_cast<size_t>(base_prog - &ex.program_set.programs[0]);
                    dctx.program_meta =
                        (meta_idx < ex.program_staging_meta.size())
                            ? &ex.program_staging_meta[meta_idx]
                            : nullptr;
                    dctx.batch_context = ex.batch_context;
                    dctx.staged_requests =
                        static_cast<const rt::DeviceRequestDescriptor*>(ex.host_request_staging);
                    dctx.staged_request_count = 1u;
                    dctx.device_requests = ex.batch_context_storage.requests.data<rt::DeviceRequestDescriptor>();
                    dctx.output_sampling_params =
                        ex.batch_context_storage.output_sampling_params.data<rt::DeviceSamplingParams>();
                    dctx.device_output_rows =
                        ex.batch_context_storage.output_rows.data<uint32_t>();
                    dctx.workspace = ws_base;
                    dctx.workspace_bytes = ws_bytes;
                    dctx.scratch = reinterpret_cast<float*>(ws_base + scratch_off);
                    dctx.scratch_floats = 3145728u;
                    dctx.decode_attn_partials = ws_base + attn_off;
                    dctx.decode_attn_partial_bytes = static_cast<uint32_t>(shelf::runtime::kDecodeAttnPartialBytes);
                    dctx.qsa_scores = reinterpret_cast<float*>(ws_base + qsa_base);
                    dctx.qsa_topk_scores = reinterpret_cast<float*>(
                        reinterpret_cast<uint8_t*>(dctx.qsa_scores) + score_bytes);
                    dctx.qsa_topk_indices = reinterpret_cast<int32_t*>(
                        reinterpret_cast<uint8_t*>(dctx.qsa_topk_scores) + state_bytes);
                    dctx.moe_persistent_ctrl = ws_base + ctrl_off;
                    dctx.moe_persistent_ctrl_bytes = kCtrlBytes;
                    if (qsa_end + exl3_xrot_bytes + exl3_dense_bytes + exl3_accum_bytes < exl3_wspace_end) {
                        dctx.exl3_xrot = ws_base + qsa_end;
                        dctx.exl3_xrot_bytes = static_cast<uint32_t>(exl3_xrot_bytes);
                        dctx.exl3_dense = ws_base + qsa_end + exl3_xrot_bytes;
                        dctx.exl3_dense_bytes = exl3_dense_bytes;
                        dctx.exl3_accum = ws_base + qsa_end + exl3_xrot_bytes + exl3_dense_bytes;
                        dctx.exl3_accum_bytes = exl3_accum_bytes;
                        dctx.exl3_rowsum = ws_base + qsa_end + exl3_xrot_bytes + exl3_dense_bytes + exl3_accum_bytes;
                        dctx.exl3_rowsum_bytes = exl3_wspace_end - (qsa_end + exl3_xrot_bytes + exl3_dense_bytes + exl3_accum_bytes);
                    }
                    dctx.spec.min_visible_tokens = 2104u;
                    dctx.spec.max_visible_tokens = 2104u;
                    dctx.custom_decode_cache = &ex.custom_decode_cache;

                    if (base_prog->plan_scratch_slot != rt::kNoWorkspace &&
                        base_prog->plan_scratch_slot < base_prog->workspace.ranges.size()) {
                        const auto& pr = base_prog->workspace.ranges[base_prog->plan_scratch_slot];
                        if (pr.offset + pr.bytes <= ws_bytes) {
                            check(hipMemsetAsync(ws_base + pr.offset, 0, pr.bytes, stream) == hipSuccess,
                                  "zero 1M plan scratch");
                        }
                    }

                    size_t last_qsa_sel = base_prog->dispatches.size();
                    for (size_t di = 0u; di < base_prog->dispatches.size(); ++di) {
                        if (base_prog->dispatches[di].kernel_id == rt::KernelId::QSA_SELECT) {
                            last_qsa_sel = di;
                        }
                    }
                    check(last_qsa_sel < base_prog->dispatches.size(), "found layer-39 QSA_SELECT");

                    constexpr size_t kMaskWords = (526u + 31u) / 32u;  // 17 words
                    constexpr size_t kMaskBytes = kMaskWords * sizeof(uint32_t);
                    mask_1m.assign(kMaskWords, 0u);

                    if (!enable_mega && last_qsa_sel < base_prog->dispatches.size()) {
                        auto st1 = shelf::execution::execute_program_range(
                            *base_prog, dctx, stream, 0u, last_qsa_sel + 1u);
                        if (!st1.ok()) {
                            std::fprintf(stderr, "std 1M prefix err: %s\n", st1.message().c_str());
                        }
                        check(st1.ok(), "std 1M prefix through layer-39 QSA_SELECT");
                        auto mask_val = shelf::execution::resolve_host_value(
                            *base_prog, rt::ValueId{base_prog->dispatches[last_qsa_sel].output_slots[0]}, dctx);
                        check(mask_val.ok() && mask_val.value().ptr != nullptr, "resolve std 1M mask");
                        if (mask_val.ok() && mask_val.value().ptr != nullptr) {
                            check(hipMemcpyAsync(mask_1m.data(), mask_val.value().ptr, kMaskBytes,
                                                 hipMemcpyDeviceToHost, stream) == hipSuccess,
                                  "copy std 1M mask");
                        }
                        auto st2 = shelf::execution::execute_program_range(
                            *base_prog, dctx, stream, last_qsa_sel + 1u, base_prog->dispatches.size());
                        if (!st2.ok()) {
                            std::fprintf(stderr, "std 1M tail err: %s\n", st2.message().c_str());
                        }
                        check(st2.ok(), "std 1M tail");
                    } else if (enable_mega) {
                        auto mres = shelf::qwen4::try_qwen4_35b_megakernel(*base_prog, dctx, stream);
                        if (!mres.ok()) {
                            std::fprintf(stderr, "mega 1M err: %s\n", mres.status().message().c_str());
                        } else if (!mres.value()) {
                            std::fprintf(stderr, "mega 1M returned false\n");
                        }
                        check(mres.ok() && mres.value(), "mega 1M direct run");
                        check(shelf::qwen4::copy_qwen4_35b_megakernel_last_block_mask(
                                  static_cast<const shelf::qwen4::Qwen4_35bMegakernelCache*>(ex.custom_decode_cache), mask_1m.data(), kMaskBytes, stream).ok(),
                              "copy mega 1M mask");
                    }
                    check(hipStreamSynchronize(stream) == hipSuccess, "sync 1M direct step");

                    uint32_t err_host = 0u;
                    check(hipMemcpy(&err_host, ex.execution_status.data<uint32_t>(), sizeof(uint32_t),
                                    hipMemcpyDeviceToHost) == hipSuccess,
                          "copy 1M status word");
                    check(err_host == 0u, "1M direct step error_word == COMPLETE");

                    logits_1m.resize(kVocab);
                    check(hipMemcpy(logits_1m.data(), ex.logits.data<float>(),
                                    kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                          "copy 1M logits");

                    const auto& qsa_view = ex.host_model_state.qsa;
                    block_525_1m.resize(10u * 128u);
                    for (uint32_t l = 0u; l < 10u; ++l) {
                        const shelf::bf16_t* src = qsa_view.pooled_base +
                            static_cast<size_t>(seq1m_slot) * qsa_view.pooled_slot_stride +
                            static_cast<size_t>(l) * qsa_view.pooled_layer_stride +
                            static_cast<size_t>(525u) * 128u;
                        check(hipMemcpy(block_525_1m.data() + static_cast<size_t>(l) * 128u, src,
                                        128u * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
                              "copy 1M pooled block 525");
                    }
                }
            }
        }

        if (seq_1m.ok()) (void)st::release_paged_sequence_state(seq_1m.value(), stream);
        check(q35::executor_shutdown(ex).ok(), "long-ctx executor_shutdown");
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    };

    std::vector<float> ref_e2e, mega_e2e, ref_1m, mega_1m;
    std::vector<uint16_t> ref_pooled, mega_pooled;
    std::vector<uint32_t> ref_mask, mega_mask;
    run_long(false, ref_e2e, ref_1m, ref_pooled, ref_mask);
    run_long(true, mega_e2e, mega_1m, mega_pooled, mega_mask);

    check(ref_e2e.size() == kVocab && mega_e2e.size() == kVocab, "E2E >512 blocks logits size");
    if (ref_e2e.size() == kVocab && mega_e2e.size() == kVocab) {
        double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        for (size_t i = 0u; i < kVocab; ++i) {
            const float a = ref_e2e[i], b = mega_e2e[i];
            max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
            dot += double(a) * double(b);
            na += double(a) * double(a);
            nb += double(b) * double(b);
            if (a > ref_e2e[arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (b > mega_e2e[arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[qsa_over_512_blocks=526 e2e] cos=%.7f max_abs=%.6f top1=(%u,%u)\n",
                    cos_sim, max_abs, arg_ref, arg_mega);
        check(cos_sim >= 0.9998 && max_abs <= 0.05 && arg_ref == arg_mega,
              "E2E >512 QSA blocks decode logits + top1 match");
    }

    // Rev3 #4: verify bit-for-bit QSA block_mask (512 selected of 526), pooled K[525], and logits at actual row_positions=1,048,572.
    check(!ref_mask.empty() && ref_mask.size() == mega_mask.size(), "1M QSA mask captured");
    if (!ref_mask.empty() && ref_mask.size() == mega_mask.size()) {
        uint32_t ref_ones = 0u, mega_ones = 0u, diff_bits = 0u;
        for (uint32_t b = 0u; b < 526u; ++b) {
            const uint32_t rbit = (ref_mask[b >> 5u] >> (b & 31u)) & 1u;
            const uint32_t mbit = (mega_mask[b >> 5u] >> (b & 31u)) & 1u;
            ref_ones += rbit;
            mega_ones += mbit;
            if (rbit != mbit) ++diff_bits;
        }
        std::printf("[qsa_long_ctx row_pos=%u mask] blocks=526 ref_sel=%u mega_sel=%u diff_bits=%u\n",
                    kLongQsaPos, ref_ones, mega_ones, diff_bits);
        check(ref_ones == 512u && mega_ones == 512u && diff_bits == 0u,
              "QSA block_mask (512 selected of 526) matches bit-for-bit at row_positions=1048572");
    }

    check(ref_pooled.size() == 10u * 128u && mega_pooled.size() == 10u * 128u,
          "long-ctx pooled block 525 captured at row_positions=1048572");
    if (ref_pooled.size() == mega_pooled.size() && !ref_pooled.empty()) {
        double max_p = 0.0, pdot = 0.0, pna = 0.0, pnb = 0.0;
        for (size_t i = 0u; i < ref_pooled.size(); ++i) {
            const float a = __bfloat162float(__ushort_as_bfloat16(ref_pooled[i]));
            const float b = __bfloat162float(__ushort_as_bfloat16(mega_pooled[i]));
            max_p = std::max(max_p, std::abs(double(a) - double(b)));
            pdot += double(a) * double(b);
            pna += double(a) * double(a);
            pnb += double(b) * double(b);
        }
        const double pcos = (pna > 0.0 && pnb > 0.0) ? pdot / (std::sqrt(pna) * std::sqrt(pnb)) : 0.0;
        std::printf("[qsa_long_ctx row_pos=%u pooled_525] cos=%.8f max_abs=%.6f\n",
                    kLongQsaPos, pcos, max_p);
        check(pcos >= 0.9998 && max_p <= 0.1,
              "long-ctx pooled K RoPE at row_positions=1048572 matches reference");
    }

    check(ref_1m.size() == kVocab && mega_1m.size() == kVocab, "1M row_positions logits size");
    if (ref_1m.size() == kVocab && mega_1m.size() == kVocab) {
        double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        for (size_t i = 0u; i < kVocab; ++i) {
            const float a = ref_1m[i], b = mega_1m[i];
            max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
            dot += double(a) * double(b);
            na += double(a) * double(a);
            nb += double(b) * double(b);
            if (a > ref_1m[arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (b > mega_1m[arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[qsa_long_ctx row_pos=%u logits] cos=%.7f max_abs=%.6f top1=(%u,%u)\n",
                    kLongQsaPos, cos_sim, max_abs, arg_ref, arg_mega);
        check(cos_sim >= 0.9998 && max_abs <= 0.05 && arg_ref == arg_mega,
              "long-ctx row_positions=1048572 decode logits + top1 match reference");
    }
}

void test_qsa_compacted_rotg4_long_context_parity(hipStream_t stream, uint32_t k_bits) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 8256u;       // 2064 QSA blocks (> 8192 visible_tok)
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = (kMaxSeq + kPageTokens - 1u) / kPageTokens;  // 516 pages
    constexpr uint32_t kPrefillTokens = 8200u;  // 2050 complete QSA blocks
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);
    const shelf::kernel::RotG4KVCacheFormat rot_fmt{static_cast<uint8_t>(k_bits), 4u, 16u};
    const char* kv_tag = (k_bits == 5u) ? "k5v4" : "k4v4";

    auto arena_res = shelf::gpu::GpuArena::create(0, 2560ull * 1024ull * 1024ull);
    check(arena_res.ok(), "rotg4 compacted 8K arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(8256u + k_bits);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "rotg4 compacted 8K lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_8k = [&](bool enable_mega, std::vector<float>& logits_out,
                      std::vector<uint32_t>& mask_out, uint64_t& decode_launches) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
        auto run_arena_res = shelf::gpu::GpuArena::create(0, 1280ull * 1024ull * 1024ull);
        check(run_arena_res.ok(), "rotg4 compacted 8K run arena");
        if (!run_arena_res.ok()) return;
        shelf::gpu::GpuArena run_arena = run_arena_res.release();

        auto slots = st::SequenceSlotPool::create(run_arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(run_arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(run_arena, kPages, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::ROTG4, rot_fmt);
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "rotg4 compacted 8K seq");

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = kMaxSeq / 4u;  // 2064 blocks
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 1024u;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), run_arena, ec);
        check(ex_res.ok(), "rotg4 compacted 8K create_executor");
        if (!ex_res.ok()) return;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.019f * float((tok * 31 + c) % 257));
                    out[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> reqs;
        for (uint32_t off = 0u; off < kPrefillTokens; off += 820u) {
            const uint32_t n = std::min<uint32_t>(820u, kPrefillTokens - off);
            std::vector<int32_t> chunk(n);
            for (uint32_t i = 0u; i < n; ++i) {
                chunk[i] = static_cast<int32_t>((off + i * 17u + 3u) % (kVocab - 1u));
            }
            auto pr = q35::execute_batch(ex, make_batch(seq.value(), reqs, chunk), stream);
            if (!pr.ok()) {
                std::fprintf(stderr, "rotg4 compacted 8K prefill chunk off=%u failed: %s\n",
                             off, pr.status().message().c_str());
            }
            check(pr.ok(), "rotg4 compacted 8K prefill chunk");
            if (!pr.ok()) {
                (void)st::release_paged_sequence_state(seq.value(), stream);
                (void)q35::executor_shutdown(ex);
                return;
            }
        }

        // Decode step at pos=8200 (visible_tok = 8201 > 8192; 2050 complete blocks + tail block 2050).
        shelf::execution::perf_stats_reset();
        const std::vector<int32_t> tok_8k{555};
        auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, tok_8k), stream);
        check(dr.ok(), "rotg4 compacted 8K decode step");
        check(hipStreamSynchronize(stream) == hipSuccess, "rotg4 compacted 8K sync");
        decode_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
        if (dr.ok()) {
            logits_out.resize(kVocab);
            check(hipMemcpy(logits_out.data(), dr.value().logits.data(),
                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "rotg4 compacted 8K copy logits");
        }
        if (enable_mega) {
            constexpr size_t kMaskWords = (kMaxSeq / 4u + 31u) / 32u;
            mask_out.assign(kMaskWords, 0u);
            check(shelf::qwen4::copy_qwen4_35b_megakernel_last_block_mask(
                      static_cast<const shelf::qwen4::Qwen4_35bMegakernelCache*>(ex.custom_decode_cache), mask_out.data(),
                      kMaskWords * sizeof(uint32_t), stream).ok(),
                  "rotg4 compacted 8K copy mega mask");
        }

        (void)st::release_paged_sequence_state(seq.value(), stream);
        check(q35::executor_shutdown(ex).ok(), "rotg4 compacted 8K executor_shutdown");
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        unsetenv("SHELF_QWEN35_PERF_STATS");
    };

    std::vector<float> ref_logits, mega_logits;
    std::vector<uint32_t> unused_ref_mask, mega_mask;
    uint64_t ref_launches = 0u, mega_launches = 0u;
    run_8k(false, ref_logits, unused_ref_mask, ref_launches);
    run_8k(true, mega_logits, mega_mask, mega_launches);

    check(ref_launches > 500u, "rotg4 compacted 8K ref launches > 500");
    check(mega_launches > 0u && mega_launches <= 8u, "rotg4 compacted 8K mega launches <= 8");

    if (!mega_mask.empty()) {
        uint32_t sel_cnt = 0u, distant_cnt = 0u;
        for (uint32_t b = 0u; b < 2050u; ++b) {
            if (((mega_mask[b >> 5u] >> (b & 31u)) & 1u) != 0u) {
                ++sel_cnt;
                if (b >= 512u) ++distant_cnt;
            }
        }
        const bool tail_set = ((mega_mask[2050u >> 5u] >> (2050u & 31u)) & 1u) != 0u;
        std::printf("[qsa_compacted_rotg4_%s visible_tok=8201] sel_complete=%u distant_gt512=%u tail_2050=%d\n",
                    kv_tag, sel_cnt, distant_cnt, int(tail_set));
        check(sel_cnt == 512u && distant_cnt > 0u && tail_set,
              "compacted ROTG4 8K selects 512 sparse blocks (including >512) + local tail block");
    }

    check(ref_logits.size() == kVocab && mega_logits.size() == kVocab, "rotg4 compacted 8K logits size");
    if (ref_logits.size() == kVocab && mega_logits.size() == kVocab) {
        double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        bool finite = true;
        for (size_t i = 0u; i < kVocab; ++i) {
            const float a = ref_logits[i], b = mega_logits[i];
            if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
            max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
            dot += double(a) * double(b);
            na += double(a) * double(a);
            nb += double(b) * double(b);
            if (a > ref_logits[arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (b > mega_logits[arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[qsa_compacted_rotg4_%s visible_tok=8201 logits] cos=%.7f max_abs=%.6f top1=(%u,%u)\n",
                    kv_tag, cos_sim, max_abs, arg_ref, arg_mega);
        check(finite && cos_sim >= 0.9997 && max_abs <= 0.05 && arg_ref == arg_mega,
              "compacted ROTG4 8K decode logits + top1 match reference");
    }
}

void test_int8_w32_embed_tokens_megakernel(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "int8_w32 fallback arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(2026u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);
    weights.embed_tokens = make_int8_w32_matrix_gpu(arena, kVocab, cfg.hidden_size, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "int8_w32 fallback lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    auto run_once = [&](bool mega_env, std::vector<float>& logits_out, uint64_t& launches_out) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", mega_env ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
        auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::BF16, {});
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "int8_w32 fallback seq");

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = kMaxSeq / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 8u;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), arena, ec);
        if (!ex_res.ok()) {
            std::fprintf(stderr, "int8_w32 create_executor err: %s\n", ex_res.status().message().c_str());
        }
        check(ex_res.ok(), "int8_w32 create_executor");
        if (!ex_res.ok()) return;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.assign(static_cast<size_t>(b.num_tokens) * 2048u, shelf::bf16_t{0});
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> reqs;
        check(q35::execute_batch(ex, make_batch(seq.value(), reqs, {11, 27, 45, 89}), stream).ok(),
              "int8_w32 prefill");
        shelf::execution::perf_stats_reset();
        auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, {105}), stream);
        check(dr.ok(), "int8_w32 B=1 decode");
        check(hipStreamSynchronize(stream) == hipSuccess, "int8_w32 sync");
        launches_out = shelf::execution::perf_stats_instance().physical_kernel_launches;
        if (dr.ok()) {
            logits_out.resize(kVocab);
            check(hipMemcpy(logits_out.data(), dr.value().logits.data(),
                            kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "int8_w32 copy logits");
        }
        (void)st::release_paged_sequence_state(seq.value(), stream);
        (void)q35::executor_shutdown(ex);
    };

    std::vector<float> ref_l, mega_l;
    uint64_t ref_launches = 0u, mega_launches = 0u;
    run_once(false, ref_l, ref_launches);
    run_once(true, mega_l, mega_launches);
    check(ref_launches > 500u, "Int8W32 standard path uses >500 launches");
    check(mega_launches <= 8u && mega_launches > 0u,
          "Int8W32 embed_tokens executes inside megakernel (launches <= 8)");
    check(ref_l.size() == kVocab && mega_l.size() == kVocab, "Int8W32 logits size");
    if (ref_l.size() == kVocab && mega_l.size() == kVocab) {
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        bool finite = true;
        for (size_t i = 0u; i < kVocab; ++i) {
            if (!std::isfinite(ref_l[i]) || !std::isfinite(mega_l[i])) finite = false;
            dot += double(ref_l[i]) * double(mega_l[i]);
            na += double(ref_l[i]) * double(ref_l[i]);
            nb += double(mega_l[i]) * double(mega_l[i]);
            max_abs = std::max(max_abs, std::abs(double(ref_l[i]) - double(mega_l[i])));
            if (ref_l[i] > ref_l[arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (mega_l[i] > mega_l[arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[Int8W32 embed] ref_launches=%llu mega_launches=%llu cos=%.8f max_abs=%.6f top1=(%u,%u)\n",
                    static_cast<unsigned long long>(ref_launches),
                    static_cast<unsigned long long>(mega_launches), cos_sim, max_abs, arg_ref, arg_mega);
        check(finite && cos_sim >= 0.9998 && max_abs <= 0.02 && arg_ref == arg_mega,
              "Int8W32 embed_tokens megakernel matches standard path (cos >= 0.9998, top1 match)");
    }
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN35_PERF_STATS");
}

void apply_hybrid_hc_bf16_int8_w32_weights(
    shelf::gpu::GpuArena& arena,
    const shelf::qwen4::Qwen4TextConfig& cfg,
    q4::Qwen4ExpRankWeights& weights,
    std::mt19937& rng,
    float bf16_scale = 0.004f) {
    const uint32_t W = cfg.hc_count * cfg.hidden_size;
    const uint32_t L = cfg.hc_lowrank;
    const auto hc_bf_dn = make_bf16_matrix_gpu(arena, L, W, rng, bf16_scale);
    const auto hc_bf_up = make_bf16_matrix_gpu(arena, W, L, rng, bf16_scale);
    auto make_scaled_int8_w32 = [&](uint32_t rows, uint32_t cols) {
        shelf::weights::MatrixWeight w;
        w.quant_spec = shelf::quantization::QuantSpecId::BF16_V1;
        w.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
        w.encoding = shelf::weights::MatrixEncoding::Int8W32;
        w.preshuffled = false;
        w.rows = rows;
        w.cols = cols;
        w.k_padded = cols;
        w.experts = 1u;
        w.codes_row_stride_bytes = cols;
        w.scale_row_stride_bytes = (cols / 32u) * sizeof(uint16_t);
        std::vector<uint8_t> codes_host(static_cast<size_t>(rows) * cols);
        std::vector<uint16_t> scales_host(static_cast<size_t>(rows) * (cols / 32u));
        constexpr uint16_t kGroupScales[6] = {0x0C00u, 0x0E00u, 0x1000u, 0x1200u, 0x1400u, 0x1600u};
        for (uint8_t& c : codes_host) c = static_cast<uint8_t>(static_cast<int8_t>(int32_t(rng() % 201u) - 100));
        for (size_t idx = 0u; idx < scales_host.size(); ++idx) {
            scales_host[idx] = kGroupScales[(idx + rng()) % 6u];
        }
        w.codes = upload_tensor<uint8_t>(arena, {rows, cols}, codes_host).release();
        w.scales = upload_tensor<uint16_t>(arena, {rows, cols / 32u}, scales_host).release();
        return w;
    };
    const auto hc_i8_dn = make_scaled_int8_w32(L, W);
    const auto hc_i8_up = make_scaled_int8_w32(W, L);
    for (uint32_t li = 0u; li < 40u; ++li) {
        const auto& dn = (li < 20u) ? hc_bf_dn : hc_i8_dn;
        const auto& up = (li < 20u) ? hc_bf_up : hc_i8_up;
        weights.layers[li].attn_hyper_connection.input_mix_down = dn;
        weights.layers[li].attn_hyper_connection.input_mix_up = up;
        weights.layers[li].mlp_hyper_connection.input_mix_down = dn;
        weights.layers[li].mlp_hyper_connection.input_mix_up = up;
    }
    weights.mixer.input_mix_down = hc_i8_dn;
    weights.mixer.input_mix_up = hc_i8_up;
}

void test_hybrid_hc_bf16_int8_w32_megakernel(hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "hybrid hc arena");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(777u);
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);
    apply_hybrid_hc_bf16_int8_w32_weights(arena, cfg, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "hybrid hc lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    auto run_once = [&](bool mega_env, std::vector<std::vector<float>>& logits_steps,
                        uint64_t& launches_out, uint64_t& fallbacks_out) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", mega_env ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
        auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::BF16, {});
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(seq.ok(), "hybrid hc seq");

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = kMaxSeq / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 8u;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), arena, ec);
        check(ex_res.ok(), "hybrid hc create_executor");
        if (!ex_res.ok()) return;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& out) {
            out.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.011f * float((tok * 13 + c) % 251));
                    out[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> reqs;
        check(q35::execute_batch(ex, make_batch(seq.value(), reqs, {11, 27, 45, 89}), stream).ok(),
              "hybrid hc prefill");
        logits_steps.resize(4u);
        launches_out = 0u;
        fallbacks_out = 0u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            shelf::execution::perf_stats_reset();
            auto dr = q35::execute_batch(ex, make_batch(seq.value(), reqs, {static_cast<int32_t>(105 + s)}), stream);
            check(dr.ok(), "hybrid hc B=1 decode");
            check(hipStreamSynchronize(stream) == hipSuccess, "hybrid hc sync");
            const auto& ps = shelf::execution::perf_stats_instance();
            if (s == 0u) launches_out = ps.physical_kernel_launches;
            const uint32_t samp_slot = shelf::execution::kernel_slot(shelf::runtime::KernelId::SAMPLING);
            const uint64_t samp_fb = (samp_slot < shelf::execution::kKernelIdCount) ? ps.kernels[samp_slot].fallback : 0u;
            fallbacks_out += (ps.correctness_fallbacks - samp_fb);
            if (dr.ok()) {
                logits_steps[s].resize(kVocab);
                check(hipMemcpy(logits_steps[s].data(), dr.value().logits.data(),
                                kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "hybrid hc copy logits");
            }
        }
        (void)st::release_paged_sequence_state(seq.value(), stream);
        (void)q35::executor_shutdown(ex);
    };

    std::vector<std::vector<float>> ref_steps, mega_steps;
    uint64_t ref_launches = 0u, mega_launches = 0u, ref_fb = 0u, mega_fb = 0u;
    run_once(false, ref_steps, ref_launches, ref_fb);
    run_once(true, mega_steps, mega_launches, mega_fb);
    check(ref_launches > 500u, "hybrid hc m0 uses standard dispatch");
    check(mega_launches > 0u && mega_launches <= 8u, "hybrid hc m1 runs inside megakernel");
    check(ref_fb == 0u && mega_fb == 0u, "hybrid hc zero correctness fallbacks");
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (ref_steps[s].size() != kVocab || mega_steps[s].size() != kVocab) continue;
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        uint32_t arg_ref = 0u, arg_mega = 0u;
        bool finite = true;
        for (size_t i = 0u; i < kVocab; ++i) {
            if (!std::isfinite(ref_steps[s][i]) || !std::isfinite(mega_steps[s][i])) finite = false;
            dot += double(ref_steps[s][i]) * double(mega_steps[s][i]);
            na += double(ref_steps[s][i]) * double(ref_steps[s][i]);
            nb += double(mega_steps[s][i]) * double(mega_steps[s][i]);
            max_abs = std::max(max_abs, std::abs(double(ref_steps[s][i]) - double(mega_steps[s][i])));
            if (ref_steps[s][i] > ref_steps[s][arg_ref]) arg_ref = static_cast<uint32_t>(i);
            if (mega_steps[s][i] > mega_steps[s][arg_mega]) arg_mega = static_cast<uint32_t>(i);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        std::printf("[hybrid HC step=%u] ref_launches=%llu mega_launches=%llu fb=(%llu,%llu) cos=%.8f max_abs=%.6f top1=(%u,%u)\n",
                    s,
                    static_cast<unsigned long long>(ref_launches),
                    static_cast<unsigned long long>(mega_launches),
                    static_cast<unsigned long long>(ref_fb),
                    static_cast<unsigned long long>(mega_fb),
                    cos_sim, max_abs, arg_ref, arg_mega);
        check(finite && cos_sim >= 0.9995 && max_abs <= 0.02 && arg_ref == arg_mega,
              "hybrid HC megakernel matches m0 standard path");
    }
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN35_PERF_STATS");
}


void run_verify_parity_suite(const char* tag,
                             uint32_t m_rows,
                             shelf::kernel::KVCacheDType kv_dtype,
                             shelf::kernel::RotG4KVCacheFormat rot_fmt,
                             hipStream_t stream,
                             bool hybrid_hc = false,
                             uint32_t prefill_len = 4u,
                             const std::vector<uint32_t>& tap_layers = {}) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = kMaxSeq / kPageTokens;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 3072ull * 1024ull * 1024ull);
    check(arena_res.ok(), "verify GpuArena::create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(700u + m_rows * 17u + static_cast<uint32_t>(kv_dtype) +
                     (hybrid_hc ? 97u : 0u) + prefill_len * 3u +
                     static_cast<uint32_t>(tap_layers.size()) * 29u +
                     (m_rows == 16u
                          ? (kv_dtype == shelf::kernel::KVCacheDType::ROTG4 ? 41u : 13u)
                          : 0u));
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);
    if (hybrid_hc) {
        apply_hybrid_hc_bf16_int8_w32_weights(arena, cfg, weights, rng, 0.0005f);
    }

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    lopts.hidden_taps = tap_layers;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "verify lower_qwen4_to_primitives");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    const uint32_t gdn_layers = static_cast<uint32_t>(gdn_layout.num_gdn_states);
    const uint32_t capture_rows = m_rows - 1u;
    const uint32_t ple_elems = m_rows * 3u * 8192u;
    const uint32_t gdn_conv_stride = 3u * gdn_layout.conv_history_stride;
    const uint32_t gdn_conv_elems = gdn_layers * capture_rows * gdn_conv_stride;
    const uint32_t compact_delta_stride = m_rows * 32u * 128u;
    const uint32_t compact_k_stride = m_rows * 32u * 128u;
    const uint32_t compact_a_stride = m_rows * 32u;
    const uint32_t qsa_partial_stride = m_rows * 4u * 128u;
    const uint32_t qsa_count_stride = m_rows * 2u;

    struct VerifyRunResult {
        std::vector<float> logits;
        std::vector<uint16_t> ple_hist;
        std::vector<uint16_t> gdn_conv_hist;
        std::vector<float> compact_delta;
        std::vector<float> compact_k;
        std::vector<float> compact_a;
        std::vector<uint16_t> qsa_partial;
        std::vector<uint32_t> qsa_counts;
        std::vector<float> gdn_rec_before;
        std::vector<float> gdn_rec_after;
        std::vector<std::vector<uint16_t>> tap_hidden;
        uint64_t launches = 0u;
    };

    const bool standard_verify = kv_dtype == shelf::kernel::KVCacheDType::BF16 && m_rows > 8u;
    auto run_once = [&](bool enable_mega, VerifyRunResult& out) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", "0", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);

        auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(slots.ok() && gdn.ok() && kv.ok() && seq.ok(), "verify state pools");

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = std::max(8u, m_rows);
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = std::max(8u, m_rows);
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;
        ec.target_hidden_tap_count = static_cast<uint32_t>(tap_layers.size());
        for (size_t t = 0u; t < tap_layers.size(); ++t) {
            ec.target_hidden_taps[t] = tap_layers[t];
        }

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), arena, ec);
        check(ex_res.ok(), "verify create_executor");
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& ext) {
            ext.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.013f * float((tok * 17 + c) % 251));
                    ext[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> reqs;
        for (uint32_t off = 0u; off < prefill_len; off += ec.max_batch_rows) {
            const uint32_t chunk = std::min(ec.max_batch_rows, prefill_len - off);
            std::vector<int32_t> chunk_toks;
            chunk_toks.reserve(chunk);
            for (uint32_t i = 0u; i < chunk; ++i) {
                chunk_toks.push_back(static_cast<int32_t>(11u + (off + i) * 19u));
            }
            auto pr = q35::execute_batch(ex, make_batch(seq.value(), reqs, chunk_toks), stream);
            if (!pr.ok()) {
                std::fprintf(stderr, "verify prefill err (mega=%d hybrid=%d off=%u): %s\n",
                             int(enable_mega), int(hybrid_hc), off, pr.status().message().c_str());
            }
            check(pr.ok(), "verify prefill");
        }
        check(q35::execute_batch(ex, make_batch(seq.value(), reqs, {105}), stream).ok(),
              "verify decode warmup");
        check(hipStreamSynchronize(stream) == hipSuccess, "verify warmup sync");

        const auto gdn_dev = gdn.value().device_view();
        const size_t rec_floats = gdn_dev.recurrent_slot_stride;
        const uint32_t slot_id = seq.value().request_handle().slot;
        const float* rec_ptr = gdn_dev.recurrent_base +
            static_cast<size_t>(slot_id) * gdn_dev.recurrent_slot_stride;
        out.gdn_rec_before.resize(rec_floats);
        check(hipMemcpy(out.gdn_rec_before.data(), rec_ptr, rec_floats * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy gdn rec before");

        auto ple_buf = upload_tensor<uint16_t>(
            arena, {ple_elems}, std::vector<uint16_t>(ple_elems, 0u)).release();
        auto gdn_hist_res = q35::create_gdn_spec_history(arena, gdn.value(), capture_rows, false);
        check(gdn_hist_res.ok(), "create_gdn_spec_history");
        auto gdn_hist = gdn_hist_res.release();
        auto compact_res = q35::create_gdn_compact_log(arena, gdn_dev, m_rows);
        check(compact_res.ok(), "create_gdn_compact_log");
        auto compact_view = compact_res.release();
        compact_view.defer_state_store = 1u;
        auto qsa_p_buf = upload_tensor<uint16_t>(
            arena, {10u * qsa_partial_stride},
            std::vector<uint16_t>(10u * qsa_partial_stride, 0u)).release();
        auto qsa_c_buf = upload_tensor<uint32_t>(
            arena, {10u * qsa_count_stride},
            std::vector<uint32_t>(10u * qsa_count_stride, 0u)).release();

        q35::SpecVerifyStateView view;
        view.gdn_history = q35::gdn_spec_history_view(gdn_hist, capture_rows);
        view.gdn_compact = compact_view;
        view.qsa_history.partial = qsa_p_buf.data<shelf::bf16_t>();
        view.qsa_history.counts = qsa_c_buf.data<uint32_t>();
        view.qsa_history.rows = m_rows;
        view.qsa_history.partial_state_stride = qsa_partial_stride;
        view.qsa_history.count_state_stride = qsa_count_stride;
        view.ple_history.store = ple_buf.data<shelf::bf16_t>();
        view.ple_history.rows = m_rows;
        view.ple_history.state_stride = ple_elems;
        q35::ExecuteBatchOptions opts = q35::make_verify_options(view, false);

        std::vector<int32_t> vtokens;
        for (uint32_t m = 0u; m < m_rows; ++m) vtokens.push_back(static_cast<int32_t>(210 + m * 13u));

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
        vbatch.token_ids = vtokens.data();
        vbatch.token_ids_location = rt::TokenIdsLocation::Host;
        vbatch.requests = reqs;
        vbatch.num_tokens = m_rows;
        vbatch.num_requests = 1u;
        vbatch.num_decode_requests = 0u;
        vbatch.num_verify_requests = 1u;
        vbatch.num_prefill_requests = 0u;
        vbatch.speculative_verify = true;

        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        shelf::execution::perf_stats_reset();
        auto vr = q35::execute_batch(ex, vbatch, stream, opts);
        if (!vr.ok()) {
            std::fprintf(stderr, "verify err (mega=%d): %s\n",
                         int(enable_mega), vr.status().message().c_str());
        }
        check(vr.ok(), "verify execute_batch");
        check(hipStreamSynchronize(stream) == hipSuccess, "verify sync");
        out.launches = shelf::execution::perf_stats_instance().physical_kernel_launches;

        if (vr.ok()) {
            out.logits.resize(static_cast<size_t>(m_rows) * kVocab);
            check(hipMemcpy(out.logits.data(), vr.value().logits.data(),
                            out.logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "copy verify logits");
            out.tap_hidden.resize(tap_layers.size());
            for (size_t t = 0u; t < tap_layers.size(); ++t) {
                out.tap_hidden[t].resize(static_cast<size_t>(m_rows) * 2048u);
                check(hipMemcpy(out.tap_hidden[t].data(),
                                ex.dflash_target_hidden[t].data<uint16_t>(),
                                out.tap_hidden[t].size() * sizeof(uint16_t),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      "copy verify tap_hidden");
            }
        }
        out.ple_hist.resize(ple_elems);
        check(hipMemcpy(out.ple_hist.data(), ple_buf.data(), ple_elems * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy ple_hist");
        out.gdn_conv_hist.resize(gdn_conv_elems);
        check(hipMemcpy(out.gdn_conv_hist.data(), gdn_hist.conv.data(),
                        gdn_conv_elems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "copy gdn_conv_hist");
        out.compact_delta.resize(gdn_layers * compact_delta_stride);
        check(hipMemcpy(out.compact_delta.data(), compact_view.delta,
                        out.compact_delta.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy compact_delta");
        out.compact_k.resize(gdn_layers * compact_k_stride);
        check(hipMemcpy(out.compact_k.data(), compact_view.k,
                        out.compact_k.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy compact_k");
        out.compact_a.resize(gdn_layers * compact_a_stride);
        check(hipMemcpy(out.compact_a.data(), compact_view.a,
                        out.compact_a.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy compact_a");
        out.qsa_partial.resize(10u * qsa_partial_stride);
        check(hipMemcpy(out.qsa_partial.data(), qsa_p_buf.data(),
                        out.qsa_partial.size() * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy qsa_partial");
        out.qsa_counts.resize(10u * qsa_count_stride);
        check(hipMemcpy(out.qsa_counts.data(), qsa_c_buf.data(),
                        out.qsa_counts.size() * sizeof(uint32_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy qsa_counts");
        out.gdn_rec_after.resize(rec_floats);
        check(hipMemcpy(out.gdn_rec_after.data(), rec_ptr, rec_floats * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy gdn rec after");

        (void)q35::shutdown_gdn_spec_history(gdn_hist);

        (void)st::release_paged_sequence_state(seq.value(), stream);
        (void)q35::executor_shutdown(ex);
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");
        unsetenv("SHELF_QWEN35_PERF_STATS");
    };

    VerifyRunResult ref_res, mega_res;
    run_once(false, ref_res);
    run_once(true, mega_res);

    std::printf("[%s M=%u] launches std=%llu mega=%llu\n", tag, m_rows,
                static_cast<unsigned long long>(ref_res.launches),
                static_cast<unsigned long long>(mega_res.launches));
    check(ref_res.launches > 500u, "verify ref launches > 500");
    if (standard_verify) {
        check(mega_res.launches == ref_res.launches, "BF16 verify uses standard dispatch above eight rows");
        check(mega_res.logits == ref_res.logits && mega_res.gdn_conv_hist == ref_res.gdn_conv_hist &&
              mega_res.compact_delta == ref_res.compact_delta && mega_res.compact_k == ref_res.compact_k &&
              mega_res.compact_a == ref_res.compact_a && mega_res.ple_hist == ref_res.ple_hist,
              "BF16 verify fallback preserves logits and rollback history");
    } else {
        check(mega_res.launches > 0u && mega_res.launches <= 8u, "verify mega launches <= 8");
    }
    check(ref_res.gdn_rec_before == mega_res.gdn_rec_before,
          "verify paths start with identical GDN recurrent state");
    check(mega_res.gdn_rec_before == mega_res.gdn_rec_after,
          "verify mega defers GDN recurrent state writeback");

    const bool have_logits =
        ref_res.logits.size() == static_cast<size_t>(m_rows) * kVocab &&
        mega_res.logits.size() == static_cast<size_t>(m_rows) * kVocab;
    check(have_logits, "verify logits size");
    if (have_logits) {
        for (uint32_t m = 0u; m < m_rows; ++m) {
            double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
            uint32_t arg_ref = 0u, arg_mega = 0u;
            bool finite = true;
            const size_t base = static_cast<size_t>(m) * kVocab;
            for (size_t i = 0u; i < kVocab; ++i) {
                const float a = ref_res.logits[base + i];
                const float b = mega_res.logits[base + i];
                if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
                max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
                dot += double(a) * double(b);
                na += double(a) * double(a);
                nb += double(b) * double(b);
                if (a > ref_res.logits[base + arg_ref]) arg_ref = static_cast<uint32_t>(i);
                if (b > mega_res.logits[base + arg_mega]) arg_mega = static_cast<uint32_t>(i);
            }
            const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            std::printf("[%s M=%u row=%u logits] cos=%.7f max_abs=%.6f top1=(%u,%u)\n",
                        tag, m_rows, m, cos_sim, max_abs, arg_ref, arg_mega);
            const bool fused_q_fixture = kv_dtype == shelf::kernel::KVCacheDType::ROTG4 &&
                m_rows == 16u && std::getenv("SHELF_DISABLE_ATTN_Q_FUSION") == nullptr;
            const float ref_gap = ref_res.logits[base + arg_ref] - ref_res.logits[base + arg_mega];
            const float mega_gap = mega_res.logits[base + arg_mega] - mega_res.logits[base + arg_ref];
            const bool near_tie = fused_q_fixture && max_abs <= 0.005 &&
                std::max(ref_gap, mega_gap) <= 0.01f;
            check(finite && cos_sim >= (fused_q_fixture ? 0.99975 : 0.9998) && max_abs <= 0.03 &&
                      (arg_ref == arg_mega || near_tie),
                  "verify logits row match");
        }
    }

    auto check_bf16_vec = [&](const char* name, const std::vector<uint16_t>& a_v,
                              const std::vector<uint16_t>& b_v, double min_cos, double max_diff_ok) {
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        for (size_t i = 0u; i < a_v.size(); ++i) {
            const float a = __bfloat162float(__ushort_as_bfloat16(a_v[i]));
            const float b = __bfloat162float(__ushort_as_bfloat16(b_v[i]));
            max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
            dot += double(a) * double(b);
            na += double(a) * double(a);
            nb += double(b) * double(b);
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
        std::printf("[%s M=%u %s] cos=%.7f max_abs=%.6f\n", tag, m_rows, name, cos_sim, max_abs);
        check(cos_sim >= min_cos && max_abs <= max_diff_ok, name);
    };
    auto check_f32_vec = [&](const char* name, const std::vector<float>& a_v,
                             const std::vector<float>& b_v, double min_cos, double max_diff_ok) {
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        for (size_t i = 0u; i < a_v.size(); ++i) {
            const double a = double(a_v[i]), b = double(b_v[i]);
            max_abs = std::max(max_abs, std::abs(a - b));
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
        std::printf("[%s M=%u %s] cos=%.7f max_abs=%.6f\n", tag, m_rows, name, cos_sim, max_abs);
        check(cos_sim >= min_cos && max_abs <= max_diff_ok, name);
    };
    check_bf16_vec("ple_conv_history", ref_res.ple_hist, mega_res.ple_hist, 0.9998, 0.05);
    check_bf16_vec("gdn_conv_history", ref_res.gdn_conv_hist, mega_res.gdn_conv_hist, 0.9998, 0.05);
    check_f32_vec("gdn_compact_delta", ref_res.compact_delta, mega_res.compact_delta, 0.9998, 0.05);
    check_f32_vec("gdn_compact_k", ref_res.compact_k, mega_res.compact_k, 0.9998, 0.05);
    check_f32_vec("gdn_compact_a", ref_res.compact_a, mega_res.compact_a, 0.9998, 0.05);
    for (size_t t = 0u; t < tap_layers.size(); ++t) {
        char tap_name[64];
        std::snprintf(tap_name, sizeof(tap_name), "tap_hidden_%u", tap_layers[t]);
        check_bf16_vec(tap_name, ref_res.tap_hidden[t], mega_res.tap_hidden[t], 0.9998, 0.05);
    }
    check(ref_res.qsa_counts == mega_res.qsa_counts, "qsa_counts match reference");
    {
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        uint32_t printed = 0u;
        for (uint32_t l = 0u; l < 10u; ++l) {
            for (uint32_t m = 0u; m < m_rows; ++m) {
                const uint32_t pc = ref_res.qsa_counts[l * qsa_count_stride + m * 2u + 1u];
                for (uint32_t i = 0u; i < pc; ++i) {
                    const size_t base = static_cast<size_t>(l) * qsa_partial_stride +
                        static_cast<size_t>(m) * 4u * 128u + static_cast<size_t>(i) * 128u;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        const uint16_t au = ref_res.qsa_partial[base + d];
                        const uint16_t bu = mega_res.qsa_partial[base + d];
                        const float a = __bfloat162float(__ushort_as_bfloat16(au));
                        const float b = __bfloat162float(__ushort_as_bfloat16(bu));
                        const double diff = std::abs(double(a) - double(b));
                        if (diff > 0.05 && printed < 4u) {
                            std::printf("  [qsa_partial diff] l=%u m=%u i=%u d=%u pc=%u ref=0x%04x(%g) mega=0x%04x(%g)\n",
                                        l, m, i, d, pc, au, a, bu, b);
                            ++printed;
                        }
                        max_abs = std::max(max_abs, diff);
                        dot += double(a) * double(b);
                        na += double(a) * double(a);
                        nb += double(b) * double(b);
                    }
                }
            }
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
        std::printf("[%s M=%u qsa_partial_valid] cos=%.7f max_abs=%.6f\n", tag, m_rows, cos_sim, max_abs);
        check(cos_sim >= 0.9998 && max_abs <= 0.05, "qsa_partial");
    }
}

void run_batch_decode_parity_suite(
    const char* tag,
    uint32_t m_rows,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    const uint32_t kPagesPerSeq = kMaxSeq / kPageTokens;
    const uint32_t kTotalPages = std::max(8u, m_rows) * kPagesPerSeq;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    const uint64_t arena_mib = m_rows > 16u ? 6144ull : 4096ull;
    auto arena_res = shelf::gpu::GpuArena::create(0, arena_mib * 1024ull * 1024ull);
    check(arena_res.ok(), "batch decode arena create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(20261206u + m_rows);
    build_synthetic_weights(arena, cfg, kv_dtype == shelf::kernel::KVCacheDType::ROTG4 ? 3u : 4u,
                            false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "batch decode lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_once = [&](bool enable_mega, std::vector<float>& out_logits, uint64_t& out_launches) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);

        auto run_arena_res = shelf::gpu::GpuArena::create(
            0, (m_rows > 16u ? 5120ull : 2048ull) * 1024ull * 1024ull);
        check(run_arena_res.ok(), "batch decode run arena");
        if (!run_arena_res.ok()) return;
        shelf::gpu::GpuArena run_arena = run_arena_res.release();

        auto slots = st::SequenceSlotPool::create(run_arena, m_rows, kPagesPerSeq);
        auto gdn = st::GdnStatePool::create(run_arena, m_rows, gdn_layout);
        auto kv = st::PagedKVPool::create(run_arena, kTotalPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        check(slots.ok() && gdn.ok() && kv.ok(), "batch decode pools");

        std::vector<st::PagedSequenceState> seqs;
        seqs.reserve(m_rows);
        for (uint32_t m = 0u; m < m_rows; ++m) {
            auto s_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(s_res.ok(), "batch decode seq");
            seqs.push_back(s_res.release());
        }

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = std::max(24u, m_rows);
        ec.max_scheduled_requests = std::max(16u, m_rows);
        ec.max_scheduled_output_rows = std::max(16u, m_rows);
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), run_arena, ec);
        if (!ex_res.ok()) {
            std::fprintf(stderr, "batch decode create_executor err (mega=%d m=%u): %s\n",
                         int(enable_mega), m_rows, ex_res.status().message().c_str());
            ++g_failures;
            return;
        }
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& ext) {
            ext.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.013f * float((tok * 17 + c) % 251));
                    ext[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> reqs;
        for (uint32_t m = 0u; m < m_rows; ++m) {
            const uint32_t plen = 6u + (m % 5u) * 4u;
            std::vector<int32_t> ptoks(plen);
            for (uint32_t i = 0u; i < plen; ++i) ptoks[i] = static_cast<int32_t>(11u + m * 31u + i * 7u);
            auto pr = q35::execute_batch(ex, make_batch(seqs[m], reqs, ptoks), stream);
            if (!pr.ok()) {
                std::fprintf(stderr, "batch decode prefill err (mega=%d m=%u req=%u plen=%u): %s\n",
                             int(enable_mega), m_rows, m, plen, pr.status().message().c_str());
            }
            check(pr.ok(), "batch decode prefill");
        }
        check(hipStreamSynchronize(stream) == hipSuccess, "batch decode prefill sync");

        for (uint32_t step = 0u; step < 3u; ++step) {
            shelf::execution::perf_stats_reset();
            std::vector<int32_t> toks(m_rows);
            std::vector<rt::ScheduledRequest> dreqs(m_rows);
            for (uint32_t m = 0u; m < m_rows; ++m) {
                toks[m] = static_cast<int32_t>(200u + step * 50u + m * 11u);
                dreqs[m].sequence = &seqs[m];
                dreqs[m].handle = seqs[m].request_handle();
                dreqs[m].execution_class = rt::ExecutionClass::DECODE;
                dreqs[m].token_begin = m;
                dreqs[m].num_tokens = 1u;
                dreqs[m].prefix_tokens = seqs[m].position;
                dreqs[m].compute_logits = true;
                dreqs[m].sample = false;
                dreqs[m].num_output_rows = 1u;
            }
            rt::ScheduledBatch batch;
            batch.token_ids = toks.data();
            batch.token_ids_location = rt::TokenIdsLocation::Host;
            batch.requests = dreqs;
            batch.num_tokens = m_rows;
            batch.num_requests = m_rows;
            batch.num_decode_requests = m_rows;
            auto res = q35::execute_batch(ex, batch, stream);
            if (!res.ok()) {
                std::fprintf(stderr, "batch decode exec err (mega=%d m=%u): %s\n",
                             int(enable_mega), m_rows, res.status().message().c_str());
            }
            check(res.ok(), "batch decode step");
            check(hipStreamSynchronize(stream) == hipSuccess, "batch decode sync");
            if (step == 0u) out_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
            if (step == 2u) {
                const auto& lg = res.value().logits;
                out_logits.resize(static_cast<size_t>(m_rows) * kVocab);
                check(hipMemcpy(out_logits.data(), lg.data(),
                                out_logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "batch decode copy f32 logits");
            }
        }

        for (uint32_t m = 0u; m < m_rows; ++m)
            (void)st::release_paged_sequence_state(seqs[m], stream);
        (void)q35::executor_shutdown(ex);
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        unsetenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL");
        unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");
        unsetenv("SHELF_QWEN35_PERF_STATS");
    };

    std::vector<float> ref_logits, mega_logits;
    uint64_t ref_launches = 0u, mega_launches = 0u;
    run_once(false, ref_logits, ref_launches);
    run_once(true, mega_logits, mega_launches);
    std::printf("[%s M=%u] launches std=%llu mega=%llu\n", tag, m_rows,
                static_cast<unsigned long long>(ref_launches),
                static_cast<unsigned long long>(mega_launches));
    check(ref_launches > 500u, "batch decode ref launches > 500");
    check(mega_launches > 0u && mega_launches <= 8u, "batch decode mega launches <= 8");

    if (mega_logits.size() != ref_logits.size()) {
        std::fprintf(stderr, "batch decode logits size mismatch (%zu vs %zu)\n",
                     mega_logits.size(), ref_logits.size());
        ++g_failures;
        return;
    }

    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    for (size_t i = 0u; i < ref_logits.size(); ++i) {
        const double a = ref_logits[i], b = mega_logits[i];
        max_abs = std::max(max_abs, std::abs(a - b));
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
    std::printf("[%s M=%u logits] cos=%.7f max_abs=%.6f\n", tag, m_rows, cos_sim, max_abs);
    check(cos_sim >= 0.9999 && max_abs <= 0.15, "batch decode logit parity");
}

void run_multi_verify_parity_suite(
    const char* tag,
    uint32_t num_reqs,
    uint32_t m_rows,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream,
    const std::vector<uint32_t>& tap_layers = {},
    bool hybrid_hc = false) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    const uint32_t kPagesPerSeq = kMaxSeq / kPageTokens;
    const uint32_t kTotalPages = std::max(8u, num_reqs) * kPagesPerSeq;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    const uint64_t arena_mib = m_rows > 16u ? 6144ull : 4096ull;
    auto arena_res = shelf::gpu::GpuArena::create(0, arena_mib * 1024ull * 1024ull);
    check(arena_res.ok(), "multi verify arena create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(20261206u + m_rows * 17u + num_reqs + (hybrid_hc ? 97u : 0u));
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);
    if (hybrid_hc) {
        apply_hybrid_hc_bf16_int8_w32_weights(arena, cfg, weights, rng, 0.0005f);
    }

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    lopts.hidden_taps = tap_layers;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "multi verify lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);
    const size_t ple_elems = static_cast<size_t>(m_rows) * 9u * 8192u;
    const size_t qsa_partial_stride = static_cast<size_t>(m_rows) * 4u * 128u;
    const size_t qsa_count_stride = static_cast<size_t>(m_rows) * 2u;
    const uint32_t gdn_layers = 30u;
    const size_t compact_delta_stride = static_cast<size_t>(m_rows) * 32u * 128u;
    const size_t compact_k_stride = static_cast<size_t>(m_rows) * 32u * 128u;
    const size_t compact_a_stride = static_cast<size_t>(m_rows) * 32u;

    struct MultiVerifyRun {
        std::vector<float> logits;
        std::vector<std::vector<uint16_t>> tap_hidden;
        std::vector<uint16_t> ple_hist;
        std::vector<float> compact_delta;
        std::vector<float> compact_k;
        std::vector<float> compact_a;
        std::vector<uint32_t> qsa_counts;
        std::vector<uint16_t> qsa_partial;
        uint64_t launches = 0u;
    };

    auto run_once = [&](bool enable_mega) -> MultiVerifyRun {
        MultiVerifyRun out;
        auto slots = st::SequenceSlotPool::create(arena, num_reqs, kPagesPerSeq);
        auto gdn = st::GdnStatePool::create(arena, num_reqs, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kTotalPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        check(slots.ok() && gdn.ok() && kv.ok(), "multi verify pools");
        if (!slots.ok() || !gdn.ok() || !kv.ok()) return out;

        std::vector<st::PagedSequenceState> seqs;
        seqs.reserve(num_reqs);
        for (uint32_t r = 0u; r < num_reqs; ++r) {
            auto s_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(s_res.ok(), "multi verify seq");
            if (!s_res.ok()) return out;
            seqs.push_back(s_res.release());
        }

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = std::max(64u, m_rows);
        ec.max_scheduled_requests = std::max(16u, num_reqs);
        ec.max_scheduled_output_rows = std::max(64u, m_rows);
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;
        ec.target_hidden_tap_count = static_cast<uint32_t>(tap_layers.size());
        for (size_t t = 0u; t < tap_layers.size(); ++t) {
            ec.target_hidden_taps[t] = tap_layers[t];
        }

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), arena, ec);
        check(ex_res.ok(), "multi verify create_executor");
        if (!ex_res.ok()) return out;
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& ext) {
            ext.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.013f * float((tok * 17 + c) % 251));
                    ext[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        setenv("SHELF_QWEN4_35B_MEGAKERNEL", "0", 1);
        std::vector<rt::ScheduledRequest> pre_reqs;
        for (uint32_t r = 0u; r < num_reqs; ++r) {
            const uint32_t plen = 6u + (r % 5u) * 3u;
            std::vector<int32_t> ptoks(plen);
            for (uint32_t i = 0u; i < plen; ++i) ptoks[i] = static_cast<int32_t>(11u + r * 29u + i * 7u);
            check(q35::execute_batch(ex, make_batch(seqs[r], pre_reqs, ptoks), stream).ok(),
                  "multi verify prefill");
        }
        check(hipStreamSynchronize(stream) == hipSuccess, "multi verify prefill sync");

        const auto gdn_dev = gdn.value().device_view();
        auto ple_buf = upload_tensor<uint16_t>(
            arena, {ple_elems}, std::vector<uint16_t>(ple_elems, 0u)).release();
        auto gdn_hist_res = q35::create_gdn_spec_history(arena, gdn.value(), m_rows, false);
        check(gdn_hist_res.ok(), "multi verify gdn_spec_history");
        if (!gdn_hist_res.ok()) return out;
        auto gdn_hist = gdn_hist_res.release();
        auto compact_res = q35::create_gdn_compact_log(arena, gdn_dev, m_rows);
        check(compact_res.ok(), "multi verify gdn_compact_log");
        if (!compact_res.ok()) return out;
        auto compact_view = compact_res.release();
        compact_view.defer_state_store = 1u;
        auto qsa_p_buf = upload_tensor<uint16_t>(
            arena, {10u * qsa_partial_stride},
            std::vector<uint16_t>(10u * qsa_partial_stride, 0u)).release();
        auto qsa_c_buf = upload_tensor<uint32_t>(
            arena, {10u * qsa_count_stride},
            std::vector<uint32_t>(10u * qsa_count_stride, 0u)).release();

        q35::SpecVerifyStateView view;
        view.gdn_history = q35::gdn_spec_history_view(gdn_hist, m_rows);
        view.gdn_compact = compact_view;
        view.qsa_history.partial = qsa_p_buf.data<shelf::bf16_t>();
        view.qsa_history.counts = qsa_c_buf.data<uint32_t>();
        view.qsa_history.rows = m_rows;
        view.qsa_history.partial_state_stride = qsa_partial_stride;
        view.qsa_history.count_state_stride = qsa_count_stride;
        view.ple_history.store = ple_buf.data<shelf::bf16_t>();
        view.ple_history.rows = m_rows;
        view.ple_history.state_stride = ple_elems;
        q35::ExecuteBatchOptions opts = q35::make_verify_options(view, false);

        std::vector<int32_t> vtokens(m_rows);
        std::vector<rt::ScheduledRequest> vreqs(num_reqs);
        uint32_t begin = 0u;
        for (uint32_t r = 0u; r < num_reqs; ++r) {
            const uint32_t rows_per_req = m_rows / num_reqs + (r < m_rows % num_reqs ? 1u : 0u);
            for (uint32_t k = 0u; k < rows_per_req; ++k) {
                vtokens[begin + k] = static_cast<int32_t>(210u + r * 37u + k * 13u);
            }
            vreqs[r].sequence = &seqs[r];
            vreqs[r].handle = seqs[r].request_handle();
            vreqs[r].execution_class = rt::ExecutionClass::SPEC_VERIFY;
            vreqs[r].token_begin = begin;
            begin += rows_per_req;
            vreqs[r].num_tokens = rows_per_req;
            vreqs[r].prefix_tokens = seqs[r].position;
            vreqs[r].compute_logits = true;
            vreqs[r].sample = true;
            vreqs[r].sampling.temperature = 0.0f;
            vreqs[r].num_output_rows = rows_per_req;
        }
        rt::ScheduledBatch vbatch;
        vbatch.token_ids = vtokens.data();
        vbatch.token_ids_location = rt::TokenIdsLocation::Host;
        vbatch.requests = vreqs;
        vbatch.num_tokens = m_rows;
        vbatch.num_requests = num_reqs;
        vbatch.num_decode_requests = 0u;
        vbatch.num_verify_requests = num_reqs;
        vbatch.num_prefill_requests = 0u;
        vbatch.speculative_verify = true;

        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
        shelf::execution::perf_stats_reset();
        auto vr = q35::execute_batch(ex, vbatch, stream, opts);
        if (!vr.ok()) {
            std::fprintf(stderr, "multi verify err (mega=%d R=%u M=%u): %s\n",
                         int(enable_mega), num_reqs, m_rows, vr.status().message().c_str());
        }
        check(vr.ok(), "multi verify execute_batch");
        check(hipStreamSynchronize(stream) == hipSuccess, "multi verify sync");
        out.launches = shelf::execution::perf_stats_instance().physical_kernel_launches;

        if (vr.ok()) {
            out.logits.resize(static_cast<size_t>(m_rows) * kVocab);
            check(hipMemcpy(out.logits.data(), vr.value().logits.data(),
                            out.logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "copy multi verify logits");
            out.tap_hidden.resize(tap_layers.size());
            for (size_t t = 0u; t < tap_layers.size(); ++t) {
                out.tap_hidden[t].resize(static_cast<size_t>(m_rows) * 2048u);
                check(hipMemcpy(out.tap_hidden[t].data(),
                                ex.dflash_target_hidden[t].data<uint16_t>(),
                                out.tap_hidden[t].size() * sizeof(uint16_t),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      "copy multi verify taps");
            }
        }
        out.ple_hist.resize(ple_elems);
        check(hipMemcpy(out.ple_hist.data(), ple_buf.data(), ple_elems * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi ple_hist");
        out.compact_delta.resize(gdn_layers * compact_delta_stride);
        check(hipMemcpy(out.compact_delta.data(), compact_view.delta,
                        out.compact_delta.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi compact_delta");
        out.compact_k.resize(gdn_layers * compact_k_stride);
        check(hipMemcpy(out.compact_k.data(), compact_view.k,
                        out.compact_k.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi compact_k");
        out.compact_a.resize(gdn_layers * compact_a_stride);
        check(hipMemcpy(out.compact_a.data(), compact_view.a,
                        out.compact_a.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi compact_a");
        out.qsa_partial.resize(10u * qsa_partial_stride);
        check(hipMemcpy(out.qsa_partial.data(), qsa_p_buf.data(),
                        out.qsa_partial.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess,
              "copy multi qsa_partial");
        out.qsa_counts.resize(10u * qsa_count_stride);
        check(hipMemcpy(out.qsa_counts.data(), qsa_c_buf.data(),
                        out.qsa_counts.size() * sizeof(uint32_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "copy multi qsa_counts");

#ifdef SHELF_HIP_GRAPH
        if (enable_mega && num_reqs == 8u && m_rows == 24u) {
            auto has_verify_graph = [&] {
                return std::any_of(ex.batch_graph_cache.begin(), ex.batch_graph_cache.end(),
                                   [&](const auto& entry) {
                                       return entry.valid && entry.custom_program_active &&
                                           entry.verify_request_count == num_reqs && entry.token_count == m_rows;
                                   });
            };
            opts.use_verify_graph = true;
            for (bool adaptive : {true, true, false, false}) {
                opts.adaptive_dflash2_verify = adaptive;
                for (auto& req : vreqs) req.prefix_tokens = req.sequence->position;
                auto step = q35::execute_batch(ex, vbatch, stream, opts);
                check(step.ok() && hipStreamSynchronize(stream) == hipSuccess, "multi verify graph policy step");
                if (adaptive) check(!has_verify_graph(), "adaptive multi verify uses eager megakernel");
            }
            check(has_verify_graph(), "fixed multi verify captures megakernel graph");
        }
#endif
        (void)q35::shutdown_gdn_spec_history(gdn_hist);
        for (uint32_t r = 0u; r < num_reqs; ++r)
            (void)st::release_paged_sequence_state(seqs[r], stream);
        (void)q35::executor_shutdown(ex);
        unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
        unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");
        unsetenv("SHELF_QWEN35_PERF_STATS");
        return out;
    };

    auto ref_res = run_once(false);
    auto mega_res = run_once(true);
    std::printf("[%s R=%u M=%u] launches std=%llu mega=%llu\n", tag, num_reqs, m_rows,
                static_cast<unsigned long long>(ref_res.launches),
                static_cast<unsigned long long>(mega_res.launches));
    check(ref_res.launches > 500u, "multi verify ref launches > 500");
    check(mega_res.launches > 0u && mega_res.launches <= 8u, "multi verify mega launches <= 8");

    auto check_vec = [&](const char* name, const auto& a, const auto& b, auto as_float,
                         double min_cos, double max_err) {
        if (a.empty() || a.size() != b.size()) { check(false, name); return; }
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        for (size_t i = 0u; i < a.size(); ++i) {
            const double av = as_float(a[i]);
            const double bv = as_float(b[i]);
            if (!std::isfinite(av) || !std::isfinite(bv)) { check(false, name); return; }
            max_abs = std::max(max_abs, std::abs(av - bv));
            dot += av * bv;
            na += av * av;
            nb += bv * bv;
        }
        const double cos_sim = na > 0.0 && nb > 0.0 ? dot / std::sqrt(na * nb) : double(na == nb);
        std::printf("[%s R=%u M=%u %s] cos=%.7f max_abs=%.6f\n", tag, num_reqs, m_rows, name, cos_sim, max_abs);
        check(cos_sim >= min_cos && max_abs <= max_err, name);
    };
    auto f32 = [](float v) { return v; };
    auto bf16 = [](uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); };
    check_vec("logits", ref_res.logits, mega_res.logits, f32, 0.9999, 0.15);
    check_vec("compact_delta", ref_res.compact_delta, mega_res.compact_delta, f32, 0.9999, 0.05);
    check_vec("compact_k", ref_res.compact_k, mega_res.compact_k, f32, 0.9999, 0.05);
    check_vec("compact_a", ref_res.compact_a, mega_res.compact_a, f32, 0.9999, hybrid_hc ? 0.08 : 0.05);
    check_vec("ple_hist", ref_res.ple_hist, mega_res.ple_hist, bf16, 0.9999, 0.05);
    check(ref_res.qsa_counts == mega_res.qsa_counts, "multi verify qsa_counts match");
    if (ref_res.qsa_counts.size() != 10u * qsa_count_stride ||
        ref_res.qsa_partial.size() != 10u * qsa_partial_stride ||
        mega_res.qsa_partial.size() != ref_res.qsa_partial.size()) {
        check(false, "multi verify QSA history size");
        return;
    }
    for (size_t row = 0; row < 10u * m_rows; ++row) {
        const uint32_t count = ref_res.qsa_counts[row * 2u + 1u];
        if (count >= 4u) { check(false, "multi verify QSA partial count"); return; }
        const size_t end = (row + 1u) * 4u * 128u;
        const size_t unused = row * 4u * 128u + count * 128u;
        std::fill(ref_res.qsa_partial.begin() + unused, ref_res.qsa_partial.begin() + end, 0u);
        std::fill(mega_res.qsa_partial.begin() + unused, mega_res.qsa_partial.begin() + end, 0u);
    }
    check_vec("qsa_partial", ref_res.qsa_partial, mega_res.qsa_partial, bf16, 0.9998, 0.05);
    if (ref_res.tap_hidden.size() != tap_layers.size() || mega_res.tap_hidden.size() != tap_layers.size()) {
        check(false, "multi verify tap count");
        return;
    }
    for (size_t t = 0u; t < tap_layers.size(); ++t) {
        char tap_name[64];
        std::snprintf(tap_name, sizeof(tap_name), "tap_%u", tap_layers[t]);
        check_vec(tap_name, ref_res.tap_hidden[t], mega_res.tap_hidden[t], bf16, 0.9998, 0.10);
    }
}

void test_verify_tp2_ep2_allreduce_f32_precision(hipStream_t stream) {
    constexpr uint32_t kVocab = 32u;
    constexpr uint32_t kH = shelf::kernel::kQwen4_35bHidden;
    constexpr uint32_t kW = shelf::kernel::kQwen4_35bWidth;
    constexpr uint32_t kHc = shelf::kernel::kQwen4_35bHc;
    constexpr uint32_t kMaxM = shelf::kernel::kQwen4_35bVerifyMaxM;
    constexpr uint32_t kGdnKeyFeat = 8u * 128u;
    constexpr uint32_t kGdnValFeat = 16u * 128u;
    constexpr uint32_t kGdnQkvFeat = 2u * kGdnKeyFeat + kGdnValFeat;

    auto bf16_to_f32 = [](uint16_t bits) -> float {
        return __bfloat162float(__ushort_as_bfloat16(bits));
    };

    auto run_case = [&](const char* label, uint32_t m_rows, bool is_ep2, uint32_t tp_rank,
                        float embed_val, float peer_attn_val, float peer_moe_val) {
        const uint32_t local_experts = is_ep2 ? 128u : 256u;
        const uint32_t expert_begin = is_ep2 ? (tp_rank * 128u) : 0u;
        const uint32_t moe_inter = is_ep2 ? 512u : 256u;
        const bool has_shared = (!is_ep2) || (tp_rank == 0u);

        auto arena_res = shelf::gpu::GpuArena::create(0, 1536ull * 1024ull * 1024ull);
        check(arena_res.ok(), "tp2_ep2_f32ar arena create");
        if (!arena_res.ok()) return;
        shelf::gpu::GpuArena arena = arena_res.release();

        std::vector<shelf::gpu::Tensor> owned;
        std::vector<rt::WeightSlot> weights;
        std::vector<rt::StaticParameterSlot> params;

        auto add_bf16_weight = [&](uint32_t rows, uint32_t cols, uint32_t experts,
                                   const std::vector<uint16_t>& data) -> uint32_t {
            owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
            rt::WeightSlot ws{};
            ws.format = shelf::quantization::WeightFormat::Bf16;
            ws.compute = shelf::quantization::ComputePolicy::Default;
            ws.payload.bf16.data = owned.back().data();
            ws.rows = rows;
            ws.cols = cols;
            ws.k_padded = cols;
            ws.experts = experts;
            weights.push_back(ws);
            return static_cast<uint32_t>(weights.size() - 1u);
        };
        auto add_bf16_param = [&](const std::vector<uint16_t>& data) -> uint32_t {
            owned.push_back(upload_tensor<uint16_t>(arena, {data.size()}, data).release());
            rt::StaticParameterSlot ps{};
            ps.device_ptr = owned.back().data();
            ps.elements = data.size();
            params.push_back(ps);
            return static_cast<uint32_t>(params.size() - 1u);
        };

        auto make_const_bf16 = [](size_t n, float v) {
            return std::vector<uint16_t>(n, shelf::f32_to_bf16_rne(v));
        };
        auto make_pattern_bf16 = [](size_t n, float scale, uint32_t salt) {
            std::vector<uint16_t> out(n);
            for (size_t i = 0u; i < n; ++i) {
                uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u;
                h ^= h >> 16u;
                h *= 0x85ebca6bu;
                h ^= h >> 13u;
                const float s = (static_cast<float>((h >> 16u) & 0xFFu) / 127.5f) - 1.0f;
                out[i] = shelf::f32_to_bf16_rne(s * scale);
            }
            return out;
        };

        const uint32_t w_embed = add_bf16_weight(kVocab, kH, 1u, make_const_bf16(static_cast<size_t>(kVocab) * kH, embed_val));
        const uint32_t w_hc_down = add_bf16_weight(256u, kW, 1u, make_const_bf16(256ull * kW, 0.001f));
        const uint32_t w_hc_up = add_bf16_weight(kW, 256u, 1u, make_const_bf16(static_cast<size_t>(kW) * 256u, 0.001f));
        const uint32_t w_hc_inject = add_bf16_weight(kHc, kW, 1u, make_const_bf16(static_cast<size_t>(kHc) * kW, 0.0f));
        const uint32_t p_hc_norm = add_bf16_param(make_const_bf16(kW, 0.0f));

        const uint32_t w_gdn_qkv = add_bf16_weight(kGdnQkvFeat, kH, 1u, make_pattern_bf16(static_cast<size_t>(kGdnQkvFeat) * kH, 0.02f, 11u));
        const uint32_t w_gdn_z = add_bf16_weight(kGdnValFeat, kH, 1u, make_pattern_bf16(static_cast<size_t>(kGdnValFeat) * kH, 0.02f, 17u));
        const uint32_t w_gdn_b = add_bf16_weight(16u, kH, 1u, make_const_bf16(16ull * kH, 0.001f));
        const uint32_t w_gdn_a = add_bf16_weight(16u, kH, 1u, make_const_bf16(16ull * kH, 0.001f));
        const uint32_t w_gdn_out = add_bf16_weight(kH, kGdnValFeat, 1u, make_pattern_bf16(static_cast<size_t>(kH) * kGdnValFeat, 0.025f, 29u));

        std::vector<uint16_t> conv_w(static_cast<size_t>(kGdnQkvFeat) * 4u, 0u);
        for (uint32_t c = 0u; c < kGdnQkvFeat; ++c) conv_w[c * 4u + 3u] = shelf::f32_to_bf16_rne(1.0f);
        const uint32_t p_gdn_conv = add_bf16_param(conv_w);
        const uint32_t p_gdn_dt = add_bf16_param(make_const_bf16(16u, 0.0f));
        const uint32_t p_gdn_alog = add_bf16_param(make_const_bf16(16u, 0.0f));
        const uint32_t p_gdn_norm = add_bf16_param(make_const_bf16(128u, 1.0f));

        std::vector<uint16_t> router_w(256ull * kH, 0u);
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t e0 = e;
            const uint32_t e1 = 128u + e;
            for (uint32_t c = 0u; c < kH; ++c) {
                router_w[static_cast<size_t>(e0) * kH + c] = shelf::f32_to_bf16_rne(-0.05f);
                router_w[static_cast<size_t>(e1) * kH + c] = shelf::f32_to_bf16_rne(-0.05f);
            }
        }
        const uint32_t w_router = add_bf16_weight(256u, kH, 1u, router_w);
        const uint32_t w_shared_gate = add_bf16_weight(1u, kH, 1u, make_const_bf16(kH, 0.0f));

        uint32_t w_sh_gate = rt::kNoWeight;
        uint32_t w_sh_up = rt::kNoWeight;
        uint32_t w_sh_down = rt::kNoWeight;
        if (has_shared) {
            w_sh_gate = add_bf16_weight(512u, kH, 1u, make_pattern_bf16(512ull * kH, 0.02f, 41u));
            w_sh_up = add_bf16_weight(512u, kH, 1u, make_pattern_bf16(512ull * kH, 0.02f, 43u));
            w_sh_down = add_bf16_weight(kH, 512u, 1u, make_pattern_bf16(static_cast<size_t>(kH) * 512u, 0.15f, 47u));
        }

        const size_t exp_up_elems = static_cast<size_t>(local_experts) * moe_inter * kH;
        const size_t exp_dn_elems = static_cast<size_t>(local_experts) * kH * moe_inter;
        const uint32_t w_exp_gate = add_bf16_weight(moe_inter, kH, local_experts, make_pattern_bf16(exp_up_elems, 0.02f, 53u));
        const uint32_t w_exp_up = add_bf16_weight(moe_inter, kH, local_experts, make_pattern_bf16(exp_up_elems, 0.02f, 59u));
        const uint32_t w_exp_down = add_bf16_weight(kH, moe_inter, local_experts, make_pattern_bf16(exp_dn_elems, 0.15f, 61u));

        shelf::kernel::Qwen4_35bLayerDesc ld{};
        ld.is_gdn = 1u;
        ld.has_ple = 0u;
        ld.state_index = 0u;
        ld.w_attn_hc_down = w_hc_down;
        ld.w_attn_hc_up = w_hc_up;
        ld.w_attn_hc_inject = w_hc_inject;
        ld.p_attn_hc_norm = p_hc_norm;
        ld.w_mlp_hc_down = w_hc_down;
        ld.w_mlp_hc_up = w_hc_up;
        ld.w_mlp_hc_inject = w_hc_inject;
        ld.p_mlp_hc_norm = p_hc_norm;
        ld.w_attn0 = w_gdn_qkv;
        ld.w_attn1 = w_gdn_z;
        ld.w_attn2 = w_gdn_b;
        ld.w_attn3 = w_gdn_a;
        ld.w_attn4 = w_gdn_out;
        ld.p_attn0 = p_gdn_conv;
        ld.p_attn1 = p_gdn_dt;
        ld.p_attn2 = p_gdn_alog;
        ld.p_attn3 = p_gdn_norm;
        ld.w_router = w_router;
        ld.w_shared_gate = w_shared_gate;
        ld.w_shared_gate_proj = w_sh_gate;
        ld.w_shared_up_proj = w_sh_up;
        ld.w_shared_down_proj = w_sh_down;
        ld.w_gate_experts = w_exp_gate;
        ld.w_up_experts = w_exp_up;
        ld.w_down_experts = w_exp_down;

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

        std::vector<int32_t> h_toks(m_rows);
        std::vector<uint32_t> h_pos(m_rows);
        std::vector<uint32_t> h_slots(m_rows);
        for (uint32_t m = 0u; m < m_rows; ++m) {
            h_toks[m] = static_cast<int32_t>(m % kVocab);
            h_pos[m] = m % 4u;
            h_slots[m] = m / 4u;
        }
        auto d_toks = upload_tensor<int32_t>(arena, {m_rows}, h_toks).release();
        auto d_pos = upload_tensor<uint32_t>(arena, {m_rows}, h_pos).release();
        auto d_slots = upload_tensor<uint32_t>(arena, {m_rows}, h_slots).release();
        auto d_final = upload_tensor<uint16_t>(arena, {static_cast<size_t>(m_rows) * kH},
                                               std::vector<uint16_t>(static_cast<size_t>(m_rows) * kH, 0u)).release();
        auto d_wide = upload_tensor<uint16_t>(arena, {static_cast<size_t>(m_rows) * kW},
                                              std::vector<uint16_t>(static_cast<size_t>(m_rows) * kW, 0u)).release();
        auto d_ctrl = upload_tensor<uint8_t>(arena, {sizeof(shelf::kernel::Qwen4_35bCtrl)},
                                             std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bCtrl), 0u)).release();
        auto d_vctrl = upload_tensor<uint8_t>(arena, {sizeof(shelf::kernel::Qwen4_35bVerifyCtrl)},
                                              std::vector<uint8_t>(sizeof(shelf::kernel::Qwen4_35bVerifyCtrl), 0u)).release();
        auto d_scratch = arena.allocate_aligned(shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, 256u);
        check(d_scratch.ok(), "tp2_ep2_f32ar scratch alloc");
        if (!d_scratch.ok()) return;
        check(hipMemsetAsync(d_scratch.value().data(), 0, shelf::kernel::kQwen4_35bVerifyTotalFixedScratchBytes, stream) == hipSuccess,
              "tp2_ep2_f32ar scratch zero");

        const uint32_t max_seqs = (m_rows + 3u) / 4u;
        auto d_conv_state = upload_tensor<uint16_t>(
            arena, {static_cast<size_t>(max_seqs) * 3u * kGdnQkvFeat},
            std::vector<uint16_t>(static_cast<size_t>(max_seqs) * 3u * kGdnQkvFeat, 0u)).release();
        auto d_rec_state = upload_tensor<float>(
            arena, {static_cast<size_t>(max_seqs) * 16u * 128u * 128u},
            std::vector<float>(static_cast<size_t>(max_seqs) * 16u * 128u * 128u, 0.0f)).release();

        const size_t inbox_elems = 2ull * kMaxM * kH;
        std::vector<uint16_t> h_my_inbox(inbox_elems, 0u);
        const uint16_t peer_attn_bf = shelf::f32_to_bf16_rne(peer_attn_val);
        const uint16_t peer_moe_bf = shelf::f32_to_bf16_rne(peer_moe_val);
        for (size_t i = 0u; i < static_cast<size_t>(m_rows) * kH; ++i) {
            h_my_inbox[static_cast<size_t>(kMaxM) * kH + i] = peer_attn_bf;
            h_my_inbox[i] = peer_moe_bf;
        }
        auto d_my_inbox = upload_tensor<uint16_t>(arena, {inbox_elems}, h_my_inbox).release();
        auto d_peer_inbox = upload_tensor<uint16_t>(arena, {inbox_elems}, std::vector<uint16_t>(inbox_elems, 0u)).release();
        std::vector<uint32_t> h_my_flags(8u, 0u);
        h_my_flags[0] = 2u;
        h_my_flags[1] = 1u;
        h_my_flags[4] = 0u;
        auto d_my_flags = upload_tensor<uint32_t>(arena, {8u}, h_my_flags).release();
        auto d_peer_flags = upload_tensor<uint32_t>(arena, {8u}, std::vector<uint32_t>(8u, 0u)).release();

        shelf::kernel::Qwen4_35bMegakernelArgs args{};
        args.layers = reinterpret_cast<const shelf::kernel::Qwen4_35bLayerDesc*>(d_layers.data());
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
        args.wide_hidden_out = d_wide.data<shelf::bf16_t>();
        args.positions = d_pos.data<uint32_t>();
        args.slots = d_slots.data<uint32_t>();
        args.kv_dtype = shelf::kernel::KVCacheDType::ROTG4;
        args.gdn_state.conv_base = d_conv_state.data<shelf::bf16_t>();
        args.gdn_state.recurrent_base = d_rec_state.data<float>();
        args.gdn_state.max_sequences = max_seqs;
        args.gdn_state.conv_history_stride = kGdnQkvFeat;
        args.gdn_state.conv_layer_stride = 3ull * kGdnQkvFeat;
        args.gdn_state.conv_slot_stride = 3ull * kGdnQkvFeat;
        args.gdn_state.recurrent_layer_stride = 16ull * 128u * 128u;
        args.gdn_state.recurrent_slot_stride = 16ull * 128u * 128u;
        args.ctrl = d_ctrl.data<shelf::kernel::Qwen4_35bCtrl>();
        args.verify_ctrl = d_vctrl.data<shelf::kernel::Qwen4_35bVerifyCtrl>();
        args.scratch = static_cast<uint8_t*>(d_scratch.value().data());
        args.rows = m_rows;
        args.tp_size = 2u;
        args.tp_rank = tp_rank;
        args.gdn_val_heads = 16u;
        args.gdn_key_heads = 8u;
        args.qsa_num_heads = 8u;
        args.qsa_kv_heads = 1u;
        args.moe_inter = moe_inter;
        args.expert_begin = expert_begin;
        args.local_experts = local_experts;
        args.fg_my_inbox = d_my_inbox.data<void>();
        args.fg_peer_inbox = d_peer_inbox.data<void>();
        args.fg_my_flags = d_my_flags.data<uint32_t>();
        args.fg_peer_flags = d_peer_flags.data<uint32_t>();

        const hipError_t lerr = shelf::kernel::launch_qwen4_35b_verify_megakernel(args, stream);
        check(lerr == hipSuccess, "tp2_ep2_f32ar launch");
        check(hipStreamSynchronize(stream) == hipSuccess, "tp2_ep2_f32ar sync");

        std::vector<uint16_t> h_wide(static_cast<size_t>(m_rows) * kW);
        std::vector<uint16_t> h_peer_out(inbox_elems);
        check(hipMemcpy(h_wide.data(), d_wide.data(), h_wide.size() * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_ep2_f32ar copy wide");
        check(hipMemcpy(h_peer_out.data(), d_peer_inbox.data(), h_peer_out.size() * sizeof(uint16_t),
                        hipMemcpyDeviceToHost) == hipSuccess, "tp2_ep2_f32ar copy peer_out");

        const uint16_t embed_bf = shelf::f32_to_bf16_rne(embed_val);
        const float embed_f = bf16_to_f32(embed_bf);
        const float p_attn_f = bf16_to_f32(peer_attn_bf);
        const float p_moe_f = bf16_to_f32(peer_moe_bf);
        size_t f32_exact_mismatches = 0u;
        double max_f32_diff = 0.0;
        double max_bf16_round_gap = 0.0;
        for (uint32_t m = 0u; m < m_rows; ++m) {
            for (uint32_t c = 0u; c < kH; ++c) {
                const float own_attn = bf16_to_f32(h_peer_out[static_cast<size_t>(kMaxM) * kH + m * kH + c]);
                const float own_moe = bf16_to_f32(h_peer_out[static_cast<size_t>(m) * kH + c]);
                const uint16_t ref_attn_bf = shelf::f32_to_bf16_rne(embed_f + (own_attn + p_attn_f) * 1.0f);
                const uint16_t ref_f32_bf = shelf::f32_to_bf16_rne(bf16_to_f32(ref_attn_bf) + (own_moe + p_moe_f) * 1.0f);
                const float ref_f32 = bf16_to_f32(ref_f32_bf);

                const uint16_t old_ar_attn = shelf::f32_to_bf16_rne(own_attn + p_attn_f);
                const uint16_t old_attn_bf = shelf::f32_to_bf16_rne(embed_f + bf16_to_f32(old_ar_attn) * 1.0f);
                const uint16_t old_ar_moe = shelf::f32_to_bf16_rne(own_moe + p_moe_f);
                const uint16_t old_bf = shelf::f32_to_bf16_rne(bf16_to_f32(old_attn_bf) + bf16_to_f32(old_ar_moe) * 1.0f);
                max_bf16_round_gap = std::max(max_bf16_round_gap, std::abs(static_cast<double>(ref_f32) - static_cast<double>(bf16_to_f32(old_bf))));

                for (uint32_t h = 0u; h < kHc; ++h) {
                    const uint16_t got_bf = h_wide[static_cast<size_t>(m) * kW + h * kH + c];
                    if (got_bf != ref_f32_bf) {
                        ++f32_exact_mismatches;
                        max_f32_diff = std::max(max_f32_diff, std::abs(static_cast<double>(bf16_to_f32(got_bf)) - static_cast<double>(ref_f32)));
                    }
                }
            }
        }
        std::printf("[Verify %s M=%u] f32_ar_mismatches=%zu max_f32_diff=%.6f old_bf16_gap=%.6f\n",
                    label, m_rows, f32_exact_mismatches, max_f32_diff, max_bf16_round_gap);
        check(f32_exact_mismatches == 0u, label);
        check(max_bf16_round_gap > 0.05, "tp2_ep2_f32ar adversarial cancellation gap");
    };

    run_case("TP2 attn-cancel", 4u, false, 0u, -128.0f, 128.0f, 0.0f);
    run_case("TP2 moe-cancel", 20u, false, 0u, -64.0f, 0.0f, 64.0f);
    run_case("EP2-r0 attn+moe-cancel", 4u, true, 0u, -64.0f, 0.0f, 64.0f);
    run_case("EP2-r1 moe-cancel", 20u, true, 1u, -64.0f, 0.0f, 64.0f);
}

void test_batch_qsa_sparse_over_512_blocks_parity(
    const char* tag,
    uint32_t num_seqs,
    uint32_t verify_seqs,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream,
    bool test_boundaries = false) {
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kMaxSeq = 2304u;
    constexpr uint32_t kPageTokens = 16u;
    const uint32_t kPagesPerSeq = (kMaxSeq + kPageTokens - 1u) / kPageTokens;
    const uint32_t kTotalPages = num_seqs * kPagesPerSeq;
    const uint32_t kVerifyLen = 3u;
    const uint32_t kVerifyRows = verify_seqs * kVerifyLen;
    const auto cfg = make_qwen4_35b_synthetic_config(kVocab);

    auto arena_res = shelf::gpu::GpuArena::create(0, 4096ull * 1024ull * 1024ull);
    check(arena_res.ok(), "batch qsa sparse arena create");
    if (!arena_res.ok()) return;
    shelf::gpu::GpuArena arena = arena_res.release();

    q4::Qwen4ExpRankWeights weights;
    std::mt19937 rng(20261207u + num_seqs + static_cast<uint32_t>(kv_dtype));
    build_synthetic_weights(arena, cfg, 4u, false, weights, rng);

    shelf::qwen4::Qwen4LowerOptions lopts;
    lopts.max_context_tokens = kMaxSeq;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(cfg, weights, lopts);
    check(lowered.ok(), "batch qsa sparse lower");
    if (!lowered.ok()) return;

    const auto gdn_layout = shelf::qwen35::make_qwen35_gdn_state_layout(cfg);

    auto run_once = [&](bool enable_mega, std::vector<float>& ar_logits,
                        std::vector<float>& verify_logits, uint64_t& ar_launches,
                        uint64_t& verify_launches) {
        setenv("SHELF_QWEN4_35B_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", enable_mega ? "1" : "0", 1);
        setenv("SHELF_QWEN35_PERF_STATS", "1", 1);

        auto run_arena_res = shelf::gpu::GpuArena::create(0, 4096ull * 1024ull * 1024ull);
        check(run_arena_res.ok(), "batch qsa sparse run arena");
        if (!run_arena_res.ok()) return;
        shelf::gpu::GpuArena run_arena = run_arena_res.release();

        auto slots = st::SequenceSlotPool::create(run_arena, num_seqs, kPagesPerSeq);
        auto gdn = st::GdnStatePool::create(run_arena, num_seqs, gdn_layout);
        auto kv = st::PagedKVPool::create(run_arena, kTotalPages, kPageTokens, 10u, 2u, 256u, kv_dtype, rot_fmt);
        check(slots.ok() && gdn.ok() && kv.ok(), "batch qsa sparse pools");
        if (!slots.ok() || !gdn.ok() || !kv.ok()) return;

        std::vector<st::PagedSequenceState> seqs;
        seqs.reserve(num_seqs);
        for (uint32_t s_i = 0u; s_i < num_seqs; ++s_i) {
            auto s_res = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(s_res.ok(), "batch qsa sparse seq");
            if (!s_res.ok()) return;
            seqs.push_back(s_res.release());
        }

        q35::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered = lowered.value();
        input.uses_qsa_state = true;
        input.qsa_layers = 10u;
        input.qsa_head_dim = 128u;
        input.qsa_max_blocks = (kMaxSeq + 3u) / 4u;
        input.qsa_compress_ratio = 4u;
        input.uses_ple_conv_state = true;
        input.ple_conv_layers = 1u;
        input.ple_conv_channels = 4u * 2048u;

        q35::ExecutorConfig ec;
        apply_qwen4_config(ec, cfg, weights);
        ec.max_batch_rows = 1024u;
        ec.max_scheduled_requests = std::max(16u, num_seqs);
        ec.max_scheduled_output_rows = std::max(64u, kVerifyRows);
        ec.max_context_tokens = kMaxSeq;
        ec.external_hidden_input = true;
        ec.external_hidden_width = 2048u;

        auto ex_res = q35::create_executor(std::move(input), slots.value(), gdn.value(),
                                           kv.value(), run_arena, ec);
        if (!ex_res.ok()) {
            std::fprintf(stderr, "batch qsa sparse create_executor err (mega=%d): %s\n",
                         int(enable_mega), ex_res.status().message().c_str());
            ++g_failures;
            return;
        }
        q35::Executor ex = ex_res.release();
        ex.external_input_preparer = [&](const rt::ScheduledBatch& b, std::vector<shelf::bf16_t>& ext) {
            ext.resize(static_cast<size_t>(b.num_tokens) * 2048u);
            for (uint32_t r = 0u; r < b.num_tokens; ++r) {
                const int32_t tok = b.token_ids[r];
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const float v = 0.01f * std::sin(0.017f * float((tok * 29 + c) % 257));
                    ext[static_cast<size_t>(r) * 2048u + c] = shelf::bf16_t{shelf::f32_to_bf16_rne(v)};
                }
            }
            return shelf::Status::make_ok();
        };

        std::vector<rt::ScheduledRequest> pre_reqs;
        constexpr uint32_t prompt_lengths[] = {2047u, 2076u, 2051u, 2048u, 2133u};
        for (uint32_t s_i = 0u; s_i < num_seqs; ++s_i) {
            const uint32_t plen = test_boundaries ? prompt_lengths[s_i % std::size(prompt_lengths)]
                : (s_i + 2u < num_seqs ? 2080u + (s_i % 4u) * 20u + s_i % 3u
                                       : 512u + (s_i % 4u) * 16u);
            for (uint32_t off = 0u; off < plen; off += 1024u) {
                const uint32_t n = std::min<uint32_t>(1024u, plen - off);
                std::vector<int32_t> ptoks(n);
                for (uint32_t i = 0u; i < n; ++i) {
                    ptoks[i] = static_cast<int32_t>((s_i * 97u + off + i * 13u + 5u) % (kVocab - 1u));
                }
                auto pr = q35::execute_batch(ex, make_batch(seqs[s_i], pre_reqs, ptoks), stream);
                check(pr.ok(), "batch qsa sparse prefill");
                if (!pr.ok()) return;
            }
        }
        check(hipStreamSynchronize(stream) == hipSuccess, "batch qsa sparse prefill sync");

        {
            shelf::execution::perf_stats_reset();
            std::vector<int32_t> toks(num_seqs);
            std::vector<rt::ScheduledRequest> dreqs(num_seqs);
            for (uint32_t s_i = 0u; s_i < num_seqs; ++s_i) {
                toks[s_i] = static_cast<int32_t>(300u + s_i * 19u);
                dreqs[s_i].sequence = &seqs[s_i];
                dreqs[s_i].handle = seqs[s_i].request_handle();
                dreqs[s_i].execution_class = rt::ExecutionClass::DECODE;
                dreqs[s_i].token_begin = s_i;
                dreqs[s_i].num_tokens = 1u;
                dreqs[s_i].prefix_tokens = seqs[s_i].position;
                dreqs[s_i].compute_logits = true;
                dreqs[s_i].sample = false;
                dreqs[s_i].num_output_rows = 1u;
            }
            rt::ScheduledBatch batch;
            batch.token_ids = toks.data();
            batch.token_ids_location = rt::TokenIdsLocation::Host;
            batch.requests = dreqs;
            batch.num_tokens = num_seqs;
            batch.num_requests = num_seqs;
            batch.num_decode_requests = num_seqs;
            auto res = q35::execute_batch(ex, batch, stream);
            check(res.ok(), "batch qsa sparse ar step");
            check(hipStreamSynchronize(stream) == hipSuccess, "batch qsa sparse ar sync");
            ar_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
            if (res.ok()) {
                ar_logits.resize(static_cast<size_t>(num_seqs) * kVocab);
                check(hipMemcpy(ar_logits.data(), res.value().logits.data(),
                                ar_logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "batch qsa sparse ar copy logits");
            }
        }

        {
            const auto gdn_dev = gdn.value().device_view();
            const size_t ple_elems = static_cast<size_t>(kVerifyRows) * 9u * 8192u;
            const uint64_t qsa_partial_stride = static_cast<uint64_t>(kVerifyRows) * 4u * 128u;
            const uint64_t qsa_count_stride = static_cast<uint64_t>(kVerifyRows) * 2u;
            auto ple_buf = upload_tensor<uint16_t>(
                run_arena, {ple_elems}, std::vector<uint16_t>(ple_elems, 0u));
            auto gdn_hist_res = q35::create_gdn_spec_history(run_arena, gdn.value(), kVerifyRows, false);
            check(gdn_hist_res.ok(), "batch qsa sparse gdn_spec_history");
            auto compact_res = q35::create_gdn_compact_log(run_arena, gdn_dev, kVerifyRows);
            check(compact_res.ok(), "batch qsa sparse gdn_compact_log");
            auto qsa_p_buf = upload_tensor<uint16_t>(
                run_arena, {10u * qsa_partial_stride},
                std::vector<uint16_t>(10u * qsa_partial_stride, 0u));
            auto qsa_c_buf = upload_tensor<uint32_t>(
                run_arena, {10u * qsa_count_stride},
                std::vector<uint32_t>(10u * qsa_count_stride, 0u));
            check(ple_buf.ok() && qsa_p_buf.ok() && qsa_c_buf.ok(), "batch qsa sparse history buffers");
            if (gdn_hist_res.ok() && compact_res.ok() && ple_buf.ok() && qsa_p_buf.ok() && qsa_c_buf.ok()) {
                auto gdn_hist = gdn_hist_res.release();
                auto compact_view = compact_res.release();
                compact_view.defer_state_store = 1u;
                q35::SpecVerifyStateView view;
                view.gdn_history = q35::gdn_spec_history_view(gdn_hist, kVerifyRows);
                view.gdn_compact = compact_view;
                view.qsa_history.partial = qsa_p_buf.value().data<shelf::bf16_t>();
                view.qsa_history.counts = qsa_c_buf.value().data<uint32_t>();
                view.qsa_history.rows = kVerifyRows;
                view.qsa_history.partial_state_stride = qsa_partial_stride;
                view.qsa_history.count_state_stride = qsa_count_stride;
                view.ple_history.store = ple_buf.value().data<shelf::bf16_t>();
                view.ple_history.rows = kVerifyRows;
                view.ple_history.state_stride = ple_elems;
                q35::ExecuteBatchOptions opts = q35::make_verify_options(view, false);

                shelf::execution::perf_stats_reset();
                std::vector<int32_t> vtoks(kVerifyRows);
                std::vector<rt::ScheduledRequest> vreqs(verify_seqs);
                for (uint32_t s_i = 0u; s_i < verify_seqs; ++s_i) {
                    for (uint32_t k_i = 0u; k_i < kVerifyLen; ++k_i) {
                        vtoks[s_i * kVerifyLen + k_i] =
                            static_cast<int32_t>(700u + s_i * 23u + k_i * 7u);
                    }
                    vreqs[s_i].sequence = &seqs[s_i];
                    vreqs[s_i].handle = seqs[s_i].request_handle();
                    vreqs[s_i].execution_class = rt::ExecutionClass::SPEC_VERIFY;
                    vreqs[s_i].token_begin = s_i * kVerifyLen;
                    vreqs[s_i].num_tokens = kVerifyLen;
                    vreqs[s_i].prefix_tokens = seqs[s_i].position;
                    vreqs[s_i].compute_logits = true;
                    vreqs[s_i].sample = true;
                    vreqs[s_i].sampling.temperature = 0.0f;
                    vreqs[s_i].num_output_rows = kVerifyLen;
                }
                rt::ScheduledBatch batch;
                batch.token_ids = vtoks.data();
                batch.token_ids_location = rt::TokenIdsLocation::Host;
                batch.requests = vreqs;
                batch.num_tokens = kVerifyRows;
                batch.num_requests = verify_seqs;
                batch.num_decode_requests = 0u;
                batch.num_verify_requests = verify_seqs;
                batch.num_prefill_requests = 0u;
                batch.speculative_verify = true;
                auto res = q35::execute_batch(ex, batch, stream, opts);
                check(res.ok(), "batch qsa sparse verify step");
                check(hipStreamSynchronize(stream) == hipSuccess, "batch qsa sparse verify sync");
                verify_launches = shelf::execution::perf_stats_instance().physical_kernel_launches;
                if (res.ok()) {
                    verify_logits.resize(static_cast<size_t>(kVerifyRows) * kVocab);
                    check(hipMemcpy(verify_logits.data(), res.value().logits.data(),
                                    verify_logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                          "batch qsa sparse verify copy logits");
                }
            }
        }

        for (uint32_t s_i = 0u; s_i < num_seqs; ++s_i) {
            (void)st::release_paged_sequence_state(seqs[s_i], stream);
        }
        (void)q35::executor_shutdown(ex);
    };

    std::vector<float> ref_ar, mega_ar, ref_ver, mega_ver;
    uint64_t ref_ar_l = 0u, mega_ar_l = 0u, ref_ver_l = 0u, mega_ver_l = 0u;
    run_once(false, ref_ar, ref_ver, ref_ar_l, ref_ver_l);
    run_once(true, mega_ar, mega_ver, mega_ar_l, mega_ver_l);
    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL");
    unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");
    unsetenv("SHELF_QWEN35_PERF_STATS");

    auto verify_logits_match = [&](const char* phase, uint32_t rows,
                                   const std::vector<float>& ref,
                                   const std::vector<float>& got,
                                   uint64_t ref_l, uint64_t mega_l) {
        check(ref_l > 500u, "batch qsa sparse ref launches > 500");
        check(mega_l > 0u && mega_l <= 8u, "batch qsa sparse mega launches <= 8");
        const size_t expected = static_cast<size_t>(rows) * kVocab;
        check(ref.size() == expected && got.size() == expected,
              "batch qsa sparse logits size");
        if (ref.size() != expected || got.size() != expected) return;
        double min_cos = 1.0;
        double max_abs = 0.0;
        uint32_t top1_match = 0u;
        bool finite = true;
        for (uint32_t r = 0u; r < rows; ++r) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            uint32_t arg_r = 0u, arg_g = 0u;
            const size_t base = static_cast<size_t>(r) * kVocab;
            for (uint32_t v = 0u; v < kVocab; ++v) {
                const float a = ref[base + v];
                const float b = got[base + v];
                if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
                max_abs = std::max(max_abs, std::abs(double(a) - double(b)));
                dot += double(a) * double(b);
                na += double(a) * double(a);
                nb += double(b) * double(b);
                if (a > ref[base + arg_r]) arg_r = v;
                if (b > got[base + arg_g]) arg_g = v;
            }
            const double c = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            min_cos = std::min(min_cos, c);
            if (arg_r == arg_g) ++top1_match;
        }
        std::printf("[%s %s rows=%u] launches=(%llu,%llu) min_cos=%.7f max_abs=%.6f top1=%u/%u\n",
                    tag, phase, rows, static_cast<unsigned long long>(ref_l),
                    static_cast<unsigned long long>(mega_l), min_cos, max_abs, top1_match, rows);
        check(finite && min_cos >= 0.9997 && max_abs <= 0.15 && top1_match == rows,
              "batch qsa sparse >512 blocks parity");
    };

    verify_logits_match("AR", num_seqs, ref_ar, mega_ar, ref_ar_l, mega_ar_l);
    verify_logits_match("MultiVerify", kVerifyRows, ref_ver, mega_ver, ref_ver_l, mega_ver_l);
}

}  // namespace

int main() {
    setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
    std::printf("=== Qwen4-35B-A3B B=1 Decode Megakernel (GPU Parity & Launch Reduction) ===\n");
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    check(hipSetDevice(0) == hipSuccess, "hipSetDevice(0)");
    check(shelf::kernel::qwen4_35b_megakernel_supported(),
          "qwen4_35b_megakernel_supported on gfx1201");

    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "hipStreamCreateWithFlags");

    test_eligibility_contract();

    test_contract_fallbacks_result_and_vram_cleanup(stream);
    test_wide_hidden_and_tap_rejection(stream);
    test_invalid_token_id_bounds(stream);
    test_int8_w32_embed_tokens_megakernel(stream);
    test_hybrid_hc_bf16_int8_w32_megakernel(stream);
    test_qsa_long_context_rope_and_over_512_blocks(stream);
    test_qsa_compacted_rotg4_long_context_parity(stream, 4u);
    test_qsa_compacted_rotg4_long_context_parity(stream, 5u);

    run_parity_suite("EXL3-4.0bpw + BF16-KV", 4u, false,
                     shelf::kernel::KVCacheDType::BF16, {}, true, stream);
    run_parity_suite("EXL3-4.0bpw + BF16-KV + eps=1e-4", 4u, false,
                     shelf::kernel::KVCacheDType::BF16, {}, false, stream,
                     false, 1.0f, false, 1e-4f);
    run_parity_suite("EXL3-mixed-grouped + BF16-KV", 4u, false,
                     shelf::kernel::KVCacheDType::BF16, {}, false, stream, true, 1.0f, false);
    run_parity_suite("QSA-rope-factor-1.15 + alt-rope-pos + BF16-KV", 4u, false,
                     shelf::kernel::KVCacheDType::BF16, {}, false, stream, false, 1.15f, true);
    run_parity_suite("EXL3-3.5bpw + ROTG4-k4v4", 3u, true,
                     shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, false, stream);
    run_parity_suite("EXL3-3.5bpw + ROTG4-k5v4", 3u, true,
                     shelf::kernel::KVCacheDType::ROTG4, {5u, 4u, 16u}, false, stream);


    run_verify_parity_suite("Verify EXL3-4.0bpw + BF16-KV", 2u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_verify_parity_suite("Verify EXL3-4.0bpw + BF16-KV", 3u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_verify_parity_suite("Verify EXL3-4.0bpw + BF16-KV", 4u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_verify_parity_suite("Verify EXL3-4.0bpw + BF16-KV", 7u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_verify_parity_suite("Verify EXL3-4.0bpw + ROTG4-k4v4", 3u,
                            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_verify_parity_suite("Verify hybrid BF16+Int8W32 HC + BF16-KV", 3u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream, true, 4u);
    run_verify_parity_suite("Verify hybrid HC + ROTG4-k4v4", 5u,
                            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, true);
    run_verify_parity_suite("Verify page-boundary pos=14..17 + BF16-KV", 4u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream, false, 13u);
    run_verify_parity_suite("Verify EXL3-4.0bpw + taps[19,23,27,31,35] + BF16-KV", 8u,
                            shelf::kernel::KVCacheDType::BF16, {}, stream, false, 4u,
                            {19u, 23u, 27u, 31u, 35u});
    run_verify_parity_suite("Verify EXL3-4.0bpw + taps[19,23,27,31,35] + ROTG4-k4v4", 8u,
                            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, false, 4u,
                            {19u, 23u, 27u, 31u, 35u});
    for (uint32_t rows : {9u, 15u, 16u}) {
        run_verify_parity_suite("Verify hybrid HC + BF16-KV", rows,
                                shelf::kernel::KVCacheDType::BF16, {}, stream, true);
    }
    run_verify_parity_suite("Verify EXL3-4.0bpw + ROTG4-k4v4", 16u,
                            shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);

    for (uint32_t rows : {17u, 31u, 33u, 63u}) {
        run_multi_verify_parity_suite("Ragged MultiVerify EXL3-4.0bpw + ROTG4-k4v4",
                                      8u, rows, shelf::kernel::KVCacheDType::ROTG4,
                                      {4u, 4u, 16u}, stream);
    }
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 8u, 24u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 4u, 32u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream,
                                  {19u, 23u, 27u, 31u, 35u});
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 16u, 48u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    for (uint32_t rows : {17u, 48u, 49u, 64u}) {
        run_multi_verify_parity_suite("MultiVerify hybrid HC + ROTG4-k4v4", 16u, rows,
                                      shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream, {}, true);
    }
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 8u, 64u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream,
                                  {19u, 23u, 27u, 31u, 35u});
    run_multi_verify_parity_suite("MultiVerify EXL3-4.0bpw + ROTG4-k4v4", 16u, 64u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream,
                                  {19u, 23u, 27u, 31u, 35u});
    test_verify_tp2_ep2_allreduce_f32_precision(stream);

    run_batch_decode_parity_suite("BatchDecode EXL3-4.0bpw + BF16-KV", 2u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-4.0bpw + BF16-KV", 4u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-4.0bpw + BF16-KV", 6u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-4.0bpw + BF16-KV", 16u,
                                  shelf::kernel::KVCacheDType::BF16, {}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 4u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 8u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 16u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 24u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 48u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    run_batch_decode_parity_suite("BatchDecode EXL3-3.5bpw + ROTG4-k4v4", 64u,
                                  shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    test_batch_qsa_sparse_over_512_blocks_parity("BatchQsaSparse>512 ROTG4-k4v4", 16u, 16u,
                                                 shelf::kernel::KVCacheDType::ROTG4, {4u, 4u, 16u}, stream);
    test_batch_qsa_sparse_over_512_blocks_parity("BatchQsaSparse>512 BF16-KV", 8u, 2u,
                                                 shelf::kernel::KVCacheDType::BF16, {}, stream);
    test_batch_qsa_sparse_over_512_blocks_parity("BatchQsaSparse boundaries BF16-KV", 7u, 2u,
                                                 shelf::kernel::KVCacheDType::BF16, {}, stream, true);

    check(hipStreamDestroy(stream) == hipSuccess, "hipStreamDestroy");
    std::printf("%s (failures=%d)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
