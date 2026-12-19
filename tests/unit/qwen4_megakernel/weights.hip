#include "fixture.h"

namespace qwen4_megakernel_test {

void apply_qwen4_config(shelf::runtime::ExecutorConfig& ec,
                        const shelf::qwen4::Qwen4TextConfig& cfg,
                        const q4::Qwen4ExpRankWeights& weights) {
    ec.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(cfg.attention_head_dim) * cfg.partial_rotary_factor);
    ec.rope.legacy_theta = cfg.rope_theta;
    ec.kv.head_dim = static_cast<std::uint32_t>(cfg.attention_head_dim);
    ec.kv.kv_heads = static_cast<std::uint32_t>(cfg.num_key_value_heads);
    ec.kv.num_attention_layers =
        static_cast<std::uint32_t>(shelf::qwen_hybrid::count_layer_topology(cfg).attention_layers);
    ec.gdn_key_heads = static_cast<std::uint32_t>(cfg.linear_num_key_heads);
    if (shelf::qwen4::qwen4_35b_megakernel_capable(cfg, weights)) {
        ec.custom_decode.dispatch_tag = 2u;
        ec.custom_decode.resident_eligible = &shelf::qwen4::mcu_batch_decode_eligible;
        ec.custom_decode.release_resident = &shelf::qwen4::release_qwen4_35b_mcu_batch;
        ec.custom_decode.whole_program_dispatch = &shelf::qwen4::try_qwen4_35b_megakernel_single;
        ec.custom_decode.tp_whole_program_dispatch = &shelf::qwen4::try_qwen4_35b_megakernel_tp;
        ec.custom_decode.whole_program_eligible = &shelf::qwen4::qwen4_35b_megakernel_eligible;
        ec.custom_decode.program_fingerprint = &shelf::qwen4::qwen4_35b_megakernel_program_fingerprint;
        ec.custom_decode.graph_compatible = &shelf::qwen4::qwen4_35b_megakernel_graph_compatible;
        ec.custom_decode.destroy_cache = &shelf::qwen4::destroy_qwen4_35b_megakernel_cache_opaque;
        ec.custom_decode.verify_batch_row_budget = &shelf::qwen4::qwen4_35b_verify_batch_row_budget;
        ec.custom_decode.tp4_verify_batch = true;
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
    auto codes_view = allocate_test_buffer(arena, total_words * sizeof(uint32_t), 256u).release();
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
    auto codes_view = allocate_test_buffer(arena, bytes, 256u).release();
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
    auto meta_view = allocate_test_buffer(arena, meta_bytes, 256u).release();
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
                             bool mixed_grouped_exl3) {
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
        f.num_experts = 256u;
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

}
