#include "fixture.h"

#include <shelf/models/qwen4/weights/weight_load_helpers.h>

namespace weight_load_test {

void test_hc_load_policy(gpu::GpuArena& arena, hipStream_t stream) {
    const auto dir = make_case_dir("hc_load_policy");
    const std::string fp = "down.weight", bf = "up.weight", up320 = "up320.weight", tail = "tail.weight";
    constexpr uint32_t k = 128;
    constexpr uint32_t k320 = 320;
    std::vector<uint8_t> fp_data(2u * k * 2u), bf_data(fp_data.size()), up320_data(2u * k320 * 2u);
    const uint16_t fp_max = 0x57f0u, bf_max = shelf::f32_to_bf16_rne(127.0f);
    std::memcpy(fp_data.data(), &fp_max, 2);
    std::memcpy(bf_data.data(), &bf_max, 2);
    std::memcpy(up320_data.data(), &bf_max, 2);
    std::vector<Planned> tensors = {
        {fp, io::SType::F16, {2, k}, fp_data}, {bf, io::SType::BF16, {2, k}, bf_data},
        {up320, io::SType::BF16, {2, k320}, up320_data},
        {tail, io::SType::BF16, {1, 33}, std::vector<uint8_t>(66)},
        {"native.int8_w32", io::SType::I8, {1, 32}, std::vector<uint8_t>(32, 42)},
        {"native.int8_w32_scales", io::SType::F16, {1, 1}, {0, 0x40}}};
    if (!write_shard((dir / "model.safetensors").string(), tensors, {})) return;
    write_index(dir.string(), "model.safetensors", tensors);
    write_text((dir / "config.json").string(), "{}");
    auto source = quantization::bundle::synthesize_hf_quantized_source(
        dir.string(), {fp, bf, up320, tail, "native.weight"}, false);
    check(source.ok(), "mixed HC source");
    if (!source.ok()) return;
    auto reader = quantization::bundle::QuantizedModelReader::open_hf_source(source.release(), false);
    check(reader.ok(), "mixed HC reader");
    if (!reader.ok()) return;
    const char* previous = std::getenv("SHELF_HC_KEEP_FP16");
    const bool had_previous = previous != nullptr;
    const std::string saved = had_previous ? previous : "";
    unsetenv("SHELF_HC_KEEP_FP16");
    auto load = [&](const std::string& name, bool body, bool quantized, bool w8a8) {
        weights::MatrixWeight w;
        weights::WeightLoadOptions options;
        options.quantize_int8_w32 = true;
        auto st = qwen4::load_qwen4_hc_matrix(reader.value(), name, body, arena, stream,
                                              options, w, "test");
        check(st.ok(), "load HC " + name);
        if (!st.ok()) return;
        check((w.encoding == weights::MatrixEncoding::Int8W32) == quantized &&
                  qwen_backbone::make_weight_slot(w).prefill_w8a8 == w8a8, "HC policy " + name);
        if (!quantized || w.encoding != weights::MatrixEncoding::Int8W32) return;
        if (name == "native.weight") {
            check(d2h(w.codes.data<void>(), 32) == tensors[4].bytes &&
                      d2h(w.scales.data<void>(), 2) == tensors[5].bytes, "HC native unchanged");
        } else {
            const uint32_t cur_k = name == up320 ? k320 : k;
            std::vector<uint8_t> expected(2u * cur_k, 0u);
            expected[0] = 127;
            check(d2h(w.codes.data<void>(), expected.size()) == expected, "HC codes " + name);
            std::vector<uint8_t> scales(2u * cur_k / 32u * 2u);
            for (std::size_t i = 1; i < scales.size(); i += 2) scales[i] = 0x3c;
            check(d2h(w.scales.data<void>(), scales.size()) == scales, "HC scales " + name);
        }
    };
    load(fp, true, true, true);
    load(bf, true, true, true);
    load(up320, true, true, true);
    load(tail, true, false, false);
    load("native.weight", true, true, true);
    load(bf, false, false, false);
    setenv("SHELF_HC_KEEP_FP16", "1", 1);
    load(fp, true, false, false);
    load(up320, true, false, false);
    load("native.weight", true, true, false);
    if (had_previous) setenv("SHELF_HC_KEEP_FP16", saved.c_str(), 1);
    else unsetenv("SHELF_HC_KEEP_FP16");
}

void test_int8_w32_direct_load_vram_and_pinned(gpu::GpuArena& arena, hipStream_t stream) {
    test_hc_load_policy(arena, stream);
    const fs::path dir = make_case_dir("hf_int8_w32_direct");
    constexpr uint32_t rows = 16u;
    constexpr uint32_t cols = 96u;
    constexpr uint32_t blocks = cols / 32u;
    std::vector<uint8_t> codes(size_t(rows) * cols);
    std::vector<uint8_t> scales(size_t(rows) * blocks * 2u);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < blocks; ++b) {
            const shelf::fp16_t s = shelf::f32_to_fp16(0.025f * float(1u + r + b));
            std::memcpy(scales.data() + (size_t(r) * blocks + b) * 2u, &s, 2u);
            for (uint32_t i = 0; i < 32u; ++i) {
                const int8_t q = static_cast<int8_t>(static_cast<int>((r * 7u + b * 11u + i) % 255u) - 127);
                codes[size_t(r) * cols + b * 32u + i] = static_cast<uint8_t>(q);
            }
        }
    }
    std::vector<Planned> shard = {
        {"model.embed_tokens.int8_w32", io::SType::I8, {rows, cols}, codes},
        {"model.embed_tokens.int8_w32_scales", io::SType::F16, {rows, blocks}, scales}};
    if (!write_shard((dir / "model.safetensors").string(), shard, {})) return;
    write_index(dir.string(), "model.safetensors", shard);
    write_text((dir / "config.json").string(), "{\"model_type\":\"qwen3_5\"}");

    check(weights::is_quantized_model_dir(dir.string()), "dir with int8_w32 is detected as quantized");
    auto src_res = quantization::bundle::synthesize_hf_quantized_source(
        dir.string(), {"model.embed_tokens.weight"}, true);
    check(src_res.ok(), "int8_w32 synthesize ok");
    if (!src_res.ok()) return;
    auto rdr_res = quantization::bundle::QuantizedModelReader::open_hf_source(src_res.release(), true);
    check(rdr_res.ok(), "int8_w32 open_hf_source ok");
    if (!rdr_res.ok()) return;

    auto w_vram_res = weights::load_quantized_matrix(
        rdr_res.value(), "model.embed_tokens.weight", arena, stream, {});
    check(w_vram_res.ok(), "int8_w32 direct vram load ok");
    if (w_vram_res.ok()) {
        const auto& w = w_vram_res.value();
        check(w.encoding == weights::MatrixEncoding::Int8W32 && !w.host_resident,
              "int8_w32 vram residency flags");
        check(w.codes.ndim() == 2 && w.scales.ndim() == 2 && w.host_codes == nullptr,
              "int8_w32 vram tensors populated");
        check(d2h(w.codes.data<void>(), codes.size()) == codes,
              "int8_w32 vram codes exact match (no re-quantization)");
        check(d2h(w.scales.data<void>(), scales.size()) == scales,
              "int8_w32 vram scales exact match (no re-quantization)");
        uint64_t bytes = 0;
        weights::add_matrix_bytes(bytes, w);
        check_eq_u64(bytes, codes.size() + scales.size(), "int8_w32 vram byte accounting");
    }

    weights::PinnedHostArena pinned;
    weights::WeightLoadOptions pinned_opts;
    pinned_opts.pinned_host = &pinned;
    auto w_host_res = weights::load_quantized_matrix(
        rdr_res.value(), "model.embed_tokens.weight", arena, stream, pinned_opts);
    check(w_host_res.ok(), "int8_w32 direct pinned host load ok");
    if (w_host_res.ok()) {
        const auto& w = w_host_res.value();
        check(w.encoding == weights::MatrixEncoding::Int8W32 && w.host_resident,
              "int8_w32 pinned host flags");
        check(w.codes.ndim() == 0 && w.scales.ndim() == 0 &&
                  w.host_codes != nullptr && w.host_scales != nullptr,
              "int8_w32 pinned host pointers populated");
        check(std::memcmp(w.host_codes, codes.data(), codes.size()) == 0,
              "int8_w32 host codes exact match");
        check(std::memcmp(w.host_scales, scales.data(), scales.size()) == 0,
              "int8_w32 host scales exact match");
        uint64_t bytes = 0;
        weights::add_matrix_bytes(bytes, w);
        check_eq_u64(bytes, 0u, "int8_w32 pinned host adds zero VRAM bytes");
        const auto slot = qwen_backbone::make_weight_slot(w);
        check(slot.format == quantization::WeightFormat::Int8W32 &&
                  slot.residency == weights::ResidencyKind::PinnedHostUnified &&
                  slot.payload.block.codes == w.host_codes &&
                  slot.payload.block.scales == w.host_scales &&
                  slot.k_padded == cols,
              "int8_w32 pinned host WeightSlot populated");
    }

    const fs::path bad_dir = make_case_dir("hf_int8_w32_nan");
    std::vector<uint8_t> bad_scales = scales;
    bad_scales[0] = 0x00u;
    bad_scales[1] = 0x7Eu;
    std::vector<Planned> bad_shard = {
        {"model.embed_tokens.int8_w32", io::SType::I8, {rows, cols}, codes},
        {"model.embed_tokens.int8_w32_scales", io::SType::F16, {rows, blocks}, bad_scales}};
    if (write_shard((bad_dir / "model.safetensors").string(), bad_shard, {})) {
        write_index(bad_dir.string(), "model.safetensors", bad_shard);
        write_text((bad_dir / "config.json").string(), "{\"model_type\":\"qwen3_5\"}");
        auto bad_src = quantization::bundle::synthesize_hf_quantized_source(
            bad_dir.string(), {"model.embed_tokens.weight"}, false);
        check(!bad_src.ok(), "int8_w32 non-finite scale rejected during bundle load");
    }

    auto expect_bf16_quant_rejected = [&](const char* label, uint16_t bf16_word) {
        const fs::path qdir = make_case_dir(std::string("bf16_quant_bad_") + label);
        constexpr uint32_t qrows = 4u;
        constexpr uint32_t qcols = 128u;
        std::vector<uint8_t> raw(size_t(qrows) * qcols * 2u, 0u);
        std::memcpy(raw.data(), &bf16_word, 2u);
        std::vector<uint8_t> one_scale = {0x00u, 0x3Cu};
        std::vector<Planned> qs = {
            {"lm_head.weight", io::SType::BF16, {qrows, qcols}, raw},
            {"x.int8_w32", io::SType::I8, {1, 32}, std::vector<uint8_t>(32u, 0u)},
            {"x.int8_w32_scales", io::SType::F16, {1, 1}, one_scale}};
        if (!write_shard((qdir / "model.safetensors").string(), qs, {})) return;
        write_index(qdir.string(), "model.safetensors", qs);
        write_text((qdir / "config.json").string(), "{\"model_type\":\"qwen3_5\"}");
        auto s = quantization::bundle::synthesize_hf_quantized_source(
            qdir.string(), {"lm_head.weight"}, false);
        check(s.ok(), std::string("bf16 bad quant source opens: ") + label);
        if (!s.ok()) return;
        auto r = quantization::bundle::QuantizedModelReader::open_hf_source(s.release(), false);
        check(r.ok(), std::string("bf16 bad quant reader opens: ") + label);
        if (!r.ok()) return;
        weights::WeightLoadOptions qopts;
        qopts.quantize_int8_w32 = true;
        auto res = weights::load_quantized_matrix(r.value(), "lm_head.weight", arena, stream, qopts);
        check(!res.ok(), std::string("quantize_int8_w32 rejects ") + label);
    };
    expect_bf16_quant_rejected("overflow_2p24", 0x4B80u);
    expect_bf16_quant_rejected("nan", 0x7FC0u);
    expect_bf16_quant_rejected("inf", 0x7F80u);
}

void test_bf16_model_with_int8_w32_embed_no_quant_config(
    gpu::GpuArena& arena, hipStream_t stream) {
    const fs::path dir = make_case_dir("bf16_no_qc_int8_w32_embed");
    std::vector<Planned> t;
    const auto add = [&](const std::string& name, io::SType dt, std::vector<std::size_t> shape,
                         uint32_t seed) {
        Planned p;
        p.name = name;
        p.dtype = dt;
        p.shape = std::move(shape);
        const uint64_t n = numel(p.shape);
        p.bytes = (dt == io::SType::F32) ? f32_bytes(n, seed) : bf16_bytes(n, seed);
        t.push_back(std::move(p));
    };
    std::vector<uint8_t> embed_codes(40u * 32u);
    for (size_t i = 0; i < embed_codes.size(); ++i) {
        embed_codes[i] = static_cast<uint8_t>(static_cast<int8_t>((i % 99u) - 49));
    }
    std::vector<uint8_t> embed_scales(40u * 2u);
    for (size_t r = 0; r < 40u; ++r) {
        const shelf::fp16_t s = shelf::f32_to_fp16(0.05f * float(r + 1u));
        std::memcpy(embed_scales.data() + r * 2u, &s, 2u);
    }
    t.push_back({"model.language_model.embed_tokens.int8_w32", io::SType::I8, {40, 32}, embed_codes});
    t.push_back({"model.language_model.embed_tokens.int8_w32_scales", io::SType::F16, {40, 1}, embed_scales});
    add("lm_head.weight", io::SType::BF16, {40, 32}, 2);
    add("model.language_model.norm.weight", io::SType::BF16, {32}, 3);
    add("model.language_model.layers.0.input_layernorm.weight", io::SType::F32, {32}, 4);
    add("model.language_model.layers.0.post_attention_layernorm.weight", io::SType::BF16, {32}, 5);
    add("model.language_model.layers.0.mlp.gate_proj.weight", io::SType::BF16, {32, 32}, 6);
    add("model.language_model.layers.0.mlp.up_proj.weight", io::SType::BF16, {32, 32}, 7);
    add("model.language_model.layers.0.mlp.down_proj.weight", io::SType::BF16, {32, 32}, 8);
    add("model.language_model.layers.0.linear_attn.in_proj_a.weight", io::SType::BF16, {8, 32}, 9);
    add("model.language_model.layers.0.linear_attn.in_proj_b.weight", io::SType::BF16, {8, 32}, 10);
    add("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", io::SType::BF16, {24, 32}, 11);
    add("model.language_model.layers.0.linear_attn.in_proj_z.weight", io::SType::BF16, {8, 32}, 12);
    add("model.language_model.layers.0.linear_attn.conv1d.weight", io::SType::F32, {8, 1, 4}, 13);
    add("model.language_model.layers.0.linear_attn.out_proj.weight", io::SType::BF16, {32, 32}, 14);
    add("model.language_model.layers.0.linear_attn.norm.weight", io::SType::F32, {32}, 15);
    add("model.language_model.layers.0.linear_attn.dt_bias", io::SType::BF16, {8}, 16);
    add("model.language_model.layers.0.linear_attn.A_log", io::SType::F32, {8}, 17);
    add("model.language_model.layers.1.input_layernorm.weight", io::SType::BF16, {32}, 18);
    add("model.language_model.layers.1.post_attention_layernorm.weight", io::SType::BF16, {32}, 19);
    add("model.language_model.layers.1.mlp.gate_proj.weight", io::SType::BF16, {32, 32}, 20);
    add("model.language_model.layers.1.mlp.up_proj.weight", io::SType::BF16, {32, 32}, 21);
    add("model.language_model.layers.1.mlp.down_proj.weight", io::SType::BF16, {32, 32}, 22);
    add("model.language_model.layers.1.self_attn.q_proj.weight", io::SType::BF16, {32, 32}, 23);
    add("model.language_model.layers.1.self_attn.k_proj.weight", io::SType::BF16, {8, 24}, 24);
    add("model.language_model.layers.1.self_attn.v_proj.weight", io::SType::BF16, {8, 24}, 25);
    add("model.language_model.layers.1.self_attn.o_proj.weight", io::SType::BF16, {32, 32}, 26);
    add("model.language_model.layers.1.self_attn.q_norm.weight", io::SType::BF16, {32}, 27);
    add("model.language_model.layers.1.self_attn.k_norm.weight", io::SType::BF16, {32}, 28);

    if (!write_shard((dir / "model-00001-of-00001.safetensors").string(), t, {})) return;
    write_index(dir.string(), "model-00001-of-00001.safetensors", t);
    write_text((dir / "config.json").string(),
               config_json(2, "\"linear_attention\",\"full_attention\""));

    check(weights::is_quantized_model_dir(dir.string()),
          "quantization_config-less bf16 model with int8_w32 embed detected");
    auto wr = qwen35::load_qwen35_weights_from_safetensors(dir.string(), arena, stream, {});
    check(wr.ok(), "quantization_config-less bf16 model with int8_w32 embed loads cleanly: " +
                       (wr.ok() ? std::string("ok") : wr.status().message()));
    if (wr.ok()) {
        const auto& w = wr.value();
        check(w.embed_tokens.encoding == weights::MatrixEncoding::Int8W32 &&
                  w.embed_tokens.host_resident &&
                  w.embed_tokens.host_codes != nullptr &&
                  std::memcmp(w.embed_tokens.host_codes, embed_codes.data(), embed_codes.size()) == 0 &&
                  std::memcmp(w.embed_tokens.host_scales, embed_scales.data(), embed_scales.size()) == 0,
              "qwen35 loader preserves pre-quantized int8_w32 embed directly");
    }
}

void test_hunyuan_dense_standalone_lm_head_int8_w32(
    gpu::GpuArena& arena, hipStream_t stream) {
    auto f16_bits = [](size_t count, float val) {
        std::vector<uint8_t> out(count * 2u);
        const shelf::fp16_t s = shelf::f32_to_fp16(val);
        for (size_t i = 0; i < count; ++i) std::memcpy(out.data() + i * 2u, &s, 2u);
        return out;
    };
    hunyuan_dense::Config cfg;
    cfg.num_hidden_layers = 1u;
    cfg.hidden_size = 128u;
    cfg.num_attention_heads = 2u;
    cfg.num_key_value_heads = 1u;
    cfg.head_dim = 64u;
    cfg.intermediate_size = 128u;
    cfg.vocab_size = 64u;
    cfg.max_position_embeddings = 128u;
    cfg.rms_norm_eps = 1e-6;

    const fs::path dir = make_case_dir("hunyuan_standalone_lm_head_i8");
    const std::vector<uint8_t> emb_codes(64u * 128u, 0x11u);
    const std::vector<uint8_t> emb_scales = f16_bits(64u * 4u, 0.02f);
    const std::vector<uint8_t> head_codes(64u * 128u, 0x22u);
    const std::vector<uint8_t> head_scales = f16_bits(64u * 4u, 0.04f);

    std::vector<Planned> t = {
        {"model.embed_tokens.int8_w32", io::SType::I8, {64, 128}, emb_codes},
        {"model.embed_tokens.int8_w32_scales", io::SType::F16, {64, 4}, emb_scales},
        {"lm_head.int8_w32", io::SType::I8, {64, 128}, head_codes},
        {"lm_head.int8_w32_scales", io::SType::F16, {64, 4}, head_scales},
        {"model.norm.weight", io::SType::BF16, {128}, bf16_bytes(128u, 1u)},
        {"model.layers.0.input_layernorm.weight", io::SType::BF16, {128}, bf16_bytes(128u, 2u)},
        {"model.layers.0.post_attention_layernorm.weight", io::SType::BF16, {128}, bf16_bytes(128u, 3u)},
        {"model.layers.0.self_attn.query_layernorm.weight", io::SType::BF16, {64}, bf16_bytes(64u, 4u)},
        {"model.layers.0.self_attn.key_layernorm.weight", io::SType::BF16, {64}, bf16_bytes(64u, 5u)},
        {"model.layers.0.self_attn.q_proj.weight", io::SType::BF16, {128, 128}, bf16_bytes(128u * 128u, 6u)},
        {"model.layers.0.self_attn.k_proj.weight", io::SType::BF16, {64, 128}, bf16_bytes(64u * 128u, 7u)},
        {"model.layers.0.self_attn.v_proj.weight", io::SType::BF16, {64, 128}, bf16_bytes(64u * 128u, 8u)},
        {"model.layers.0.self_attn.o_proj.weight", io::SType::BF16, {128, 128}, bf16_bytes(128u * 128u, 9u)},
        {"model.layers.0.mlp.gate_proj.weight", io::SType::BF16, {128, 128}, bf16_bytes(128u * 128u, 10u)},
        {"model.layers.0.mlp.up_proj.weight", io::SType::BF16, {128, 128}, bf16_bytes(128u * 128u, 11u)},
        {"model.layers.0.mlp.down_proj.weight", io::SType::BF16, {128, 128}, bf16_bytes(128u * 128u, 12u)}};
    if (!write_shard((dir / "model.safetensors").string(), t, {})) return;
    write_index(dir.string(), "model.safetensors", t);
    write_text((dir / "config.json").string(),
               "{\"model_type\":\"hunyuan_v1_dense\",\"tie_word_embeddings\":true}");

    cfg.tie_word_embeddings = true;
    auto tied_res = hunyuan_dense::load_weights(dir.string(), cfg, arena, stream, {});
    check(tied_res.ok(), "hunyuan_dense with standalone lm_head.int8_w32 and tie=true loads: " +
                             (tied_res.ok() ? std::string("ok") : tied_res.status().message()));
    if (tied_res.ok()) {
        const auto& w = tied_res.value();
        check(!w.lm_head_tied &&
                  w.embed_tokens.encoding == weights::MatrixEncoding::Int8W32 &&
                  w.lm_head.encoding == weights::MatrixEncoding::Int8W32 &&
                  d2h(w.lm_head.codes.data<void>(), head_codes.size()) == head_codes &&
                  d2h(w.embed_tokens.codes.data<void>(), emb_codes.size()) == emb_codes,
              "hunyuan_dense prefers independent lm_head.int8_w32 over tying embed_tokens");
    }

    cfg.tie_word_embeddings = false;
    auto untied_res = hunyuan_dense::load_weights(dir.string(), cfg, arena, stream, {});
    check(untied_res.ok(), "hunyuan_dense with standalone lm_head.int8_w32 and tie=false loads");
    if (untied_res.ok()) {
        check(!untied_res.value().lm_head_tied &&
                  d2h(untied_res.value().lm_head.codes.data<void>(), head_codes.size()) == head_codes,
              "hunyuan_dense tie=false loads lm_head.int8_w32 cleanly");
    }

    const fs::path bad_dir = make_case_dir("hunyuan_incomplete_lm_head_i8");
    std::vector<Planned> bad_t = t;
    bad_t.erase(bad_t.begin() + 3);
    if (write_shard((bad_dir / "model.safetensors").string(), bad_t, {})) {
        write_index(bad_dir.string(), "model.safetensors", bad_t);
        write_text((bad_dir / "config.json").string(),
                   "{\"model_type\":\"hunyuan_v1_dense\",\"tie_word_embeddings\":true}");
        cfg.tie_word_embeddings = true;
        check(!hunyuan_dense::load_weights(bad_dir.string(), cfg, arena, stream, {}).ok(),
              "hunyuan_dense rejects incomplete lm_head.int8_w32 pair");
    }
}

void test_plamo3_bf16_fused_with_int8_w32_embed(
    gpu::GpuArena& arena, hipStream_t stream) {
    auto f16_bits = [](size_t count, float val) {
        std::vector<uint8_t> out(count * 2u);
        const shelf::fp16_t s = shelf::f32_to_fp16(val);
        for (size_t i = 0; i < count; ++i) std::memcpy(out.data() + i * 2u, &s, 2u);
        return out;
    };
    plamo3::Config cfg;
    cfg.num_hidden_layers = 1u;
    cfg.hidden_size = 128u;
    cfg.num_attention_heads = 2u;
    cfg.num_key_value_heads = 1u;
    cfg.head_dim = 64u;
    cfg.intermediate_size = 128u;
    cfg.vocab_size = 64u;
    cfg.window_size = 64u;
    cfg.sliding_window_pattern = 1u;
    cfg.max_position_embeddings = 128u;
    cfg.rms_norm_eps = 1e-6;

    const fs::path dir = make_case_dir("plamo3_fused_bf16_i8_embed");
    const std::vector<uint8_t> emb_codes(64u * 128u, 0x13u);
    const std::vector<uint8_t> emb_scales = f16_bits(64u * 4u, 0.03f);

    std::vector<Planned> t = {
        {"model.embed_tokens.int8_w32", io::SType::I8, {64, 128}, emb_codes},
        {"model.embed_tokens.int8_w32_scales", io::SType::F16, {64, 4}, emb_scales},
        {"lm_head.weight", io::SType::BF16, {64, 128}, bf16_bytes(64u * 128u, 1u)},
        {"model.norm.weight", io::SType::BF16, {128}, bf16_bytes(128u, 2u)},
        {"model.layers.layers.0.pre_mixer_norm.weight", io::SType::BF16, {128}, bf16_bytes(128u, 3u)},
        {"model.layers.layers.0.post_mixer_norm.weight", io::SType::BF16, {128}, bf16_bytes(128u, 4u)},
        {"model.layers.layers.0.pre_mlp_norm.weight", io::SType::BF16, {128}, bf16_bytes(128u, 5u)},
        {"model.layers.layers.0.post_mlp_norm.weight", io::SType::BF16, {128}, bf16_bytes(128u, 6u)},
        {"model.layers.layers.0.mixer.q_norm.weight", io::SType::BF16, {64}, bf16_bytes(64u, 7u)},
        {"model.layers.layers.0.mixer.k_norm.weight", io::SType::BF16, {64}, bf16_bytes(64u, 8u)},
        {"model.layers.layers.0.mixer.qkv_proj.weight", io::SType::BF16, {256, 128}, bf16_bytes(256u * 128u, 9u)},
        {"model.layers.layers.0.mixer.o_proj.weight", io::SType::BF16, {128, 128}, bf16_bytes(128u * 128u, 10u)},
        {"model.layers.layers.0.mlp.gate_up_proj.weight", io::SType::BF16, {256, 128}, bf16_bytes(256u * 128u, 11u)},
        {"model.layers.layers.0.mlp.down_proj.weight", io::SType::BF16, {128, 128}, bf16_bytes(128u * 128u, 12u)}};
    if (!write_shard((dir / "model.safetensors").string(), t, {})) return;
    write_index(dir.string(), "model.safetensors", t);
    write_text((dir / "config.json").string(), "{\"model_type\":\"plamo3\"}");

    auto res = plamo3::load_weights(dir.string(), cfg, arena, stream);
    check(res.ok(), "plamo3 fused BF16 + int8_w32 embed loads cleanly: " +
                        (res.ok() ? std::string("ok") : res.status().message()));
    if (res.ok()) {
        const auto& w = res.value();
        check(w.embed_tokens.encoding == weights::MatrixEncoding::Int8W32 &&
                  w.lm_head.encoding == weights::MatrixEncoding::Bf16 &&
                  w.layers.size() == 1u && !w.layers[0].split_projections &&
                  w.layers[0].qkv.rows == 256u && w.layers[0].gate_up.rows == 256u &&
                  d2h(w.embed_tokens.codes.data<void>(), emb_codes.size()) == emb_codes,
              "plamo3 preserves fused qkv_proj/gate_up_proj layout with int8_w32 embed");
    }

    const fs::path sm_dir = make_case_dir("plamo3_shelf_manifest_split_custom_phys");
    using namespace quantization;
    using manifest::QuantizedEncoding;
    manifest::QuantizedManifest sm_manifest;
    sm_manifest.architecture = "plamo3";
    sm_manifest.preset = "mixed";
    sm_manifest.source_dtype = "BF16";
    sm_manifest.payload_bytes = 0;
    std::vector<Planned> sm_shard;
    auto add_sm_bf16 = [&](const std::string& logical, uint64_t r, uint64_t k, const std::string& phys) {
        auto plan = make_matrix(QuantizedEncoding::Bf16, r, k, phys);
        for (const auto& pt : plan.physical) {
            sm_shard.push_back({pt.physical, pt.dtype, pt.shape, pt.bytes});
            sm_manifest.payload_bytes += pt.bytes.size();
        }
        sm_manifest.tensors[logical] = plan.meta;
    };
    auto add_sm_small = [&](const std::string& logical, std::vector<std::size_t> shape, const std::string& phys) {
        const uint64_t n = numel(shape);
        QTensor qt = make_small(n, phys, shape);
        sm_shard.push_back({qt.physical, qt.dtype, qt.shape, qt.bytes});
        sm_manifest.payload_bytes += qt.bytes.size();
        sm_manifest.tensors[logical] = small_meta(qt, "norm");
    };
    {
        manifest::QuantizedTensorMetadata em;
        em.role = "embed_tokens";
        em.encoding = QuantizedEncoding::Int8W32;
        em.logical_shape = {64, 128};
        em.k_padded = 128;
        em.scale_block_n = 1;
        em.scale_block_k = 32;
        sm_shard.push_back({"phys_custom_emb_codes", io::SType::I8, {64, 128}, emb_codes});
        sm_shard.push_back({"phys_custom_emb_scales", io::SType::F16, {64, 4}, emb_scales});
        sm_manifest.payload_bytes += emb_codes.size() + emb_scales.size();
        em.codes = manifest::QuantizedTensorRef{"phys_custom_emb_codes", "I8", crc_hex(emb_codes)};
        em.metadata1 = manifest::QuantizedTensorRef{"phys_custom_emb_scales", "FP16", crc_hex(emb_scales)};
        sm_manifest.tensors["model.embed_tokens.weight"] = std::move(em);
    }
    add_sm_bf16("lm_head.weight", 64, 128, "phys_custom_lmhead");
    add_sm_small("model.norm.weight", {128}, "phys_custom_norm");
    add_sm_small("model.layers.layers.0.pre_mixer_norm.weight", {128}, "phys_l0_pre_m");
    add_sm_small("model.layers.layers.0.post_mixer_norm.weight", {128}, "phys_l0_post_m");
    add_sm_small("model.layers.layers.0.pre_mlp_norm.weight", {128}, "phys_l0_pre_f");
    add_sm_small("model.layers.layers.0.post_mlp_norm.weight", {128}, "phys_l0_post_f");
    add_sm_small("model.layers.layers.0.mixer.q_norm.weight", {64}, "phys_l0_qn");
    add_sm_small("model.layers.layers.0.mixer.k_norm.weight", {64}, "phys_l0_kn");
    add_sm_bf16("model.layers.layers.0.mixer.q_proj.weight", 128, 128, "phys_l0_q_opaque");
    add_sm_bf16("model.layers.layers.0.mixer.k_proj.weight", 64, 128, "phys_l0_k_opaque");
    add_sm_bf16("model.layers.layers.0.mixer.v_proj.weight", 64, 128, "phys_l0_v_opaque");
    add_sm_bf16("model.layers.layers.0.mixer.o_proj.weight", 128, 128, "phys_l0_o_opaque");
    add_sm_bf16("model.layers.layers.0.mlp.gate_proj.weight", 128, 128, "phys_l0_g_opaque");
    add_sm_bf16("model.layers.layers.0.mlp.up_proj.weight", 128, 128, "phys_l0_u_opaque");
    add_sm_bf16("model.layers.layers.0.mlp.down_proj.weight", 128, 128, "phys_l0_d_opaque");

    auto sm_ser = manifest::serialize_quantized_manifest(sm_manifest);
    check(sm_ser.ok(), "serialize plamo3 shelf manifest");
    if (sm_ser.ok() && write_shard((sm_dir / "model.safetensors").string(), sm_shard,
                                   {{"shelf.format", manifest::kQuantizedSafetensorsFormat},
                                    {"shelf.format_version", std::to_string(manifest::kQuantizedSafetensorsFormatVersion)},
                                    {"shelf.quantization_metadata", manifest::kQuantizedMetadataFile}})) {
        write_text((sm_dir / manifest::kQuantizedMetadataFile).string(), sm_ser.value());
        write_text((sm_dir / "config.json").string(), "{\"model_type\":\"plamo3\"}");
        auto sm_res = plamo3::load_weights(sm_dir.string(), cfg, arena, stream);
        check(sm_res.ok(), "plamo3 shelf manifest split projections with opaque physical names loads: " +
                               (sm_res.ok() ? std::string("ok") : sm_res.status().message()));
        if (sm_res.ok()) {
            const auto& w = sm_res.value();
            check(w.embed_tokens.encoding == weights::MatrixEncoding::Int8W32 &&
                      w.layers.size() == 1u && w.layers[0].split_projections &&
                      w.layers[0].q.rows == 128u && w.layers[0].gate.rows == 128u &&
                      d2h(w.embed_tokens.codes.data<void>(), emb_codes.size()) == emb_codes,
                  "plamo3 shelf manifest resolves split projections via logical names");
        }
    }
}

}
