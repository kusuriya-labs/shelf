#include "fixture.h"

namespace weight_load_test {

struct HfFxpFixture {
    std::map<std::string, std::vector<uint8_t>> codes;
    std::map<std::string, std::vector<float>> scales;
    std::map<std::string, std::vector<uint8_t>> bf16;
};

static std::vector<uint8_t> bf16_bytes_from_f32(const std::vector<float>& values) {
    std::vector<uint8_t> out(values.size() * 2u);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const uint16_t h = shelf::f32_to_bf16_rne(values[i]);
        std::memcpy(out.data() + i * 2, &h, 2);
    }
    return out;
}

static std::vector<float> bf16_rounded_scales(uint64_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.01f, 0.5f);
    std::vector<float> out(count);
    for (uint64_t i = 0; i < count; ++i) {
        out[i] = shelf_test::bf16_to_f32(shelf_test::f32_to_bf16_rne(dist(rng)));
    }
    return out;
}

static void hf_add_fp8_matrix(HfFxpFixture& f, std::vector<Planned>& shard,
                              const std::string& logical, uint64_t rows, uint64_t k,
                              uint32_t seed) {
    const uint64_t kp = (k + 127u) / 128u * 128u;
    std::vector<uint8_t> codes(rows * kp);
    std::mt19937 rng(seed);
    for (uint8_t& b : codes) b = static_cast<uint8_t>(rng() & 0x7Fu);
    const uint64_t scale_n = (rows + 127u) / 128u;
    const uint64_t scale_k = kp / 128u;
    std::vector<float> scales = bf16_rounded_scales(scale_n * scale_k, seed + 1u);

    Planned cw;
    cw.name = logical;
    cw.dtype = io::SType::F8_E4M3;
    cw.shape = {static_cast<std::size_t>(rows), static_cast<std::size_t>(kp)};
    cw.bytes = codes;
    shard.push_back(std::move(cw));
    Planned sw;
    sw.name = logical + "_scale_inv";
    sw.dtype = io::SType::BF16;
    sw.shape = {static_cast<std::size_t>(scale_n), static_cast<std::size_t>(scale_k)};
    sw.bytes = bf16_bytes_from_f32(scales);
    shard.push_back(std::move(sw));

    f.codes[logical] = std::move(codes);
    f.scales[logical] = std::move(scales);
}

static void hf_add_bf16(HfFxpFixture& f, std::vector<Planned>& shard,
                        const std::string& logical, std::vector<std::size_t> shape,
                        uint32_t seed) {
    std::vector<uint8_t> bytes;
    if (!shape.empty()) {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        bytes = bf16_bytes(n, seed);
    }
    Planned p;
    p.name = logical;
    p.dtype = io::SType::BF16;
    p.shape = shape;
    p.bytes = bytes;
    shard.push_back(std::move(p));
    f.bf16[logical] = std::move(bytes);
}

static void write_index_multi(const std::string& dir,
                              const std::vector<Planned>& a, const std::string& shard_a,
                              const std::vector<Planned>& b, const std::string& shard_b) {
    std::string j = "{\"weight_map\":{";
    bool first = true;
    const auto append = [&](const std::vector<Planned>& tensors, const std::string& shard) {
        for (const auto& t : tensors) {
            if (!first) j += ",";
            first = false;
            j += "\"" + t.name + "\":\"" + shard + "\"";
        }
    };
    append(a, shard_a);
    append(b, shard_b);
    j += "},\"metadata\":{\"total_size\":0}}";
    write_text(dir + "/model.safetensors.index.json", j);
}

static std::string hf_config_json(const std::string& quant_config) {
    return std::string("{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":false,") +
        "\"text_config\":{\"model_type\":\"qwen3_5_text\",\"vocab_size\":40,\"hidden_size\":128," +
        "\"intermediate_size\":128,\"num_hidden_layers\":2,\"full_attention_interval\":2," +
        "\"layer_types\":[\"linear_attention\",\"full_attention\"]}," +
        "\"quantization_config\":" + quant_config + "}";
}

static std::string hf_fp8_quant_config() {
    return std::string("{\"quant_method\":\"fp8\",\"fmt\":\"e4m3\",\"activation_scheme\":\"dynamic\",") +
           "\"weight_block_size\":[128,128]}";
}

static const std::string& hf_layer_prefix(std::size_t layer) {
    static const std::vector<std::string> prefixes = {
        "model.language_model.layers.0.",
        "model.language_model.layers.1.",
    };
    return prefixes[layer];
}

static void hf_add_gdn_layer(HfFxpFixture& f,
                             std::vector<Planned>& shard, std::size_t layer) {
    const std::string p = hf_layer_prefix(layer);
    hf_add_bf16(f, shard, p + "input_layernorm.weight", {128}, static_cast<uint32_t>(layer * 7 + 1));
    hf_add_bf16(f, shard, p + "post_attention_layernorm.weight", {128}, static_cast<uint32_t>(layer * 7 + 2));
    const auto add_matrix = [&](const std::string& name, uint64_t rows, uint64_t k, uint32_t seed) {
        hf_add_fp8_matrix(f, shard, p + name, rows, k, seed);
    };
    add_matrix("mlp.gate_proj.weight", 128, 128, static_cast<uint32_t>(layer * 101 + 11));
    add_matrix("mlp.up_proj.weight", 128, 128, static_cast<uint32_t>(layer * 101 + 13));
    add_matrix("mlp.down_proj.weight", 128, 128, static_cast<uint32_t>(layer * 101 + 17));
    hf_add_bf16(f, shard, p + "linear_attn.in_proj_a.weight", {48, 128}, static_cast<uint32_t>(layer * 7 + 3));
    hf_add_bf16(f, shard, p + "linear_attn.in_proj_b.weight", {48, 128}, static_cast<uint32_t>(layer * 7 + 4));
    add_matrix("linear_attn.in_proj_qkv.weight", 24, 128, static_cast<uint32_t>(layer * 101 + 19));
    add_matrix("linear_attn.in_proj_z.weight", 8, 128, static_cast<uint32_t>(layer * 101 + 23));
    hf_add_bf16(f, shard, p + "linear_attn.conv1d.weight", {8, 1, 4}, static_cast<uint32_t>(layer * 7 + 5));
    add_matrix("linear_attn.out_proj.weight", 128, 128, static_cast<uint32_t>(layer * 101 + 29));
    hf_add_bf16(f, shard, p + "linear_attn.norm.weight", {128}, static_cast<uint32_t>(layer * 7 + 6));
    hf_add_bf16(f, shard, p + "linear_attn.dt_bias", {8}, static_cast<uint32_t>(layer * 7 + 7));
    hf_add_bf16(f, shard, p + "linear_attn.A_log", {8}, static_cast<uint32_t>(layer * 7 + 8));
}

static void hf_add_attn_layer(HfFxpFixture& f,
                              std::vector<Planned>& shard, std::size_t layer) {
    const std::string p = hf_layer_prefix(layer);
    hf_add_bf16(f, shard, p + "input_layernorm.weight", {128}, static_cast<uint32_t>(layer * 7 + 1));
    hf_add_bf16(f, shard, p + "post_attention_layernorm.weight", {128}, static_cast<uint32_t>(layer * 7 + 2));
    const auto add_matrix = [&](const std::string& name, uint64_t rows, uint64_t k, uint32_t seed) {
        hf_add_fp8_matrix(f, shard, p + name, rows, k, seed);
    };
    add_matrix("mlp.gate_proj.weight", 128, 128, static_cast<uint32_t>(layer * 101 + 31));
    add_matrix("mlp.up_proj.weight", 128, 128, static_cast<uint32_t>(layer * 101 + 37));
    add_matrix("mlp.down_proj.weight", 128, 128, static_cast<uint32_t>(layer * 101 + 41));
    add_matrix("self_attn.q_proj.weight", 128, 128, static_cast<uint32_t>(layer * 101 + 43));
    add_matrix("self_attn.k_proj.weight", 32, 128, static_cast<uint32_t>(layer * 101 + 47));
    add_matrix("self_attn.v_proj.weight", 32, 128, static_cast<uint32_t>(layer * 101 + 53));
    add_matrix("self_attn.o_proj.weight", 128, 128, static_cast<uint32_t>(layer * 101 + 59));
    hf_add_bf16(f, shard, p + "self_attn.q_norm.weight", {32}, static_cast<uint32_t>(layer * 7 + 9));
    hf_add_bf16(f, shard, p + "self_attn.k_norm.weight", {32}, static_cast<uint32_t>(layer * 7 + 10));
}

static void hf_add_mtp(HfFxpFixture& f, std::vector<Planned>& shard) {
    hf_add_bf16(f, shard, "mtp.pre_fc_norm_embedding.weight", {128}, 71);
    hf_add_bf16(f, shard, "mtp.pre_fc_norm_hidden.weight", {128}, 72);
    hf_add_bf16(f, shard, "mtp.norm.weight", {128}, 73);
    hf_add_bf16(f, shard, "mtp.fc.weight", {128, 256}, 74);
    hf_add_bf16(f, shard, "mtp.layers.0.input_layernorm.weight", {128}, 75);
    hf_add_bf16(f, shard, "mtp.layers.0.post_attention_layernorm.weight", {128}, 76);
    const auto add_matrix = [&](const std::string& name, uint64_t rows, uint64_t k, uint32_t seed) {
        hf_add_fp8_matrix(f, shard, name, rows, k, seed);
    };
    add_matrix("mtp.layers.0.mlp.gate_proj.weight", 128, 128, 77);
    add_matrix("mtp.layers.0.mlp.up_proj.weight", 128, 128, 78);
    add_matrix("mtp.layers.0.mlp.down_proj.weight", 128, 128, 79);
    add_matrix("mtp.layers.0.self_attn.q_proj.weight", 128, 128, 80);
    add_matrix("mtp.layers.0.self_attn.k_proj.weight", 32, 128, 81);
    add_matrix("mtp.layers.0.self_attn.v_proj.weight", 32, 128, 82);
    add_matrix("mtp.layers.0.self_attn.o_proj.weight", 128, 128, 83);
    hf_add_bf16(f, shard, "mtp.layers.0.self_attn.q_norm.weight", {32}, 84);
    hf_add_bf16(f, shard, "mtp.layers.0.self_attn.k_norm.weight", {32}, 85);
}

static bool build_hf_fp8_model(const fs::path& dir, HfFxpFixture& f,
                               bool invalid_mtp = false) {
    std::vector<Planned> a;
    std::vector<Planned> b;
    hf_add_bf16(f, a, "model.language_model.embed_tokens.weight", {40, 128}, 5);
    hf_add_bf16(f, a, "model.language_model.norm.weight", {128}, 6);
    hf_add_bf16(f, b, "lm_head.weight", {40, 128}, 7);
    hf_add_gdn_layer(f, a, 0);
    hf_add_attn_layer(f, b, 1);
    if (invalid_mtp) {
        Planned p;
        p.name = "mtp.fc.weight";
        p.dtype = io::SType::F32;
        p.shape = {128, 256};
        p.bytes.assign(128u * 256u * 4u, 0u);
        b.push_back(std::move(p));
    } else {
        hf_add_mtp(f, b);
    }

    const std::string shard_a = "model-00001-of-00002.safetensors";
    const std::string shard_b = "model-00002-of-00002.safetensors";
    if (!write_shard((dir / shard_a).string(), a, {})) return false;
    if (!write_shard((dir / shard_b).string(), b, {})) return false;
    write_index_multi(dir.string(), a, shard_a, b, shard_b);
    write_text((dir / "config.json").string(), hf_config_json(hf_fp8_quant_config()));
    return true;
}

static void check_fp8_hf_matrix(const weights::MatrixWeight& m, const HfFxpFixture& f,
                                const std::string& logical, uint64_t rows, uint64_t k) {
    const uint64_t kp = (k + 127u) / 128u * 128u;
    check(m.encoding == weights::MatrixEncoding::Fp8Finegrained, logical + " fp8 encoding");
    check(m.preshuffled, logical + " preshuffled");
    const auto n = expect_native_fp8(f.codes.at(logical), as_bytes(f.scales.at(logical)), rows, kp);
    check_matrix_bytes(m, n.codes_span(), as_bytes(n.scales_span()), logical + " native");
}

void test_qwen35_hf_fp8_model_load(gpu::GpuArena& arena, hipStream_t stream) {
    const fs::path dir = make_case_dir("hf_fp8_model");
    HfFxpFixture f;
    if (!build_hf_fp8_model(dir, f)) return;

    check(weights::is_quantized_model_dir(dir.string()), "hf fp8 dir is quantized");

    qwen35::Qwen35LoadOptions options;
    options.load_mtp_layers = true;
    options.verify_quantized_payload_crc = true;
    auto rr = qwen35::load_qwen35_weights_from_safetensors(dir.string(), arena, stream, options);
    if (!rr.ok()) { fail("hf fp8 model load: " + rr.status().message()); return; }
    qwen35::Qwen35ModelWeights w = rr.release();

    check_eq_u64(w.layers.size(), 2, "hf fp8 layers");
    check(w.layers[0].is_gdn, "hf fp8 layer0 gdn");
    check(!w.layers[1].is_gdn, "hf fp8 layer1 attn");
    check(w.mtp.present, "hf fp8 mtp present");
    check(!w.lm_head_tied, "hf fp8 lm_head untied");

    check(w.embed_tokens.encoding == weights::MatrixEncoding::Bf16, "hf fp8 embed bf16");
    {
        // An untied embedding is page-locked host memory, not VRAM: the device
        // tensor stays empty and the payload is compared from the host pointer.
        check(w.embed_tokens.host_resident, "hf fp8 embed lives in pinned host memory");
        check(w.embed_tokens.bf16.ndim() == 0, "hf fp8 embed keeps no device tensor");
        check(!w.pinned_host.empty(), "hf fp8 weights own the pinned host arena");
        const auto& want = f.bf16.at("model.language_model.embed_tokens.weight");
        const auto* got = static_cast<const std::uint8_t*>(w.embed_tokens.host_payload);
        check(got != nullptr && want.size() == static_cast<std::size_t>(w.embed_tokens.rows) *
                                                   w.embed_tokens.cols * 2u &&
                  std::memcmp(got, want.data(), want.size()) == 0,
              "hf fp8 embed bytes match the checkpoint");
    }
    {
        // The BF16 lm_head is converted at load time, so the arena keeps only the
        // row-major E4M3 codes and one FP16 scale per 32-element block.
        check(w.lm_head.encoding == weights::MatrixEncoding::Int8W32,
              "hf fp8 lm_head is fp8 w32");
        check(w.lm_head.k_padded == w.lm_head.cols, "hf fp8 lm_head k_padded");
        check(w.lm_head.codes.ndim() != 0 && w.lm_head.scales.ndim() != 0,
              "hf fp8 lm_head payload present");
        const std::size_t code_bytes = static_cast<std::size_t>(w.lm_head.rows) * w.lm_head.cols;
        const std::size_t scale_bytes =
            static_cast<std::size_t>(w.lm_head.rows) * (w.lm_head.cols / 32u) * 2u;
        const auto codes = d2h(w.lm_head.codes.data<void>(), code_bytes);
        const auto scales = d2h(w.lm_head.scales.data<void>(), scale_bytes);
        const auto& source = f.bf16.at("lm_head.weight");
        bool close = codes.size() == code_bytes && scales.size() == scale_bytes;
        if (close) {
            for (std::size_t i = 0; i < w.lm_head.cols && i < 256u; ++i) {
                const std::uint8_t code = static_cast<std::uint8_t>(codes[i]);
                std::uint16_t scale_bits = 0;
                std::memcpy(&scale_bits, scales.data() + (i / 32u) * 2u, 2);
                const float scale = static_cast<float>(*reinterpret_cast<const _Float16*>(&scale_bits));
                const float dequant =
                    static_cast<float>(static_cast<std::int8_t>(code)) * scale;
                const std::uint16_t bits = static_cast<std::uint16_t>(
                    static_cast<std::uint16_t>(source[2u * i]) |
                    (static_cast<std::uint16_t>(source[2u * i + 1u]) << 8u));
                const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16u;
                float original = 0.0f;
                std::memcpy(&original, &wide, sizeof(original));
                if (std::fabs(dequant - original) > 0.07f * std::fabs(original) + 1e-6f)
                    close = false;
            }
        }
        check(close, "hf fp8 lm_head codes dequantize to the checkpoint rows");
    }

    check_fp8_hf_matrix(w.layers[0].ffn.gate, f, hf_layer_prefix(0) + "mlp.gate_proj.weight", 128, 128);
    check_fp8_hf_matrix(w.layers[0].attn_in_proj_qkv, f, hf_layer_prefix(0) + "linear_attn.in_proj_qkv.weight", 24, 128);
    check_fp8_hf_matrix(w.layers[1].attn_q_proj, f, hf_layer_prefix(1) + "self_attn.q_proj.weight", 128, 128);
    check_fp8_hf_matrix(w.layers[1].attn_k_proj, f, hf_layer_prefix(1) + "self_attn.k_proj.weight", 32, 128);
    check_fp8_hf_matrix(w.layers[1].ffn.down, f, hf_layer_prefix(1) + "mlp.down_proj.weight", 128, 128);

    check(w.layers[0].attn_in_proj_a.encoding == weights::MatrixEncoding::Bf16, "hf fp8 in_proj_a bf16");
    check(w.layers[0].attn_conv1d_weight.ndim() == 3, "hf fp8 conv1d ndim");
    check(w.mtp.fc.encoding == weights::MatrixEncoding::Bf16, "hf fp8 mtp fc bf16");
    check(w.mtp.layer.ffn.gate.encoding == weights::MatrixEncoding::Fp8Finegrained,
          "hf fp8 mtp layer fp8");
}

static std::string hf_quark_mxfp4_quant_config() {
    return std::string("{\"quant_method\":\"quark\",\"global_quant_config\":{\"weight\":{") +
        "\"dtype\":\"fp4\",\"qscheme\":\"per_group\",\"group_size\":32,\"is_dynamic\":false," +
        "\"scale_format\":\"e8m0\"},\"input_tensors\":{\"dtype\":\"fp4\",\"qscheme\":\"per_group\"," +
        "\"group_size\":32,\"is_dynamic\":true,\"scale_format\":\"e8m0\"}}," +
        "\"export\":{\"weight_format\":\"real_quantized\"}}";
}

struct MxMatrix {
    uint64_t rows = 0;
    uint64_t k = 0;
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
};

static MxMatrix make_mxfp4_matrix(uint64_t rows, uint64_t k, uint32_t seed,
                                  uint8_t forced_scale_byte = 0u) {
    MxMatrix m;
    m.rows = rows;
    m.k = k;
    std::vector<float> w(static_cast<std::size_t>(rows) * k, 0.0f);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    for (float& value : w) value = dist(rng);
    m.codes.assign(static_cast<std::size_t>(rows) * (k / 2u), 0u);
    m.scales.assign(static_cast<std::size_t>(rows) * (k / 32u), 0u);
    quantization::mxfp4::quantize_mxfp4_matrix(
        w.data(), k, rows, k, k, m.codes.data(), m.scales.data());
    if (forced_scale_byte != 0u) m.scales[0] = forced_scale_byte;
    return m;
}

void test_hf_mxfp4_matrix_load(gpu::GpuArena& arena, hipStream_t stream) {
    const fs::path dir = make_case_dir("hf_mxfp4");
    const MxMatrix good = make_mxfp4_matrix(32u, 128u, 91u);
    const MxMatrix nan_scale = make_mxfp4_matrix(32u, 128u, 93u, 255u);
    const MxMatrix narrow_rows = make_mxfp4_matrix(24u, 128u, 95u);

    std::vector<Planned> shard;
    const auto add = [&](const std::string& base, const MxMatrix& m) {
        Planned c;
        c.name = base + ".weight";
        c.dtype = io::SType::U8;
        c.shape = {static_cast<std::size_t>(m.rows), static_cast<std::size_t>(m.k / 2u)};
        c.bytes = m.codes;
        shard.push_back(std::move(c));
        Planned s;
        s.name = base + ".weight_scale";
        s.dtype = io::SType::U8;
        s.shape = {static_cast<std::size_t>(m.rows), static_cast<std::size_t>(m.k / 32u)};
        s.bytes = m.scales;
        shard.push_back(std::move(s));
    };
    add("gate", good);
    add("badscale", nan_scale);
    add("narrow", narrow_rows);
    if (!write_shard((dir / "model.safetensors").string(), shard, {})) return;
    write_text((dir / "config.json").string(),
               std::string("{\"model_type\":\"qwen3_5\",\"quantization_config\":") +
                   hf_quark_mxfp4_quant_config() + "}");

    check(weights::is_quantized_model_dir(dir.string()), "hf quark mxfp4 dir is quantized");
    auto source = quantization::bundle::synthesize_hf_quantized_source(
        dir.string(), {"gate.weight", "badscale.weight", "narrow.weight"}, true);
    if (!source.ok()) {
        fail("mxfp4 hf source: " + source.status().message());
        return;
    }
    auto reader_result = quantization::bundle::QuantizedModelReader::open_hf_source(
        source.release(), true);
    if (!reader_result.ok()) {
        fail("mxfp4 reader: " + reader_result.status().message());
        return;
    }
    quantization::bundle::QuantizedModelReader reader = reader_result.release();

    auto loaded = weights::load_quantized_matrix(
        reader, "gate.weight", arena, stream, weights::WeightLoadOptions{});
    if (!loaded.ok()) {
        fail("load mxfp4 matrix: " + loaded.status().message());
        return;
    }
    weights::MatrixWeight m = loaded.release();
    check(m.encoding == weights::MatrixEncoding::Mxfp4, "mxfp4 matrix encoding");
    check_eq_u64(m.rows, 32, "mxfp4 matrix rows");
    check_eq_u64(m.cols, 128, "mxfp4 matrix cols");
    check_eq_u64(m.k_padded, 128, "mxfp4 matrix k_padded");
    check_eq_u64(m.weight_scale_group, 32, "mxfp4 matrix weight scale group");
    check_eq_u64(m.codes_row_stride_bytes, 1024, "mxfp4 codes row stride is the native tile stride");
    check_eq_u64(m.scale_row_stride_bytes, 4, "mxfp4 scale row stride is group count");
    check_eq_u64(m.storage_scale_stride_bytes, 4, "mxfp4 storage scale stride");
    check(m.preshuffled, "mxfp4 matrix is native layout");
    check(m.quant_spec == quantization::QuantSpecId::MXFP4_E8M0_G32_V1, "mxfp4 quant spec");
    check(m.compute_spec == quantization::ComputeSpecId::MXFP4_W4A8_F32_BF16, "mxfp4 compute spec");
    quantization::mxfp4::Mxfp4CanonicalView cv;
    cv.batch = 1;
    cv.n = good.rows;
    cv.padded_k = good.k;
    cv.codes = good.codes.data();
    cv.codes_bytes = good.codes.size();
    cv.scales = good.scales.data();
    cv.scales_bytes = good.scales.size();
    quantization::mxfp4::Mxfp4NativeHost native;
    check(quantization::mxfp4::preshuffle_mxfp4_native(cv, native),
          "mxfp4 native preshuffle of the loaded payload");
    check(d2h(m.codes.data<void>(), native.codes.size()) == native.codes,
          "mxfp4 codes reach the GPU in the native fragment order");
    check(d2h(m.scales.data<void>(), good.scales.size()) == good.scales,
          "mxfp4 scale bytes reach the GPU unchanged");
    check(m.row_ref.ndim() != 0 && m.row_ref.data<void>() != nullptr,
          "mxfp4 native payload carries the row reference plane");
    check(d2h(m.row_ref.data<void>(), native.row_ref.size()) == native.row_ref,
          "mxfp4 row reference bytes reach the GPU");
    check(m.row_ref_exact == native.row_ref_exact,
          "mxfp4 fold exactness flag travels with the payload");

    weights::WeightLoadOptions canonical;
    canonical.preshuffle = false;
    auto canonical_load = weights::load_quantized_matrix(
        reader, "gate.weight", arena, stream, canonical);
    if (!canonical_load.ok()) {
        fail("load mxfp4 canonical: " + canonical_load.status().message());
    } else {
        const weights::MatrixWeight& cm = canonical_load.value();
        check(!cm.preshuffled, "mxfp4 canonical load keeps preshuffled false");
        check(d2h(cm.codes.data<void>(), good.codes.size()) == good.codes,
              "mxfp4 canonical codes bytes");
        check(d2h(cm.scales.data<void>(), good.scales.size()) == good.scales,
              "mxfp4 canonical scale bytes");
        check(cm.row_ref.ndim() == 0, "mxfp4 canonical payload has no row reference plane");
    }

    auto bad = weights::load_quantized_matrix(
        reader, "badscale.weight", arena, stream, weights::WeightLoadOptions{});
    check(!bad.ok(), "mxfp4 E8M0 NaN scale byte rejected at load");
    if (!bad.ok())
        check(std::string(bad.status().message()).find("E8M0") != std::string::npos,
              "mxfp4 NaN scale rejection message names E8M0");

    auto narrow = weights::load_quantized_matrix(
        reader, "narrow.weight", arena, stream, weights::WeightLoadOptions{});
    if (!narrow.ok()) {
        fail("load mxfp4 narrow rows: " + narrow.status().message());
    } else {
        const weights::MatrixWeight& nm = narrow.value();
        check_eq_u64(nm.rows, 24, "mxfp4 narrow rows keep the logical row count");
        check(nm.preshuffled, "mxfp4 narrow rows load as native layout");
        check_eq_u64(nm.codes.dim(0), 2, "mxfp4 24 rows pad to two native output tiles");
    }
}

void test_qwen35_hf_fp8_model_load_without_mtp(
    gpu::GpuArena& arena, hipStream_t stream) {
    const fs::path dir = make_case_dir("hf_fp8_model_no_mtp");
    HfFxpFixture f;
    if (!build_hf_fp8_model(dir, f, true)) return;

    qwen35::Qwen35LoadOptions options;
    options.verify_quantized_payload_crc = true;
    auto rr = qwen35::load_qwen35_weights_from_safetensors(dir.string(), arena, stream, options);
    if (!rr.ok()) {
        fail("hf fp8 model load without mtp: " + rr.status().message());
        return;
    }
    qwen35::Qwen35ModelWeights w = rr.release();

    check_eq_u64(w.layers.size(), 2, "hf fp8 no mtp layers");
    check(!w.mtp.present, "hf fp8 no mtp present");
    check_eq_u64(w.mtp.fc.rows, 0, "hf fp8 no mtp fc rows");
    check_eq_u64(w.mtp.layer.ffn.gate.rows, 0, "hf fp8 no mtp layer rows");
}

}
