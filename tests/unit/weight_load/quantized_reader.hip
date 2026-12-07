#include "fixture.h"

namespace weight_load_test {

void test_standalone_quantized_reader(gpu::GpuArena& arena, hipStream_t stream) {
    using namespace quantization;
    using manifest::QuantizedEncoding;
    using bundle::QuantizedModelReader;

    const fs::path dir = make_case_dir("quantized_standalone");

    QMatrixPlan m_fp8 = make_matrix(QuantizedEncoding::Fp8, 130, 200, "fp8");
    QMatrixPlan m_bf = make_matrix(QuantizedEncoding::Bf16, 8, 24, "bf");
    QTensor small = make_small(32, "vec", {32});

    std::vector<Planned> shard;
    manifest::QuantizedManifest manifest;
    manifest.architecture = "qwen35_dense";
    manifest.preset = "fp8";
    manifest.source_dtype = "BF16";
    const auto add_matrix = [&](const std::string& logical, QMatrixPlan& plan) {
        for (auto& p : plan.physical) {
            Planned pl;
            pl.name = p.physical;
            pl.dtype = p.dtype;
            pl.shape = p.shape;
            pl.bytes = p.bytes;
            shard.push_back(std::move(pl));
        }
        manifest.tensors[logical] = plan.meta;
    };
    add_matrix("fp8", m_fp8);
    add_matrix("bf", m_bf);
    {
        Planned pl;
        pl.name = small.physical;
        pl.dtype = small.dtype;
        pl.shape = small.shape;
        pl.bytes = small.bytes;
        shard.push_back(std::move(pl));
        manifest.tensors["vec"] = small_meta(small, "norm");
    }
    manifest.aliases["vec_alias"] = "vec";
    manifest.aliases["dangling"] = "nope";

    auto ms = manifest::serialize_quantized_manifest(manifest);
    if (!ms.ok()) { fail("serialize manifest"); return; }
    if (!write_shard((dir / "model.safetensors").string(), shard,
                     {{"shelf.format", manifest::kQuantizedSafetensorsFormat},
                      {"shelf.format_version", std::to_string(manifest::kQuantizedSafetensorsFormatVersion)},
                      {"shelf.quantization_metadata", manifest::kQuantizedMetadataFile}})) {
        return;
    }
    write_text((dir / manifest::kQuantizedMetadataFile).string(), ms.value());

    check(weights::is_quantized_model_dir(dir.string()), "is_quantized_model_dir(standalone)");

    auto rr = QuantizedModelReader::open(dir.string(), true);
    if (!rr.ok()) { fail("reader open: " + rr.status().message()); return; }
    QuantizedModelReader reader = rr.release();

    check(!weights::validate_quantized_model(reader).ok(), "dangling alias must fail validation");
    manifest.aliases.erase("dangling");
    auto ms2 = manifest::serialize_quantized_manifest(manifest);
    if (!ms2.ok()) { fail("serialize manifest 2"); return; }
    write_text((dir / manifest::kQuantizedMetadataFile).string(), ms2.value());
    auto rr2 = QuantizedModelReader::open(dir.string(), true);
    if (!rr2.ok()) { fail("reader reopen: " + rr2.status().message()); return; }
    QuantizedModelReader good = rr2.release();
    check(weights::validate_quantized_model(good).ok(), "validate_quantized_model");

    {
        auto w = weights::load_quantized_matrix(good, "fp8", arena, stream, weights::WeightLoadOptions{});
        if (!w.ok()) { fail("load fp8: " + w.status().message()); }
        else {
            weights::MatrixWeight m = w.release();
            check_eq_u64(static_cast<uint32_t>(m.encoding),
                         static_cast<uint32_t>(weights::MatrixEncoding::Fp8Finegrained), "fp8 encoding");
            check_eq_u64(m.rows, 130, "fp8 rows");
            check_eq_u64(m.cols, 200, "fp8 cols");
            check_eq_u64(m.k_padded, 256, "fp8 k_padded");
            check_eq_u64(m.weight_scale_group, 128, "fp8 wsg");
            check(m.preshuffled, "fp8 preshuffled");
            check(m.quant_spec == QuantSpecId::FP8_FINEGRAINED_F32_V1, "fp8 quant_spec");
            check(m.compute_spec == ComputeSpecId::FP8_FINEGRAINED_W8A8_F32_BF16, "fp8 compute_spec");
            const auto n = expect_native_fp8(m_fp8.codes, m_fp8.metadata1, 130, 256);
            check_matrix_bytes(m, n.codes_span(), as_bytes(n.scales_span()), "fp8");
        }
    }
    {
        weights::WeightLoadOptions no_pre;
        no_pre.preshuffle = false;
        auto w = weights::load_quantized_matrix(good, "fp8", arena, stream, no_pre);
        if (!w.ok()) { fail("load fp8 canonical: " + w.status().message()); }
        else {
            weights::MatrixWeight m = w.release();
            check(!m.preshuffled, "fp8 canonical not preshuffled");
            check_eq_u64(m.codes_row_stride_bytes, 256, "fp8 canonical codes stride");
            check_eq_u64(m.storage_scale_stride_bytes, 8, "fp8 canonical scale stride");
            check_matrix_bytes(m, m_fp8.codes, m_fp8.metadata1, "fp8 canonical");
        }
    }
    {
        auto w = weights::load_quantized_matrix(good, "bf", arena, stream, weights::WeightLoadOptions{});
        if (!w.ok()) { fail("load bf: " + w.status().message()); }
        else {
            weights::MatrixWeight m = w.release();
            check_eq_u64(static_cast<uint32_t>(m.encoding), static_cast<uint32_t>(weights::MatrixEncoding::Bf16), "bf encoding");
            check_eq_u64(m.rows, 8, "bf rows");
            check_eq_u64(m.cols, 24, "bf cols");
            check_eq_u64(m.k_padded, 24, "bf k_padded");
            check(!m.preshuffled, "bf not preshuffled");
            check(m.quant_spec == QuantSpecId::BF16_V1, "bf quant_spec");
            const auto got = d2h(m.bf16.data<void>(), m_bf.codes.size());
            check(got == m_bf.codes, "bf bytes");
        }
    }
    {
        auto tv = weights::load_quantized_small(good, "vec", arena, stream);
        if (!tv.ok()) { fail("load small vec: " + tv.status().message()); }
        else {
            const gpu::Tensor v = tv.release();
            check_eq_u64(v.ndim(), 1, "vec ndim");
            const auto got = d2h(v.data<void>(), small.bytes.size());
            check(got == small.bytes, "vec bytes");
        }
        auto ta = weights::load_quantized_small(good, "vec_alias", arena, stream);
        check(ta.ok(), "vec alias resolve");
        auto miss = weights::load_quantized_small(good, "nope", arena, stream);
        check(!miss.ok(), "missing tensor must fail");
    }
}

void test_qwen35_quantized_model_load(gpu::GpuArena& arena, hipStream_t stream) {
    using namespace quantization;
    using manifest::QuantizedEncoding;
    const fs::path dir = make_case_dir("quantized_model");

    std::vector<Planned> shard;
    manifest::QuantizedManifest manifest;
    manifest.architecture = "qwen35_dense";
    manifest.preset = "fp8";
    manifest.source_dtype = "BF16";

    const auto add_matrix = [&](const std::string& logical, QMatrixPlan plan) {
        for (auto& p : plan.physical) {
            Planned pl;
            pl.name = p.physical;
            pl.dtype = p.dtype;
            pl.shape = p.shape;
            pl.bytes = p.bytes;
            shard.push_back(std::move(pl));
        }
        manifest.tensors[logical] = plan.meta;
    };
    const auto add_small = [&](const std::string& logical, std::vector<std::size_t> shape) {
        const uint64_t n = numel(shape);
        QTensor t = make_small(n, logical, shape);
        Planned pl;
        pl.name = t.physical;
        pl.dtype = t.dtype;
        pl.shape = t.shape;
        pl.bytes = t.bytes;
        shard.push_back(std::move(pl));
        manifest.tensors[logical] = small_meta(t, "norm");
    };

    const auto L = [](const char* s) { return std::string("model.language_model.") + s; };

    add_small(L("layers.0.input_layernorm.weight"), {32});
    add_small(L("layers.0.post_attention_layernorm.weight"), {32});
    add_matrix(L("layers.0.mlp.gate_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 32, 32, "L0_g"));
    add_matrix(L("layers.0.mlp.up_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 32, 32, "L0_u"));
    add_matrix(L("layers.0.mlp.down_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 32, 32, "L0_d"));
    add_matrix(L("layers.0.linear_attn.in_proj_a.weight"), make_matrix(QuantizedEncoding::Bf16, 8, 32, "L0_ia"));
    add_matrix(L("layers.0.linear_attn.in_proj_b.weight"), make_matrix(QuantizedEncoding::Bf16, 8, 32, "L0_ib"));
    add_matrix(L("layers.0.linear_attn.in_proj_qkv.weight"), make_matrix(QuantizedEncoding::Fp8, 24, 32, "L0_iqkv"));
    add_matrix(L("layers.0.linear_attn.in_proj_z.weight"), make_matrix(QuantizedEncoding::Bf16, 8, 32, "L0_iz"));
    add_small(L("layers.0.linear_attn.conv1d.weight"), {8, 1, 4});
    add_matrix(L("layers.0.linear_attn.out_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 32, 32, "L0_op"));
    add_small(L("layers.0.linear_attn.norm.weight"), {32});
    add_small(L("layers.0.linear_attn.dt_bias"), {8});
    add_small(L("layers.0.linear_attn.A_log"), {8});

    add_small(L("layers.1.input_layernorm.weight"), {32});
    add_small(L("layers.1.post_attention_layernorm.weight"), {32});
    add_matrix(L("layers.1.mlp.gate_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 32, 32, "L1_g"));
    add_matrix(L("layers.1.mlp.up_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 32, 32, "L1_u"));
    add_matrix(L("layers.1.mlp.down_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 32, 32, "L1_d"));
    add_matrix(L("layers.1.self_attn.q_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 32, 32, "L1_q"));
    add_matrix(L("layers.1.self_attn.k_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 8, 32, "L1_k"));
    add_matrix(L("layers.1.self_attn.v_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 8, 32, "L1_v"));
    add_matrix(L("layers.1.self_attn.o_proj.weight"), make_matrix(QuantizedEncoding::Fp8, 32, 32, "L1_o"));
    add_small(L("layers.1.self_attn.q_norm.weight"), {32});
    add_small(L("layers.1.self_attn.k_norm.weight"), {32});

    add_matrix(L("embed_tokens.weight"), make_matrix(QuantizedEncoding::Bf16, 40, 32, "embed"));
    add_matrix(L("lm_head.weight"), make_matrix(QuantizedEncoding::Bf16, 40, 32, "lmhead"));
    add_small(L("norm.weight"), {32});

    add_small("mtp.pre_fc_norm_embedding.weight", {32});
    add_small("mtp.pre_fc_norm_hidden.weight", {32});
    add_small("mtp.norm.weight", {32});
    add_matrix("mtp.fc.weight", make_matrix(QuantizedEncoding::Bf16, 32, 64, "mtp_fc"));
    add_small("mtp.layers.0.input_layernorm.weight", {32});
    add_small("mtp.layers.0.post_attention_layernorm.weight", {32});
    add_matrix("mtp.layers.0.mlp.gate_proj.weight", make_matrix(QuantizedEncoding::Fp8, 32, 32, "mtp_e_g"));
    add_matrix("mtp.layers.0.mlp.up_proj.weight", make_matrix(QuantizedEncoding::Fp8, 32, 32, "mtp_e_u"));
    add_matrix("mtp.layers.0.mlp.down_proj.weight", make_matrix(QuantizedEncoding::Fp8, 32, 32, "mtp_e_d"));
    add_matrix("mtp.layers.0.self_attn.q_proj.weight", make_matrix(QuantizedEncoding::Fp8, 32, 32, "mtp_e_q"));
    add_matrix("mtp.layers.0.self_attn.k_proj.weight", make_matrix(QuantizedEncoding::Fp8, 8, 32, "mtp_e_k"));
    add_matrix("mtp.layers.0.self_attn.v_proj.weight", make_matrix(QuantizedEncoding::Fp8, 8, 32, "mtp_e_v"));
    add_matrix("mtp.layers.0.self_attn.o_proj.weight", make_matrix(QuantizedEncoding::Fp8, 32, 32, "mtp_e_o"));
    add_small("mtp.layers.0.self_attn.q_norm.weight", {32});
    add_small("mtp.layers.0.self_attn.k_norm.weight", {32});

    auto ms = manifest::serialize_quantized_manifest(manifest);
    if (!ms.ok()) { fail("serialize model manifest"); return; }
    if (!write_shard((dir / "model.safetensors").string(), shard,
                     {{"shelf.format", manifest::kQuantizedSafetensorsFormat},
                      {"shelf.format_version", std::to_string(manifest::kQuantizedSafetensorsFormatVersion)},
                      {"shelf.quantization_metadata", manifest::kQuantizedMetadataFile}})) {
        return;
    }
    write_text((dir / manifest::kQuantizedMetadataFile).string(), ms.value());
    write_text((dir / "config.json").string(), config_json(2, "\"linear_attention\",\"full_attention\""));

    check(weights::is_quantized_model_dir(dir.string()), "is_quantized_model_dir(model)");

    qwen35::Qwen35LoadOptions options;
    options.load_mtp_layers = true;
    options.verify_quantized_payload_crc = true;
    auto rr = qwen35::load_qwen35_weights_from_safetensors(dir.string(), arena, stream, options);
    if (!rr.ok()) { fail("qwen35 quantized load: " + rr.status().message()); return; }
    qwen35::Qwen35ModelWeights w = rr.release();

    check_eq_u64(w.layers.size(), 2, "quant model layers");
    check(w.layers[0].is_gdn, "quant layer0 gdn");
    check(!w.layers[1].is_gdn, "quant layer1 attn");
    check(w.mtp.present, "quant mtp");
    check(!w.lm_head_tied, "quant lm_head untied");

    check_eq_u64(w.embed_tokens.rows, 40, "quant embed rows");
    check_eq_u64(w.embed_tokens.cols, 32, "quant embed cols");
    check(w.embed_tokens.encoding == weights::MatrixEncoding::Bf16, "quant embed encoding");

    check_eq_u64(static_cast<uint32_t>(w.layers[0].ffn.gate.encoding),
                 static_cast<uint32_t>(weights::MatrixEncoding::Fp8Finegrained), "quant gate encoding");
    check(w.layers[0].ffn.gate.preshuffled, "quant gate preshuffled");
    check(w.layers[0].ffn.down.compute_spec ==
              quantization::ComputeSpecId::FP8_FINEGRAINED_W8A8_F32_BF16,
          "quant down compute_spec");
    check(w.layers[0].attn_in_proj_a.encoding == weights::MatrixEncoding::Bf16, "in_proj_a bf16 matrix");
    check_eq_u64(static_cast<uint32_t>(w.layers[1].attn_q_proj.encoding),
                 static_cast<uint32_t>(weights::MatrixEncoding::Fp8Finegrained), "quant q encoding");
    check(w.mtp.fc.encoding == weights::MatrixEncoding::Bf16, "mtp fc encoding bf16 (MTP not quantized)");
    check_eq_u64(w.mtp.fc.rows, 32, "mtp fc rows == H");
    check_eq_u64(w.mtp.fc.cols, 64, "mtp fc cols == 2H");

    {
        weights::TensorPartitionPlan guard_plan;
        guard_plan.tp_size = 2;
        guard_plan.tp_rank = 0;
        qwen35::Qwen35LoadOptions guard_options;
        guard_options.weights.partition_plan = &guard_plan;
        auto blocked = qwen35::load_qwen35_weights_from_safetensors(
            dir.string(), arena, stream, guard_options);
        check(!blocked.ok() && blocked.status().code() == Status::Code::unsupported,
              "qwen35 load path rejects a tensor partition plan");
    }

    {
        auto rdr = bundle::QuantizedModelReader::open(dir.string(), false);
        if (!rdr.ok()) { fail("reopen reader"); return; }
        auto view = rdr.value().resolve("model.language_model.layers.1.self_attn.q_proj.weight");
        if (!view.ok()) { fail("resolve q"); return; }
        const auto& qv = view.value();
        const std::vector<uint8_t> codes_src(static_cast<const uint8_t*>(qv.codes.data),
                                            static_cast<const uint8_t*>(qv.codes.data) + qv.codes.size);
        const std::vector<uint8_t> metadata1_src(static_cast<const uint8_t*>(qv.metadata1.data),
                                          static_cast<const uint8_t*>(qv.metadata1.data) + qv.metadata1.size);
        const auto n = expect_native_fp8(codes_src, metadata1_src, 32, 128);
        check_matrix_bytes(w.layers[1].attn_q_proj, n.codes_span(), as_bytes(n.scales_span()),
                           "quant layer1 q bytes");

        auto norm_view = rdr.value().resolve(L("norm.weight"));
        if (!norm_view.ok()) { fail("resolve final norm"); return; }
        const auto& nv = norm_view.value();
        const std::vector<uint8_t> norm_src(static_cast<const uint8_t*>(nv.data.data),
                                            static_cast<const uint8_t*>(nv.data.data) + nv.data.size);
        const auto got = d2h(w.final_norm_weight.data<void>(), norm_src.size());
        check(got == norm_src, "final norm bytes");
    }
}

}
