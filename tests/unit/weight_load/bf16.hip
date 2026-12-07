#include "fixture.h"

namespace weight_load_test {

void test_bf16_matrix_load(gpu::GpuArena& arena, hipStream_t stream) {
    const fs::path dir = make_case_dir("bf16_single");
    std::vector<Planned> t;
    Planned mat;
    mat.name = "x.weight";
    mat.dtype = io::SType::BF16;
    mat.shape = {32, 32};
    mat.bytes = bf16_bytes(32 * 32, 55);
    t.push_back(std::move(mat));
    write_index(dir.string(), "model.safetensors-00001-of-00001.safetensors", t);
    if (!write_shard((dir / "model.safetensors-00001-of-00001.safetensors").string(), t, {})) return;

    auto cr = weights::SafetensorsCollection::open(dir.string());
    if (!cr.ok()) { fail("collection open"); return; }
    weights::SafetensorsCollection coll = cr.release();

    check(!weights::is_quantized_model_dir(dir.string()), "bf16 dir not quantized");
    check(!coll.tensor_spec("missing.weight").ok(), "missing spec");

    weights::WeightLoadOptions raw_options;
    raw_options.preshuffle = false;
    auto raw = weights::load_bf16_matrix(coll, "x.weight", arena, stream, raw_options);
    if (!raw.ok()) { fail("raw load"); return; }
    weights::MatrixWeight m = raw.release();
    check_eq_u64(m.rows, 32, "raw rows");
    check_eq_u64(m.cols, 32, "raw cols");
    check_eq_u64(m.k_padded, 32, "raw k_padded");
    check(!m.preshuffled, "raw not preshuffled");
    check(m.quant_spec == quantization::QuantSpecId::BF16_V1, "raw quant_spec");
    check(m.compute_spec == quantization::ComputeSpecId::BF16_F32_BF16, "raw compute_spec");
    {
        const auto got = d2h(m.bf16.data<void>(), t[0].bytes.size());
        check(got == t[0].bytes, "raw bytes");
    }

    auto pre = weights::load_bf16_matrix(coll, "x.weight", arena, stream,
                                         weights::WeightLoadOptions{});
    if (!pre.ok()) { fail("preshuffle load"); return; }
    weights::MatrixWeight p = pre.release();
    check(!p.preshuffled, "bf16 never preshuffled");
    const auto got = d2h(p.bf16.data<void>(), t[0].bytes.size());
    check(got == t[0].bytes, "bf16 bytes");
}

static bool message_has(const Status& st, const std::string& needle) {
    return std::string(st.message()).find(needle) != std::string::npos;
}

// A checkpoint whose payload is not bf16 has to fail at load. The bf16 path reads the
// payload as 2-byte elements, so an F32 matrix would write twice the requested bytes past
// the tensor and only fail later, inside a kernel.
void test_bf16_payload_dtype_guard(gpu::GpuArena& arena, hipStream_t stream) {
    const fs::path dir = make_case_dir("bf16_payload_dtype");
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
    add("bf16.weight", io::SType::BF16, {16, 16}, 1);
    add("f32.weight", io::SType::F32, {16, 16}, 2);
    add("f16.weight", io::SType::F16, {16}, 3);
    add("f32_vec.weight", io::SType::F32, {16}, 4);
    if (!write_shard((dir / "model.safetensors").string(), t, {})) return;
    write_index(dir.string(), "model.safetensors", t);

    auto cr = weights::SafetensorsCollection::open(dir.string());
    if (!cr.ok()) {
        fail("payload dtype guard: collection open");
        return;
    }
    weights::SafetensorsCollection coll = cr.release();

    auto matrix = weights::load_bf16_matrix(coll, "f32.weight", arena, stream,
                                           weights::WeightLoadOptions{});
    check(matrix.ok(), "an F32 matrix is converted while loading");
    if (matrix.ok()) {
        const auto got = d2h(matrix.value().bf16.data<void>(), 16u * 16u * 2u);
        check(bf16_convert_matches(got, t[1].bytes),
              "the F32 matrix converts to bf16 with round to nearest even");
    }

    auto f16_norm = weights::load_bf16_or_f32_tensor(coll, "f16.weight", arena, stream);
    check(!f16_norm.ok() && message_has(f16_norm.status(), "f16.weight is F16"),
          "an F16 vector is rejected instead of read as bf16");

    auto f16_vector = weights::load_bf16_tensor(coll, "f16.weight", arena, stream);
    check(!f16_vector.ok() && message_has(f16_vector.status(), "f16.weight is F16"),
          "the vector path guards the same way");

    auto f32_vector = weights::load_bf16_or_f32_tensor(coll, "f32_vec.weight", arena, stream);
    check(f32_vector.ok(), "an F32 vector keeps being converted, which the path supports");

    auto bf16 = weights::load_bf16_matrix(coll, "bf16.weight", arena, stream,
                                         weights::WeightLoadOptions{});
    check(bf16.ok(), "a bf16 payload keeps loading");
}

// lm_head_name lets a case place the output head the way a HF checkpoint does: the
// transformer tensors carry the model.language_model. prefix, lm_head does not.
static bool build_bf16_model(const fs::path& dir,
                             const char* lm_head_name = "model.language_model.lm_head.weight") {
    std::vector<Planned> t;
    const auto add = [&](const std::string& name, io::SType dt, std::vector<std::size_t> shape, uint32_t seed) {
        Planned p;
        p.name = name;
        p.dtype = dt;
        p.shape = std::move(shape);
        const uint64_t n = numel(p.shape);
        p.bytes = (dt == io::SType::F32) ? f32_bytes(n, seed) : bf16_bytes(n, seed);
        t.push_back(std::move(p));
    };

    add("model.language_model.embed_tokens.weight", io::SType::BF16, {40, 32}, 1);
    add(lm_head_name, io::SType::BF16, {40, 32}, 2);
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

    add("mtp.pre_fc_norm_embedding.weight", io::SType::BF16, {32}, 29);
    add("mtp.pre_fc_norm_hidden.weight", io::SType::BF16, {32}, 30);
    add("mtp.norm.weight", io::SType::BF16, {32}, 31);
    add("mtp.fc.weight", io::SType::BF16, {32, 64}, 32);
    add("mtp.layers.0.input_layernorm.weight", io::SType::BF16, {32}, 33);
    add("mtp.layers.0.post_attention_layernorm.weight", io::SType::BF16, {32}, 34);
    add("mtp.layers.0.mlp.gate_proj.weight", io::SType::BF16, {32, 32}, 35);
    add("mtp.layers.0.mlp.up_proj.weight", io::SType::BF16, {32, 32}, 36);
    add("mtp.layers.0.mlp.down_proj.weight", io::SType::BF16, {32, 32}, 37);
    add("mtp.layers.0.self_attn.q_proj.weight", io::SType::BF16, {32, 32}, 38);
    add("mtp.layers.0.self_attn.k_proj.weight", io::SType::BF16, {8, 32}, 39);
    add("mtp.layers.0.self_attn.v_proj.weight", io::SType::BF16, {8, 32}, 40);
    add("mtp.layers.0.self_attn.o_proj.weight", io::SType::BF16, {32, 32}, 41);
    add("mtp.layers.0.self_attn.q_norm.weight", io::SType::BF16, {32}, 42);
    add("mtp.layers.0.self_attn.k_norm.weight", io::SType::BF16, {32}, 43);

    if (!write_shard((dir / "model.safetensors-00001-of-00001.safetensors").string(), t, {})) {
        return false;
    }
    write_index(dir.string(), "model.safetensors-00001-of-00001.safetensors", t);
    write_text((dir / "config.json").string(), config_json(2, "\"linear_attention\",\"full_attention\""));
    return true;
}

void test_bf16_model_load(gpu::GpuArena& arena, hipStream_t stream) {
    const fs::path dir = make_case_dir("bf16_model");
    if (!build_bf16_model(dir)) return;

    qwen35::Qwen35LoadOptions options;
    options.load_mtp_layers = true;
    auto wr = qwen35::load_qwen35_weights_from_safetensors(dir.string(), arena, stream, options);
    if (!wr.ok()) { fail("bf16 model load: " + wr.status().message()); return; }
    qwen35::Qwen35ModelWeights w = wr.release();

    check_eq_u64(w.layers.size(), 2, "model layers");
    check(w.layers[0].is_gdn, "layer0 gdn");
    check(!w.layers[1].is_gdn, "layer1 attn");
    check(w.mtp.present, "mtp present");
    check(!w.lm_head_tied, "lm_head untied");

    check_eq_u64(w.embed_tokens.rows, 40, "embed rows");
    check_eq_u64(w.embed_tokens.cols, 32, "embed cols");
    check_eq_u64(w.embed_tokens.k_padded, 32, "embed k_padded");
    check(!w.embed_tokens.preshuffled, "embed not preshuffled");

    check_eq_u64(w.layers[1].attn_q_proj.rows, 32, "q rows");
    check_eq_u64(w.layers[1].attn_k_proj.cols, 24, "k cols");
    check_eq_u64(w.layers[1].attn_k_proj.k_padded, 24, "k k_padded fallback");
    check(!w.layers[1].attn_k_proj.preshuffled, "k not preshuffled");

    {
        const auto got = d2h(w.layers[0].attn_A_log.data<void>(), 8 * 2);
        check(bf16_convert_matches(got, f32_bytes(8, 17)), "A_log f32->bf16 conversion");
    }
    {
        const auto got = d2h(w.layers[0].input_layernorm_weight.data<void>(), 32 * 4);
        check(got == f32_bytes(32, 4), "input_layernorm f32 preserved");
    }
    {
        const auto got = d2h(w.layers[0].attn_norm_weight.data<void>(), 32 * 2);
        check(bf16_convert_matches(got, f32_bytes(32, 15)), "gdn norm f32->bf16 conversion");
    }
    {
        const auto got = d2h(w.layers[0].attn_conv1d_weight.data<void>(), 32 * 2);
        check(bf16_convert_matches(got, f32_bytes(32, 13)), "conv1d f32->bf16 conversion");
        check_eq_u64(w.layers[0].attn_conv1d_weight.ndim(), 3, "conv1d ndim");
    }
    {
        const auto got = d2h(w.final_norm_weight.data<void>(), 64);
        check(got == bf16_bytes(32, 3), "final_norm bytes");
    }
    check(w.mtp.fc.encoding == weights::MatrixEncoding::Bf16, "mtp fc encoding");
    check_eq_u64(w.mtp.fc.rows, 32, "mtp fc rows == H");
    check_eq_u64(w.mtp.fc.cols, 64, "mtp fc cols == 2H");
    check(!w.mtp.layer.is_gdn, "mtp layer attn");

    qwen35::Qwen35LoadOptions no_pre;
    no_pre.load_mtp_layers = true;
    no_pre.weights.preshuffle = false;
    auto wr2 = qwen35::load_qwen35_weights_from_safetensors(dir.string(), arena, stream, no_pre);
    if (!wr2.ok()) { fail("bf16 model load skip_preshuffle"); return; }
    qwen35::Qwen35ModelWeights w2 = wr2.release();
    check(!w2.layers[1].attn_q_proj.preshuffled, "skip_preshuffle q raw");
}

void test_bf16_model_load_bare_lm_head(gpu::GpuArena& arena, hipStream_t stream) {
    const fs::path dir = make_case_dir("bf16_model_bare_head");
    if (!build_bf16_model(dir, "lm_head.weight")) return;

    auto wr = qwen35::load_qwen35_weights_from_safetensors(dir.string(), arena, stream,
                                                           qwen35::Qwen35LoadOptions{});
    if (!wr.ok()) { fail("bf16 model load with bare lm_head.weight: " + wr.status().message()); return; }
    qwen35::Qwen35ModelWeights w = wr.release();

    check_eq_u64(w.lm_head.rows, 40, "bare lm_head rows");
    check_eq_u64(w.lm_head.cols, 32, "bare lm_head cols");
    check(!w.lm_head_tied, "bare lm_head is untied");
    check(shelf::weights::matrix_payload(w.lm_head) !=
              shelf::weights::matrix_payload(w.embed_tokens),
          "bare lm_head is its own storage");

    auto config_res = qwen35::read_qwen35_text_config(dir.string());
    check(config_res.ok(), "bare lm_head config read");
    if (config_res.ok()) {
        auto st = qwen35::validate_qwen35_weights(w, config_res.value());
        check(st.ok(), std::string("bare lm_head model invariants: ") + (st.ok() ? "" : st.message()));
    }
}

}
