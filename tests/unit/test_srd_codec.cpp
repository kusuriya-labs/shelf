#include <shelf/io/safetensors_writer.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/quantization/srd/srd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

int failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++failed;
    }
}

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << text;
}

void test_decode_and_repack() {
    using namespace shelf::quantization::srd;
    std::mt19937 rng(42u);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);

    std::vector<int32_t> tp(kSrdCodebookSize);
    for (uint32_t i = 0u; i < kSrdCodebookSize; ++i) {
        tp[i] = static_cast<int32_t>((i * 0x01020304u) ^ 0x40404040u);
    }

    for (uint32_t dmode = 0u; dmode <= 1u; ++dmode) {
        uint32_t w[4] = {u32_dist(rng), u32_dist(rng), u32_dist(rng), u32_dist(rng)};
        int8_t out[32] = {};
        srd_decode_block_cpu(w, tp.data(), dmode, out);

        const uint32_t s_a = w[0] & 0x3FFFFFu;
        const uint32_t s_b = w[0] >> 10u;
        const uint32_t idx[8] = {
            w[1] & 0xFFFu,
            (w[1] >> 12u) & 0xFFFu,
            ((w[1] >> 24u) | ((w[2] & 0xFu) << 8u)) & 0xFFFu,
            (w[2] >> 4u) & 0xFFFu,
            w[3] & 0xFFFu,
            (w[3] >> 12u) & 0xFFFu,
            ((w[3] >> 24u) | (((w[2] >> 16u) & 0xFu) << 8u)) & 0xFFFu,
            ((w[2] >> 16u) >> 4u) & 0xFFFu,
        };
        const uint32_t seeds[4] = {s_a, s_a, s_b, s_b};
        const uint32_t m_lo[4] = {kSrdM0[0], kSrdM0[1], kSrdM0[0], kSrdM0[1]};
        const uint32_t m_hi[4] = {kSrdM0[2], kSrdM0[3], kSrdM0[2], kSrdM0[3]};
        const uint32_t order[8] = {0u, 1u, 4u, 5u, 2u, 3u, 6u, 7u};

        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t sub = g >> 2u;
            const uint32_t j = g & 3u;
            const uint32_t mult = sub ? m_hi[j] : m_lo[j];
            uint32_t d = (seeds[j] & 0xFFFFFFu) * (mult & 0xFFFFFFu);
            if (dmode == 1u) d >>= 2u;
            d &= 0x3F3F3F3Fu;
            const uint32_t q4 = (static_cast<uint32_t>(tp[idx[g]]) + d) ^ 0x80808080u;
            const uint32_t base = order[g] * 4u;
            for (uint32_t b = 0u; b < 4u; ++b) {
                const int8_t want = static_cast<int8_t>((q4 >> (b * 8u)) & 0xFFu);
                check(out[base + b] == want, "srd_decode_block_cpu bit-exact");
            }
        }
    }

    constexpr uint64_t kN = 32u;
    constexpr uint64_t kBlocks = 4u;
    std::vector<uint32_t> src_pay(kN * kBlocks * 4u);
    for (uint64_t i = 0u; i < src_pay.size(); ++i) src_pay[i] = static_cast<uint32_t>(i + 1u);
    std::vector<uint32_t> dst_pay(src_pay.size(), 0u);
    srd_repack_payload_to_tiles(src_pay.data(), dst_pay.data(), kN, kBlocks);
    for (uint64_t nt = 0u; nt < kN / 16u; ++nt) {
        for (uint64_t kb = 0u; kb < kBlocks; ++kb) {
            for (uint64_t nl = 0u; nl < 16u; ++nl) {
                const uint64_t src_off = ((nt * 16u + nl) * kBlocks + kb) * 4u;
                const uint64_t dst_off = ((nt * kBlocks + kb) * 16u + nl) * 4u;
                check(std::memcmp(src_pay.data() + src_off, dst_pay.data() + dst_off, 16u) == 0,
                      "payload repack tile offset");
            }
        }
    }

    constexpr uint64_t kDenseN = 32u;
    constexpr uint64_t kK = 64u;
    std::vector<int8_t> src_dense(kDenseN * kK);
    for (uint64_t i = 0u; i < src_dense.size(); ++i) src_dense[i] = static_cast<int8_t>(i % 127u);
    std::vector<uint8_t> dst_dense(src_dense.size(), 0u);
    srd_repack_dense_to_tiles(src_dense.data(), dst_dense.data(), kDenseN, kK);
    for (uint64_t nt = 0u; nt < kDenseN / 16u; ++nt) {
        for (uint64_t kb = 0u; kb < kK / 32u; ++kb) {
            for (uint64_t lane = 0u; lane < 32u; ++lane) {
                const uint64_t nl = lane & 15u;
                const uint64_t sub = lane >> 4u;
                const uint64_t row = nt * 16u + nl;
                const uint64_t k_lo = kb * 32u + sub * 8u;
                const uint64_t k_hi = k_lo + 16u;
                const uint64_t dst_off = ((nt * (kK / 32u) + kb) * 32u + lane) * 16u;
                check(std::memcmp(src_dense.data() + row * kK + k_lo, dst_dense.data() + dst_off, 8u) == 0,
                      "dense repack lo 8 bytes");
                check(std::memcmp(src_dense.data() + row * kK + k_hi, dst_dense.data() + dst_off + 8u, 8u) == 0,
                      "dense repack hi 8 bytes");
            }
        }
    }

    const int64_t good_perm[4] = {2, 0, 3, 1};
    int32_t inv_out[4] = {};
    check(srd_invert_row_perm(good_perm, inv_out, 4u), "invert_row_perm valid");
    check(inv_out[0] == 1 && inv_out[1] == 3 && inv_out[2] == 0 && inv_out[3] == 2,
          "invert_row_perm exact values");

    const int64_t dup_perm[4] = {1, 1, 2, 3};
    check(!srd_invert_row_perm(dup_perm, inv_out, 4u), "invert_row_perm rejects duplicate");
    const int64_t oob_perm[4] = {0, 1, 2, 4};
    check(!srd_invert_row_perm(oob_perm, inv_out, 4u), "invert_row_perm rejects oob");
}

void test_srd_manifest_open() {
    using namespace shelf::io;
    using namespace shelf::quantization::bundle;
    using namespace shelf::quantization::manifest;

    const fs::path dir = fs::temp_directory_path() /
                         ("shelf_srd_test_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    write_text(dir / "config.json",
               "{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":false,"
               "\"text_config\":{\"model_type\":\"qwen3_5_text\",\"num_hidden_layers\":1}}");
    write_text(dir / "srd_config.json",
               "{\"format_version\":\"srd_v1\",\"codebook_size\":4096,\"mtp_file\":\"mtp.safetensors\",\"quantized_layers\":{"
               "\"model.language_model.layers.0.mlp.down_proj\":{"
               "\"in_features\":256,\"out_features\":64,\"dense_rows\":16,"
               "\"had_k\":128,\"had_n\":16,\"dmode\":0,\"scale_mode\":\"per_channel\","
               "\"scale_dtype\":\"fp16\",\"rot_scale_dtype\":\"fp16\",\"has_su\":true,\"has_sv\":true,"
               "\"has_inv_row_perm\":true,\"has_act_mu\":true,\"has_mean_bias\":true,"
               "\"has_s_in\":false,\"heterogeneous_bands\":false},"
               "\"model.language_model.layers.0.mlp.gate_proj\":{"
               "\"in_features\":256,\"out_features\":64,\"dense_rows\":64,"
               "\"had_k\":128,\"had_n\":16,\"dmode\":0,\"scale_mode\":\"per_channel\","
               "\"scale_dtype\":\"fp16\",\"rot_scale_dtype\":\"fp16\",\"has_su\":true,\"has_sv\":true,"
               "\"has_inv_row_perm\":false,\"has_act_mu\":true,\"has_mean_bias\":true,"
               "\"has_s_in\":false,\"heterogeneous_bands\":false}}}");

    auto w_res = SafetensorsWriter::create((dir / "srd_model.safetensors").string());
    check(w_res.ok(), "create srd_model.safetensors");
    if (w_res.ok()) {
        SafetensorsWriter w = w_res.release();
        std::vector<uint8_t> tp(4096u * 4u, 0u);
        std::vector<uint8_t> pay(48u * 8u * 4u * 4u, 0u);
        std::vector<uint8_t> sc(48u * 2u, 0u);
        std::vector<uint8_t> dq(16u * 256u, 0u);
        std::vector<uint8_t> ds(16u * 2u, 0u);
        std::vector<uint8_t> dq_all(64u * 256u, 0u);
        std::vector<uint8_t> ds_all(64u * 2u, 0u);
        std::vector<uint8_t> su(256u * 2u, 0u);
        std::vector<uint8_t> sv(64u * 2u, 0u);
        std::vector<uint8_t> mu(256u * 4u, 0u);
        std::vector<uint8_t> mb(64u * 4u, 0u);
        std::vector<int64_t> perm(64u);
        for (size_t i = 0u; i < 64u; ++i) perm[i] = static_cast<int64_t>(63u - i);
        std::vector<uint8_t> norm(256u * 2u, 0u);

        const std::string p = "model.language_model.layers.0.mlp.down_proj";
        const std::string p_dense = "model.language_model.layers.0.mlp.gate_proj";
        check(w.plan_tensor("srd.tp_biased", SType::I32, {4096u}).ok(), "plan tp");
        check(w.plan_tensor(p + ".weight_payload", SType::I32, {48u, 8u, 4u}).ok(), "plan pay");
        check(w.plan_tensor(p + ".scales", SType::F16, {48u}).ok(), "plan scales");
        check(w.plan_tensor(p + ".dense_q_i8", SType::I8, {16u, 256u}).ok(), "plan dense_q");
        check(w.plan_tensor(p + ".dense_scales", SType::F16, {16u}).ok(), "plan dense_s");
        check(w.plan_tensor(p + ".su", SType::F16, {256u}).ok(), "plan su");
        check(w.plan_tensor(p + ".sv", SType::F16, {64u}).ok(), "plan sv");
        check(w.plan_tensor(p + ".inv_row_perm", SType::I64, {64u}).ok(), "plan perm");
        check(w.plan_tensor(p + ".act_mu", SType::F32, {256u}).ok(), "plan mu");
        check(w.plan_tensor(p + ".mean_bias", SType::F32, {64u}).ok(), "plan mb");
        check(w.plan_tensor(p_dense + ".dense_q_i8", SType::I8, {64u, 256u}).ok(), "plan dense_all q");
        check(w.plan_tensor(p_dense + ".dense_scales", SType::F16, {64u}).ok(), "plan dense_all s");
        check(w.plan_tensor(p_dense + ".su", SType::F16, {256u}).ok(), "plan dense_all su");
        check(w.plan_tensor(p_dense + ".sv", SType::F16, {64u}).ok(), "plan dense_all sv");
        check(w.plan_tensor(p_dense + ".act_mu", SType::F32, {256u}).ok(), "plan dense_all mu");
        check(w.plan_tensor(p_dense + ".mean_bias", SType::F32, {64u}).ok(), "plan dense_all mb");
        check(w.plan_tensor("model.language_model.layers.0.input_layernorm.weight",
                            SType::BF16, {256u}).ok(), "plan norm");
        check(w.write_header().ok(), "write header");
        check(w.write_tensor("srd.tp_biased", tp.data(), tp.size()).ok(), "write tp");
        check(w.write_tensor(p + ".weight_payload", pay.data(), pay.size()).ok(), "write pay");
        check(w.write_tensor(p + ".scales", sc.data(), sc.size()).ok(), "write scales");
        check(w.write_tensor(p + ".dense_q_i8", dq.data(), dq.size()).ok(), "write dense_q");
        check(w.write_tensor(p + ".dense_scales", ds.data(), ds.size()).ok(), "write dense_s");
        check(w.write_tensor(p + ".su", su.data(), su.size()).ok(), "write su");
        check(w.write_tensor(p + ".sv", sv.data(), sv.size()).ok(), "write sv");
        check(w.write_tensor(p + ".inv_row_perm", perm.data(), perm.size() * sizeof(int64_t)).ok(),
              "write perm");
        check(w.write_tensor(p + ".act_mu", mu.data(), mu.size()).ok(), "write mu");
        check(w.write_tensor(p + ".mean_bias", mb.data(), mb.size()).ok(), "write mb");
        check(w.write_tensor(p_dense + ".dense_q_i8", dq_all.data(), dq_all.size()).ok(), "write dense_all q");
        check(w.write_tensor(p_dense + ".dense_scales", ds_all.data(), ds_all.size()).ok(), "write dense_all s");
        check(w.write_tensor(p_dense + ".su", su.data(), su.size()).ok(), "write dense_all su");
        check(w.write_tensor(p_dense + ".sv", sv.data(), sv.size()).ok(), "write dense_all sv");
        check(w.write_tensor(p_dense + ".act_mu", mu.data(), mu.size()).ok(), "write dense_all mu");
        check(w.write_tensor(p_dense + ".mean_bias", mb.data(), mb.size()).ok(), "write dense_all mb");
        check(w.write_tensor("model.language_model.layers.0.input_layernorm.weight",
                             norm.data(), norm.size()).ok(), "write norm");
        check(w.finish().ok(), "finish safetensors");
    }

    auto mtp_res = SafetensorsWriter::create((dir / "mtp.safetensors").string());
    check(mtp_res.ok(), "create mtp.safetensors");
    if (mtp_res.ok()) {
        SafetensorsWriter w = mtp_res.release();
        std::vector<uint8_t> fc(64u * 64u * 2u, 0u);
        check(w.plan_tensor("mtp.fc.weight", SType::BF16, {64u, 64u}).ok(), "plan mtp.fc");
        check(w.write_header().ok(), "mtp header");
        check(w.write_tensor("mtp.fc.weight", fc.data(), fc.size()).ok(), "write mtp.fc");
        check(w.finish().ok(), "finish mtp");
    }

    auto method = detect_hf_quant_method(dir.string());
    check(method.ok() && method.value() == HfQuantMethod::Srd, "detect_hf_quant_method Srd");
    auto src_res = synthesize_hf_quantized_source(
        dir.string(),
        {"model.language_model.layers.0.mlp.down_proj.weight",
         "model.language_model.layers.0.mlp.gate_proj.weight",
         "model.language_model.layers.0.input_layernorm.weight",
         "mtp.fc.weight"},
        false);
    if (!src_res.ok()) std::printf("MSG: %s\n", src_res.status().message().c_str());
    check(src_res.ok(), "open_hf_manifest srd");
    if (src_res.ok()) {
        auto r_res = QuantizedModelReader::open_hf_source(src_res.release(), false);
        check(r_res.ok(), "open_hf_source srd");
        if (r_res.ok()) {
            auto reader = r_res.release();
            const std::string logical = "model.language_model.layers.0.mlp.down_proj.weight";
            check(reader.has_tensor(logical), "has srd linear tensor");
            auto tv_res = reader.resolve(logical);
            check(tv_res.ok(), "resolve srd linear tensor");
            if (tv_res.ok()) {
                const auto& tv = tv_res.value();
                check(tv.encoding == QuantizedEncoding::Srd, "encoding == Srd");
                check(tv.logical_shape.size() == 2u &&
                          tv.logical_shape[0] == 64 && tv.logical_shape[1] == 256,
                      "logical shape [64, 256]");
                check(tv.srd_dense_rows == 16u, "dense_rows == 16");
                check(tv.srd_had_k == 128u, "had_k == 128");
                check(tv.srd_had_n == 16u, "had_n == 16");
                check(tv.srd_dmode == 0u, "dmode == 0");
                check(tv.codes.size == 48u * 8u * 4u * 4u, "codes bytes");
                check(tv.metadata1.size == 48u * 2u, "scales bytes");
                check(tv.metadata2.size == 16u * 256u, "dense_codes bytes");
                check(tv.metadata3.size == 16u * 2u, "dense_scales bytes");
                check(tv.suh.size == 256u * 2u, "su bytes");
                check(tv.svh.size == 64u * 2u, "sv bytes");
                check(tv.metadata4.size == 64u * 8u, "inv_row_perm bytes");
                check(tv.srd_act_mu.size == 256u * 4u, "act_mu bytes");
                check(tv.srd_mean_bias.size == 64u * 4u, "mean_bias bytes");
                check(tv.marker.size == 4096u * 4u, "tp_biased bytes");
            }
            const std::string logical_dense = "model.language_model.layers.0.mlp.gate_proj.weight";
            check(reader.has_tensor(logical_dense), "has all-dense srd linear tensor");
            auto tvd_res = reader.resolve(logical_dense);
            check(tvd_res.ok(), "resolve all-dense srd linear tensor");
            if (tvd_res.ok()) {
                const auto& tv = tvd_res.value();
                check(tv.encoding == QuantizedEncoding::Srd, "all-dense encoding == Srd");
                check(tv.srd_dense_rows == 64u, "all-dense dense_rows == 64");
                check(tv.codes.data == nullptr && tv.codes.size == 0u, "all-dense codes empty");
                check(tv.metadata1.data == nullptr && tv.metadata1.size == 0u, "all-dense scales empty");
                check(tv.metadata2.size == 64u * 256u, "all-dense dense_codes bytes");
                check(tv.metadata3.size == 64u * 2u, "all-dense dense_scales bytes");
                check(tv.srd_act_mu.size == 256u * 4u, "all-dense act_mu bytes");
                check(tv.srd_mean_bias.size == 64u * 4u, "all-dense mean_bias bytes");
            }
            auto norm_res = reader.resolve("model.language_model.layers.0.input_layernorm.weight");
            check(norm_res.ok() && norm_res.value().encoding == QuantizedEncoding::Bf16,
                  "resolve bf16 norm");
            auto mtp_tv = reader.resolve("mtp.fc.weight");
            check(mtp_tv.ok() && mtp_tv.value().encoding == QuantizedEncoding::Bf16,
                  "resolve mtp tensor");
        }
    }

    fs::remove_all(dir, ec);
}

void test_srdt_v3_manifest_and_decode() {
    using namespace shelf::io;
    using namespace shelf::quantization::bundle;
    using namespace shelf::quantization::manifest;
    using namespace shelf::quantization::srd;

    const fs::path dir = fs::temp_directory_path() /
                         ("shelf_srdt_v3_test_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    constexpr uint64_t kN = 96u;
    constexpr uint64_t kK = 128u;
    constexpr uint64_t kDen = 32u;
    constexpr uint64_t kMid = 32u;
    constexpr uint64_t kBase = 32u;
    const uint64_t pay_bytes = srdt_v3_payload_bytes(kK, kDen, kMid, kBase, 4u);
    check(pay_bytes == (kK / 32u) * (kDen * 32u + kMid * 20u + kBase * 16u), "srdt_v3 payload bytes");

    write_text(dir / "config.json",
               "{\"model_type\":\"muse_glimmer\",\"tie_word_embeddings\":false,"
               "\"text_config\":{\"num_hidden_layers\":1}}");
    write_text(dir / "srd_config.json",
               "{\"format_version\":\"srdt_v3\",\"codebook_size\":4096,\"quantized_layers\":{"
               "\"model.language_model.layers.0.self_attn.q_proj\":{"
               "\"in_features\":128,\"out_features\":96,\"trellis_version\":3,\"base_bits\":4,"
               "\"mid_bits\":5,\"dense_rows\":32,\"mid_rows\":32,\"base_rows\":32,"
               "\"had_k\":128,\"had_n\":32,\"dmode\":0,\"scale_mode\":\"per_channel\","
               "\"scale_dtype\":\"fp16\",\"rot_scale_dtype\":\"fp16\",\"has_su\":true,\"has_sv\":true,"
               "\"has_inv_row_perm\":true,\"has_act_mu\":false,\"has_mean_bias\":false,"
               "\"has_s_in\":false,\"has_bias\":false,\"heterogeneous_bands\":false}}}");

    std::mt19937 rng(123u);
    std::uniform_int_distribution<uint32_t> u8_dist(0u, 255u);
    std::vector<int32_t> tp(kSrdCodebookSize);
    for (uint32_t i = 0u; i < kSrdCodebookSize; ++i) {
        tp[i] = static_cast<int32_t>(0x40404040u + ((i * 0x01010101u) & 0x3F3F3F3Fu));
    }
    std::vector<uint8_t> pay(static_cast<std::size_t>(pay_bytes));
    for (auto& b : pay) b = static_cast<uint8_t>(u8_dist(rng));

    std::vector<int8_t> dec(static_cast<std::size_t>(kN * kK), 0);
    srdt_v3_decode_3band_cpu(pay.data(), tp.data(), kK, kDen, kMid, kBase, 4u, dec.data());
    for (uint64_t r = 0u; r < kDen; ++r) {
        check(std::memcmp(dec.data() + r * kK, pay.data() + r * 16u, 16u) == 0, "srdt_v3 dense lo word0");
    }

    auto w_res = SafetensorsWriter::create((dir / "srd_model.safetensors").string());
    check(w_res.ok(), "create srdt_v3 safetensors");
    if (w_res.ok()) {
        SafetensorsWriter w = w_res.release();
        const std::string p = "model.language_model.layers.0.self_attn.q_proj";
        std::vector<uint8_t> sc(kN * 2u, 0u);
        std::vector<uint8_t> su(kK * 2u, 0u);
        std::vector<uint8_t> sv(kN * 2u, 0u);
        std::vector<int64_t> perm(kN);
        for (uint64_t i = 0u; i < kN; ++i) perm[i] = static_cast<int64_t>(kN - 1u - i);
        check(w.plan_tensor("srd.tp_biased", SType::I32, {kSrdCodebookSize}).ok(), "v3 plan tp");
        check(w.plan_tensor(p + ".weight_payload", SType::U8, {static_cast<std::size_t>(pay_bytes)}).ok(), "v3 plan pay");
        check(w.plan_tensor(p + ".scales", SType::F16, {static_cast<std::size_t>(kN)}).ok(), "v3 plan scales");
        check(w.plan_tensor(p + ".su", SType::F16, {static_cast<std::size_t>(kK)}).ok(), "v3 plan su");
        check(w.plan_tensor(p + ".sv", SType::F16, {static_cast<std::size_t>(kN)}).ok(), "v3 plan sv");
        check(w.plan_tensor(p + ".inv_row_perm", SType::I64, {static_cast<std::size_t>(kN)}).ok(), "v3 plan perm");
        check(w.write_header().ok(), "v3 write header");
        check(w.write_tensor("srd.tp_biased", tp.data(), tp.size() * sizeof(int32_t)).ok(), "v3 write tp");
        check(w.write_tensor(p + ".weight_payload", pay.data(), pay.size()).ok(), "v3 write pay");
        check(w.write_tensor(p + ".scales", sc.data(), sc.size()).ok(), "v3 write scales");
        check(w.write_tensor(p + ".su", su.data(), su.size()).ok(), "v3 write su");
        check(w.write_tensor(p + ".sv", sv.data(), sv.size()).ok(), "v3 write sv");
        check(w.write_tensor(p + ".inv_row_perm", perm.data(), perm.size() * sizeof(int64_t)).ok(), "v3 write perm");
        check(w.finish().ok(), "v3 finish");
    }

    auto method = detect_hf_quant_method(dir.string());
    check(method.ok() && method.value() == HfQuantMethod::Srd, "v3 detect Srd");
    auto src_res = synthesize_hf_quantized_source(
        dir.string(), {"model.language_model.layers.0.self_attn.q_proj.weight"}, false);
    if (!src_res.ok()) std::printf("V3 MSG: %s\n", src_res.status().message().c_str());
    check(src_res.ok(), "v3 open_hf_manifest");
    if (src_res.ok()) {
        auto r_res = QuantizedModelReader::open_hf_source(src_res.release(), false);
        check(r_res.ok(), "v3 open_hf_source");
        if (r_res.ok()) {
            auto reader = r_res.release();
            auto tv_res = reader.resolve("model.language_model.layers.0.self_attn.q_proj.weight");
            check(tv_res.ok(), "v3 resolve");
            if (tv_res.ok()) {
                const auto& tv = tv_res.value();
                check(tv.encoding == QuantizedEncoding::Srd, "v3 encoding");
                check(tv.srd_trellis_version == 3u, "v3 trellis_version == 3");
                check(tv.srd_base_bits == 4u, "v3 base_bits == 4");
                check(tv.srd_dense_rows == 32u && tv.srd_mid_rows == 32u && tv.srd_base_rows == 32u, "v3 bands");
                check(tv.codes.size == pay_bytes, "v3 codes bytes");
                check(tv.metadata1.size == kN * 2u, "v3 scales bytes");
            }
        }
    }
    fs::remove_all(dir, ec);
}

}

int main() {
    test_decode_and_repack();
    test_srd_manifest_open();
    test_srdt_v3_manifest_and_decode();
    if (failed != 0) {
        std::printf("FAILED: %d assertions\n", failed);
        return 1;
    }
    std::printf("ALL SRD CODEC TESTS PASSED\n");
    return 0;
}
