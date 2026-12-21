#include <shelf/kernels/arch/ple/ple_gather.h>
#include <shelf/quantization/ngram/ngram.h>
#include <shelf/io/safetensors_writer.h>
#include "support/temp_dir.h"
#include "support/test_harness.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

using namespace shelf::quantization::ngram;
namespace fs = std::filesystem;
shelf_test::TestContext g_ctx;
void check(bool v, const char* what) { g_ctx.check(v, what); }
uint16_t half(float v) { return std::bit_cast<uint16_t>(static_cast<_Float16>(v)); }

Table make_table(unsigned bits, const char* id, std::size_t rows = 2, std::size_t dim = 9) {
    Table t;
    t.id = id;
    t.name = id;
    t.shard = "data.safetensors";
    t.codes_tensor = t.id + ".codes";
    t.scale_tensor = t.id + ".scale";
    if (bits == 4u || bits == 5u) {
        t.codebook_tensor = t.id + ".codebook";
    }
    if (bits == 6u) {
        t.group_size = kInt6GroupSize;
    }
    t.ngram_order = 2;
    t.rows = rows;
    t.dim = dim;
    t.bits = bits;
    return t;
}

void write_lloyd_table(const fs::path& p, const Table& t, std::vector<uint8_t> codes, std::vector<uint16_t> scales, std::vector<uint16_t> cb, bool wrong_shape = false, bool wrong_dtype = false, bool missing = false) {
    auto w = shelf::io::SafetensorsWriter::create(p.string());
    check(w.ok(), "writer create");
    if (!w.ok()) return;
    auto& x = w.value();
    auto width = row_bytes(t.dim, t.bits).value();
    check(x.plan_tensor(t.codes_tensor, wrong_dtype ? shelf::io::SType::I8 : shelf::io::SType::U8, {t.rows, wrong_shape ? width - 1 : width}).ok(), "plan codes");
    check(x.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows}).ok(), "plan scale");
    if (!missing) check(x.plan_tensor(t.codebook_tensor, shelf::io::SType::F16, {std::size_t(1u << t.bits)}).ok(), "plan codebook");
    check(x.write_header().ok(), "header");
    if (wrong_shape) codes.resize(t.rows * (width - 1));
    check(x.write_tensor(t.codes_tensor, codes.data(), codes.size()).ok(), "write codes");
    check(x.write_tensor(t.scale_tensor, scales.data(), scales.size() * 2).ok(), "write scales");
    if (!missing) check(x.write_tensor(t.codebook_tensor, cb.data(), cb.size() * 2).ok(), "write codebook");
    check(x.finish().ok(), "finish");
}

void write_lutfree_table(const fs::path& p, const Table& t, std::vector<uint8_t> codes, std::vector<uint16_t> scales, bool wrong_codes_dtype = false, bool wrong_scale_shape = false, bool extra_codebook = false) {
    auto w = shelf::io::SafetensorsWriter::create(p.string());
    check(w.ok(), "lutfree writer create");
    if (!w.ok()) return;
    auto& x = w.value();
    const auto width = row_bytes(t.dim, t.bits).value();
    const auto groups = scale_count(t.dim, t.bits).value();
    const auto codes_dtype = t.bits == 8u
        ? (wrong_codes_dtype ? shelf::io::SType::U8 : shelf::io::SType::I8)
        : (wrong_codes_dtype ? shelf::io::SType::I8 : shelf::io::SType::U8);
    check(x.plan_tensor(t.codes_tensor, codes_dtype, {t.rows, width}).ok(), "plan lutfree codes");
    if (t.bits == 6u) {
        if (wrong_scale_shape) {
            check(x.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows}).ok(), "plan bad int6 scale");
        } else {
            check(x.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows, groups}).ok(), "plan int6 scale");
        }
    } else {
        if (wrong_scale_shape) {
            check(x.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows, 1u}).ok(), "plan bad int8 scale");
        } else {
            check(x.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows}).ok(), "plan int8 scale");
        }
    }
    std::vector<uint16_t> dummy_cb(16, half(1.0f));
    if (extra_codebook) {
        check(x.plan_tensor(t.id + ".codebook", shelf::io::SType::F16, {dummy_cb.size()}).ok(), "plan extra cb");
    }
    check(x.write_header().ok(), "lutfree header");
    check(x.write_tensor(t.codes_tensor, codes.data(), codes.size()).ok(), "write lutfree codes");
    if (t.bits == 6u && wrong_scale_shape) {
        scales.resize(t.rows);
    }
    check(x.write_tensor(t.scale_tensor, scales.data(), scales.size() * 2).ok(), "write lutfree scales");
    if (extra_codebook) {
        check(x.write_tensor(t.id + ".codebook", dummy_cb.data(), dummy_cb.size() * 2).ok(), "write extra cb");
    }
    check(x.finish().ok(), "lutfree finish");
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<float> samples(100000);
    for (auto& x : samples) x = normal(rng);

    std::vector<uint8_t> known4{1, 2, 3}, packed4(2);
    check(pack(known4, 4, packed4).ok() && packed4 == std::vector<uint8_t>({0x21, 0x03}), "4 bit order");
    std::vector<uint8_t> known5{0, 1, 2, 3, 4, 5, 6, 7}, packed5(5);
    check(pack(known5, 5, packed5).ok() && packed5 == std::vector<uint8_t>({0x20, 0x88, 0x41, 0x8a, 0x39}), "5 bit order");
    std::vector<uint8_t> known6a{1, 2, 3, 4}, packed6a(3), unpacked6a(4);
    check(pack(known6a, 6, packed6a).ok() && packed6a == std::vector<uint8_t>({0x81, 0x30, 0x10}) && unpack(packed6a, 6, unpacked6a).ok() && unpacked6a == known6a, "6 bit order a");
    std::vector<uint8_t> known6b{0, 62, 31, 17}, packed6b(3), unpacked6b(4);
    check(pack(known6b, 6, packed6b).ok() && packed6b == std::vector<uint8_t>({0x80, 0xFF, 0x45}) && unpack(packed6b, 6, unpacked6b).ok() && unpacked6b == known6b, "6 bit order b");
    std::vector<uint8_t> bad6{0, 63, 1, 2}, bad6_out(3);
    check(!pack(bad6, 6, bad6_out).ok(), "6 bit pack rejects 63");
    bad6_out = {0x3F, 0x00, 0x00};
    check(!unpack(bad6_out, 6, unpacked6a).ok(), "6 bit unpack rejects 63");
    std::vector<uint8_t> bad6_pad{0xC0}, bad6_pad_out(1);
    check(!unpack(bad6_pad, 6, bad6_pad_out).ok(), "6 bit unpack rejects nonzero padding");
    std::vector<uint8_t> bad8{0x01, 0x80, 0x7F}, bad8_out(3);
    check(!pack(bad8, 8, bad8_out).ok(), "8 bit pack rejects -128");
    check(!unpack(bad8, 8, bad8_out).ok(), "8 bit unpack rejects -128");
    check(!train(samples, 6).ok(), "train rejects 6-bit");
    check(!train(samples, 8).ok(), "train rejects 8-bit");

    for (const std::size_t dim : {std::size_t{33u}, std::size_t{37u}, std::size_t{96u}, std::size_t{128u}, std::size_t{131u}, std::size_t{160u}}) {
        for (const unsigned bits : {4u, 5u, 6u, 8u}) {
            const auto rb = row_bytes(dim, bits).value();
            const auto sc = scale_count(dim, bits).value();
            const auto sb = sc * 2u;
            check(shelf::kernel::ple_gather_ngram_row_bytes(static_cast<uint32_t>(dim), bits) == rb, "ple_gather row_bytes math");
            check(shelf::kernel::ple_gather_ngram_scale_bytes(static_cast<uint32_t>(dim), bits) == sb, "ple_gather scale_bytes math");
            check(shelf::kernel::ple_gather_ngram_interleaved_stride(static_cast<uint32_t>(dim), bits) == rb + sb, "ple_gather interleaved_stride math");
        }
    }
    check(shelf::kernel::ple_gather_ngram_scale_bytes(128u, 6u) == 8u &&
              shelf::kernel::ple_gather_ngram_interleaved_stride(128u, 6u) == 104u,
          "ple_gather ngram6 dim128 layout");
    check(shelf::kernel::ple_gather_ngram_scale_bytes(160u, 6u) == 10u &&
              shelf::kernel::ple_gather_ngram_interleaved_stride(160u, 6u) == 130u,
          "ple_gather ngram6 dim160 layout");
    check(shelf::kernel::ple_gather_ngram_scale_bytes(128u, 8u) == 2u &&
              shelf::kernel::ple_gather_ngram_interleaved_stride(128u, 8u) == 130u,
          "ple_gather ngram8 dim128 layout");

    shelf_test::ScopedTempDir temp_dir("shelf-ngram-");
    check(temp_dir.ok(), "create temp dir");
    if (!temp_dir.ok()) return 1;
    const fs::path& root = temp_dir.path();
    std::array<std::vector<uint16_t>, 6> cached_cb;
    for (unsigned bits : {4u, 5u}) {
        auto trained = train(samples, bits);
        check(trained.ok(), "train");
        if (!trained.ok()) continue;
        auto cb = trained.value();
        cached_cb[bits] = cb;
        for (std::size_t dim : {1u, 2u, 7u, 8u, 9u, 15u, 16u, 96u, 160u, 256u}) {
            std::vector<uint8_t> idx(dim), back(dim), packed(row_bytes(dim, bits).value());
            for (auto& v : idx) v = rng() % (1u << bits);
            check(pack(idx, bits, packed).ok() && unpack(packed, bits, back).ok() && idx == back, "pack round trip");
            std::vector<float> zero(dim), decoded(dim, 1);
            uint16_t scale = 1;
            check(quantize(zero, cb, bits, scale, packed).ok() && scale == 0 && std::all_of(packed.begin(), packed.end(), [](auto v) { return v == 0; }) && decode(packed, scale, cb, bits, decoded).ok() && std::all_of(decoded.begin(), decoded.end(), [](float v) { return v == 0 && !std::signbit(v); }), "zero row");
            if (dim >= 96) {
                std::vector<float> row(dim);
                for (auto& x : row) x = normal(rng);
                check(quantize(row, cb, bits, scale, packed).ok(), "quantize");
                std::vector<uint16_t> bf(dim);
                check(decode_bf16(packed, scale, cb, bits, bf).ok() && decode(packed, scale, cb, bits, decoded).ok(), "bf16 decode");
                bool bf_ok = true;
                for (std::size_t j = 0; j < dim; ++j) bf_ok &= bf[j] == shelf_test::f32_to_bf16_rne(decoded[j]);
                check(bf_ok, "bf16 rounding");
                const auto diff = shelf_test::compare_f32(decoded.data(), row.data(), dim);
                check(diff.non_finite == 0 && diff.rel_l2 < (bits == 4 ? .16 : .10), "quantization accuracy");
            }
        }
        double err_sum = 0, ref_sum = 0;
        for (int r = 0; r < 200; ++r) {
            std::vector<float> row(256), out(256);
            for (auto& v : row) v = normal(rng);
            std::vector<uint8_t> c(row_bytes(row.size(), bits).value());
            uint16_t scale = 0;
            check(quantize(row, cb, bits, scale, c).ok() && decode(c, scale, cb, bits, out).ok(), "gaussian row");
            for (std::size_t i = 0; i < row.size(); ++i) {
                err_sum += (row[i] - out[i]) * (row[i] - out[i]);
                ref_sum += row[i] * row[i];
            }
        }
        double relative = std::sqrt(err_sum / ref_sum);
        std::printf("bits=%u gaussian relative RMSE=%.4f\n", bits, relative);
        check(relative < (bits == 4 ? 0.11 : 0.065), "gaussian accuracy");
        Table t = make_table(bits, "a");
        Manifest m;
        m.profile = bits == 4 ? "ngram4" : "ngram5";
        m.source_model = "test";
        m.tables = {t};
        auto width = row_bytes(t.dim, bits).value();
        std::vector<uint8_t> codes(t.rows * width);
        std::vector<uint16_t> scales{0, half(1)};
        write_lloyd_table(root / t.shard, t, codes, scales, cb);
        auto serialized = serialize_manifest(m);
        check(serialized.ok(), "serialize");
        auto parsed = parse_manifest(serialized.value());
        check(parsed.ok() && validate_bundle(root, parsed.value()).ok(), "bundle round trip");
        std::ofstream(root / "ngram_manifest.json") << serialized.value();
        std::ifstream manifest_file(root / "ngram_manifest.json");
        std::string manifest_text((std::istreambuf_iterator<char>(manifest_file)), {});
        check(parse_manifest(manifest_text).ok(), "manifest file round trip");
        auto reader = TableReader::open(root, t);
        std::vector<float> out(t.dim, 1);
        check(reader.ok() && reader.value().decode_row(0, out).ok() && out[0] == 0, "read zero row");
        codes[0] = 1; write_lloyd_table(root / t.shard, t, codes, scales, cb); check(!validate_bundle(root, m).ok(), "zero row violation"); codes[0] = 0;
        codes[width * 2 - 1] = 128; write_lloyd_table(root / t.shard, t, codes, scales, cb); check(!validate_bundle(root, m).ok(), "padding violation"); codes[width * 2 - 1] = 0;
        scales[1] = 0x8000; write_lloyd_table(root / t.shard, t, codes, scales, cb); check(!validate_bundle(root, m).ok(), "negative zero scale");
        scales[1] = 0x7c00; write_lloyd_table(root / t.shard, t, codes, scales, cb); check(!validate_bundle(root, m).ok(), "infinite scale");
        scales[1] = half(-1); write_lloyd_table(root / t.shard, t, codes, scales, cb); check(!validate_bundle(root, m).ok(), "negative scale"); scales[1] = half(1);
        auto badcb = cb; badcb[0] = 0x7e00; write_lloyd_table(root / t.shard, t, codes, scales, badcb); check(!validate_bundle(root, m).ok(), "nan codebook");
        badcb = cb; for (auto& x : badcb) x = half(0.5f); write_lloyd_table(root / t.shard, t, codes, scales, badcb); check(!validate_bundle(root, m).ok(), "unnormalized codebook");
        badcb = cb; badcb[0] = half(1); write_lloyd_table(root / t.shard, t, codes, scales, badcb); check(!validate_bundle(root, m).ok(), "unordered codebook");
        write_lloyd_table(root / t.shard, t, codes, scales, cb, true); check(!validate_bundle(root, m).ok(), "wrong shape");
        write_lloyd_table(root / t.shard, t, codes, scales, cb, false, true); check(!validate_bundle(root, m).ok(), "wrong dtype");
        write_lloyd_table(root / t.shard, t, codes, scales, cb, false, false, true); check(!validate_bundle(root, m).ok(), "missing tensor");
        m.tables[0].shard = "../escape"; check(!validate_bundle(root, m).ok(), "path escape");
        m.tables[0].shard = "/etc/passwd"; check(!validate_bundle(root, m).ok(), "absolute path");
        fs::path link = root / "escape-link";
        std::error_code ec;
        fs::create_symlink("/etc/passwd", link, ec);
        if (!ec) { m.tables[0].shard = "escape-link"; check(!validate_bundle(root, m).ok(), "symlink escape"); }
        m.tables[0] = t; m.tables[0].bits = 3; check(!validate_manifest(m).ok(), "bad bits");
        check(!parse_manifest("{}").ok(), "missing manifest fields");
        auto good = parse_manifest(serialized.value());
        check(good.ok(), "parse valid manifest");
        auto altered = good.value(); altered.format = "unknown"; check(!validate_manifest(altered).ok(), "unknown format");
        altered = good.value(); altered.version = 2; check(!validate_manifest(altered).ok(), "unknown version");
        altered = good.value(); altered.codec = "unknown"; check(!validate_manifest(altered).ok(), "unknown codec");
        altered = good.value(); altered.profile = "unknown"; check(!validate_manifest(altered).ok(), "unknown profile");
        altered = good.value(); altered.profile = bits == 4 ? "ngram5" : "ngram4"; check(!validate_manifest(altered).ok(), "profile mismatch");
        altered = good.value(); altered.tables[0].rows = 0; check(!validate_manifest(altered).ok(), "zero rows");
        altered = good.value(); altered.tables[0].dim = 0; check(!validate_manifest(altered).ok(), "zero dim");
        altered = good.value(); altered.tables[0].codes_tensor = "wrong"; check(!validate_manifest(altered).ok(), "wrong tensor name");
        altered = good.value(); altered.tables[0].group_size = 32; check(!validate_manifest(altered).ok(), "lloyd unexpected group_size");
        altered = good.value(); altered.tables[0].shard = "missing"; check(!validate_bundle(root, altered).ok(), "missing shard");
        check(!parse_manifest("{\"format\":true}").ok(), "wrong type");
    }

    for (unsigned bits : {6u, 8u}) {
        for (std::size_t dim : {1u, 2u, 7u, 8u, 9u, 15u, 16u, 31u, 32u, 33u, 37u, 96u, 128u, 131u, 160u, 256u}) {
            const auto width = row_bytes(dim, bits).value();
            const auto groups = scale_count(dim, bits).value();
            std::vector<uint8_t> idx(dim), back(dim), packed(width);
            for (std::size_t j = 0; j < dim; ++j) {
                if (bits == 6u) {
                    idx[j] = static_cast<uint8_t>(rng() % 63u);
                } else {
                    int q = static_cast<int>(rng() % 255u) - 127;
                    idx[j] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
            check(pack(idx, bits, packed).ok() && unpack(packed, bits, back).ok() && idx == back, "lutfree pack round trip");

            std::vector<float> zero(dim, 0.0f), decoded(dim, 1.0f);
            std::vector<uint16_t> scales(groups, half(1.0f));
            check(quantize(zero, {}, bits, scales, packed).ok(), "lutfree zero quantize");
            check(std::all_of(scales.begin(), scales.end(), [](uint16_t s) { return s == 0u; }), "lutfree zero scales");
            if (bits == 8u) {
                check(std::all_of(packed.begin(), packed.end(), [](uint8_t b) { return b == 0u; }), "int8 zero row canonical");
            } else {
                check(unpack(packed, 6u, back).ok() && std::all_of(back.begin(), back.end(), [](uint8_t u) { return u == 31u; }), "int6 zero block canonical");
            }
            check(decode(packed, scales, {}, bits, decoded).ok() &&
                      std::all_of(decoded.begin(), decoded.end(), [](float v) { return v == 0.0f && !std::signbit(v); }),
                  "lutfree zero decode +0.0");
            std::vector<uint16_t> bf_zero(dim, 0x1234u);
            check(decode_bf16(packed, scales, {}, bits, bf_zero).ok() &&
                      std::all_of(bf_zero.begin(), bf_zero.end(), [](uint16_t v) { return v == 0u; }),
                  "lutfree zero decode_bf16");

            std::vector<float> row(dim);
            for (auto& x : row) x = normal(rng);
            if (bits == 6u && dim >= 96u) {
                for (std::size_t j = 0; j < 32u; ++j) row[j] = 0.0f;
                for (std::size_t j = 64u; j < 96u; ++j) row[j] = 0.0f;
            }
            check(quantize(row, {}, bits, scales, packed).ok(), "lutfree quantize");
            check(decode(packed, scales, {}, bits, decoded).ok(), "lutfree decode");
            std::vector<uint16_t> bf(dim);
            check(decode_bf16(packed, scales, {}, bits, bf).ok(), "lutfree decode_bf16");
            bool bf_ok = true;
            for (std::size_t j = 0; j < dim; ++j) bf_ok &= (bf[j] == shelf_test::f32_to_bf16_rne(decoded[j]));
            check(bf_ok, "lutfree bf16 rounding exact");
            if (bits == 6u && dim >= 96u) {
                check(scales[0] == 0u && scales[1] != 0u && scales[2] == 0u, "int6 mixed zero/nonzero blocks");
                for (std::size_t j = 0; j < 32u; ++j) check(decoded[j] == 0.0f && !std::signbit(decoded[j]), "int6 zero block 0");
                for (std::size_t j = 64u; j < 96u; ++j) check(decoded[j] == 0.0f && !std::signbit(decoded[j]), "int6 zero block 2");
            }
        }

        double err_sum = 0.0, ref_sum = 0.0;
        for (int r = 0; r < 200; ++r) {
            std::vector<float> row(160), out(160);
            for (auto& v : row) v = normal(rng);
            std::vector<uint8_t> c(row_bytes(row.size(), bits).value());
            std::vector<uint16_t> sc(scale_count(row.size(), bits).value());
            check(quantize(row, {}, bits, sc, c).ok() && decode(c, sc, {}, bits, out).ok(), "lutfree gaussian row");
            for (std::size_t i = 0; i < row.size(); ++i) {
                err_sum += double(row[i] - out[i]) * double(row[i] - out[i]);
                ref_sum += double(row[i]) * double(row[i]);
            }
        }
        const double relative = std::sqrt(err_sum / ref_sum);
        std::printf("bits=%u gaussian relative RMSE=%.5f\n", bits, relative);
        check(relative < (bits == 6u ? 0.03 : 0.015), "lutfree gaussian accuracy");

        std::vector<uint16_t> dummy_cb(16, half(1.0f));
        {
            std::vector<float> row(37, 0.5f), out(37);
            std::vector<uint8_t> c(row_bytes(37, bits).value());
            std::vector<uint16_t> sc(scale_count(37, bits).value());
            check(!quantize(row, dummy_cb, bits, sc, c).ok(), "lutfree quantize rejects codebook");
            check(quantize(row, {}, bits, sc, c).ok(), "lutfree dim37 quantize");
            check(!decode(c, sc, dummy_cb, bits, out).ok(), "lutfree decode rejects codebook");
            uint16_t single_s = sc[0];
            if (bits == 6u) {
                check(!quantize(row, {}, 6u, single_s, c).ok(), "int6 scalar quantize rejected");
                check(!decode(c, single_s, {}, 6u, out).ok(), "int6 scalar decode rejected");
            } else {
                check(quantize(row, {}, 8u, single_s, c).ok() && decode(c, single_s, {}, 8u, out).ok(), "int8 scalar overload works");
            }
        }

        const std::size_t test_dim = 37u;
        Table t = make_table(bits, bits == 6u ? "t6" : "t8", 2u, test_dim);
        t.shard = bits == 6u ? "t6.safetensors" : "t8.safetensors";
        Manifest m;
        m.profile = bits == 6u ? "ngram6" : "ngram8";
        m.codec = bits == 6u ? "int6-w32-f16" : "int8-row-f16";
        m.source_model = "test";
        m.tables = {t};
        const auto width = row_bytes(t.dim, bits).value();
        const auto groups = scale_count(t.dim, bits).value();
        std::vector<uint8_t> codes(t.rows * width, 0u);
        std::vector<uint16_t> scales(t.rows * groups, 0u);
        std::vector<float> row0(t.dim, 0.0f);
        std::vector<float> row1(t.dim);
        for (std::size_t j = 0; j < t.dim; ++j) row1[j] = normal(rng);
        check(quantize(row0, {}, bits, {scales.data(), groups}, {codes.data(), width}).ok(), "q row0");
        check(quantize(row1, {}, bits, {scales.data() + groups, groups}, {codes.data() + width, width}).ok(), "q row1");
        write_lutfree_table(root / t.shard, t, codes, scales);
        auto serialized = serialize_manifest(m);
        check(serialized.ok(), "serialize lutfree manifest");
        auto parsed = parse_manifest(serialized.value());
        check(parsed.ok() && validate_bundle(root, parsed.value()).ok(), "lutfree bundle round trip");
        auto reader = TableReader::open(root, t);
        check(reader.ok(), "lutfree TableReader open");
        if (reader.ok()) {
            std::vector<float> out0(t.dim, 1.0f), out1(t.dim, 0.0f), ref1(t.dim, 0.0f);
            check(reader.value().decode_row(0, out0).ok() &&
                      std::all_of(out0.begin(), out0.end(), [](float v) { return v == 0.0f && !std::signbit(v); }),
                  "lutfree read zero row");
            check(reader.value().decode_row(1, out1).ok() &&
                      decode({codes.data() + width, width}, {scales.data() + groups, groups}, {}, bits, ref1).ok() &&
                      out1 == ref1,
                  "lutfree read nonzero row matches decode");
        }

        if (bits == 8u) {
            auto bad_codes = codes;
            bad_codes[width] = 0x80u;
            write_lutfree_table(root / t.shard, t, bad_codes, scales);
            check(!validate_bundle(root, m).ok(), "int8 rejects -128");
            bad_codes = codes;
            bad_codes[0] = 1u;
            write_lutfree_table(root / t.shard, t, bad_codes, scales);
            check(!validate_bundle(root, m).ok(), "int8 rejects non-canonical zero row");
        } else {
            auto bad_codes = codes;
            bad_codes[width] |= 0x3Fu;
            write_lutfree_table(root / t.shard, t, bad_codes, scales);
            check(!validate_bundle(root, m).ok(), "int6 rejects u==63");
            bad_codes = codes;
            bad_codes[0] = 0u;
            write_lutfree_table(root / t.shard, t, bad_codes, scales);
            check(!validate_bundle(root, m).ok(), "int6 rejects non-canonical zero block");
            bad_codes = codes;
            bad_codes[width * 2 - 1] |= 0x80u;
            write_lutfree_table(root / t.shard, t, bad_codes, scales);
            check(!validate_bundle(root, m).ok(), "int6 rejects trailing nonzero padding bits");
        }

        for (uint16_t bad_scale : {uint16_t(0x8000u), uint16_t(0x7c00u), uint16_t(0x7e00u), half(-1.0f)}) {
            auto bad_scales = scales;
            bad_scales[groups] = bad_scale;
            write_lutfree_table(root / t.shard, t, codes, bad_scales);
            check(!validate_bundle(root, m).ok(), "lutfree rejects invalid scale");
        }
        write_lutfree_table(root / t.shard, t, codes, scales, true, false, false);
        check(!validate_bundle(root, m).ok(), "lutfree rejects wrong codes dtype");
        write_lutfree_table(root / t.shard, t, codes, scales, false, true, false);
        check(!validate_bundle(root, m).ok(), "lutfree rejects wrong scale shape");
        write_lutfree_table(root / t.shard, t, codes, scales, false, false, true);
        check(!validate_bundle(root, m).ok(), "lutfree rejects unexpected codebook tensor in shard");
        write_lutfree_table(root / t.shard, t, codes, scales);
        check(validate_bundle(root, m).ok(), "lutfree valid after restore");

        auto alt = m;
        alt.codec = "lloyd-row-f16";
        check(!validate_manifest(alt).ok(), "lutfree rejects mismatched codec");
        alt = m;
        alt.profile = bits == 6u ? "ngram8" : "ngram6";
        check(!validate_manifest(alt).ok(), "lutfree rejects mismatched profile");
        alt = m;
        alt.tables[0].bits = bits == 6u ? 8u : 6u;
        check(!validate_manifest(alt).ok(), "lutfree rejects mismatched bits");
        alt = m;
        alt.tables[0].codebook_tensor = t.id + ".codebook";
        check(!validate_manifest(alt).ok(), "lutfree rejects codebook_tensor in manifest");
        if (bits == 6u) {
            for (std::size_t bad_gs : {std::size_t{0u}, std::size_t{16u}, std::size_t{64u}}) {
                alt = m;
                alt.tables[0].group_size = bad_gs;
                check(!validate_manifest(alt).ok(), "int6 rejects invalid group_size");
            }
            auto pos = serialized.value().find("\"group_size\"");
            check(pos != std::string::npos, "int6 serialized has group_size");
            std::string bad_json = serialized.value();
            bad_json.insert(pos, "\"codebook_tensor\": \"t6.codebook\", ");
            check(!parse_manifest(bad_json).ok(), "int6 parse rejects codebook_tensor");
        } else {
            alt = m;
            alt.tables[0].group_size = 32u;
            check(!validate_manifest(alt).ok(), "int8 rejects group_size");
            auto pos = serialized.value().find("\"scale_tensor\"");
            check(pos != std::string::npos, "int8 serialized has scale_tensor");
            std::string bad_json = serialized.value();
            bad_json.insert(pos, "\"codebook_tensor\": \"t8.codebook\", ");
            check(!parse_manifest(bad_json).ok(), "int8 parse rejects codebook_tensor");
            std::string bad_json_gs = serialized.value();
            bad_json_gs.insert(pos, "\"group_size\": 32, ");
            check(!parse_manifest(bad_json_gs).ok(), "int8 parse rejects group_size");
        }
    }

    Manifest mixed;
    mixed.profile = "mixed";
    mixed.source_model = "test";
    mixed.tables = {make_table(4, "a"), make_table(5, "b")};
    mixed.tables[0].shard = "a.safetensors";
    mixed.tables[1].shard = "b.safetensors";
    for (const auto& t : mixed.tables) {
        const auto& cb = cached_cb[t.bits];
        auto width = row_bytes(t.dim, t.bits).value();
        write_lloyd_table(root / t.shard, t, std::vector<uint8_t>(t.rows * width), std::vector<uint16_t>(t.rows), cb);
    }
    check(validate_manifest(mixed).ok() && parse_manifest(serialize_manifest(mixed).value()).ok() && validate_bundle(root, mixed).ok(), "mixed profile");
    mixed.tables[1].id = "a";
    check(!validate_manifest(mixed).ok(), "duplicate id");
    return g_ctx.finish("test_ngram_quantization");
}
