#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/models/qwen4/exp/model.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/quantization/ngram/ngram.h>
#include <shelf/io/safetensors_writer.h>
#include "support/temp_dir.h"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;
namespace nq = shelf::quantization::ngram;
using shelf::qwen_backbone::PleTable;
using shelf::qwen4::Qwen4TextConfig;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* name) { if (!ok) { std::printf("FAIL: %s\n", name); ++failures; } };
    check(shelf::qwen_backbone::parse_mem_available_bytes(
              "MemTotal:       32768000 kB\nMemAvailable:   24000000 kB\n") ==
              24000000ULL * 1024ULL,
          "parse_mem_available_bytes parses kB");
    check(!shelf::qwen_backbone::parse_mem_available_bytes("MemTotal: 1000 kB\n").has_value(),
          "parse_mem_available_bytes returns nullopt when MemAvailable is missing");
    constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    check(shelf::qwen_backbone::should_prefault_ple_table(10ULL * kGiB, 24ULL * kGiB),
          "prefault allowed when MemAvailable covers table + safety margin");
    check(!shelf::qwen_backbone::should_prefault_ple_table(10ULL * kGiB, 14ULL * kGiB),
          "prefault skipped on low-RAM host without sufficient safety margin");
    check(!shelf::qwen_backbone::should_prefault_ple_table(25ULL * kGiB, 30ULL * kGiB),
          "prefault skipped for 25 GiB table on 32 GiB host");
    check(!shelf::qwen_backbone::should_prefault_ple_table(0u, 80ULL * kGiB),
          "prefault skipped for empty table");
    Qwen4TextConfig config;
    config.vocab_size = 128;
    config.ple.layer_ids = {2};
    config.ple.embed_dim = 2560;
    config.ple.ngram_size = 3;
    config.ple.heads_per_ngram = 8;
    config.ple.ngram_vocab_size_base = 2;
    auto sizes = shelf::qwen4::qwen4_ple_head_vocab_sizes(config).value();
    shelf_test::ScopedTempDir temp_dir("shelf-qwen-ngram-");
    check(temp_dir.ok(), "create temp dir");
    if (!temp_dir.ok()) return 1;
    const auto& root = temp_dir.path();
    std::ofstream(root / "ngram_embedding.safetensors") << "exl3";
    auto legacy = shelf::qwen4::exp::Qwen4ExpModel::adopt({}, config, root.string());
    const auto& status = legacy.status();
    check(!legacy.ok() && status.code() == shelf::Status::Code::unsupported &&
              status.message().find((root / "ngram_embedding.safetensors").string()) != std::string::npos &&
              status.message().find("EXL3") != std::string::npos &&
              status.message().find("Ngram4") != std::string::npos &&
              status.message().find("Ngram5") != std::string::npos &&
              status.message().find("ngram_manifest.json") != std::string::npos,
          "TP=1 model rejects EXL3 PLE with the table path and Ngram installation details");
    auto no_ple_config = config;
    no_ple_config.ple.layer_ids.clear();
    auto no_ple = shelf::qwen4::exp::Qwen4ExpModel::adopt({}, no_ple_config, root.string());
    check(no_ple.ok() && !no_ple.value().ple_table(), "model without PLE needs no table");

    const char* profiles[5] = {"ngram4", "ngram5", "mixed", "ngram6", "ngram8"};
    const char* codecs[5] = {"lloyd-row-f16", "lloyd-row-f16", "lloyd-row-f16", "int6-w32-f16", "int8-row-f16"};
    for (int profile = 0; profile < 5; ++profile) {
        nq::Manifest manifest;
        manifest.profile = profiles[profile];
        manifest.codec = codecs[profile];
        manifest.source_model = "test";
        for (std::size_t h = 0; h < 16; ++h) {
            nq::Table t;
            t.id = "head_" + std::to_string(h);
            t.name = t.id;
            t.shard = t.id + ".safetensors";
            t.codes_tensor = t.id + ".codes";
            t.scale_tensor = t.id + ".scale";
            t.layer = 1;
            t.head = h;
            t.ngram_order = 2 + h / 8;
            t.rows = sizes[h];
            t.dim = 160;
            if (profile == 0) t.bits = 4;
            else if (profile == 1) t.bits = 5;
            else if (profile == 2) t.bits = h < 8 ? 4 : 5;
            else if (profile == 3) t.bits = 6;
            else t.bits = 8;
            const bool is_lloyd = (t.bits == 4 || t.bits == 5);
            if (is_lloyd) t.codebook_tensor = t.id + ".codebook";
            if (t.bits == 6) t.group_size = nq::kInt6GroupSize;
            const auto width = nq::row_bytes(t.dim, t.bits).value();
            const auto groups = nq::scale_count(t.dim, t.bits).value();
            std::vector<std::uint8_t> codes(t.rows * width, 0);
            std::vector<std::uint16_t> scales(t.rows * groups, std::bit_cast<std::uint16_t>(_Float16(1)));
            std::vector<std::uint16_t> book;
            if (is_lloyd) {
                std::vector<std::uint8_t> indices(t.dim);
                for (std::size_t r = 0; r < t.rows; ++r) {
                    for (std::size_t j = 0; j < t.dim; ++j)
                        indices[j] = static_cast<std::uint8_t>((h + r + j) % (1u << t.bits));
                    check(nq::pack(indices, t.bits, {codes.data() + r * width, width}).ok(), "pack");
                }
                book.resize(1u << t.bits);
                for (std::size_t i = 0; i < book.size(); ++i)
                    book[i] = std::bit_cast<std::uint16_t>(_Float16(-1.0f + 2.0f * i / (book.size() - 1)));
            } else if (t.bits == 6) {
                std::vector<std::uint8_t> indices(t.dim);
                for (std::size_t r = 0; r < t.rows; ++r) {
                    for (std::size_t g = 0; g < groups; ++g) {
                        const bool zero_blk = ((r + h + g) % 7u == 0u);
                        scales[r * groups + g] = zero_blk ? 0u : std::bit_cast<std::uint16_t>(_Float16(0.25f + 0.1f * g));
                        for (std::size_t j = g * 32u; j < std::min((g + 1u) * 32u, t.dim); ++j) {
                            indices[j] = zero_blk ? 31u : static_cast<std::uint8_t>((h * 5u + r * 3u + j) % 63u);
                        }
                    }
                    check(nq::pack(indices, 6u, {codes.data() + r * width, width}).ok(), "pack6");
                }
            } else {
                for (std::size_t r = 0; r < t.rows; ++r) {
                    const bool zero_row = ((r + h) % 7u == 0u);
                    scales[r] = zero_row ? 0u : std::bit_cast<std::uint16_t>(_Float16(0.5f + 0.05f * (r % 9u)));
                    for (std::size_t j = 0; j < t.dim; ++j) {
                        int q = zero_row ? 0 : (static_cast<int>((h * 11u + r * 7u + j * 3u) % 255u) - 127);
                        codes[r * width + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    }
                }
            }
            auto writer = shelf::io::SafetensorsWriter::create((root / t.shard).string());
            check(writer.ok(), "writer");
            if (!writer.ok()) return 1;
            auto& w = writer.value();
            check(w.plan_tensor(t.codes_tensor, t.bits == 8 ? shelf::io::SType::I8 : shelf::io::SType::U8, {t.rows, width}).ok(), "codes plan");
            if (t.bits == 6) {
                check(w.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows, groups}).ok(), "scale plan6");
            } else {
                check(w.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows}).ok(), "scale plan");
            }
            if (is_lloyd) check(w.plan_tensor(t.codebook_tensor, shelf::io::SType::F16, {book.size()}).ok(), "book plan");
            check(w.write_header().ok(), "header");
            check(w.write_tensor(t.codes_tensor, codes.data(), codes.size()).ok(), "codes write");
            check(w.write_tensor(t.scale_tensor, scales.data(), scales.size() * 2).ok(), "scales write");
            if (is_lloyd) check(w.write_tensor(t.codebook_tensor, book.data(), book.size() * 2).ok(), "book write");
            check(w.finish().ok(), "finish");
            manifest.tables.push_back(t);
        }
        auto json = nq::serialize_manifest(manifest);
        check(json.ok(), "manifest serialize");
        std::ofstream(root / "ngram_manifest.json") << json.value();
        for (const char* cache : {"0", "0.001"}) {
            setenv("SHELF_PLE_HOT_CACHE_GIB", cache, 1);
            unsetenv("SHELF_PLE_PREFAULT");
            auto model = shelf::qwen4::exp::Qwen4ExpModel::adopt({}, config, root.string());
            check(model.ok() && model.value().ple_table(), "TP=1 model loads Ngram PLE");
            if (!model.ok() || !model.value().ple_table()) continue;
            const auto& table = *model.value().ple_table();
            const bool full_resident = (cache[1] != '.');
            check(table.prefaulted() == full_resident,
                  "full resident Ngram PLE prefaults when host RAM allows, hot-cache skips prefault");
            auto rows = table.ngram_rows({1, 2, 3}, 1);
            auto gathered = table.gather_bf16({1, 2, 3}, 1);
            check(rows.ok() && gathered.ok(), "gather");
            if (!rows.ok() || !gathered.ok()) continue;
            for (std::size_t h = 0; h < 16; ++h) {
                auto reader = nq::TableReader::open(root, manifest.tables[h]);
                std::vector<float> direct(160);
                auto local = rows.value()[h] - table.head_offsets()[h];
                check(reader.ok() && reader.value().decode_row(local, direct).ok(), "direct decode");
                for (std::size_t j = 0; j < 160; ++j)
                    check(gathered.value()[h * 160 + j].data == shelf::f32_to_bf16_rne(direct[j]), "bitwise gather");
            }
            check((table.cached_blocks() > 0) == (cache[1] == '.'), "cache path");
            std::uint64_t payload = 0;
            for (const auto& t : manifest.tables) {
                const auto sb = nq::scale_count(t.dim, t.bits).value() * 2u;
                const auto cb_bytes = (t.bits == 4 || t.bits == 5) ? (2u << t.bits) : 0u;
                payload += t.rows * (nq::row_bytes(t.dim, t.bits).value() + sb) + cb_bytes;
            }
            check(table.payload_bytes() == payload, "payload size");
            check(table.host_bytes() <= payload, "host size");
            const std::vector<std::int32_t> history = {9, 5, 1, 2, 3};
            for (const std::size_t count : {2u, 3u}) {
                auto batch = table.gather_bf16(history, count);
                std::vector<shelf::bf16_t> expected;
                for (std::size_t end = history.size() - count + 1; end <= history.size(); ++end) {
                    auto single = table.gather_bf16({history.begin(), history.begin() + end}, 1);
                    check(single.ok(), "single-position gather");
                    if (!single.ok()) break;
                    expected.insert(expected.end(), single.value().begin(), single.value().end());
                }
                check(batch.ok() && expected.size() == count * table.head_count() * table.row_width() &&
                          batch.value().size() == expected.size() &&
                          std::memcmp(batch.value().data(), expected.data(),
                                      expected.size() * sizeof(shelf::bf16_t)) == 0,
                      "batch gather matches consecutive single-position gathers bit for bit");
            }
        }
        setenv("SHELF_PLE_HOT_CACHE_GIB", "0", 1);
        setenv("SHELF_PLE_PREFAULT", "0", 1);
        {
            auto no_prefault_model = shelf::qwen4::exp::Qwen4ExpModel::adopt({}, config, root.string());
            check(no_prefault_model.ok() && no_prefault_model.value().ple_table() &&
                      !no_prefault_model.value().ple_table()->prefaulted(),
                  "SHELF_PLE_PREFAULT=0 disables mmap prefault");
        }
        unsetenv("SHELF_PLE_PREFAULT");
        {
            const auto geometry = shelf::qwen4::make_qwen4_ple_geometry(config).value();
            setenv("SHELF_PLE_DIR", "", 1);
            auto model_table = PleTable::load_shared(root.string(), geometry);
            check(model_table.ok(), "empty PLE directory uses the model");
            const auto missing = root / "missing";
            setenv("SHELF_PLE_DIR", missing.c_str(), 1);
            auto absent = PleTable::load_shared(root.string(), geometry);
            check(!absent.ok() && absent.status().message().find(missing.string()) != std::string::npos,
                  "missing PLE override reports its path with a previous table still live");
            setenv("SHELF_PLE_DIR", root.c_str(), 1);
            check(PleTable::load_shared(missing.string(), geometry).ok(), "separate PLE directory");
            unsetenv("SHELF_PLE_DIR");
        }
        auto bad = manifest;
        bad.tables[0].head = 16;
        std::ofstream(root / "ngram_manifest.json") << nq::serialize_manifest(bad).value();
        auto bad_geometry = shelf::qwen4::make_qwen4_ple_geometry(config);
        check(!bad_geometry.ok() ||
                  !PleTable::load(root.string(), bad_geometry.value()).ok(),
              "reject geometry");
        std::ofstream(root / "ngram_manifest.json") << json.value();
        auto source = shelf::io::SafetensorsReader::open((root / manifest.tables[0].shard).string());
        check(source.ok(), "corrupt source open");
        auto scale_span = source.value().tensor_span(manifest.tables[0].scale_tensor);
        check(scale_span.ok(), "corrupt scale span");
        {
            std::fstream file(root / manifest.tables[0].shard, std::ios::in | std::ios::out | std::ios::binary);
            file.seekp(static_cast<std::streamoff>(scale_span.value().absolute_offset));
            const char invalid_scale[2] = {0, static_cast<char>(0xfc)};
            file.write(invalid_scale, sizeof(invalid_scale));
        }
        auto corrupt = shelf::qwen4::exp::Qwen4ExpModel::adopt({}, config, root.string());
        check(!corrupt.ok() && corrupt.status().code() == shelf::Status::Code::invalid_argument &&
                  corrupt.status().message().find((root / manifest.tables[0].shard).string()) != std::string::npos &&
                  corrupt.status().message().find("invalid scale") != std::string::npos,
              "TP=1 model reports the corrupt Ngram shard and cause");
        std::ofstream(root / "ngram_manifest.json") << "{";
        check(!PleTable::load(root.string(), bad_geometry.value()).ok(),
              "reject corrupt manifest");
    }
    unsetenv("SHELF_PLE_HOT_CACHE_GIB");
    unsetenv("SHELF_PLE_PREFAULT");
    return failures ? 1 : 0;
}
