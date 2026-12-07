#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/io/safetensors_writer.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/config.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/quantization/ngram/ngram.h>
#include <shelf/runtime/ple_prefetch_worker.h>
#include <stdexcept>
#include "support/temp_dir.h"

#include <bit>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace nq = shelf::quantization::ngram;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

std::vector<shelf::bf16_t> sequential(const shelf::qwen_backbone::PleTable& table,
                                      const std::vector<std::int32_t>& prefix,
                                      const std::vector<std::int32_t>& tokens) {
    std::vector<std::int32_t> history(prefix);
    std::vector<shelf::bf16_t> out;
    for (const std::int32_t token : tokens) {
        history.push_back(token);
        auto rows = table.gather_bf16(history, 1u);
        if (!rows.ok()) return {};
        out.insert(out.end(), rows.value().begin(), rows.value().end());
    }
    return out;
}

}

int main() {
    using shelf::qwen_backbone::PleTable;
    using shelf::qwen4::Qwen4TextConfig;

    Qwen4TextConfig config;
    config.vocab_size = 96;
    config.ple.layer_ids = {2};
    config.ple.embed_dim = 2560;
    config.ple.ngram_size = 3;
    config.ple.heads_per_ngram = 8;
    config.ple.ngram_vocab_size_base = 2;

    auto sizes = shelf::qwen4::qwen4_ple_head_vocab_sizes(config).value();
    shelf_test::ScopedTempDir temp_dir("shelf-ple-batch-");
    check(temp_dir.ok(), "create temp dir");
    if (!temp_dir.ok()) return 1;
    const fs::path& root = temp_dir.path();

    nq::Manifest manifest;
    manifest.profile = "ngram4";
    manifest.source_model = "test";
    for (std::size_t h = 0; h < sizes.size(); ++h) {
        nq::Table t;
        t.id = "head_" + std::to_string(h);
        t.name = t.id;
        t.shard = t.id + ".safetensors";
        t.codes_tensor = t.id + ".codes";
        t.scale_tensor = t.id + ".scale";
        t.codebook_tensor = t.id + ".codebook";
        t.layer = 1;
        t.head = h;
        t.ngram_order = 2 + static_cast<int>(h / 8u);
        t.rows = sizes[h];
        t.dim = 160;
        t.bits = 4;
        const auto width = nq::row_bytes(t.dim, t.bits).value();
        std::vector<std::uint8_t> codes(t.rows * width, 0);
        std::vector<std::uint8_t> indices(t.dim);
        for (std::size_t r = 0; r < t.rows; ++r) {
            for (std::size_t j = 0; j < t.dim; ++j)
                indices[j] = static_cast<std::uint8_t>((h + r + j) % 16u);
            check(nq::pack(indices, t.bits, {codes.data() + r * width, width}).ok(),
                  "pack");
        }
        std::vector<std::uint16_t> scales(t.rows,
                                          std::bit_cast<std::uint16_t>(_Float16(1)));
        std::vector<std::uint16_t> book(16);
        for (std::size_t i = 0; i < book.size(); ++i)
            book[i] = std::bit_cast<std::uint16_t>(
                _Float16(-1.0f + 2.0f * static_cast<float>(i) / 15.0f));
        auto writer = shelf::io::SafetensorsWriter::create((root / t.shard).string());
        check(writer.ok(), "writer");
        auto& w = writer.value();
        check(w.plan_tensor(t.codes_tensor, shelf::io::SType::U8,
                            {t.rows, width})
                  .ok(),
              "codes plan");
        check(w.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows}).ok(),
              "scale plan");
        check(w.plan_tensor(t.codebook_tensor, shelf::io::SType::F16, {book.size()})
                  .ok(),
              "book plan");
        check(w.write_header().ok(), "header");
        check(w.write_tensor(t.codes_tensor, codes.data(), codes.size()).ok(),
              "codes write");
        check(w.write_tensor(t.scale_tensor, scales.data(), scales.size() * 2).ok(),
              "scales write");
        check(w.write_tensor(t.codebook_tensor, book.data(), book.size() * 2).ok(),
              "book write");
        check(w.finish().ok(), "finish");
        manifest.tables.push_back(t);
    }
    auto json = nq::serialize_manifest(manifest);
    check(json.ok(), "manifest serialize");
    std::ofstream(root / "ngram_manifest.json") << json.value();

    auto geometry = shelf::qwen4::make_qwen4_ple_geometry(config);
    if (!geometry.ok()) {
        std::printf("geometry: %s\n", geometry.status().message().c_str());
        return 1;
    }
    auto loaded = PleTable::load(root.string(), geometry.value());
    check(loaded.ok(), "table load");
    if (loaded.ok()) {
        const PleTable& table = loaded.value();
        const std::uint32_t width = table.head_count() * table.row_width();
        const std::int32_t eos = config.ple.eos_token_id;
        check(!table.gather_bf16({1}, SIZE_MAX).ok(), "invalid length rejected before allocation");
        std::vector<shelf::bf16_t> short_output(width - 1u);
        check(!table.gather_bf16_into({1}, 1u, short_output).ok(), "short gather buffer rejected");
        struct BatchCase {
            std::vector<std::int32_t> prefix;
            std::vector<std::int32_t> tokens;
        };
        std::vector<std::int32_t> long_tokens(128u);
        for (std::size_t i = 0; i < long_tokens.size(); ++i) {
            long_tokens[i] = (i % 17u == 0u) ? eos : static_cast<std::int32_t>(1u + (i * 7u) % 90u);
        }
        const std::vector<BatchCase> cases = {
            {{1, 2}, {3}},
            {{1, 2, 3}, {4, 5, 6, 7, 8}},
            {{}, {10, 20, eos, 30, 40, 50, 60, 70}},
            {{7, 8, 9}, {}},
            {{5}, {eos, eos, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}},
            {{2, 4}, long_tokens},
        };
        for (std::size_t c = 0; c < cases.size(); ++c) {
            auto got = table.gather_bf16_batch(cases[c].prefix, cases[c].tokens);
            check(got.ok(), "batch gather ok");
            if (!got.ok()) continue;
            check(got.value().size() == cases[c].tokens.size() * width,
                  "batch gather size");
            auto want = sequential(table, cases[c].prefix, cases[c].tokens);
            check(got.value().size() == want.size(), "batch size matches sequential");
            bool bit_equal = got.value().size() == want.size();
            for (std::size_t i = 0; bit_equal && i < want.size(); ++i)
                bit_equal = got.value()[i].data == want[i].data;
            check(bit_equal, "batch gather is bit-identical to sequential gather");
            auto stateless =
                table.gather_bf16_stateless(cases[c].prefix, cases[c].tokens);
            bool wrapper_equal = stateless.ok() &&
                                 stateless.value().size() == got.value().size();
            for (std::size_t i = 0; wrapper_equal && i < got.value().size(); ++i)
                wrapper_equal =
                    stateless.value()[i].data == got.value()[i].data;
            check(wrapper_equal, "stateless wrapper matches batch gather");
        }

        shelf::runtime::ExternalInputStatelessFn stateless_fn =
            [&table](std::span<const std::int32_t> prefix_tail,
                     std::span<const std::int32_t> tokens,
                     std::vector<shelf::bf16_t>& out) {
                std::vector<std::int32_t> tail(prefix_tail.begin(), prefix_tail.end());
                auto rows = table.gather_bf16_stateless(tail, tokens);
                if (!rows.ok()) return rows.status();
                out = std::move(rows.value());
                return shelf::Status::make_ok();
            };
        shelf::runtime::PlePrefetchWorker worker(stateless_fn);
        const std::vector<std::int32_t> prompt_a = {1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<std::int32_t> prompt_b = {9, 10, 11, 12, 13};
        const std::vector<shelf::runtime::PlePrefetchKey> k1{{100u, 3u, 8u}};
        const auto fourgram = shelf::runtime::PlePrefetchWorker::make_item(prompt_a.data(), 4u, 5u, 3u);
        check(fourgram.prefix_tail == std::vector<std::int32_t>{2, 3, 4}, "4-gram retains three prefix tokens");
        worker.submit(k1, {shelf::runtime::PlePrefetchWorker::make_item(prompt_a.data(), 3u, 8u, table.history_tokens())});
        std::vector<shelf::bf16_t> pf1;
        shelf::Status pf_err = shelf::Status::make_ok();
        check(worker.try_take(k1, pf1, pf_err) && pf_err.ok(), "ple worker single take ok");
        const std::vector<std::int32_t> p1{2, 3}, t1{4, 5, 6, 7, 8};
        auto ref1 = table.gather_bf16_stateless(p1, t1);
        bool pf1_eq = ref1.ok() && pf1.size() == ref1.value().size();
        for (std::size_t i = 0; pf1_eq && i < pf1.size(); ++i) pf1_eq = pf1[i].data == ref1.value()[i].data;
        check(pf1_eq, "ple worker single output bit-exact");

        const std::vector<shelf::runtime::PlePrefetchKey> k2{{100u, 0u, 4u}, {200u, 2u, 5u}};
        worker.submit(k2, {
            shelf::runtime::PlePrefetchWorker::make_item(prompt_a.data(), 0u, 4u, table.history_tokens()),
            shelf::runtime::PlePrefetchWorker::make_item(prompt_b.data(), 2u, 5u, table.history_tokens()),
        });
        std::vector<shelf::bf16_t> pf2;
        check(worker.try_take(k2, pf2, pf_err) && pf_err.ok(), "ple worker multi take ok");
        const std::vector<std::int32_t> p2a{}, t2a{1, 2, 3, 4}, p2b{9, 10}, t2b{11, 12, 13};
        auto ref2a = table.gather_bf16_stateless(p2a, t2a);
        auto ref2b = table.gather_bf16_stateless(p2b, t2b);
        bool pf2_eq = ref2a.ok() && ref2b.ok() && pf2.size() == ref2a.value().size() + ref2b.value().size();
        for (std::size_t i = 0; pf2_eq && i < ref2a.value().size(); ++i)
            pf2_eq = pf2[i].data == ref2a.value()[i].data;
        for (std::size_t i = 0; pf2_eq && i < ref2b.value().size(); ++i)
            pf2_eq = pf2[ref2a.value().size() + i].data == ref2b.value()[i].data;
        check(pf2_eq, "ple worker multi output bit-exact");

        worker.submit(k1, {shelf::runtime::PlePrefetchWorker::make_item(prompt_a.data(), 3u, 8u, table.history_tokens())});
        std::vector<shelf::bf16_t> pf_miss;
        check(!worker.try_take(k2, pf_miss, pf_err) && pf_err.ok(), "ple worker key mismatch misses cleanly");
        shelf::runtime::PlePrefetchWorker throwing_worker(
            [](std::span<const int32_t>, std::span<const int32_t>, std::vector<shelf::bf16_t>&) -> shelf::Status {
                throw std::runtime_error("gather failed");
            });
        throwing_worker.submit(k1, {shelf::runtime::PlePrefetchWorker::make_item(prompt_a.data(), 3u, 8u, table.history_tokens())});
        check(!throwing_worker.try_take(k1, pf_miss, pf_err) && !pf_err.ok(), "gather exception returned to caller");
    }

    const auto fp8 = root / "fp8";
    fs::create_directories(fp8);
    config.ple.split_ngram_parts = 1u;
    const auto padded = shelf::qwen4::qwen4_ple_padded_rows(config, 0u);
    auto fp8_geometry = shelf::qwen4::make_qwen4_ple_geometry(config);
    check(fp8_geometry.ok(), "FP8 geometry resolves");
    const std::string prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    const std::string weight = prefix + "shard_0.weight";
    const std::string scale = prefix + "weight_scale";
    check(padded.ok(), "FP8 fixture row count");
    if (padded.ok()) {
        std::vector<uint8_t> packed(padded.value() * 160u, 0x78);
        packed[1] = 0x79;
        packed[2] = 0xfe;
        uint16_t scale_bits = 0x3f80;
        auto writer = shelf::io::SafetensorsWriter::create((fp8 / "weights.safetensors").string());
        check(writer.ok(), "FP8 fixture writer");
        if (writer.ok()) {
            auto& w = writer.value();
            check(w.plan_tensor(weight, shelf::io::SType::F8_E4M3, {padded.value(), 160u}).ok() &&
                  w.plan_tensor(scale, shelf::io::SType::BF16, {1u}).ok() && w.write_header().ok() &&
                  w.write_tensor(weight, packed.data(), packed.size()).ok() &&
                  w.write_tensor(scale, &scale_bits, sizeof(scale_bits)).ok() && w.finish().ok(), "FP8 fixture");
            std::ofstream(fp8 / "model.safetensors.index.json")
                << R"({"weight_map":{")" << weight << R"(":"weights.safetensors",")"
                << scale << R"(":"weights.safetensors"}})";
            auto table = PleTable::load(fp8.string(), fp8_geometry.value());
            check(table.ok(), "legacy FP8 load");
            if (table.ok()) {
                auto row = table.value().decode_row(0);
                check(row.ok() && row.value()[0] == 256 && row.value()[1] == 288 &&
                      row.value()[2] == -448, "finite FP8 values in the highest exponent");
            }
        }
    }

    std::fprintf(stderr, failures == 0 ? "PASS\n" : "FAILURES=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
