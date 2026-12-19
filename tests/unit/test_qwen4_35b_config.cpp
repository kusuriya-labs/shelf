#include "support/qwen4_config_fixture.h"
#include "support/temp_dir.h"
#include <shelf/core/memory/types.h>
#include <shelf/core/memory/arena.h>
#include <shelf/inference/execution/selectors/paged_attention_selector.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/io/safetensors_writer.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/models/common/qwen_hybrid/tensor_parallel_context.h>
#include <shelf/models/qwen4/weights/tp_plan.h>
#include <shelf/models/model_descriptor.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/moe/expert_residency.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/models/qwen4/model/megakernel_eligibility.h>
#include <shelf/models/qwen4/exp/model.h>
#include <shelf/models/qwen4/model/executor_footprint.h>
#include <shelf/models/common/qwen_backbone/ple/input.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/quantization/codec/e4m3.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/manifest/quantized_manifest.h>
#include <shelf/quantization/ngram/ngram.h>
#include <shelf/runtime/graph/primitive_graph.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
namespace nq = shelf::quantization::ngram;
namespace rt = shelf::runtime;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool condition, const char* message) {
    if (condition) {
        ++g_passed;
    } else {
        ++g_failed;
        std::printf("FAIL: %s\n", message);
    }
}

using shelf_test::make_qwen4_35b_config_json;

shelf::weights::MatrixWeight make_matrix(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    return w;
}

shelf::weights::MatrixWeight make_experts(std::uint32_t rows, std::uint32_t cols,
                                          std::uint32_t n_experts) {
    shelf::weights::MatrixWeight w = make_matrix(rows, cols);
    w.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.experts = n_experts;
    w.exl3_ka = 1u;
    return w;
}

shelf::weights::MatrixWeight make_empty_host(std::uint32_t rows, std::uint32_t cols) {
    shelf::weights::MatrixWeight w = make_matrix(rows, cols);
    w.experts = 0u;
    return w;
}

shelf::qwen4::Qwen4HyperConnectionWeights make_hyper(std::uint32_t hc, std::uint32_t lowrank,
                                                            std::uint32_t hidden) {
    const std::uint32_t width = hc * hidden;
    shelf::qwen4::Qwen4HyperConnectionWeights w;
    w.input_mix_down = make_matrix(lowrank, width);
    w.input_mix_up = make_matrix(width, lowrank);
    w.block_inject = make_matrix(hc, width);
    return w;
}

void test_config_and_policy(const fs::path& root) {
    const fs::path model_dir = root / "qwen4_35b_config";
    fs::create_directories(model_dir);
    std::ofstream(model_dir / "config.json") << make_qwen4_35b_config_json();

    auto id_status = shelf::qwen_hybrid::check_config_identity(model_dir.string());
    check(id_status.ok(), "check_config_identity accepts qwen4_moe");

    auto probed = shelf::models::probe_model_dir(model_dir.string());
    check(probed.ok() && probed.value() == shelf::models::ModelFamily::Qwen4Exp,
          "probe_model_dir classifies Qwen4-35B-A3B as Qwen4Exp");

    auto parsed = shelf::qwen4::read_qwen4_text_config(model_dir.string());
    check(parsed.ok(), "read_qwen4exp_text_config parses Qwen4-35B-A3B");
    if (parsed.ok()) {
        const auto& c = parsed.value();
        check(c.vocab_size == 248320u, "vocab_size == 248320");
        check(c.hidden_size == 2048u, "hidden_size == 2048");
        check(c.num_hidden_layers == 40u, "num_hidden_layers == 40");
        check(c.num_attention_heads == 16u && c.num_key_value_heads == 2u &&
                  c.attention_head_dim == 256u,
              "full attention heads (16, 2, 256)");
        check(c.linear_num_key_heads == 16u && c.linear_num_value_heads == 32u &&
                  c.linear_key_head_dim == 128u && c.linear_value_head_dim == 128u,
              "linear attention geometry");
        check(c.ffn.num_experts == 256u && c.ffn.num_experts_per_tok == 8u &&
                  c.ffn.moe_intermediate_size == 512u &&
                  c.ffn.shared_expert_intermediate_size == 512u,
              "MoE 256E top-8 inter=512 shared=512");
        check(c.hc_count == 4u && c.hc_lowrank == 256u, "hc_count=4, hc_lowrank=256");
        check(c.indexer.budget == 2048u && c.indexer.compress_ratio == 4u &&
                  c.indexer.n_heads == 4u && c.indexer.kv_heads == 1u &&
                  c.indexer.head_dim == 128u,
              "QSA indexer geometry");
        check(c.ple.embed_dim == 2048u && c.ple.ngram_size == 3u && c.ple.heads_per_ngram == 8u &&
                  c.ple.split_ngram_parts == 128u && c.ple.layer_ids == std::vector<std::size_t>{2u},
              "PLE embed_dim=2048 head_dim=128 geometry");
        check(c.output_gate_type == "sigmoid", "output_gate_type == sigmoid");
        check(!c.tie_word_embeddings, "tie_word_embeddings == false");
    }

    shelf::models::ModelRuntimeRequest req;
    req.model_dir = model_dir.string();
    req.rope_factor = "auto";
    req.max_seq_len = 1048576u;
    req.mtp = true;
    auto resolved = shelf::models::resolve_model_options(req);
    check(resolved.ok() && resolved.value().model_class == shelf::models::ModelClass::Qwen4Exp,
          "resolve_model_options accepts 1M context on Qwen4-35B-A3B");
    if (resolved.ok()) {
        check(shelf::models::validate_model_runtime_options(req, resolved.value()).ok(),
              "validate_model_runtime_options accepts 1M + MTP");
        check(resolved.value().mtp_drafts == 2u,
              "Qwen4-35B-A3B 1-layer MTP auto-defaults mtp_drafts to 2");
    }
    {
        auto req_explicit = req;
        req_explicit.mtp_drafts = 4u;
        auto res_explicit = shelf::models::resolve_model_options(req_explicit);
        check(res_explicit.ok() && res_explicit.value().mtp_drafts == 4u,
              "explicit mtp_drafts overrides 1-layer auto default");

        const fs::path mtp2_dir = root / "qwen4_2layer_mtp";
        fs::create_directories(mtp2_dir);
        auto j2 = nlohmann::json::parse(make_qwen4_35b_config_json());
        j2["text_config"]["mtp_num_hidden_layers"] = 2;
        j2["text_config"]["mtp"]["num_hidden_layers"] = 2;
        std::ofstream(mtp2_dir / "config.json") << j2.dump();
        auto req_2l = req;
        req_2l.model_dir = mtp2_dir.string();
        req_2l.mtp_drafts = 0u;
        auto res_2l = shelf::models::resolve_model_options(req_2l);
        check(res_2l.ok() && res_2l.value().mtp_drafts == 7u,
              "multi-layer Qwen4 MTP preserves default mtp_drafts == 7");
    }

    {
        const fs::path bad_ple_dir = root / "bad_ple_dim";
        fs::create_directories(bad_ple_dir);
        auto bad_json = nlohmann::json::parse(make_qwen4_35b_config_json());
        bad_json["text_config"]["ple_embed_dim"] = 1281;
        std::ofstream(bad_ple_dir / "config.json") << bad_json.dump();
        auto bad_cfg = shelf::qwen4::read_qwen4_text_config(bad_ple_dir.string());
        check(!bad_cfg.ok() && bad_cfg.status().code() == shelf::Status::Code::invalid_argument,
              "non-divisible ple_embed_dim=1281 is rejected");

        const fs::path q38_dir = root / "qwen38_160";
        fs::create_directories(q38_dir);
        auto q38_json = nlohmann::json::parse(make_qwen4_35b_config_json());
        q38_json["model_type"] = "qwen4_exp";
        q38_json["text_config"]["model_type"] = "qwen4_exp_text";
        q38_json["text_config"]["hidden_size"] = 2560;
        q38_json["text_config"]["ple_embed_dim"] = 2560;
        std::ofstream(q38_dir / "config.json") << q38_json.dump();
        auto q38_cfg = shelf::qwen4::read_qwen4_text_config(q38_dir.string());
        check(q38_cfg.ok() && q38_cfg.value().ple.embed_dim == 2560u &&
                  q38_cfg.value().ple.head_dim == 160u,
              "Qwen3.8-Flash-Next 160-element PLE config has zero regression");
    }

    {
        const fs::path fp8_dir = root / "qwen4_moe_hf_fp8";
        fs::create_directories(fp8_dir);
        auto fp8_json = nlohmann::json::parse(make_qwen4_35b_config_json());
        fp8_json["quantization_config"] = {
            {"quant_method", "fp8"},
            {"weight_block_size", {128, 128}},
        };
        std::ofstream(fp8_dir / "config.json") << fp8_json.dump();
        auto p = shelf::models::probe_model_dir(fp8_dir.string());
        check(p.ok() && p.value() == shelf::models::ModelFamily::Qwen4Moe,
              "HF block FP8 qwen4_moe routes to Qwen4Moe");
        auto cfg = shelf::qwen4::read_qwen4_text_config(fp8_dir.string());
        check(cfg.ok(), "read block FP8 config");
        if (cfg.ok()) {
            for (std::uint32_t rank = 0; rank < 4; ++rank) {
                shelf::qwen4::Qwen4TpPlanRequest request;
                request.tp_size = 4;
                request.tp_rank = rank;
                request.shard_mtp = true;
                request.shard_shared_expert = true;
                auto plan = shelf::qwen4::build_qwen4_tp_plan(cfg.value(), request);
                auto ctx = shelf::qwen_hybrid::make_qwen_hybrid_tensor_parallel_context(
                    cfg.value(), 4, rank, false);
                check(ctx.ok() && ctx.value().local_attention_heads == 4 &&
                          ctx.value().local_key_value_heads == 1, "FP8 TP4 local Q/KV heads");
                check(plan.ok(), "FP8 TP4 plan");
                if (!plan.ok()) continue;
                for (const auto* prefix : {"model.language_model.layers.3.", "mtp.layers.0."}) {
                    for (const auto* suffix : {"self_attn.k_proj.weight", "self_attn.v_proj.weight"}) {
                        const auto& ranges = plan.value().tensors.at(std::string(prefix) + suffix).ranges;
                        check(ranges.size() == 1 && ranges.front().global_offset == (rank / 2) * 256 &&
                                  ranges.front().extent == 256, "FP8 TP4 replicated K/V range");
                    }
                }
            }
            cfg.value().num_key_value_heads = 3;
            check(!shelf::qwen_hybrid::make_qwen_hybrid_tensor_parallel_context(
                      cfg.value(), 4, 0, false).ok(), "reject non-divisible KV replication");
        }
        shelf::models::ModelRuntimeRequest fp8_req;
        fp8_req.model_dir = fp8_dir.string();
        fp8_req.max_seq_len = 1048576u;
        auto fp8_res = shelf::models::resolve_model_options(fp8_req);
        check(fp8_res.ok() && fp8_res.value().model_class == shelf::models::ModelClass::Qwen4Moe,
              "resolve_model_options keeps ModelClass::Qwen4Moe for FP8");
    }

    {
        const fs::path exl3_dir = root / "qwen4_moe_hf_exl3";
        fs::create_directories(exl3_dir);
        auto exl3_json = nlohmann::json::parse(make_qwen4_35b_config_json());
        exl3_json["model_type"] = "qwen4_moe_vision";
        exl3_json["quantization_config"] = {
            {"quant_method", "exl3"},
            {"bits", 4.0},
        };
        std::ofstream(exl3_dir / "config.json") << exl3_json.dump();
        auto p = shelf::models::probe_model_dir(exl3_dir.string());
        check(p.ok() && p.value() == shelf::models::ModelFamily::Qwen4Exp,
              "HF EXL3 qwen4_moe_vision routes to Qwen4Exp");
    }

    {
        const fs::path mxfp4_dir = root / "qwen4_moe_hf_mxfp4";
        fs::create_directories(mxfp4_dir);
        auto mxfp4_json = nlohmann::json::parse(make_qwen4_35b_config_json());
        mxfp4_json["quantization_config"] = {
            {"quant_method", "quark"},
            {"global_quant_config",
             {{"weight",
               {{"dtype", "fp4"},
                {"qscheme", "per_group"},
                {"group_size", 32},
                {"scale_format", "e8m0"},
                {"is_dynamic", false}}}}},
        };
        std::ofstream(mxfp4_dir / "config.json") << mxfp4_json.dump();
        auto p = shelf::models::probe_model_dir(mxfp4_dir.string());
        check(p.ok() && p.value() == shelf::models::ModelFamily::Qwen4Exp,
              "HF Quark MXFP4 qwen4_moe routes to Qwen4Exp");
    }

    {
        const fs::path bundle_fp8 = root / "qwen4_moe_bundle_fp8";
        fs::create_directories(bundle_fp8);
        std::ofstream(bundle_fp8 / "config.json") << make_qwen4_35b_config_json();
        nlohmann::json mf;
        mf["format"] = "shelf-fpx-safetensors";
        mf["format_version"] = 3;
        mf["architecture"] = "qwen4_moe";
        mf["source_dtype"] = "BF16";
        mf["tensors"] = {
            {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
             {{"role", "expert"},
              {"encoding", "fp8_e4m3_block128_f32"},
              {"layout", "fp8_e4m3_row_major_block128_v1"},
              {"logical_shape", {512, 2048}},
              {"k_padded", 2048}}}};
        std::ofstream(bundle_fp8 / "shelf_quantization.json") << mf.dump();
        auto p = shelf::models::probe_model_dir(bundle_fp8.string());
        check(p.ok() && p.value() == shelf::models::ModelFamily::Qwen4Moe,
              "bundle FP8 qwen4_moe routes to Qwen4Moe");

        const fs::path bundle_exl3 = root / "qwen4_moe_bundle_exl3";
        fs::create_directories(bundle_exl3);
        std::ofstream(bundle_exl3 / "config.json") << make_qwen4_35b_config_json();
        mf["tensors"]["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"]["encoding"] =
            "exl3_trellis_mul24_int8";
        mf["tensors"]["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"]["layout"] =
            "exl3_trellis_v1";
        std::ofstream(bundle_exl3 / "shelf_quantization.json") << mf.dump();
        auto p2 = shelf::models::probe_model_dir(bundle_exl3.string());
        check(p2.ok() && p2.value() == shelf::models::ModelFamily::Qwen4Exp,
              "bundle EXL3 qwen4_moe routes to Qwen4Exp");
    }

    {
        auto m_bad_ver = shelf::quantization::manifest::parse_quantized_manifest(
            R"json({"format_version":"4"})json");
        check(!m_bad_ver.ok() &&
                  m_bad_ver.status().code() == shelf::Status::Code::invalid_argument,
              "parse_quantized_manifest rejects string format_version without throwing");

        auto m_bad_tensors = shelf::quantization::manifest::parse_quantized_manifest(
            R"json({"format":"shelf-fpx-safetensors","format_version":4,"tensors":123})json");
        check(!m_bad_tensors.ok() &&
                  m_bad_tensors.status().code() == shelf::Status::Code::invalid_argument,
              "parse_quantized_manifest rejects non-object tensors without throwing");

        const fs::path bad_mf_dir = root / "qwen4_moe_bad_manifest";
        fs::create_directories(bad_mf_dir);
        std::ofstream(bad_mf_dir / "config.json") << make_qwen4_35b_config_json();
        std::ofstream(bad_mf_dir / "shelf_quantization.json")
            << R"json({"format_version":"4"})json";
        auto p_bad_mf = shelf::models::probe_model_dir(bad_mf_dir.string());
        check(!p_bad_mf.ok() &&
                  p_bad_mf.status().code() == shelf::Status::Code::invalid_argument,
              "probe_model_dir rejects corrupted shelf_quantization.json as invalid_argument");

        const fs::path bad_qc_dir = root / "qwen4_moe_bad_qc_string";
        fs::create_directories(bad_qc_dir);
        auto bad_qc_json = nlohmann::json::parse(make_qwen4_35b_config_json());
        bad_qc_json["quantization_config"] = "fp8";
        std::ofstream(bad_qc_dir / "config.json") << bad_qc_json.dump();
        auto p_bad_qc = shelf::models::probe_model_dir(bad_qc_dir.string());
        check(!p_bad_qc.ok() &&
                  p_bad_qc.status().code() == shelf::Status::Code::invalid_argument,
              "probe_model_dir rejects non-object quantization_config instead of misclassifying as Qwen4Exp");
        auto hqc = shelf::quantization::bundle::has_hf_quantization_config(bad_qc_dir.string());
        check(!hqc.ok() && hqc.status().code() == shelf::Status::Code::invalid_argument,
              "has_hf_quantization_config rejects non-object quantization_config");

        const fs::path bad_nested_dir = root / "qwen4_moe_bad_nested_qc";
        fs::create_directories(bad_nested_dir);
        auto bad_nested_json = nlohmann::json::parse(make_qwen4_35b_config_json());
        bad_nested_json["text_config"]["quantization_config"] = 123;
        std::ofstream(bad_nested_dir / "config.json") << bad_nested_json.dump();
        auto p_bad_nested = shelf::models::probe_model_dir(bad_nested_dir.string());
        check(!p_bad_nested.ok() &&
                  p_bad_nested.status().code() == shelf::Status::Code::invalid_argument,
              "probe_model_dir rejects non-object nested text_config.quantization_config");

        const fs::path null_qc_dir = root / "qwen4_moe_null_qc";
        fs::create_directories(null_qc_dir);
        auto null_qc_json = nlohmann::json::parse(make_qwen4_35b_config_json());
        null_qc_json["quantization_config"] = nullptr;
        std::ofstream(null_qc_dir / "config.json") << null_qc_json.dump();
        auto p_null_qc = shelf::models::probe_model_dir(null_qc_dir.string());
        check(p_null_qc.ok() && p_null_qc.value() == shelf::models::ModelFamily::Qwen4Exp,
              "null quantization_config remains unquantized Qwen4Exp");
    }
}

void test_ple_128_ngram_and_fp8_shards(const fs::path& root) {
    shelf::qwen4::Qwen4TextConfig config;
    config.vocab_size = 248320u;
    config.hidden_size = 2048u;
    config.ple.layer_ids = {2u};
    config.ple.embed_dim = 2048u;
    config.ple.ngram_size = 3u;
    config.ple.heads_per_ngram = 8u;
    config.ple.ngram_vocab_size_base = 2u;
    config.ple.make_ngram_vocab_size_divisible_by = 8u;
    config.ple.split_ngram_parts = 4u;
    config.ple.eos_token_id = 248044;

    auto sizes = shelf::qwen4::qwen4_ple_head_vocab_sizes(config).value();
    check(sizes.size() == 16u, "16 ngram heads");

    // 1. Ngram4/5 table with row_width = 128 and PleInputRuntime(hidden = 2048)
    const fs::path ngram_dir = root / "ple_128_ngram";
    fs::create_directories(ngram_dir);
    nq::Manifest manifest;
    manifest.profile = "ngram4";
    manifest.source_model = "Qwen/Qwen4-35B-A3B";
    for (std::size_t h = 0; h < 16u; ++h) {
        nq::Table t;
        t.id = "head_" + std::to_string(h);
        t.name = t.id;
        t.shard = t.id + ".safetensors";
        t.codes_tensor = t.id + ".codes";
        t.scale_tensor = t.id + ".scale";
        t.codebook_tensor = t.id + ".codebook";
        t.layer = 1u;
        t.head = h;
        t.ngram_order = 2u + h / 8u;
        t.rows = sizes[h];
        t.dim = 128u;
        t.bits = 4u;
        const auto width = nq::row_bytes(t.dim, t.bits).value();
        std::vector<std::uint8_t> codes(t.rows * width, 0);
        std::vector<std::uint8_t> indices(t.dim);
        for (std::size_t r = 0; r < t.rows; ++r) {
            for (std::size_t j = 0; j < t.dim; ++j)
                indices[j] = static_cast<std::uint8_t>((h * 3u + r + j) % 16u);
            check(nq::pack(indices, t.bits, {codes.data() + r * width, width}).ok(),
                  "pack ple-128 ngram4 row");
        }
        std::vector<std::uint16_t> scales(t.rows, std::bit_cast<std::uint16_t>(_Float16(1)));
        std::vector<std::uint16_t> book(16u);
        for (std::size_t i = 0; i < 16u; ++i) {
            book[i] = std::bit_cast<std::uint16_t>(_Float16(-1.0f + 2.0f * i / 15.0f));
        }
        auto writer = shelf::io::SafetensorsWriter::create((ngram_dir / t.shard).string());
        check(writer.ok(), "create ngram safetensors");
        auto& w = writer.value();
        check(w.plan_tensor(t.codes_tensor, shelf::io::SType::U8, {t.rows, width}).ok(), "codes");
        check(w.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows}).ok(), "scale");
        check(w.plan_tensor(t.codebook_tensor, shelf::io::SType::F16, {16u}).ok(), "book");
        check(w.write_header().ok(), "header");
        check(w.write_tensor(t.codes_tensor, codes.data(), codes.size()).ok(), "wcodes");
        check(w.write_tensor(t.scale_tensor, scales.data(), scales.size() * 2u).ok(), "wscale");
        check(w.write_tensor(t.codebook_tensor, book.data(), book.size() * 2u).ok(), "wbook");
        check(w.finish().ok(), "finish");
        manifest.tables.push_back(t);
    }
    std::ofstream(ngram_dir / "ngram_manifest.json") << nq::serialize_manifest(manifest).value();

    setenv("SHELF_PLE_HOT_CACHE_GIB", "0.001", 1);
    auto model_res = shelf::qwen4::exp::Qwen4ExpModel::adopt({}, config, ngram_dir.string());
    check(model_res.ok() && model_res.value().ple_table(), "adopt Ngram PLE head_dim=128");
    if (model_res.ok() && model_res.value().ple_table()) {
        const auto& table = *model_res.value().ple_table();
        check(table.row_width() == 128u && table.head_count() == 16u,
              "PleTable row_width == 128, head_count == 16");
        auto rt_ple = shelf::qwen_backbone::PleInputRuntime::create(model_res.value().ple_table(), 2048u);
        const std::vector<std::int32_t> tokens = {10, 20};
        shelf::state::PagedSequenceState seq{};
        seq.slot = 0u;
        seq.position = 0u;
        shelf::scheduling::ScheduledRequest req{};
        req.sequence = &seq;
        req.handle.slot = 0u;
        req.token_begin = 0u;
        req.num_tokens = 2u;
        shelf::scheduling::ScheduledBatch batch;
        batch.token_ids = tokens.data();
        batch.token_ids_location = shelf::scheduling::TokenIdsLocation::Host;
        batch.requests = {&req, 1u};
        batch.num_tokens = 2u;
        batch.num_requests = 1u;
        std::vector<shelf::bf16_t> out;
        auto prep = rt_ple->prepare(batch, out);
        check(prep.ok() && out.size() == 2u * 2048u,
              "PleInputRuntime::prepare produces 2 * 2048 BF16 elements");
        auto direct = table.gather_bf16({10, 20}, 2u);
        check(direct.ok() && direct.value().size() == out.size() &&
                  std::memcmp(direct.value().data(), out.data(), out.size() * sizeof(shelf::bf16_t)) ==
                      0,
              "PleInputRuntime matches PleTable::gather_bf16 bitwise for row_width=128");
    }
    unsetenv("SHELF_PLE_HOT_CACHE_GIB");

    // 2. FP8 E4M3 sharded index table with row_width = 128 (split_ngram_parts = 4)
    const fs::path fp8_dir = root / "ple_128_fp8";
    fs::create_directories(fp8_dir);
    const std::size_t padded_rows = shelf::qwen4::qwen4_ple_padded_rows(config).value();
    const std::size_t shard_rows = padded_rows / 4u;
    check(shard_rows * 4u == padded_rows, "padded_rows divides split_ngram_parts");
    const std::string shard_file = "ple_fp8.safetensors";
    auto wres = shelf::io::SafetensorsWriter::create((fp8_dir / shard_file).string());
    check(wres.ok(), "create fp8 ple shard writer");
    auto& w = wres.value();
    nlohmann::json weight_map = nlohmann::json::object();
    const std::string prefix = "model.language_model.layers.1.ple.ple_embedding.";
    const std::string scale_name = prefix + "ngram_embedding.weight_scale";
    check(w.plan_tensor(scale_name, shelf::io::SType::BF16, {1}).ok(), "plan fp8 scale");
    weight_map[scale_name] = shard_file;
    std::vector<std::string> shard_names;
    for (std::uint32_t s = 0; s < 4u; ++s) {
        std::string sname = prefix + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
        shard_names.push_back(sname);
        weight_map[sname] = shard_file;
        check(w.plan_tensor(sname, shelf::io::SType::F8_E4M3, {shard_rows, 128u}).ok(),
              "plan fp8 shard [rows, 128]");
    }
    check(w.write_header().ok(), "write fp8 header");
    const std::uint16_t bf16_one = shelf::f32_to_bf16_rne(1.0f);
    check(w.write_tensor(scale_name, &bf16_one, sizeof(bf16_one)).ok(), "write fp8 scale");
    const std::uint8_t fp8_half = 0x30u;  // E4M3: 2^(6-7) * 1.0 = 0.5f
    std::vector<std::uint8_t> fp8_buf(shard_rows * 128u, fp8_half);
    for (const auto& sname : shard_names) {
        check(w.write_tensor(sname, fp8_buf.data(), fp8_buf.size()).ok(), "write fp8 shard");
    }
    check(w.finish().ok(), "finish fp8 ple");
    std::ofstream(fp8_dir / "model.safetensors.index.json")
        << nlohmann::json{{"weight_map", weight_map}}.dump();

    const auto fp8_geometry = shelf::qwen4::make_qwen4_ple_geometry(config);
    check(fp8_geometry.ok(), "make_qwen4_ple_geometry");
    auto fp8_table = shelf::qwen_backbone::PleTable::load(fp8_dir.string(),
                                                          fp8_geometry.value());
    check(fp8_table.ok(), "PleTable::load loads row_width=128 FP8 shards");
    if (fp8_table.ok()) {
        check(fp8_table.value().row_width() == 128u, "FP8 table row_width == 128");
        auto row0 = fp8_table.value().decode_row(0u, false);
        check(row0.ok() && row0.value().size() == 128u && row0.value()[0] == 0.5f,
              "FP8 decode_row decodes 128 elements");
    }
}

void test_qwen4_35b_full_lowering_and_mtp() {
    shelf::qwen4::Qwen4TextConfig config;
    config.vocab_size = 248320u;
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
    for (std::size_t i = 0; i < 40u; ++i) config.layer_types[i] = (i % 4u == 3u) ? 1 : 0;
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

    const std::uint32_t H = 2048u;
    const std::uint32_t W = 4u * H;  // 8192
    const std::uint32_t gdn_key = 16u * 128u;
    const std::uint32_t gdn_val = 32u * 128u;
    const std::uint32_t gdn_conv = 2u * gdn_key + gdn_val;  // 8192
    const std::uint32_t q_feat = 16u * 256u;                // 4096
    const std::uint32_t kv_feat = 2u * 256u;                // 512

    shelf::qwen4::exp::Qwen4ExpRankWeights weights;
    weights.embed_tokens = make_matrix(248320u, H);
    weights.lm_head = make_matrix(248320u, H);
    weights.mixer = make_hyper(4u, 256u, H);
    weights.layers.resize(40u);
    weights.ffn.resize(40u);
    for (std::uint32_t li = 0; li < 40u; ++li) {
        auto& l = weights.layers[li];
        l.attn_hyper_connection = make_hyper(4u, 256u, H);
        l.mlp_hyper_connection = make_hyper(4u, 256u, H);
        l.attention.is_gdn = (li % 4u) != 3u;
        if (l.attention.is_gdn) {
            l.attention.in_proj_qkv = make_matrix(gdn_conv, H);
            l.attention.in_proj_z = make_matrix(gdn_val, H);
            l.attention.in_proj_b = make_matrix(32u, H);
            l.attention.in_proj_a = make_matrix(32u, H);
            l.attention.out_proj = make_matrix(H, gdn_val);
        } else {
            l.attention.q_proj = make_matrix(2u * q_feat, H);
            l.attention.k_proj = make_matrix(kv_feat, H);
            l.attention.v_proj = make_matrix(kv_feat, H);
            l.attention.o_proj = make_matrix(H, q_feat);
            l.attention.index_qk_proj = make_matrix(5u * 128u, H);
        }
        auto& f = weights.ffn[li];
        f.router = make_matrix(256u, H);
        f.shared_gate = make_matrix(1u, H);
        f.shared_gate_proj = make_matrix(512u, H);
        f.shared_up_proj = make_matrix(512u, H);
        f.shared_down_proj = make_matrix(H, 512u);
        f.gate_experts = make_experts(512u, H, 256u);
        f.up_experts = make_experts(512u, H, 256u);
        f.down_experts = make_experts(H, 512u, 256u);
        f.num_experts = 256u;
        f.gate_experts_host = make_empty_host(512u, H);
        f.up_experts_host = make_empty_host(512u, H);
        f.down_experts_host = make_empty_host(H, 512u);
        if (config.layer_has_ple(li)) {
            l.ple.present = true;
            l.ple.key_proj = make_matrix(W, H);
            l.ple.value_proj = make_matrix(H, H);
        }
    }

    // MTP full-attention layer
    weights.mtp.present = true;
    weights.mtp.fc_hidden = make_matrix(H, H);
    weights.mtp.fc_embedding = make_matrix(H, H);
    weights.mtp.mixer = make_hyper(4u, 256u, H);
    weights.mtp.layer.attn_hyper_connection = make_hyper(4u, 256u, H);
    weights.mtp.layer.mlp_hyper_connection = make_hyper(4u, 256u, H);
    weights.mtp.layer.attention.is_gdn = false;
    weights.mtp.layer.attention.q_proj = make_matrix(2u * q_feat, H);
    weights.mtp.layer.attention.k_proj = make_matrix(kv_feat, H);
    weights.mtp.layer.attention.v_proj = make_matrix(kv_feat, H);
    weights.mtp.layer.attention.o_proj = make_matrix(H, q_feat);
    weights.mtp.layer.attention.index_qk_proj = make_matrix(5u * 128u, H);
    weights.mtp_ffn = weights.ffn[3];

    shelf::qwen4::Qwen4LowerOptions opts;
    opts.max_context_tokens = 1048576u;
    auto lowered = shelf::qwen4::lower_qwen4_to_primitives(config, weights, opts);
    check(lowered.ok(), "lower 40-layer Qwen4-35B-A3B trunk at 1M context");
    if (lowered.ok()) {
        check(rt::validate_primitive_graph(lowered.value().graph).ok(),
              "40-layer Qwen4-35B-A3B primitive graph validates");
        check(lowered.value().graph.external_inputs.size() == 2u,
              "trunk has 2 external inputs (tokens + PLE rows)");
    }

    auto mtp_lowered = shelf::qwen4::lower_qwen4_mtp_to_primitives(config, weights, opts);
    check(mtp_lowered.ok(), "lower Qwen4-35B-A3B MTP head");
    if (mtp_lowered.ok()) {
        check(rt::validate_primitive_graph(mtp_lowered.value().graph).ok(),
              "MTP primitive graph validates");
    }

    auto offloaded = weights;
    offloaded.host_experts = 2u;
    offloaded.vram_experts = config.ffn.num_experts - 2u;
    std::vector<std::uint8_t> host_codes(64u, 0u);
    std::vector<std::uint16_t> host_meta(64u, 0u);
    const auto make_host_plane = [&](auto& vram, auto& host, std::uint32_t rows,
                                     std::uint32_t cols) {
        vram.experts = offloaded.vram_experts;
        host = make_experts(rows, cols, 2u);
        host.host_resident = true;
        host.host_codes = host_codes.data();
        host.host_exl3_suh = host_meta.data();
        host.host_exl3_svh = host_meta.data();
        host.host_exl3_marker = host_meta.data();
    };
    make_host_plane(offloaded.mtp_ffn.gate_experts, offloaded.mtp_ffn.gate_experts_host,
                    offloaded.mtp_ffn.gate_experts.rows, offloaded.mtp_ffn.gate_experts.cols);
    make_host_plane(offloaded.mtp_ffn.up_experts, offloaded.mtp_ffn.up_experts_host,
                    offloaded.mtp_ffn.up_experts.rows, offloaded.mtp_ffn.up_experts.cols);
    make_host_plane(offloaded.mtp_ffn.down_experts, offloaded.mtp_ffn.down_experts_host,
                    offloaded.mtp_ffn.down_experts.rows, offloaded.mtp_ffn.down_experts.cols);

    const auto check_offloaded = [&](bool mtp_only, std::size_t rows) {
        auto w = offloaded;
        w.mtp_only = mtp_only;
        const std::size_t experts = config.ffn.num_experts;
        std::vector<std::int32_t> slots(rows * experts, 0);
        std::vector<std::int32_t> freq(rows * experts, 0);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t expert = 0; expert < experts; ++expert) {
                slots[row * experts + expert] = expert < w.vram_experts
                    ? static_cast<std::int32_t>(expert)
                    : -1 - static_cast<std::int32_t>(expert - w.vram_experts);
            }
        }
        auto slot_view = shelf::gpu::GpuArena::make_view(
            slots.data(), slots.size() * sizeof(slots[0]), -1);
        auto freq_view = shelf::gpu::GpuArena::make_view(
            freq.data(), freq.size() * sizeof(freq[0]), -1);
        auto slot_tensor = shelf::gpu::Tensor::create<std::int32_t>(
            slot_view, {rows, experts}, {experts, 1u});
        auto freq_tensor = shelf::gpu::Tensor::create<std::int32_t>(
            freq_view, {rows, experts}, {experts, 1u});
        check(slot_tensor.ok() && freq_tensor.ok(), "CPU host tensor fixtures");
        if (!slot_tensor.ok() || !freq_tensor.ok()) return;
        w.expert_slot_map = slot_tensor.release();
        w.expert_route_freq = freq_tensor.release();
        auto lowered_offloaded = shelf::qwen4::lower_qwen4_mtp_to_primitives(
            config, w, opts);
        check(lowered_offloaded.ok(), "MTP host expert lowering");
        if (!lowered_offloaded.ok()) return;
        const auto& parameters = lowered_offloaded.value().parameters;
        const std::size_t map_row = mtp_only ? 0u : config.num_hidden_layers;
        const void* expected_slots =
            w.expert_slot_map.data<std::int32_t>() + map_row * experts;
        const void* expected_freq =
            w.expert_route_freq.data<std::int32_t>() + map_row * experts;
        std::size_t host_projections = 0u;
        bool router_binding = false;
        for (const auto& node : lowered_offloaded.value().graph.nodes) {
            const auto kind = rt::primitive_kind_of(node.node);
            if (kind == rt::PrimitiveKind::MOE_GROUPED_LINEAR) {
                const auto& linear = std::get<rt::MoeGroupedLinearNode>(node.node);
                if (linear.host_weight_index != UINT32_MAX) ++host_projections;
            }
            if (kind == rt::PrimitiveKind::MOE_ROUTER) {
                const auto& route = std::get<rt::MoeRouterNode>(node.node);
                if (route.slot_map_parameter_index < parameters.size() &&
                    route.route_freq_parameter_index < parameters.size()) {
                    router_binding =
                        parameters[route.slot_map_parameter_index].device_ptr == expected_slots &&
                        parameters[route.route_freq_parameter_index].device_ptr == expected_freq &&
                        parameters[route.slot_map_parameter_index].elements == experts &&
                        parameters[route.route_freq_parameter_index].elements == experts;
                }
            }
        }
        check(host_projections == 3u, "MTP gate/up/down host planes are bound");
        check(router_binding, "MTP slot map and route frequency use the dedicated row");
        check(rt::validate_primitive_graph(lowered_offloaded.value().graph).ok(),
              "MTP host expert graph validates");
        const auto residency = shelf::qwen4::expert_residency(w);
        check(residency.layers.size() == rows, "MTP residency rows match the slot map");
        check(!residency.layers.empty() &&
                  residency.layers.back().planes[0].vram == &w.mtp_ffn.gate_experts,
              "MTP residency includes the draft expert planes");
    };
    check_offloaded(false, config.num_hidden_layers + 1u);
    check_offloaded(true, 1u);

    // Check R9700 32 GB VRAM memory plan: 4.0 bpw full 256E weights + rotg4 KV up to 1M + states
    constexpr std::uint64_t kR9700Vram = 32ull * 1024ull * 1024ull * 1024ull;
    // Active/MoE weight count ~35B params -> at 4.0 bpw (~0.52 B/param with EXL3 metadata/head),
    // compute exact parameter count from dimensions:
    const std::uint64_t routed_elems_per_layer = 256ull * 3ull * 512ull * 2048ull;  // 805.3M
    const std::uint64_t total_routed_bytes_4bpw =
        40ull * ((routed_elems_per_layer * 4u) / 8u + 4096ull);  // ~16.11 GB
    const std::uint64_t gdn_elems_per_layer =
        8192ull * 2048u + 4096ull * 2048u + 2048ull * 4096u + 64ull * 2048u;
    const std::uint64_t qsa_elems_per_layer =
        8192ull * 2048u + 512ull * 2048u * 2u + 2048ull * 4096u + 640ull * 2048u;
    const std::uint64_t shared_hc_elems_per_layer =
        3ull * 512ull * 2048u + 256ull * 2048u + 2ull * (256ull * 8192u * 2u + 4ull * 8192u);
    const std::uint64_t dense_bytes_4bpw =
        ((30ull * gdn_elems_per_layer + 10ull * qsa_elems_per_layer +
          40ull * shared_hc_elems_per_layer + 248320ull * 2048u) *
         4ull) /
        8u;

    shelf::kernel::RotG4KVCacheFormat k4v4{4, 4, 16};
    shelf::kernel::RotG4KVCacheFormat k5v4{5, 4, 16};
    const std::uint32_t pages_1m = 1048576u / 16u;
    const std::uint64_t kv_1m_k4v4 =
        static_cast<std::uint64_t>(pages_1m) *
        shelf::state::PagedKVPool::page_bytes(
            16u, 10u, 2u, 256u, shelf::kernel::KVCacheDType::ROTG4, k4v4);
    const std::uint64_t kv_1m_k5v4 =
        static_cast<std::uint64_t>(pages_1m) *
        shelf::state::PagedKVPool::page_bytes(
            16u, 10u, 2u, 256u, shelf::kernel::KVCacheDType::ROTG4, k5v4);
    const std::uint64_t gdn_state_bytes =
        30ull * (32ull * 128ull * 128ull * sizeof(float) + 3ull * 8192ull * 2ull);
    const std::uint64_t qsa_state_bytes = 10ull * (1048576ull / 4ull) * 128ull * 2ull;
    const std::uint64_t total_vram_1m_k4v4 =
        total_routed_bytes_4bpw + dense_bytes_4bpw + kv_1m_k4v4 + gdn_state_bytes + qsa_state_bytes;
    const std::uint64_t total_vram_1m_k5v4 =
        total_routed_bytes_4bpw + dense_bytes_4bpw + kv_1m_k5v4 + gdn_state_bytes + qsa_state_bytes;

    std::printf("R9700 32GiB budget check: weights4bpw=%.2f GiB, kv1M(k4v4)=%.2f GiB, "
                "kv1M(k5v4)=%.2f GiB, total(k5v4)=%.2f GiB\n",
                (total_routed_bytes_4bpw + dense_bytes_4bpw) / double(1ull << 30),
                kv_1m_k4v4 / double(1ull << 30), kv_1m_k5v4 / double(1ull << 30),
                total_vram_1m_k5v4 / double(1ull << 30));
    check(total_vram_1m_k4v4 < kR9700Vram && total_vram_1m_k5v4 < kR9700Vram,
          "all 256 experts in VRAM + 1M ROTG4 k4v4/k5v4 KV + GDN/QSA state fits on 32 GiB R9700");

    // Selector contract up to 1M context on ROTG4 (TP=1 16/2, TP=2 8/1)
    auto sel_tp1 = shelf::execution::select_paged_attention_implementation(
        shelf::execution::PagedAttentionSelectorInput{
            .kv_dtype = shelf::kernel::KVCacheDType::ROTG4,
            .output_dtype = rt::ValueDType::F32,
            .rows = 1u,
            .q_heads = 16u,
            .kv_heads = 2u,
            .head_dim = 256u,
            .page_tokens = 16u,
            .max_visible_tokens = 1048576u,
        });
    auto sel_tp2 = shelf::execution::select_paged_attention_implementation(
        shelf::execution::PagedAttentionSelectorInput{
            .kv_dtype = shelf::kernel::KVCacheDType::ROTG4,
            .output_dtype = rt::ValueDType::F32,
            .rows = 1u,
            .q_heads = 8u,
            .kv_heads = 1u,
            .head_dim = 256u,
            .page_tokens = 16u,
            .max_visible_tokens = 1048576u,
        });
    check(sel_tp1 == shelf::execution::PagedAttentionImplementation::Optimized &&
              sel_tp2 == shelf::execution::PagedAttentionImplementation::Optimized,
          "PagedAttentionSelector picks Optimized for ROTG4 up to 1M context");

    check(shelf::qwen4::qwen4_35b_megakernel_capable(config, weights),
          "EXL3-INT8 Qwen4-35B-A3B weights are megakernel capable");
    {
        auto i8_embed_weights = weights;
        i8_embed_weights.embed_tokens.encoding = shelf::weights::MatrixEncoding::Int8W32;
        check(shelf::qwen4::qwen4_35b_megakernel_capable(config, i8_embed_weights),
              "Int8W32 embed_tokens is megakernel capable");
    }
    {
        auto i8_lm_head_weights = weights;
        i8_lm_head_weights.lm_head.encoding = shelf::weights::MatrixEncoding::Int8W32;
        const char* master_key = "SHELF_MCU";
        const char* prior_master = std::getenv(master_key);
        const std::string saved_master = prior_master ? prior_master : "";
        const char* key = "SHELF_MCU_BATCH_DECODE";
        const char* prior = std::getenv(key);
        const std::string saved = prior ? prior : "";
        setenv(master_key, "0", 1);
        unsetenv(key);
        check(!shelf::qwen4::qwen4_35b_megakernel_capable(config, i8_lm_head_weights),
              "Int8W32 lm_head off when SHELF_MCU=0");
        setenv(key, "0", 1);
        check(!shelf::qwen4::qwen4_35b_megakernel_capable(config, i8_lm_head_weights),
              "Int8W32 lm_head explicit off");
        setenv(key, "1", 1);
        check(shelf::qwen4::qwen4_35b_megakernel_capable(config, i8_lm_head_weights),
              "Int8W32 lm_head opt-in");
        if (prior) setenv(key, saved.c_str(), 1);
        else unsetenv(key);
        if (prior_master) setenv(master_key, saved_master.c_str(), 1);
        else unsetenv(master_key);
    }
    {
        auto fp8_weights = weights;
        for (auto& ffn : fp8_weights.ffn) {
            ffn.gate_experts.encoding = shelf::weights::MatrixEncoding::Fp8Finegrained;
        }
        check(!shelf::qwen4::qwen4_35b_megakernel_capable(config, fp8_weights),
              "FP8 expert plane is not megakernel capable");
    }
    {
        auto mxfp4_weights = weights;
        for (auto& ffn : mxfp4_weights.ffn) {
            ffn.up_experts.encoding = shelf::weights::MatrixEncoding::Mxfp4;
        }
        check(!shelf::qwen4::qwen4_35b_megakernel_capable(config, mxfp4_weights),
              "MXFP4 expert plane is not megakernel capable");
    }
    {
        auto other_shape = config;
        other_shape.hidden_size = 2560u;
        check(!shelf::qwen4::qwen4_35b_megakernel_capable(other_shape, weights),
              "a non-35B geometry is not megakernel capable");
    }

    {
        shelf::qwen4::Qwen4TextConfig fn_cfg = config;
        fn_cfg.hidden_size = 2560u;
        fn_cfg.num_hidden_layers = 48u;
        fn_cfg.hc_count = 4u;
        fn_cfg.hc_lowrank = 320u;
        fn_cfg.ffn.num_experts = 512u;
        fn_cfg.ffn.num_experts_per_tok = 10u;
        fn_cfg.ffn.moe_intermediate_size = 640u;
        fn_cfg.ffn.shared_expert_intermediate_size = 640u;
        fn_cfg.linear_num_key_heads = 16u;
        fn_cfg.linear_num_value_heads = 48u;
        fn_cfg.linear_key_head_dim = 128u;
        fn_cfg.linear_value_head_dim = 128u;
        fn_cfg.num_attention_heads = 24u;
        fn_cfg.num_key_value_heads = 2u;
        fn_cfg.attention_head_dim = 256u;

        shelf::qwen4::moe::Qwen4MoeRankWeights fn_w{};
        fn_w.embed_tokens.encoding = shelf::weights::MatrixEncoding::Int8W32;
        fn_w.lm_head.encoding = shelf::weights::MatrixEncoding::Exl3;
        fn_w.layers.resize(48u);
        fn_w.ffn.resize(48u);
        for (auto& f : fn_w.ffn) {
            f.num_experts = 512u;
            f.router.encoding = shelf::weights::MatrixEncoding::Bf16;
            f.gate_experts.encoding = shelf::weights::MatrixEncoding::Exl3;
            f.up_experts.encoding = shelf::weights::MatrixEncoding::Exl3;
            f.down_experts.encoding = shelf::weights::MatrixEncoding::Exl3;
        }
        check(shelf::qwen4::qwen4_flashnext_megakernel_capable(fn_cfg, fn_w),
              "EXL3-INT8 Qwen3.8-Flash-Next weights are flashnext megakernel capable");
        check(!shelf::qwen4::qwen4_35b_megakernel_capable(fn_cfg, fn_w),
              "Qwen3.8-Flash-Next is not matched by 35B capability");
        check(!shelf::qwen4::qwen4_flashnext_megakernel_capable(config, weights),
              "Qwen4-35B-A3B is not matched by flashnext capability");
        auto bad_heads = fn_cfg;
        bad_heads.linear_num_value_heads = 32u;
        check(!shelf::qwen4::qwen4_flashnext_megakernel_capable(bad_heads, fn_w),
              "mismatched GDN value heads rejected by flashnext capability");
    }
}

}  // namespace

int main() {
    shelf_test::ScopedTempDir temp_dir("shelf-qwen4-35b-test-");
    if (!temp_dir.ok()) {
        std::printf("FAIL mkdtemp\n");
        return 1;
    }
    const fs::path& root = temp_dir.path();

    test_config_and_policy(root);
    test_ple_128_ngram_and_fp8_shards(root);
    test_qwen4_35b_full_lowering_and_mtp();

    std::printf("%s (%d passed, %d failed)\n", g_failed == 0 ? "PASS" : "FAIL", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
