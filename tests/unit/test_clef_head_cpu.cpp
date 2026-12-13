#include <shelf/models/qwen4/clef/clef_head_config.h>
#include <shelf/models/qwen4/clef/clef_head_cpu.h>
#include <shelf/models/qwen4/clef/clef_head_weights.h>
#include <shelf/models/qwen4/clef/clef_hidden_cache.h>

#include "apps/compute/stdio_request_parse.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace shelf::qwen4::clef;

int fail(const char* expr, int line) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    return 1;
}

#define CHECK(expr) do { if (!(expr)) return fail(#expr, __LINE__); } while (0)

shelf::bf16_t make_bf16(float x) {
    return shelf::bf16_t{shelf::f32_to_bf16_rne(x)};
}

std::vector<shelf::bf16_t> fill_pattern(std::size_t n, float scale, std::uint32_t seed) {
    std::vector<shelf::bf16_t> out(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float v = (static_cast<float>((s >> 8u) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        out[i] = make_bf16(v);
    }
    return out;
}

ClefNormHost make_norm(std::size_t dim, std::uint32_t seed) {
    ClefNormHost n;
    n.weight.resize(dim);
    n.bias.resize(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        n.weight[i] = make_bf16(1.0f + 0.01f * static_cast<float>((i + seed) % 7u));
        n.bias[i] = make_bf16(0.01f * static_cast<float>((i + seed) % 5u) - 0.02f);
    }
    return n;
}

ClefLinearHost make_lin(std::size_t rows, std::size_t cols, std::uint32_t seed) {
    ClefLinearHost l;
    l.weight = fill_pattern(rows * cols, 0.1f, seed);
    l.bias = fill_pattern(rows, 0.05f, seed + 17u);
    return l;
}

int test_config_and_request_validation() {
    ClefHeadConfig cfg{};
    cfg.hidden_size = 2048u;
    cfg.width = 1024u;
    cfg.heads = 16u;
    cfg.feedforward = 4096u;
    cfg.layers = 4u;
    cfg.routing_layers = 2u;
    CHECK(validate_clef_head_config(cfg).ok());
    CHECK(clef_head_expected_tensor_count(cfg) == 122u);
    CHECK(clef_head_weights_bytes(cfg) > 200ull * 1024ull * 1024ull);

    ClefHeadConfig bad = cfg;
    bad.heads = 15u;
    CHECK(!validate_clef_head_config(bad).ok());

    ClefDecideRequest req{};
    req.request_id = 1;
    req.input_ids = {10, 11, 12, 13, 14, 15, 16, 17};
    req.prefix_cache_save_hint = 4u;
    ClefQuestionSpec q{};
    q.type_id = 1u;
    q.question_span = {1u, 3u};
    q.option_spans = {{3u, 5u}, {5u, 7u}};
    req.questions.push_back(q);
    CHECK(validate_clef_decide_request(req, 16u, 100u).ok());

    ClefDecideRequest bad_req = req;
    bad_req.prefix_cache_save_hint = 8u;
    CHECK(!validate_clef_decide_request(bad_req, 16u, 100u).ok());

    bad_req = req;
    bad_req.questions[0].type_id = 3u;
    CHECK(!validate_clef_decide_request(bad_req, 16u, 100u).ok());

    bad_req = req;
    bad_req.questions[0].option_spans[0] = {5u, 5u};
    CHECK(!validate_clef_decide_request(bad_req, 16u, 100u).ok());

    CHECK(!validate_clef_decide_request(req, 4u, 100u).ok());
    bad_req = req;
    bad_req.questions.assign(kClefMaxQuestions, q);
    CHECK(validate_clef_decide_request(bad_req, 16u, 100u).ok());
    bad_req.questions.push_back(q);
    CHECK(!validate_clef_decide_request(bad_req, 16u, 100u).ok());
    bad_req = req;
    bad_req.input_ids.resize(kClefMaxLexTokens + 1u);
    bad_req.questions[0].option_spans = {{0u, kClefMaxLexTokens + 1u}};
    CHECK(!validate_clef_decide_request(bad_req, 0u, 100u).ok());
    bad_req = req;
    bad_req.input_ids.resize(kClefMaxPromptTokens + 1u);
    CHECK(!validate_clef_decide_request(bad_req, UINT32_MAX, 100u).ok());
    bad = cfg;
    bad.feedforward = UINT32_MAX;
    CHECK(!validate_clef_head_config(bad).ok());
    return 0;
}

int test_stdio_parse() {
    nlohmann::json valid = {
        {"op", "clef_decide"},
        {"request_id", 7},
        {"input_ids", {1, 2, 3, 4, 5, 6}},
        {"prefix_cache_save_hint", 2},
        {"questions", {
            {
                {"type_id", 1},
                {"question_span", {1, 2}},
                {"option_spans", {{2, 4}, {4, 6}}},
            }
        }},
    };
    ClefDecideRequest parsed{};
    shelf::app::StdioParseError err{};
    CHECK(shelf::app::parse_stdio_clef_decide(valid, 16u, 100u, parsed, err));
    CHECK(parsed.input_ids.size() == 6u);
    CHECK(parsed.prefix_cache_save_hint == 2u);
    CHECK(parsed.questions.size() == 1u);
    CHECK(parsed.questions[0].option_spans.size() == 2u);

    CHECK(!shelf::app::parse_stdio_clef_decide(valid, 4u, 100u, parsed, err));
    CHECK(err.code == "context_length_exceeded");

    for (const auto id : {-1, 100}) {
        auto bad = valid;
        bad["input_ids"][0] = id;
        CHECK(!shelf::app::parse_stdio_clef_decide(bad, 16u, 100u, parsed, err));
    }
    auto bad = valid;
    bad["questions"][0]["type_id"] = UINT64_MAX;
    CHECK(!shelf::app::parse_stdio_clef_decide(bad, 16u, 100u, parsed, err));
    bad = valid;
    bad["questions"][0]["question_span"] = {4, 4};
    CHECK(!shelf::app::parse_stdio_clef_decide(bad, 16u, 100u, parsed, err));
    bad = valid;
    bad["questions"][0]["option_spans"] = nlohmann::json(kClefMaxOptions + 1u, {1, 2});
    CHECK(!shelf::app::parse_stdio_clef_decide(bad, 16u, 100u, parsed, err));
    nlohmann::json unknown = valid;
    unknown["extra_key"] = 123;
    CHECK(!shelf::app::parse_stdio_clef_decide(unknown, 16u, 100u, parsed, err));
    CHECK(err.code == "invalid_argument");
    return 0;
}

int test_hidden_page_index() {
    std::vector<std::int32_t> tok_a(48);
    std::vector<std::int32_t> tok_b(48);
    for (std::size_t i = 0; i < 48; ++i) {
        tok_a[i] = static_cast<std::int32_t>(100 + i);
        tok_b[i] = static_cast<std::int32_t>(100 + i);
    }
    tok_b[35] = 9999;

    const auto keys_a = compute_clef_page_keys(tok_a, 16u);
    const auto keys_b = compute_clef_page_keys(tok_b, 16u);
    CHECK(keys_a.size() == 3u);
    CHECK(keys_b.size() == 3u);
    CHECK(keys_a[0] == keys_b[0]);
    CHECK(keys_a[1] == keys_b[1]);
    CHECK(!(keys_a[2] == keys_b[2]));

    ClefHiddenPageIndex idx(3u);
    const std::uint32_t s0 = idx.insert_or_touch(keys_a[0]);
    const std::uint32_t s1 = idx.insert_or_touch(keys_a[1]);
    const std::uint32_t s2 = idx.insert_or_touch(keys_a[2]);
    CHECK(s0 != s1 && s1 != s2 && s0 != s2);

    std::vector<std::uint32_t> out;
    CHECK(idx.lookup_prefix(keys_b, 2u, out));
    CHECK(out.size() == 2u && out[0] == s0 && out[1] == s1);
    CHECK(!idx.lookup_prefix(keys_b, 3u, out));

    const std::uint32_t s3 = idx.insert_or_touch(keys_b[2]);
    CHECK(s3 == s2);
    CHECK(idx.lookup_prefix(keys_b, 3u, out));
    CHECK(!idx.lookup_prefix(keys_a, 3u, out));

    idx.clear();
    CHECK(idx.size() == 0u);
    CHECK(!idx.lookup_prefix(keys_b, 1u, out));
    return 0;
}

int test_synthetic_forward() {
    ClefHeadHostWeights w;
    w.config.hidden_size = 32u;
    w.config.width = 16u;
    w.config.heads = 2u;
    w.config.feedforward = 32u;
    w.config.layers = 2u;
    w.config.routing_layers = 1u;

    const std::size_t e = w.config.hidden_size;
    const std::size_t wd = w.config.width;
    const std::size_t ff = w.config.feedforward;

    w.hidden_norm = make_norm(e, 1u);
    w.memory_projection = fill_pattern(wd * e, 0.1f, 2u);
    w.question_projection = fill_pattern(wd * e, 0.1f, 3u);
    w.option_question_projection = fill_pattern(wd * e, 0.1f, 4u);
    w.global_projection = fill_pattern(wd * e, 0.1f, 5u);
    w.option_context_projection = fill_pattern(wd * e, 0.1f, 6u);
    w.option_lexical_projection = fill_pattern(wd * e, 0.1f, 7u);
    w.type_embedding = fill_pattern(kClefTypeCount * wd, 0.1f, 8u);

    w.evidence_layers.resize(1u);
    w.evidence_layers[0].query_norm = make_norm(wd, 10u);
    w.evidence_layers[0].memory_norm = make_norm(wd, 11u);
    w.evidence_layers[0].attn_in_proj = make_lin(3u * wd, wd, 12u);
    w.evidence_layers[0].attn_out_proj = make_lin(wd, wd, 13u);
    w.evidence_layers[0].ff_norm = make_norm(wd, 14u);
    w.evidence_layers[0].ff_0 = make_lin(ff, wd, 15u);
    w.evidence_layers[0].ff_3 = make_lin(wd, ff, 16u);

    w.option_summary_norm = make_norm(wd, 20u);
    w.layers.resize(2u);
    for (std::size_t i = 0; i < 2u; ++i) {
        const std::uint32_t b = static_cast<std::uint32_t>(30u + i * 20u);
        w.layers[i].norm1 = make_norm(wd, b + 0u);
        w.layers[i].self_attn_in_proj = make_lin(3u * wd, wd, b + 1u);
        w.layers[i].self_attn_out_proj = make_lin(wd, wd, b + 2u);
        w.layers[i].norm2 = make_norm(wd, b + 3u);
        w.layers[i].cross_attn_in_proj = make_lin(3u * wd, wd, b + 4u);
        w.layers[i].cross_attn_out_proj = make_lin(wd, wd, b + 5u);
        w.layers[i].norm3 = make_norm(wd, b + 6u);
        w.layers[i].linear1 = make_lin(ff, wd, b + 7u);
        w.layers[i].linear2 = make_lin(wd, ff, b + 8u);
    }
    w.field_norm = make_norm(wd, 80u);
    w.option_norm = make_norm(wd, 81u);
    w.residual_scorer_0 = make_lin(wd, 4u * wd, 82u);
    w.residual_scorer_3 = make_lin(1u, wd, 83u);
    w.prior_logit_scale = 2.296875f;
    w.joint_logit_scale = 2.296875f;
    w.residual_gate = -2.0f;

    const std::uint32_t seq_len = 12u;
    const std::size_t vocab = 32u;
    const auto hidden = fill_pattern(seq_len * e, 0.5f, 100u);
    const auto lm_head = fill_pattern(vocab * e, 0.25f, 200u);

    ClefDecideRequest req{};
    req.input_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    req.questions = {
        ClefQuestionSpec{0u, {1u, 3u}, {{3u, 5u}, {5u, 7u}}},
        ClefQuestionSpec{1u, {7u, 8u}, {{8u, 9u}, {9u, 11u}, {11u, 12u}}},
    };

    auto res = clef_head_forward_cpu(w, hidden.data(), seq_len, lm_head.data(), vocab, req, false);
    CHECK(res.ok());
    CHECK(res.value().size() == 2u);
    CHECK(res.value()[0].size() == 2u);
    CHECK(res.value()[1].size() == 3u);
    for (const auto& row : res.value()) {
        for (float v : row) CHECK(std::isfinite(v));
    }
    return 0;
}

int run_oracle_cli(const std::string& model_dir, const std::string& meta_json_path,
                   const std::string& hidden_bin_path, const std::string& lm_bin_path) {
    auto weights_res = load_clef_head_host_weights(model_dir, 0u);
    if (!weights_res.ok()) {
        std::fprintf(stderr, "load_clef_head_host_weights failed: %s\n",
                     weights_res.status().message().c_str());
        return 2;
    }
    const ClefHeadHostWeights weights = weights_res.release();

    std::ifstream meta_f(meta_json_path);
    if (!meta_f.is_open()) {
        std::fprintf(stderr, "failed to open meta json\n");
        return 2;
    }
    nlohmann::json meta;
    meta_f >> meta;

    const std::uint32_t seq_len = meta.at("seq_len").get<std::uint32_t>();
    const std::size_t vocab_size = meta.at("vocab_size").get<std::size_t>();
    const std::size_t hidden_size = weights.config.hidden_size;

    ClefDecideRequest req{};
    req.input_ids = meta.at("input_ids").get<std::vector<std::int32_t>>();
    for (const auto& qj : meta.at("questions")) {
        ClefQuestionSpec qs{};
        qs.type_id = qj.at("type_id").get<std::uint32_t>();
        qs.question_span.begin = qj.at("question_span")[0].get<std::uint32_t>();
        qs.question_span.end = qj.at("question_span")[1].get<std::uint32_t>();
        for (const auto& osp : qj.at("option_spans")) {
            qs.option_spans.push_back(ClefSpan{osp[0].get<std::uint32_t>(), osp[1].get<std::uint32_t>()});
        }
        req.questions.push_back(std::move(qs));
    }

    std::vector<shelf::bf16_t> hidden(static_cast<std::size_t>(seq_len) * hidden_size);
    std::ifstream hf(hidden_bin_path, std::ios::binary);
    if (!hf.read(reinterpret_cast<char*>(hidden.data()),
                 static_cast<std::streamsize>(hidden.size() * sizeof(shelf::bf16_t)))) {
        std::fprintf(stderr, "failed reading hidden bin\n");
        return 2;
    }

    std::vector<shelf::bf16_t> lm_head(vocab_size * hidden_size);
    std::ifstream lf(lm_bin_path, std::ios::binary);
    if (!lf.read(reinterpret_cast<char*>(lm_head.data()),
                 static_cast<std::streamsize>(lm_head.size() * sizeof(shelf::bf16_t)))) {
        std::fprintf(stderr, "failed reading lm_head bin\n");
        return 2;
    }

    auto res = clef_head_forward_cpu(
        weights, hidden.data(), seq_len, lm_head.data(), vocab_size, req, false);
    if (!res.ok()) {
        std::fprintf(stderr, "clef_head_forward_cpu failed: %s\n",
                     res.status().message().c_str());
        return 2;
    }
    nlohmann::json out = {
        {"logits", res.value()},
        {"prior_logit_scale", weights.prior_logit_scale},
        {"joint_logit_scale", weights.joint_logit_scale},
        {"residual_gate", weights.residual_gate},
    };
    std::cout << out.dump() << '\n';
    return 0;
}

}

int main(int argc, char** argv) {
    if (argc == 6 && std::string(argv[1]) == "--oracle") {
        return run_oracle_cli(argv[2], argv[3], argv[4], argv[5]);
    }
    if (test_config_and_request_validation() != 0) return 1;
    if (test_stdio_parse() != 0) return 1;
    if (test_hidden_page_index() != 0) return 1;
    if (test_synthetic_forward() != 0) return 1;
    return 0;
}
