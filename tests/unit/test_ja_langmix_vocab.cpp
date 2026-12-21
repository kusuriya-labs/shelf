#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/components/sampling/ja_langmix_tables.h>
#include "support/temp_dir.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) ++g_fail;
    std::printf("  [%-56s] %s\n", msg, cond ? "PASS" : "FAIL");
}

void test_token_classification() {
    using shelf::runtime::LangMixTokenClass;
    using shelf::runtime::classify_ja_langmix_token_bytes;

    for (const char* s : {"\xE5\x9B\xBD", "\xE5\xAD\xA6", "\xE5\xA4\x89",
                          "\xE5\xBA\x83", "\xE7\xAB\x9C", "\xE5\x89\xA3",
                          "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E",
                          "\xE5\x89\x9D", "\xE5\xA1\xA1", "\xE9\xA0\xB0",
                          "\xF0\xA0\xAE\x9F", "\xE7\x98\xA6", "\xE7\xB9\xAB",
                          "\xE9\xBA\xB5", "\xE5\x80\xB6",
                          "\xE3\x81\x82", "\xE3\x82\xAB",
                          "\xE3\x80\x85", "\xE3\x83\xBC"}) {
        check(classify_ja_langmix_token_bytes(s) == LangMixTokenClass::JisJa, s);
    }

    for (const char* s : {"\xE8\xBF\x99", "\xE4\xB8\xBA", "\xE4\xBB\xAC",
                          "\xE8\xAF\xB4", "\xE5\xAF\xB9", "\xE7\xBB\x8F",
                          "\xE5\x8F\xAF\xE8\xA7\x81", "\xE9\x97\xAE\xE9\xA2\x98"}) {
        check(classify_ja_langmix_token_bytes(s) == LangMixTokenClass::NonJisHanzi, s);
    }

    const auto& tokens = shelf::runtime::detail::kPureChineseTokens;
    for (const auto token : tokens) {
        check(classify_ja_langmix_token_bytes(token) == LangMixTokenClass::NonJisHanzi, token.data());
    }
    for (const auto token : {tokens.front(), tokens.back()}) {
        check(classify_ja_langmix_token_bytes(" " + std::string(token) + "\t") ==
              LangMixTokenClass::NonJisHanzi, "trim whitespace at both dictionary boundaries");
        check(classify_ja_langmix_token_bytes(std::string(token) + "\xff") ==
              LangMixTokenClass::Neutral, "malformed tail cannot match a table entry");
    }
    check(classify_ja_langmix_token_bytes("") == LangMixTokenClass::Neutral, "empty token");
    for (const char* s : {"或者", "願意", "向来", "順便", "自己的人生", "一點", "效果",
                          "專門", "都會", "情報控制", "油然而", "多方面的", "是非曲直",
                          "乃木希典", "什麼", "不知道", "可以", "可以堂", "日本我們研究", "我 們"}) {
        check(classify_ja_langmix_token_bytes(s) == LangMixTokenClass::JisJa, s);
    }

    for (const char* s : {"\xE7\x8F\xBE\xE5\x9C\xA8", "\xE9\x80\xB2\xE8\xA1\x8C",
                          "\xE4\xBD\xBF\xE7\x94\xA8", "\xE7\xA2\xBA\xE8\xAA\x8D",
                          "\xE5\x8F\xAF\xE8\x83\xBD", "\xE7\xB5\x90\xE6\x9E\x9C",
                          "\xE6\x96\xB9\xE6\xB3\x95", "\xE5\x95\x8F\xE9\xA1\x8C",
                          "\xE5\xBF\x85\xE8\xA6\x81", "\xE6\x83\x85\xE5\xA0\xB1",
                          "\xE5\xAE\x9F\xE8\xA3\x85", "\xE6\xA4\x9C\xE8\xA8\xBC",
                          "\xE6\xAF\x94\xE8\xBC\x83", "\xE7\x89\xB9\xE5\x88\xA5",
                          "\xE5\x9C\xB0\xE6\x96\xB9", "\xE6\x9D\xB1\xE8\xA5\xBF",
                          "\xE9\x96\x8B\xE5\xA7\x8B", "\xE7\xB5\x90\xE6\x9D\x9F",
                          "\xE7\x99\xBA\xE8\xA6\x8B", "\xE9\x80\x9A\xE9\x81\x8E",
                          "\xE9\x9C\x80\xE8\xA6\x81", "\xE6\x8F\x90\xE4\xBE\x9B",
                          "\xE9\x81\x8E\xE5\x8E\xBB", "\xE4\xB8\x80\xE5\x88\x87",
                          "\xE4\xB8\x80\xE5\xAE\x9A", "\xE4\xBB\xA5\xE5\x89\x8D",
                          "\xE4\xBB\xA5\xE5\xBE\x8C", "\xE4\xB9\x8B\xE5\x89\x8D",
                          "\xE4\xB9\x8B\xE5\xBE\x8C", "\xE4\xB9\x8B\xE9\x96\x93",
                          "\xE5\x85\xB6\xE4\xB8\xAD", "\xE7\x95\xB6\xE7\x84\xB6",
                          "\xE9\x9D\x9E\xE5\xB8\xB8", "\xE4\xB8\x8D\xE8\x83\xBD",
                          "\xE4\xB8\x80\xE7\x82\xB9", "\xE4\xB8\x80\xE7\x9B\xB4",
                          "\xE4\xB8\x80\xE4\xB8\x8B", "\xE6\x99\x82\xE5\x80\x99",
                          "\xE9\xA6\xAC\xE4\xB8\x8A", "\xE4\xB8\x80\xE8\xB5\xB7",
                          "\xE6\xB0\xB8\xE9\x81\xA0", "\xE6\x9C\x80\xE5\xBE\x8C",
                          "\xE7\x84\xA1\xE6\xB3\x95", "\xE7\x84\xA1\xE8\xAB\x96",
                          "\xE5\xA7\x8B\xE7\xB5\x82", "\xE6\x89\x93\xE7\xAE\x97",
                          "\xE4\xB8\x80\xE5\x80\x8B", "\xE4\xBA\xBA\xE7\x9A\x84",
                          "\xE7\x9C\x9F\xE7\x9A\x84", "\xE4\xBB\x96\xE7\x9A\x84",
                          "\xE6\x96\xB0\xE7\x9A\x84", "\xE5\x87\xBA\xE6\x9D\xA5",
                          "\xE6\x9C\x80\xE5\xA4\x9A", "\xE5\xA4\x96\xE9\x9D\xA2",
                          "\xE6\x89\x80\xE4\xBB\xA5", "\xE5\x8C\xBB\xE7\x94\x9F",
                          "\xE4\xB8\x8D\xE4\xBA\x86",
                          "\xE5\x8F\xAF\xE4\xBB\xA5\xE3\x81\xAE"}) {
        check(classify_ja_langmix_token_bytes(s) == LangMixTokenClass::JisJa, s);
    }

    for (const char* s : {"\xEC\x9D\xB4", "\xEB\x8B\xA4",
                          "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4"}) {
        check(classify_ja_langmix_token_bytes(s) == LangMixTokenClass::Hangul, s);
    }

    for (const char* s : {"\xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82",
                          "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7",
                          "\xCF\x82", "\xCE\xB1\xCE\xB9"}) {
        check(classify_ja_langmix_token_bytes(s) == LangMixTokenClass::CyrillicOther, s);
    }

    for (const char* s : {"\xC2\xB5", " \xC2\xB5", "\xCE\xB1", "\xCE\xBC",
                          "\xCF\x80", "\xCE\xA9",
                          "\xE2\x84\x93", "\xE2\x84\x9D", "\xE2\x84\x95",
                          "\xE2\x84\xA4", "\xE2\x84\x8F",
                          "\xC2\xAA", "\xC2\xBA", "\xCA\xB0",
                          "\xE3\x80\xBB", "\xE3\x80\xBC",
                          "GPU", " the", "123", "```", ""}) {
        check(classify_ja_langmix_token_bytes(s) == LangMixTokenClass::Neutral, s);
    }

    check(classify_ja_langmix_token_bytes(std::string_view("\xEC\x9D", 2)) ==
              LangMixTokenClass::Hangul,
          "incomplete Hangul fragment");
    check(classify_ja_langmix_token_bytes(std::string_view("\xD0", 1)) ==
              LangMixTokenClass::CyrillicOther,
          "incomplete Cyrillic fragment");
    check(classify_ja_langmix_token_bytes(std::string_view("\xE4\xB8", 2)) ==
              LangMixTokenClass::Neutral,
          "incomplete CJK fragment conservative neutral");
}

void test_tokenizer_load_and_fsm() {
    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_test_langmix_vocab_");
    check(temp_dir.ok(), "create temp dir");
    if (!temp_dir.ok()) return;
    const fs::path& base = temp_dir.path();

    const fs::path think_dir = base / "think_model";
    fs::create_directories(think_dir);
    {
        std::ofstream cfg(think_dir / "config.json");
        cfg << R"({"text_config":{"vocab_size":10}})";
    }
    {
        std::ofstream tj(think_dir / "tokenizer.json");
        tj << R"({
  "model": {
    "type": "BPE",
    "vocab": {
      "hello": 0,
      "\u65e5\u672c\u8a9e": 1,
      "\u8fd9": 2,
      "\ud55c": 3,
      "\u00b5": 4,
      "```": 5
    }
  },
  "added_tokens": [
    {"id": 6, "content": "<think>", "special": true},
    {"id": 7, "content": "</think>", "special": true}
  ],
  "decoder": {"type": "ByteLevel"}
})";
    }

    shelf::runtime::JaLangMixConfig cfg;
    const shelf::Status st =
        shelf::runtime::load_ja_langmix_vocab_from_model_dir(think_dir.string(), cfg);
    check(st.ok(), "load think tokenizer.json");
    check(cfg.token_classes.size() == 10u, "vocab_size includes reserved slots");
    check(cfg.open_token == 6, "resolved <think>");
    check(cfg.close_token == 7, "resolved </think>");
    check(cfg.token_classes[0] == static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::Neutral),
          "latin token neutral");
    check(cfg.token_classes[1] == static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::JisJa),
          "japanese token JisJa");
    check(cfg.token_classes[2] == static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::NonJisHanzi),
          "non-jis hanzi token");
    check(cfg.token_classes[3] == static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::Hangul),
          "hangul token");
    check(cfg.token_classes[4] == static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::Neutral),
          "micro sign protected neutral");
    check(cfg.token_classes[6] == static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::Neutral),
          "special token neutral");
    check(cfg.token_classes[9] == static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::Neutral),
          "reserved slot neutral");

    shelf::runtime::JaLangMixRequestState fsm;
    fsm.reset_for_prompt({6}, -1, &cfg);
    check(!fsm.post_think(), "thinking prompt starts pre-think");
    check(fsm.active_flags(&cfg) == 0u, "pre-think flags 0");
    fsm.ingest_token(5, &cfg);
    check(!fsm.in_fenced_code(), "CoT ignores markdown fences");
    fsm.ingest_token(7, &cfg);
    check(fsm.post_think(), "transitions post-think on </think>");
    check(fsm.active_flags(&cfg) == shelf::runtime::kLangMixGuardActiveBit,
          "active after </think>");

    fsm.reset_for_prompt({6, 7}, -1, &cfg);
    check(fsm.post_think(), "enable_thinking=false prompt starts post-think");
    check(fsm.active_flags(&cfg) == shelf::runtime::kLangMixGuardActiveBit,
          "enable_thinking=false active immediately");

    fsm.ingest_text("価格は $20$ です。$5 と $10 の差は $5$ で通常文です。");
    check(!fsm.in_latex(), "$20$ currency does not invert latex state");
    check(fsm.active_flags(&cfg) == shelf::runtime::kLangMixGuardActiveBit,
          "active after currency symbols");

    fsm.ingest_text("$$\n\\frac{a}{b}\n$$ ");
    check(!fsm.in_latex(), "exited $$...$$ block math");
    check(fsm.active_flags(&cfg) == shelf::runtime::kLangMixGuardActiveBit,
          "active after block math");
    fsm.ingest_text("$$x + y");
    check(fsm.in_latex(), "entered $$...$$ block math");
    check(fsm.active_flags(&cfg) == 0u, "exempt inside $$...$$");
    fsm.ingest_text("$$ ");
    check(!fsm.in_latex(), "exited $$...$$");

    fsm.ingest_text("\n~~~cpp\nint x = 1;\n~~~\n");
    check(!fsm.in_fenced_code(), "exited ~~~ fence");
    fsm.ingest_text("```py\n");
    check(fsm.in_fenced_code() && fsm.active_flags(&cfg) == 0u, "exempt inside ``` fence");
    fsm.ingest_text("```\n");
    check(!fsm.in_fenced_code() && fsm.active_flags(&cfg) != 0u, "active after ``` fence");

    fsm.ingest_text("`--ja-langmix-guard");
    check(fsm.in_inline_code() && fsm.active_flags(&cfg) == 0u, "exempt inside inline code");
    fsm.ingest_text("` ");
    check(!fsm.in_inline_code() && fsm.active_flags(&cfg) != 0u, "active after inline code");

    fsm.ingest_text("https://example.com/a");
    check(fsm.in_url() && fsm.active_flags(&cfg) == 0u, "exempt inside URL");
    fsm.ingest_text(" です");
    check(!fsm.in_url() && fsm.active_flags(&cfg) != 0u, "active after URL");

    fsm.ingest_text("\"HIP error");
    check(fsm.in_quote() && fsm.active_flags(&cfg) == 0u, "exempt inside ASCII quote");
    fsm.ingest_text("\" ");
    check(!fsm.in_quote() && fsm.active_flags(&cfg) != 0u, "active after ASCII quote");

    fsm.ingest_text("\xE2\x80\x9C" "quoted");
    check(fsm.in_quote() && fsm.active_flags(&cfg) == 0u, "exempt inside typographic quote");
    fsm.ingest_text("\xE2\x80\x9D ");
    check(!fsm.in_quote() && fsm.active_flags(&cfg) != 0u, "active after typographic quote");

    fsm.ingest_text("\"unclosed before turn 2");
    check(fsm.in_quote() && fsm.active_flags(&cfg) == 0u, "quote active before multi-turn <think>");
    fsm.ingest_token(6, &cfg);
    check(!fsm.post_think() && !fsm.in_quote() && fsm.active_flags(&cfg) == 0u,
          "multi-turn <think> resets post_think and protection state");
    fsm.ingest_token(2, &cfg);
    check(!fsm.post_think() && fsm.active_flags(&cfg) == 0u,
          "multi-turn CoT remains exempt");
    fsm.ingest_token(7, &cfg);
    check(fsm.post_think() && fsm.active_flags(&cfg) == shelf::runtime::kLangMixGuardActiveBit,
          "multi-turn </think> reactivates guard");

    const fs::path non_think_dir = base / "non_think_model";
    fs::create_directories(non_think_dir);
    {
        std::ofstream tj(non_think_dir / "tokenizer.json");
        tj << R"({
  "model": {
    "type": "BPE",
    "vocab": {"hello": 0, "\u65e5": 1}
  },
  "added_tokens": [],
  "decoder": {"type": "ByteLevel"}
})";
    }
    shelf::runtime::JaLangMixConfig ncfg;
    const shelf::Status nst =
        shelf::runtime::load_ja_langmix_vocab_from_model_dir(non_think_dir.string(), ncfg);
    check(nst.ok(), "load non-thinking tokenizer.json");
    check(ncfg.close_token == -1, "non-thinking close_token is -1");
    fsm.reset_for_prompt({0, 1}, -1, &ncfg);
    check(fsm.post_think(), "non-thinking model starts active");
    check(fsm.active_flags(&ncfg) == shelf::runtime::kLangMixGuardActiveBit,
          "non-thinking model active immediately");

    const fs::path unigram_dir = base / "unigram_model";
    fs::create_directories(unigram_dir);
    {
        std::ofstream tj(unigram_dir / "tokenizer.json");
        tj << R"({"model": {"type": "Unigram", "vocab": [["<unk>", 0.0], ["a", -1.0]]}})";
    }
    shelf::runtime::JaLangMixConfig ucfg;
    const shelf::Status ust =
        shelf::runtime::load_ja_langmix_vocab_from_model_dir(unigram_dir.string(), ucfg);
    check(!ust.ok() && ust.message().find("tokenizer.json") != std::string::npos &&
              ust.message().find("Unigram") != std::string::npos,
          "unigram vocab reports path and Unigram error context");

    const shelf::Status missing_st =
        shelf::runtime::load_ja_langmix_vocab_from_model_dir((base / "missing").string(), ucfg);
    check(!missing_st.ok() &&
              missing_st.message().find("tokenizer.json") != std::string::npos,
          "missing tokenizer.json reports path in error message");
}

bool contains_newly_neutral_symbol(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t adv = 1;
        if (b0 < 0x80u) {
            cp = b0;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
            cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                 static_cast<uint32_t>(static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            adv = 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
            cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                 (static_cast<uint32_t>(static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                 static_cast<uint32_t>(static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            adv = 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
            cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                 (static_cast<uint32_t>(static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                 (static_cast<uint32_t>(static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                 static_cast<uint32_t>(static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
            adv = 4;
        }
        i += adv;
        if (cp == 0x00AAu || cp == 0x00BAu || (0x02B0u <= cp && cp <= 0x02FFu) ||
            (0x2100u <= cp && cp <= 0x214Fu) || cp == 0x303Bu || cp == 0x303Cu) {
            return true;
        }
    }
    return false;
}

void test_optional_vocab_parity() {
    const char* model_dir = std::getenv("SHELF_LANGMIX_PARITY_MODEL_DIR");
    const char* bin_path = std::getenv("SHELF_LANGMIX_PARITY_BIN");
    if (model_dir == nullptr || model_dir[0] == '\0' ||
        bin_path == nullptr || bin_path[0] == '\0') {
        return;
    }

    shelf::runtime::JaLangMixConfig cfg;
    const shelf::Status st =
        shelf::runtime::load_ja_langmix_vocab_from_model_dir(model_dir, cfg);
    check(st.ok(), "parity load model tokenizer.json");
    if (!st.ok()) return;

    std::ifstream bin(bin_path, std::ios::binary | std::ios::ate);
    check(bin.is_open(), "parity open expected bin");
    if (!bin.is_open()) return;
    const std::streamsize sz = bin.tellg();
    bin.seekg(0, std::ios::beg);
    std::vector<uint8_t> expected(static_cast<size_t>(sz));
    bin.read(reinterpret_cast<char*>(expected.data()), sz);
    check(expected.size() == cfg.token_classes.size(), "parity vocab size match");
    if (expected.size() != cfg.token_classes.size()) return;

    size_t mismatches = 0;
    size_t expected_exclusions = 0;
    size_t new_matches = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        uint8_t e = expected[i];
        if (e == 5u || e == 6u) e = 0u;
        if (cfg.token_classes[i] != e) {
            if (e == 1u && cfg.token_classes[i] == 2u) {
                const std::string_view raw = cfg.token_surfaces[i];
                const auto first = raw.find_first_not_of(" \t\r\n");
                if (first != raw.npos) {
                    const auto token = raw.substr(first, raw.find_last_not_of(" \t\r\n") - first + 1);
                    const auto& tokens = shelf::runtime::detail::kPureChineseTokens;
                    if (std::binary_search(tokens.begin(), tokens.end(), token)) {
                        ++new_matches;
                        continue;
                    }
                }
            }
            if (e == 4u && cfg.token_classes[i] == 0u &&
                contains_newly_neutral_symbol(cfg.token_surfaces[i])) {
                ++expected_exclusions;
                continue;
            }
            if (mismatches < 10u) {
                std::printf("  parity mismatch tid=%zu got=%u expected=%u\n",
                            i, static_cast<unsigned>(cfg.token_classes[i]),
                            static_cast<unsigned>(e));
            }
            ++mismatches;
        }
    }
    std::printf("  parity expected neutral exclusions vs legacy bin: %zu\n",
                expected_exclusions);
    std::printf("  exact dictionary matches vs legacy bin: %zu\n", new_matches);
    check(mismatches == 0u, "vocab parity with legacy bin after expected reclassifications");
}

void test_guard_dispatch_plan() {
    const auto disabled = shelf::runtime::plan_ja_langmix_guard(false, false);
    check(!disabled.launch && !disabled.warn_skipped, "disabled guard stays untouched");

    const auto missing = shelf::runtime::plan_ja_langmix_guard(true, false);
    check(!missing.launch && missing.warn_skipped, "missing table warns instead of silent skip");

    const auto ready = shelf::runtime::plan_ja_langmix_guard(true, true);
    check(ready.launch && !ready.warn_skipped,
          "correctness fallback applies guard when device table is ready");
}

void test_logit_bias_file_parser() {
    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_test_logit_bias_");
    check(temp_dir.ok(), "create logit bias temp dir");
    if (!temp_dir.ok()) return;
    const fs::path& base = temp_dir.path();

    const fs::path txt_path = base / "bias.txt";
    {
        std::ofstream out(txt_path);
        out << "\xEF\xBB\xBF"
            << "# comment line\r\n"
            << "\n"
            << "42 : -12.5 # inline comment\n"
            << "10 3.25\n"
            << "7:-100.0\n"
            << "8 -150.25\n"
            << "9:-99.5\n"
            << "10:-2.0\n"
            << "99:-5.0\n"
            << "99:0.0";
    }
    std::vector<shelf::runtime::LogitBiasEntry> entries;
    check(shelf::runtime::load_logit_bias_file(txt_path.string(), entries, 12346u).ok(),
          "load text logit bias file");
    check(entries.size() == 5u, "text parser deduplicates and drops zero entries");
    if (entries.size() == 5u) {
        check(entries[0].token_id == 7u && std::isinf(entries[0].bias) && entries[0].bias < 0.0f,
              "bias -100.0 becomes -inf");
        check(entries[1].token_id == 8u && std::isinf(entries[1].bias) && entries[1].bias < 0.0f,
              "bias < -100.0 becomes -inf");
        check(entries[2].token_id == 9u && std::fabs(entries[2].bias - (-99.5f)) < 1e-5f,
              "bias > -100.0 stays finite");
        check(entries[3].token_id == 10u && std::fabs(entries[3].bias - (-2.0f)) < 1e-5f,
              "duplicate token_id uses last entry");
        check(entries[4].token_id == 42u && std::fabs(entries[4].bias - (-12.5f)) < 1e-5f,
              "colon syntax parsed");
    }

    const fs::path json_path = base / "bias.json";
    {
        std::ofstream out(json_path);
        out << R"({"12345": -12.0, "5": -100.0, "0": 2, "00": 3, "0": 1.5, "77": 0.0})";
    }
    check(shelf::runtime::load_logit_bias_file(json_path.string(), entries, 12346u).ok(),
          "load JSON logit bias file");
    check(entries.size() == 3u, "JSON parser drops zero entries and sorts");
    if (entries.size() == 3u) {
        check(entries[0].token_id == 0u && std::fabs(entries[0].bias - 1.5f) < 1e-5f,
              "JSON id 0 positive bias");
        check(entries[1].token_id == 5u && std::isinf(entries[1].bias) && entries[1].bias < 0.0f,
              "JSON hard ban <= -100");
        check(entries[2].token_id == 12345u && std::fabs(entries[2].bias - (-12.0f)) < 1e-5f,
              "JSON negative bias");
    }

    const fs::path empty_path = base / "empty.txt";
    {
        std::ofstream out(empty_path);
        out << "# only comments\n   \n";
    }
    check(shelf::runtime::load_logit_bias_file(empty_path.string(), entries, 12346u).ok() &&
              entries.empty(),
          "comment-only file loads cleanly with zero entries");

    check(!shelf::runtime::load_logit_bias_file("", entries, 12346u).ok(), "reject empty path");
    check(!shelf::runtime::load_logit_bias_file((base / "missing.txt").string(), entries, 12346u).ok(),
          "reject missing file");
    check(!shelf::runtime::load_logit_bias_file(base.string(), entries, 12346u).ok(),
          "reject directory path");

    for (const std::string& input : {std::string("1:5\0bad", 7), std::string("{\"1\":5}\0bad", 11)}) {
        std::ofstream(empty_path, std::ios::binary).write(input.data(), input.size());
        check(!shelf::runtime::load_logit_bias_file(empty_path.string(), entries, 8u).ok(),
              "reject embedded NUL");
    }
    std::ofstream(empty_path).close();
    check(shelf::runtime::load_logit_bias_file(empty_path.string(), entries, 8u).ok() && entries.empty(),
          "empty file loads with zero entries");

    {
        std::ofstream out(empty_path);
        for (size_t line = 0; line < 100000u; ++line) out << "7:3.25\n";
        out << "7:-99.99999";
    }
    check(shelf::runtime::load_logit_bias_file(empty_path.string(), entries, 8u).ok() &&
          entries.size() == 1u && entries.front().bias > -100.0f,
          "stream large duplicate file and keep the last finite bias above the threshold");

    const char* bad_cases[] = {
        "12346:0",
        R"({"12346":0})",
        R"({"4":[]})",
        R"({"4":{"5":0}})",
        R"({"4":true,"4":1})",
        "10 nan\n",
        "10 inf\n",
        "10 -inf\n",
        "10 +inf\n",
        "10 1e40\n",
        "-1 -5.0\n",
        "abc -5.0\n",
        "10\n",
        "10:\n",
        "10 -1.0 extra\n",
        R"({"10": "bad"})",
        R"({"10": true})",
        R"({"-1": -5.0})",
        R"({"10": 1e40})",
        R"([1, 2, 3])",
    };
    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); ++i) {
        const fs::path bad_path = base / ("bad_" + std::to_string(i) + ".txt");
        {
            std::ofstream out(bad_path);
            out << bad_cases[i];
        }
        check(!shelf::runtime::load_logit_bias_file(bad_path.string(), entries, 12346u).ok(),
              bad_cases[i]);
    }
}

}  // namespace

int main() {
    std::printf("ja_langmix_vocab unit tests\n");
    test_token_classification();
    test_tokenizer_load_and_fsm();
    test_guard_dispatch_plan();
    test_logit_bias_file_parser();
    test_optional_vocab_parity();
    std::printf("%s: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
