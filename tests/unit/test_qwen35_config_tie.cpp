#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include "support/temp_dir.h"
#include "support/test_harness.h"

#include <cstdio>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

using shelf::qwen35::read_qwen35_text_config;
using shelf::qwen_hybrid::read_tie_word_embeddings;

static shelf_test::TestContext g_ctx;
static fs::path g_root;

static const char* kTextConfig =
    R"json("vocab_size":248320,"hidden_size":2560,"num_hidden_layers":32,"intermediate_size":9728)json";

static void expect_tie(const std::string& name, const std::string& text, bool expected) {
    if (!g_ctx.check(shelf_test::write_config_json(g_root, name, text), name + ": write config")) return;
    const std::string dir = (g_root / name).string();

    auto cfg = read_qwen35_text_config(dir);
    g_ctx.check(cfg.ok(), name + ": text config parse: " + (cfg.ok() ? "" : cfg.status().message()));
    if (cfg.ok()) {
        g_ctx.check(cfg.value().tie_word_embeddings == expected,
                    name + ": text config tie_word_embeddings");
    }

    auto tie = read_tie_word_embeddings(dir);
    g_ctx.check(tie.ok(), name + ": tie reader: " + (tie.ok() ? "" : tie.status().message()));
    if (tie.ok()) {
        g_ctx.check(tie.value() == expected, name + ": tie reader value");
    }
}

static std::string with_text_config(const std::string& root_tie, const std::string& text_tie) {
    std::string text = R"json({"model_type":"qwen3_5")json";
    if (!root_tie.empty()) {
        text += R"json(,"tie_word_embeddings":)json";
        text += root_tie;
    }
    text += R"json(,"text_config":{)json";
    text += kTextConfig;
    if (!text_tie.empty()) {
        text += R"json(,"tie_word_embeddings":)json";
        text += text_tie;
    }
    text += "}}";
    return text;
}

int main() {
    shelf_test::ScopedTempDir temp_dir("qwen35_config_tie_");
    if (!temp_dir.ok()) {
        std::printf("FAIL mkdtemp\n");
        return 1;
    }
    g_root = temp_dir.path();

    expect_tie("root_false", with_text_config("false", ""), false);
    expect_tie("root_true", with_text_config("true", ""), true);
    expect_tie("root_false_wins", with_text_config("false", "true"), false);
    expect_tie("text_true", with_text_config("", "true"), true);
    expect_tie("text_false", with_text_config("", "false"), false);
    expect_tie("absent", with_text_config("", ""), false);

    return g_ctx.finish("test_qwen35_config_tie");
}
