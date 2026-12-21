#include "apps/compute/stdio_request_parse.h"
#include "support/temp_dir.h"

#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/kernels/optimized/sampling_common.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/hunyuan_dense/model/config.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/runtime/runtime_request.h>
#include <shelf/runtime/spec/spec_decode.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_sampling_and_stdio_narrowing_contracts() {
    using nlohmann::json;
    using shelf::app::StdioParseError;
    using shelf::app::parse_stdio_sampling;
    using shelf::scheduling::SamplingConfig;
    using shelf::scheduling::SamplingMode;
    using shelf::scheduling::make_sampling_request;
    using shelf::scheduling::validate_sampling_config;

    {
        SamplingConfig c;
        c.temperature = 0.0f;
        c.top_p = 1.0f;
        c.min_p = 0.0f;
        c.presence_penalty = -2.0f;
        check(validate_sampling_config(c).ok(), "temp=0 top_p=1 presence=-2 valid");
        check(make_sampling_request(c, true, 0u).mode == SamplingMode::Greedy,
              "temp=0 always maps to Greedy");
    }
    {
        SamplingConfig c;
        c.temperature = 0.0f;
        c.top_p = 0.25f;
        c.top_k = 4u;
        c.presence_penalty = 2.0f;
        check(validate_sampling_config(c).ok(), "temp=0 presence=+2 valid");
        check(make_sampling_request(c, true, 5u).mode == SamplingMode::Greedy,
              "temp=0 stays Greedy even with top_p/top_k");
    }
    {
        SamplingConfig c;
        c.temperature = 0.7f;
        c.top_p = 1.0f;
        c.presence_penalty = 0.0f;
        check(validate_sampling_config(c).ok(), "temp>0 top_p=1 valid");
        check(make_sampling_request(c, true, 9u).mode == SamplingMode::Stochastic,
              "temp>0 top_p=1 maps to Stochastic");
    }

    for (const char* raw : {
             R"({"temperature":0.0,"top_p":1.0,"min_p":0.0,"presence_penalty":-2.0})",
             R"({"temperature":0.8,"top_p":1.0,"min_p":1.0,"presence_penalty":2.0})",
             R"({"temperature":1e-45,"top_p":1e-45,"min_p":1e-45,"presence_penalty":-0.25})",
             R"({"temperature":3.4028234663852886e38,"top_p":1,"min_p":0,"presence_penalty":0})",
             R"({"temperature":1e-30,"top_p":1e-30,"min_p":1e-30,"presence_penalty":0.0})",
         }) {
        SamplingConfig s;
        StdioParseError err;
        const auto request = json::parse(raw);
        check(parse_stdio_sampling(request, s, err) &&
                  s.temperature == request.at("temperature").get<float>() &&
                  s.top_p == request.at("top_p").get<float>() &&
                  s.min_p == request.at("min_p").get<float>() &&
                  s.presence_penalty == request.at("presence_penalty").get<float>(), raw);
    }

    for (const char* raw : {
             R"({"temperature":-1e-70})",
             R"({"temperature":1e-50})",
             R"({"temperature":1e300})",
             R"({"temperature":3.4028235e38})",
             R"({"top_p":0.0})",
             R"({"top_p":1e-50})",
             R"({"top_p":1.00000001})",
             R"({"min_p":-1e-70})",
             R"({"min_p":1e-50})",
             R"({"min_p":1.00000001})",
             R"({"presence_penalty":-2.00000001})",
             R"({"presence_penalty":2.00000001})",
         }) {
        SamplingConfig s;
        StdioParseError err;
        check(!parse_stdio_sampling(json::parse(raw), s, err) && err.code == "invalid_argument",
              raw);
    }

    constexpr struct {
        uint64_t seed;
        uint32_t bits;
        float uniform;
    } cases[] = {
        {0x48691eea7619a8d2ull, 0u, 0x1p-33f},
        {0xb7b0bb9afb36f078ull, 1u, 0x1.8p-32f},
        {0xa516c7e7b792f3ccull, 0x7fffffffu, 0.5f},
        {0x0b3d9ed65fb4feecull, 0xffffff7fu, 0x1.fffffep-1f},
        {0x5554a21eda7fb8d4ull, 0xffffff80u, 0x1.fffffep-1f},
        {0xa75fc98e45da15aaull, 0xfffffffeu, 0x1.fffffep-1f},
        {0xc1601a834fe5cd45ull, 0xffffffffu, 0x1.fffffep-1f},
    };
    for (const auto& test : cases) {
        const auto bits = shelf::kernel::sampling_rng_bits(test.seed, 0, 0, 0);
        check(static_cast<uint32_t>(bits) == test.bits, "RNG boundary vector");
        const float u = shelf::kernel::sampling_uniform(test.seed, 0, 0, 0);
        check(u == test.uniform, "uniform in open interval at rounding boundary");
        check(std::isfinite(shelf::kernel::sampling_gumbel(u)), "finite Gumbel at RNG boundary");
    }
}

void test_ja_langmix_guard_joyo_and_standard_forms_not_blocked() {
    using shelf::runtime::LangMixTokenClass;
    using shelf::runtime::classify_ja_langmix_token_bytes;

    const char* allowed_ja_tokens[] = {
        "説明", "処理", "確認", "実装", "検証", "環境", "最適", "推論", "量子化",
        "日本語", "漢字", "標準", "字体", "常用", "変換", "結果", "計算", "高速",
        "設計", "構成", "状態", "遷移", "境界", "試験", "保証", "信頼", "精度",
        "國", "學", "變", "廣", "龍", "劍", "舊", "體", "齋", "邊", "澤", "櫻",
        "髙", "﨑", "鴎", "剝", "塡", "頰", "\xF0\xA0\xAE\x9F", "瘦", "繫", "麵", "俱",
        "ひらがな", "カタカナ", "々", "ー", "令和", "東京都", "研究開発",
        "株式会社", "機械学習", "自然言語処理", "並列計算", "メモリ帯域",
    };
    for (const char* tok : allowed_ja_tokens) {
        const auto cls = classify_ja_langmix_token_bytes(tok);
        check(cls == LangMixTokenClass::JisJa || cls == LangMixTokenClass::Neutral, tok);
    }

    const char* blocked_simplified_cn[] = {
        "这", "为", "们", "说", "对", "经", "问题", "说明", "处理", "确认",
    };
    for (const char* tok : blocked_simplified_cn) {
        check(classify_ja_langmix_token_bytes(tok) == LangMixTokenClass::NonJisHanzi, tok);
    }

    check(classify_ja_langmix_token_bytes("한국어") == LangMixTokenClass::Hangul,
          "hangul blocked");
    check(classify_ja_langmix_token_bytes("привет") == LangMixTokenClass::CyrillicOther,
          "cyrillic blocked");
}

void test_logit_bias_hard_ban_boundary_contracts() {
    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_pillar_d_bias_");
    check(temp_dir.ok(), "create logit bias temp dir");
    if (!temp_dir.ok()) return;
    const fs::path& base = temp_dir.path();

    const fs::path json_path = base / "boundary.json";
    {
        std::ofstream out(json_path);
        out << "{\"0\": -100.0, \"1\": -100.0001, \"2\": -99.9999, \"3\": 100.0, \"4\": -100.0, \"4\": 0.0, \"99\": -5.5}\n";
    }
    std::vector<shelf::runtime::LogitBiasEntry> entries;
    check(shelf::runtime::load_logit_bias_file(json_path.string(), entries, 100u).ok(),
          "JSON with trailing newline loads");
    check(entries.size() == 5u, "JSON zero override dropped");
    if (entries.size() == 5u) {
        check(entries[0].token_id == 0u && std::isinf(entries[0].bias) && entries[0].bias < 0.0f,
              "JSON -100.0 hard banned to -inf");
        check(entries[1].token_id == 1u && std::isinf(entries[1].bias) && entries[1].bias < 0.0f,
              "JSON -100.0001 hard banned to -inf");
        check(entries[2].token_id == 2u && std::isfinite(entries[2].bias) &&
                  entries[2].bias > -100.0f,
              "JSON -99.9999 remains finite");
        check(entries[3].token_id == 3u && std::fabs(entries[3].bias - 100.0f) < 1e-4f,
              "JSON +100.0 remains finite positive");
        check(entries[4].token_id == 99u && std::fabs(entries[4].bias - (-5.5f)) < 1e-4f,
              "JSON vocab_size-1 accepted");
    }

    const fs::path txt_path = base / "boundary.txt";
    {
        std::ofstream out(txt_path);
        out << "0:-100.0\n"
            << "1 -100.5\n"
            << "2:-99.999\n"
            << "3:-100.0\n"
            << "3:0.0\n"
            << "99 1.25\n";
    }
    check(shelf::runtime::load_logit_bias_file(txt_path.string(), entries, 100u).ok(),
          "text boundary file loads");
    check(entries.size() == 4u, "text zero override dropped");
    if (entries.size() == 4u) {
        check(entries[0].token_id == 0u && std::isinf(entries[0].bias) && entries[0].bias < 0.0f,
              "text -100.0 hard banned");
        check(entries[1].token_id == 1u && std::isinf(entries[1].bias) && entries[1].bias < 0.0f,
              "text -100.5 hard banned");
        check(entries[2].token_id == 2u && std::isfinite(entries[2].bias) &&
                  entries[2].bias > -100.0f,
              "text -99.999 stays finite");
        check(entries[3].token_id == 99u && std::fabs(entries[3].bias - 1.25f) < 1e-4f,
              "text vocab_size-1 accepted");
    }

    const fs::path oob_path = base / "oob.json";
    {
        std::ofstream out(oob_path);
        out << "{\"100\": -100.0}\n";
    }
    check(!shelf::runtime::load_logit_bias_file(oob_path.string(), entries, 100u).ok(),
          "token_id == vocab_size rejected");

    check(!shelf::runtime::logit_bias_enabled(), "logit bias disabled by default");
    check(!shelf::runtime::logit_bias_applies_to_vocab(100u),
          "logit bias does not apply when unset");
}

void test_stop_tokens_over_eight_contracts() {
    using shelf::runtime::CommitAction;
    using shelf::runtime::FinishReason;
    using shelf::runtime::RuntimeRequest;
    using shelf::runtime::SpecVerifyResult;
    using shelf::runtime::commit_sampled_token;
    using shelf::runtime::spec_bound_result;
    using shelf::scheduling::StopTokens;
    using shelf::scheduling::is_stop_token;

    StopTokens stops;
    for (int32_t i = 0; i < 24; ++i) {
        stops.push_back(1000 + i * 7);
    }
    stops.push_back(-1);

    for (std::size_t idx = 0; idx < 24u; ++idx) {
        check(is_stop_token(stops, stops[idx]), "is_stop_token matches index 0..23");
    }
    check(!is_stop_token(stops, -1), "negative stop sentinel never matches");
    check(!is_stop_token(stops, 99999), "non-stop token rejected");

    for (std::size_t idx : {0u, 7u, 8u, 9u, 15u, 23u}) {
        RuntimeRequest req;
        req.max_new_tokens = 16u;
        const auto action = commit_sampled_token(req, stops[idx], stops);
        check(action == CommitAction::Finished && req.finish_reason == FinishReason::Eos,
              "commit_sampled_token stops for >8 stop_tokens");

        RuntimeRequest ignored;
        ignored.max_new_tokens = 16u;
        ignored.ignore_eos = true;
        check(commit_sampled_token(ignored, stops[idx], stops) == CommitAction::Continue,
              "ignore_eos bypasses >8 stop_tokens");

        SpecVerifyResult vr;
        vr.num_drafts = 3u;
        vr.num_accepted_drafts = 3u;
        vr.emitted_tokens = {42, stops[idx], 43, 44};
        vr.num_emitted_tokens = 4u;
        vr.bonus_token_valid = true;
        vr.bonus_token = 44;
        const bool stopped = spec_bound_result(vr, 8u, stops);
        check(stopped && vr.emitted_tokens.size() == 2u && vr.emitted_tokens[1] == stops[idx] &&
                  !vr.bonus_token_valid && vr.correction_valid &&
                  vr.correction_token == stops[idx],
              "spec_bound_result truncates at >8 stop_tokens");
    }

    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_pillar_d_stops_");
    check(temp_dir.ok(), "create stop_tokens config temp dir");
    if (!temp_dir.ok()) return;

    const fs::path qwen_dir = temp_dir.path() / "qwen";
    fs::create_directories(qwen_dir);
    {
        std::ofstream cfg(qwen_dir / "config.json");
        cfg << R"({
  "model_type": "qwen3_5",
  "text_config": {
    "model_type": "qwen3_5_text",
    "vocab_size": 4096,
    "hidden_size": 128,
    "num_hidden_layers": 2,
    "full_attention_interval": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "intermediate_size": 256
  }
})";
    }
    {
        std::ofstream gen(qwen_dir / "generation_config.json");
        gen << R"({"eos_token_id":[10,11,12,13,14,15,16,17,18,19,20,21]})";
    }
    const auto qres = shelf::qwen35::read_qwen35_text_config(qwen_dir.string());
    check(qres.ok() && qres.value().stop_tokens.size() == 12u &&
              qres.value().stop_tokens[8] == 18 && qres.value().stop_tokens[11] == 21,
          "qwen35 preserves all 12 stop_tokens without truncating at 8");

    const fs::path hy_dir = temp_dir.path() / "hunyuan";
    fs::create_directories(hy_dir);
    {
        std::ofstream cfg(hy_dir / "config.json");
        cfg << R"({
  "model_type": "hunyuan_v1_dense",
  "architectures": ["HunYuanDenseV1ForCausalLM"],
  "vocab_size": 4096,
  "hidden_size": 128,
  "intermediate_size": 256,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "max_position_embeddings": 1024,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0
})";
    }
    {
        std::ofstream gen(hy_dir / "generation_config.json");
        gen << R"({"eos_token_id":[100,101,102,103,104,105,106,107,108,109,110,111]})";
    }
    const auto hres = shelf::hunyuan_dense::read_config(hy_dir.string());
    check(hres.ok() && hres.value().stop_tokens.size() == 12u &&
              hres.value().stop_tokens[8] == 108 && hres.value().stop_tokens[11] == 111,
          "hunyuan_dense preserves all 12 stop_tokens without truncating at 8");
}

}

int main() {
    test_sampling_and_stdio_narrowing_contracts();
    test_ja_langmix_guard_joyo_and_standard_forms_not_blocked();
    test_logit_bias_hard_ban_boundary_contracts();
    test_stop_tokens_over_eight_contracts();
    if (g_fail == 0) {
        std::printf("test_pillar_d_sampling_guard_contracts: ok\n");
        return 0;
    }
    std::fprintf(stderr, "test_pillar_d_sampling_guard_contracts: %d failures\n", g_fail);
    return 1;
}
