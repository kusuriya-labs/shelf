#include "apps/compute/stdio_request_parse.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <unistd.h>

using nlohmann::json;
using shelf::app::StdioParsedGenerate;
using shelf::app::StdioParsedThinking;
using shelf::app::StdioParseError;
using shelf::app::parse_stdio_draft_masks_header;
using shelf::app::parse_stdio_generate_fields;
using shelf::app::parse_stdio_int32;
using shelf::app::parse_stdio_int64;
using shelf::app::parse_stdio_request_id;
using shelf::app::parse_stdio_sampling;
using shelf::app::parse_stdio_seed;
using shelf::app::parse_stdio_thinking;
using shelf::app::parse_stdio_uint32;
using shelf::app::parse_stdio_uint64;
using shelf::scheduling::SamplingConfig;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

json parse_json(const std::string& raw) {
    return json::parse(raw);
}

void test_integer_primitives() {
    int64_t i64 = 0;
    check(parse_stdio_int64(parse_json("0"), i64) && i64 == 0, "int64 0");
    check(parse_stdio_int64(parse_json("-1"), i64) && i64 == -1, "int64 -1");
    check(parse_stdio_int64(parse_json("9223372036854775807"), i64) &&
              i64 == std::numeric_limits<int64_t>::max(),
          "int64 max");
    check(parse_stdio_int64(parse_json("-9223372036854775808"), i64) &&
              i64 == std::numeric_limits<int64_t>::min(),
          "int64 min");
    check(!parse_stdio_int64(parse_json("9223372036854775808"), i64), "int64 max+1 rejected");
    check(!parse_stdio_int64(parse_json("18446744073709551615"), i64), "uint64 max rejected for int64");
    check(!parse_stdio_int64(parse_json("-9223372036854775809"), i64), "int64 min-1 rejected");
    check(!parse_stdio_int64(parse_json("1.0"), i64), "float rejected for int64");
    check(!parse_stdio_int64(parse_json("true"), i64), "bool rejected for int64");
    check(!parse_stdio_int64(parse_json("\"1\""), i64), "string rejected for int64");
    check(!parse_stdio_int64(parse_json("null"), i64), "null rejected for int64");

    uint64_t u64 = 0;
    check(parse_stdio_uint64(parse_json("0"), u64) && u64 == 0, "uint64 0");
    check(parse_stdio_uint64(json(42), u64) && u64 == 42, "uint64 cpp int");
    check(parse_stdio_uint64(parse_json("18446744073709551615"), u64) &&
              u64 == std::numeric_limits<uint64_t>::max(),
          "uint64 max");
    check(!parse_stdio_uint64(parse_json("-1"), u64), "uint64 -1 rejected");
    check(!parse_stdio_uint64(parse_json("-9223372036854775808"), u64), "uint64 int64_min rejected");
    check(!parse_stdio_uint64(parse_json("18446744073709551616"), u64), "uint64 max+1 rejected");
    check(!parse_stdio_uint64(parse_json("1.5"), u64), "uint64 float rejected");

    uint32_t u32 = 0;
    check(parse_stdio_uint32(parse_json("0"), u32) && u32 == 0u, "uint32 0");
    check(parse_stdio_uint32(parse_json("4294967295"), u32) &&
              u32 == std::numeric_limits<uint32_t>::max(),
          "uint32 max");
    check(!parse_stdio_uint32(parse_json("-1"), u32), "uint32 -1 rejected");
    check(!parse_stdio_uint32(parse_json("4294967296"), u32), "uint32 2^32 rejected");
    check(!parse_stdio_uint32(parse_json("4294967297"), u32), "uint32 2^32+1 rejected");
    check(!parse_stdio_uint32(parse_json("18446744073709551615"), u32), "uint32 uint64_max rejected");
    check(!parse_stdio_uint32(parse_json("1.0"), u32), "uint32 float rejected");

    int32_t i32 = 0;
    check(parse_stdio_int32(parse_json("0"), i32) && i32 == 0, "int32 0");
    check(parse_stdio_int32(parse_json("2147483647"), i32) &&
              i32 == std::numeric_limits<int32_t>::max(),
          "int32 max");
    check(parse_stdio_int32(parse_json("-2147483648"), i32) &&
              i32 == std::numeric_limits<int32_t>::min(),
          "int32 min");
    check(!parse_stdio_int32(parse_json("2147483648"), i32), "int32 max+1 rejected");
    check(!parse_stdio_int32(parse_json("-2147483649"), i32), "int32 min-1 rejected");
    check(!parse_stdio_int32(parse_json("4294967296"), i32), "int32 2^32 rejected");
    check(!parse_stdio_int32(parse_json("18446744073709551615"), i32), "int32 uint64_max rejected");

    uint64_t seed = 0;
    check(parse_stdio_seed(parse_json("0"), seed) && seed == 0u, "seed 0");
    check(parse_stdio_seed(parse_json("42"), seed) && seed == 42u, "seed 42");
    check(parse_stdio_seed(parse_json("-1"), seed) &&
              seed == std::numeric_limits<uint64_t>::max(),
          "seed -1 preserves uint64 cast");
    check(parse_stdio_seed(parse_json("-9223372036854775808"), seed) &&
              seed == (uint64_t{1} << 63),
          "seed int64_min preserves uint64 cast");
    check(parse_stdio_seed(parse_json("9223372036854775807"), seed) &&
              seed == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
          "seed int64_max");
    check(parse_stdio_seed(parse_json("18446744073709551615"), seed) &&
              seed == std::numeric_limits<uint64_t>::max(),
          "seed uint64_max");
    check(!parse_stdio_seed(parse_json("18446744073709551616"), seed), "seed 2^64 rejected");
    check(!parse_stdio_seed(parse_json("-9223372036854775809"), seed), "seed -2^63-1 rejected");
    check(!parse_stdio_seed(parse_json("1.5"), seed), "seed float rejected");
    check(!parse_stdio_seed(parse_json("true"), seed), "seed bool rejected");
    check(!parse_stdio_seed(parse_json("\"1\""), seed), "seed string rejected");
}

void test_request_id() {
    int64_t id = 0;
    check(parse_stdio_request_id(parse_json(R"({"request_id":1})"), id) && id == 1,
          "request_id 1");
    check(parse_stdio_request_id(parse_json(R"({"request_id":-9223372036854775808})"), id) &&
              id == std::numeric_limits<int64_t>::min(),
          "request_id int64_min");
    check(!parse_stdio_request_id(parse_json(R"({})"), id), "missing request_id");
    check(!parse_stdio_request_id(parse_json(R"({"request_id":9223372036854775808})"), id),
          "request_id 2^63 rejected");
    check(!parse_stdio_request_id(parse_json(R"({"request_id":18446744073709551615})"), id),
          "request_id uint64_max rejected");
    check(!parse_stdio_request_id(parse_json(R"({"request_id":1.5})"), id),
          "request_id float rejected");
}

void test_sampling() {
    {
        SamplingConfig s;
        StdioParseError err;
        check(parse_stdio_sampling(parse_json(R"({"top_k":4294967295,"seed":-1})"), s, err) &&
                  s.top_k == std::numeric_limits<uint32_t>::max() &&
                  s.seed == std::numeric_limits<uint64_t>::max(),
              "sampling top_k uint32_max + negative int64 seed");
    }
    for (const std::string& raw : {
             std::string(R"({"top_k":-1})"),
             std::string(R"({"top_k":4294967296})"),
             std::string(R"({"top_k":18446744073709551615})"),
         }) {
        SamplingConfig s;
        StdioParseError err;
        check(!parse_stdio_sampling(parse_json(raw), s, err) &&
                  err.code == "invalid_argument" && err.message == "top_k must be in range",
              "sampling top_k out of range");
    }
    for (const std::string& raw : {
             std::string(R"({"top_k":"10"})"),
             std::string(R"({"top_k":1.5})"),
             std::string(R"({"top_k":true})"),
             std::string(R"({"top_k":18446744073709551616})"),
         }) {
        SamplingConfig s;
        StdioParseError err;
        check(!parse_stdio_sampling(parse_json(raw), s, err) &&
                  err.code == "invalid_argument" && err.message == "top_k must be an integer",
              "sampling top_k non-integer");
    }
    {
        SamplingConfig s;
        StdioParseError err;
        check(!parse_stdio_sampling(parse_json(R"({"seed":"1"})"), s, err) &&
                  err.code == "invalid_argument" && err.message == "seed must be an integer",
              "sampling seed non-integer");
    }
    {
        SamplingConfig s;
        StdioParseError err;
        check(parse_stdio_sampling(parse_json(R"({"presence_penalty":1.25})"), s, err) &&
                  s.presence_penalty == 1.25f,
              "sampling positive presence_penalty");
        check(parse_stdio_sampling(parse_json(R"({"presence_penalty":-2.0})"), s, err) &&
                  s.presence_penalty == -2.0f,
              "sampling negative boundary presence_penalty");
        check(parse_stdio_sampling(parse_json(R"({"presence_penalty":null})"), s, err) &&
                  s.presence_penalty == 0.0f,
              "sampling zero presence_penalty");
    }
    for (const std::string& raw : {
             std::string(R"({"presence_penalty":true})"),
             std::string(R"({"presence_penalty":"0.5"})"),
             std::string(R"({"presence_penalty":-2.01})"),
             std::string(R"({"presence_penalty":2.01})"),
             std::string(R"({"presence_penalty":2.00000001})"),
         }) {
        SamplingConfig s;
        StdioParseError err;
        check(!parse_stdio_sampling(parse_json(raw), s, err) &&
                  err.code == "invalid_argument",
              "sampling invalid presence_penalty rejected");
    }
}

void test_thinking() {
    constexpr std::size_t kVocab = 248320;
    {
        StdioParsedThinking t;
        StdioParseError err;
        check(parse_stdio_thinking(parse_json(R"({"reasoning_budget_tokens":0,"reasoning_close_token":-1})"),
                                   8u, kVocab, t, err) &&
                  t.tokens == 0u && t.close_token == -1,
              "thinking default sentinel -1 with budget 0");
    }
    {
        StdioParsedThinking t;
        StdioParseError err;
        check(parse_stdio_thinking(parse_json(R"({"reasoning_budget_tokens":8,"reasoning_close_token":248319})"),
                                   8u, kVocab, t, err) &&
                  t.tokens == 8u && t.close_token == 248319,
              "thinking budget == max_new_tokens and vocab_size-1");
    }
    for (const std::string& raw : {
             std::string(R"({"reasoning_budget_tokens":"abc"})"),
             std::string(R"({"reasoning_budget_tokens":null})"),
             std::string(R"({"reasoning_budget_tokens":true})"),
             std::string(R"({"reasoning_budget_tokens":1.5})"),
             std::string(R"({"reasoning_budget_tokens":{}})"),
             std::string(R"({"reasoning_budget_tokens":[]})"),
             std::string(R"({"reasoning_budget_tokens":-1})"),
             std::string(R"({"reasoning_budget_tokens":4294967296})"),
             std::string(R"({"reasoning_budget_tokens":18446744073709551615})"),
         }) {
        StdioParsedThinking t;
        StdioParseError err;
        check(!parse_stdio_thinking(parse_json(raw), 8u, kVocab, t, err) &&
                  err.code == "invalid_argument" &&
                  err.message == "reasoning_budget_tokens must be a non-negative integer",
              "thinking budget type/range rejected without throwing");
    }
    for (const std::string& raw : {
             std::string(R"({"reasoning_close_token":"abc"})"),
             std::string(R"({"reasoning_close_token":null})"),
             std::string(R"({"reasoning_close_token":true})"),
             std::string(R"({"reasoning_close_token":1.5})"),
             std::string(R"({"reasoning_close_token":{}})"),
             std::string(R"({"reasoning_close_token":[]})"),
             std::string(R"({"reasoning_close_token":2147483648})"),
             std::string(R"({"reasoning_close_token":-2147483649})"),
             std::string(R"({"reasoning_close_token":4294967296})"),
             std::string(R"({"reasoning_close_token":18446744073709551615})"),
         }) {
        StdioParsedThinking t;
        StdioParseError err;
        check(!parse_stdio_thinking(parse_json(raw), 8u, kVocab, t, err) &&
                  err.code == "invalid_argument" &&
                  err.message == "reasoning_close_token must be an integer",
              "thinking close_token type/int32 range rejected without throwing");
    }
    for (const std::string& raw : {
             std::string(R"({"reasoning_close_token":-2})"),
             std::string(R"({"reasoning_close_token":248320})"),
             std::string(R"({"reasoning_close_token":2147483647})"),
         }) {
        StdioParsedThinking t;
        StdioParseError err;
        check(!parse_stdio_thinking(parse_json(raw), 8u, kVocab, t, err) &&
                  err.code == "invalid_argument" &&
                  err.message == "reasoning_close_token out of range",
              "thinking close_token semantic range rejected");
    }
    {
        StdioParsedThinking t;
        StdioParseError err;
        check(!parse_stdio_thinking(parse_json(R"({"reasoning_budget_tokens":1,"reasoning_close_token":-1})"),
                                    8u, kVocab, t, err) &&
                  err.code == "invalid_argument" &&
                  err.message == "reasoning_close_token is required with reasoning_budget_tokens",
              "thinking close_token required when budget > 0");
    }
    {
        StdioParsedThinking t;
        StdioParseError err;
        check(!parse_stdio_thinking(parse_json(R"({"reasoning_budget_tokens":9,"reasoning_close_token":104})"),
                                    8u, kVocab, t, err) &&
                  err.code == "invalid_argument" &&
                  err.message == "reasoning_budget_tokens exceeds max_new_tokens",
              "thinking budget exceeds max_new_tokens");
    }
    {
        StdioParsedThinking t;
        StdioParseError err;
        check(parse_stdio_thinking(
                  parse_json(R"({"reasoning_budget_tokens":4,"reasoning_open_token":103,"reasoning_close_token":104,"reasoning_soft_close_tokens":[20,21,104]})"),
                  8u, kVocab, t, err) &&
                  t.tokens == 4u && t.close_token == 104 &&
                  t.soft_close_tokens == std::vector<int32_t>({20, 21, 104}),
              "valid reasoning_soft_close_tokens parsed");
    }
    {
        StdioParsedThinking t;
        StdioParseError err;
        check(parse_stdio_thinking(
                  parse_json(R"({"reasoning_budget_tokens":4,"reasoning_close_token":104,"reasoning_soft_close_tokens":null})"),
                  8u, kVocab, t, err) &&
                  t.soft_close_tokens.empty(),
              "null reasoning_soft_close_tokens treated as absent");
    }
    for (const std::string& raw : {
             std::string(R"({"reasoning_budget_tokens":4,"reasoning_close_token":104,"reasoning_soft_close_tokens":[]})"),
             std::string(R"({"reasoning_budget_tokens":4,"reasoning_close_token":104,"reasoning_soft_close_tokens":"bad"})"),
             std::string(R"({"reasoning_budget_tokens":4,"reasoning_close_token":104,"reasoning_soft_close_tokens":[20,"x",104]})"),
             std::string(R"({"reasoning_budget_tokens":4,"reasoning_close_token":104,"reasoning_soft_close_tokens":[-1,104]})"),
             std::string(R"({"reasoning_budget_tokens":4,"reasoning_close_token":104,"reasoning_soft_close_tokens":[248320,104]})"),
             std::string(R"({"reasoning_budget_tokens":0,"reasoning_close_token":104,"reasoning_soft_close_tokens":[20,104]})"),
             std::string(R"({"reasoning_budget_tokens":4,"reasoning_close_token":104,"reasoning_soft_close_tokens":[20,21]})"),
             std::string(R"({"reasoning_budget_tokens":4,"reasoning_close_token":104,"reasoning_soft_close_tokens":[20,104,104]})"),
             std::string(R"({"reasoning_budget_tokens":4,"reasoning_open_token":103,"reasoning_close_token":104,"reasoning_soft_close_tokens":[103,104]})"),
         }) {
        StdioParsedThinking t;
        StdioParseError err;
        check(!parse_stdio_thinking(parse_json(raw), 8u, kVocab, t, err) &&
                  err.code == "invalid_argument",
              "invalid reasoning_soft_close_tokens rejected");
    }
    {
        nlohmann::json over = nlohmann::json::array();
        for (std::size_t i = 0; i < 64u; ++i) over.push_back(20);
        over.push_back(104);
        nlohmann::json req = {
            {"reasoning_budget_tokens", 4},
            {"reasoning_close_token", 104},
            {"reasoning_soft_close_tokens", over},
        };
        StdioParsedThinking t;
        StdioParseError err;
        check(!parse_stdio_thinking(req, 8u, kVocab, t, err) &&
                  err.code == "invalid_argument",
              "reasoning_soft_close_tokens exceeding max length rejected");
    }
    {
        check(shelf::app::is_allowed_generate_field("reasoning_soft_close_tokens", false) &&
                  shelf::app::is_allowed_generate_field("reasoning_soft_close_tokens", true),
              "reasoning_soft_close_tokens allowed on normal and MTP paths");
    }
}

void test_generate_issue59_and_contracts() {
    constexpr uint64_t kMaxSeq = 256;
    constexpr std::size_t kVocab = 248320;

    for (const std::string& raw : {
             std::string(R"({"op":"generate","request_id":1,"input_ids":[9707,11,1879],"max_new_tokens":4294967297})"),
             std::string(R"({"op":"generate","request_id":2,"input_ids":[9707,11,1879],"max_new_tokens":4294967296})"),
             std::string(R"({"op":"generate","request_id":5,"input_ids":[9707],"max_new_tokens":0})"),
             std::string(R"({"op":"generate","request_id":6,"input_ids":[9707],"max_new_tokens":-1})"),
             std::string(R"({"op":"generate","request_id":7,"input_ids":[9707],"max_new_tokens":18446744073709551615})"),
             std::string(R"({"op":"generate","request_id":8,"input_ids":[9707],"max_new_tokens":18446744073709551616})"),
         }) {
        StdioParsedGenerate out;
        StdioParseError err;
        check(!parse_stdio_generate_fields(parse_json(raw), false, kMaxSeq, kVocab, out, err) &&
                  err.code == "invalid_argument" &&
                  err.message == "max_new_tokens must be a positive integer",
              "issue59 max_new_tokens overflow/non-positive");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(!parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":3,"input_ids":[9707,11,1879],"max_new_tokens":2,"top_k":4294967296})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  err.code == "invalid_argument" && err.message == "top_k must be in range",
              "issue59 top_k 2^32");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(!parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":4,"input_ids":[4294977003,11,1879],"max_new_tokens":2})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  err.code == "invalid_argument" &&
                  err.message == "input_ids must contain integers",
              "issue59 input_ids 2^32+9707");
    }

    for (const std::string& raw : {
             std::string(R"({"op":"generate","request_id":9,"input_ids":[-1,11],"max_new_tokens":2})"),
             std::string(R"({"op":"generate","request_id":10,"input_ids":[248320,11],"max_new_tokens":2})"),
             std::string(R"({"op":"generate","request_id":11,"input_ids":[1000000000],"max_new_tokens":2})"),
         }) {
        StdioParsedGenerate out;
        StdioParseError err;
        check(!parse_stdio_generate_fields(parse_json(raw), false, kMaxSeq, kVocab, out, err) &&
                  err.code == "invalid_argument" &&
                  err.message == "input_ids token_id out of range",
              "input_ids vocab range rejected");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(!parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":12,"input_ids":[1,2],"max_new_tokens":1024})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  err.code == "invalid_argument" &&
                  err.message == "input_ids + max_new_tokens exceeds max_seq_len",
              "valid uint32 max_new_tokens > max_seq_len preserves max_seq_len error");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":13,"input_ids":[0,248319],"max_new_tokens":254,"seed":-42,"top_k":50,"prefix_cache_checkpoint_position":0})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  out.input_ids.size() == 2u && out.max_new_tokens == 254u &&
                  out.sampling.top_k == 50u &&
                  out.sampling.seed == static_cast<uint64_t>(int64_t{-42}),
              "exact boundary input_ids + max_new_tokens == max_seq_len");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(!parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":14,"input_ids":[1,2],"max_new_tokens":2,"prefix_cache_checkpoint_position":18446744073709551615})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  err.code == "invalid_argument" &&
                  err.message.find("prefix_cache_checkpoint_position must be 0") != std::string::npos,
              "checkpoint uint64_max rejected");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":15,"input_ids":[1,2,3],"max_new_tokens":4,"prefix_cache_save_hint":1})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  out.prefix_cache_save_hint == 1u,
              "prefix_cache_save_hint accepted on non-mtp path");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":16,"input_ids":[1,2,3],"max_new_tokens":4,"prefix_cache_save_hint":2})"),
                  true, kMaxSeq, kVocab, out, err) &&
                  out.prefix_cache_save_hint == 2u,
              "prefix_cache_save_hint accepted on mtp path");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(!parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":17,"input_ids":[1,2,3],"max_new_tokens":4,"prefix_cache_save_hint":-1})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  err.code == "invalid_argument",
              "negative prefix_cache_save_hint rejected");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(!parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":18,"input_ids":[1,2,3],"max_new_tokens":4,"prefix_cache_save_hint":"64"})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  err.code == "invalid_argument",
              "string prefix_cache_save_hint rejected");
    }
    for (const bool mtp : {false, true}) {
        StdioParsedGenerate out;
        StdioParseError err;
        auto req = parse_json(R"({"op":"generate","request_id":19,"input_ids":[1,2,3],"max_new_tokens":4})");
        req["mm_payload_path"] = "payload.bin";
        req["mrope_delta"] = -1;
        check(parse_stdio_generate_fields(req, mtp, kMaxSeq, kVocab, out, err) &&
                  out.mm_payload_path == "payload.bin" && out.mrope_delta == -1,
              "multimodal metadata parsed");
        req["mm_payload_path"] = std::string("abc\0def", 7);
        check(!parse_stdio_generate_fields(req, mtp, kMaxSeq, kVocab, out, err),
              "embedded NUL in payload path rejected");
        req.erase("mm_payload_path");
        req.erase("mrope_delta");
        for (const auto hint : {3ull, 4ull, 4294967295ull, 4294967296ull}) {
            req["prefix_cache_save_hint"] = hint;
            check(!parse_stdio_generate_fields(req, mtp, kMaxSeq, kVocab, out, err) &&
                      err.code == "invalid_argument", "out-of-range prefix hint rejected");
        }
        req["prefix_cache_save_hint"] = 1;
        req["prefix_cache_checkpoint_position"] = 1;
        check(!parse_stdio_generate_fields(req, mtp, kMaxSeq, kVocab, out, err) &&
                  err.message.find("checkpoint_position") != std::string::npos,
              "save hint never overrides checkpoint validation");
    }
}

void test_post_thinking() {
    constexpr uint64_t kMaxSeq = 256;
    constexpr std::size_t kVocab = 248320;

    for (bool mtp_path : {false, true}) {
        StdioParsedGenerate out;
        StdioParseError err;
        check(parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":20,"input_ids":[1,248068],"max_new_tokens":16,"temperature":1.0,"top_p":0.95,"top_k":20,"seed":99,"reasoning_open_token":248068,"reasoning_close_token":248069,"post_thinking":{"temperature":0.6}})"),
                  mtp_path, kMaxSeq, kVocab, out, err) &&
                  out.post_thinking.enabled &&
                  out.post_thinking.open_token == 248068 &&
                  out.post_thinking.close_token == 248069 &&
                  out.post_thinking.sampling.temperature == 0.6f &&
                  out.post_thinking.sampling.top_p == 0.95f &&
                  out.post_thinking.sampling.min_p == 0.0f &&
                  out.post_thinking.sampling.top_k == 20u &&
                  out.post_thinking.sampling.seed == 99u,
              mtp_path ? "mtp post_thinking partial override inherits base"
                       : "non-mtp post_thinking partial override inherits base");
    }

    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":21,"input_ids":[1,2],"max_new_tokens":8,"temperature":1.0,"presence_penalty":0.5,"reasoning_close_token":248069,"post_thinking":{"temperature":0.6,"top_p":0.85,"min_p":0.05,"presence_penalty":-0.5,"top_k":12}})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  out.post_thinking.enabled &&
                  out.post_thinking.open_token == -1 &&
                  out.post_thinking.close_token == 248069 &&
                  out.post_thinking.sampling.temperature == 0.6f &&
                  out.post_thinking.sampling.top_p == 0.85f &&
                  out.post_thinking.sampling.min_p == 0.05f &&
                  out.post_thinking.sampling.presence_penalty == -0.5f &&
                  out.post_thinking.sampling.top_k == 12u,
              "post_thinking all fields without open_token");
    }
    {
        StdioParsedGenerate out;
        StdioParseError err;
        check(parse_stdio_generate_fields(
                  parse_json(R"({"op":"generate","request_id":210,"input_ids":[1,2],"max_new_tokens":8,"presence_penalty":0.75,"reasoning_close_token":248069,"post_thinking":{"temperature":0.6}})"),
                  false, kMaxSeq, kVocab, out, err) &&
                  out.post_thinking.sampling.presence_penalty == 0.75f,
              "post_thinking inherits base presence_penalty");
    }

    const char* bad_cases[] = {
        R"({"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"min_p":1.00000001}})",
        R"({"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"temperature":1e300}})",
        R"({"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"temperature":-1e-70}})",
        R"({"op":"generate","request_id":22,"input_ids":[1],"max_new_tokens":4,"post_thinking":{"temperature":0.6}})",
        R"({"op":"generate","request_id":23,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{}})",
        R"({"op":"generate","request_id":24,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":123})",
        R"({"op":"generate","request_id":25,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"seed":1}})",
        R"({"op":"generate","request_id":26,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"temperature":-0.1}})",
        R"({"op":"generate","request_id":27,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"top_p":0.0}})",
        R"({"op":"generate","request_id":28,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"min_p":1.5}})",
        R"({"op":"generate","request_id":29,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"top_k":-1}})",
        R"({"op":"generate","request_id":30,"input_ids":[1],"max_new_tokens":4,"reasoning_open_token":10,"reasoning_close_token":10,"post_thinking":{"temperature":0.6}})",
        R"({"op":"generate","request_id":31,"input_ids":[1],"max_new_tokens":4,"reasoning_open_token":248320,"reasoning_close_token":10,"post_thinking":{"temperature":0.6}})",
        R"({"op":"generate","request_id":32,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"presence_penalty":2.5}})",
        R"({"op":"generate","request_id":33,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"presence_penalty":-2.5}})",
        R"({"op":"generate","request_id":34,"input_ids":[1],"max_new_tokens":4,"reasoning_close_token":10,"post_thinking":{"presence_penalty":true}})",
    };
    for (std::size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); ++i) {
        StdioParsedGenerate out;
        StdioParseError err;
        const std::string label = "post_thinking invalid case " + std::to_string(i);
        check(!parse_stdio_generate_fields(parse_json(bad_cases[i]), false, kMaxSeq, kVocab, out,
                                           err) &&
                  err.code == "invalid_argument",
              label.c_str());
    }
}

void test_draft_masks_header() {
    uint32_t prefix = 0;
    check(parse_stdio_draft_masks_header(
              parse_json(R"({"valid_prefix":0,"bitmasks":["AAAA"]})"), 4u, prefix) &&
              prefix == 0u,
          "draft_masks valid_prefix 0");
    check(parse_stdio_draft_masks_header(
              parse_json(R"({"valid_prefix":2,"bitmasks":["A","B","C"]})"), 2u, prefix) &&
              prefix == 2u,
          "draft_masks valid_prefix == count");
    check(!parse_stdio_draft_masks_header(
              parse_json(R"({"valid_prefix":-1,"bitmasks":[]})"), 4u, prefix),
          "draft_masks negative valid_prefix");
    check(!parse_stdio_draft_masks_header(
              parse_json(R"({"valid_prefix":4294967296,"bitmasks":["A"]})"), 4u, prefix),
          "draft_masks 2^32 valid_prefix");
    check(!parse_stdio_draft_masks_header(
              parse_json(R"({"valid_prefix":3,"bitmasks":["A","B","C","D"]})"), 2u, prefix),
          "draft_masks valid_prefix > count");
}

}

int main() {
    for (const auto& op : {json(nullptr), json(1), json::array(), json::object()}) {
        check(shelf::app::stdio_operation(json{{"op", op}}) == nullptr, "invalid op type");
    }
    const json ping{{"op", "ping"}};
    const auto* operation = shelf::app::stdio_operation(ping);
    check(operation && *operation == "ping", "valid operation after invalid input");
    char path[] = "/tmp/shelf-prefix-XXXXXX";
    int fd = mkstemp(path);
    check(fd >= 0, "create prefix fixture");
    if (fd >= 0) {
        std::vector<int32_t> out;
        StdioParseError error;
        int32_t id = 17;
        check(write(fd, &id, sizeof(id)) == sizeof(id), "write prefix fixture");
        check(!shelf::app::load_prefix_ids_file(path, 0, 32, out, error), "prefix length limit");
        check(shelf::app::load_prefix_ids_file(path, 1, 32, out, error) && out[0] == id, "prefix read");
        id = 31;
        check(pwrite(fd, &id, sizeof(id), 0) == sizeof(id), "replace prefix contents");
        check(!shelf::app::load_prefix_ids_file(path, 1, 24, out, error), "validate current prefix contents");
        close(fd);
        unlink(path);
    }
    test_integer_primitives();
    test_request_id();
    test_sampling();
    test_thinking();
    test_post_thinking();
    test_generate_issue59_and_contracts();
    test_draft_masks_header();
    if (g_fail == 0) {
        std::printf("test_stdio_request_parse: ok\n");
        return 0;
    }
    return 1;
}
